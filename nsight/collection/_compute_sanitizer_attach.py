# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wait for a self-injected sanitizer backend and exec its attach frontend."""

import os
import sys
import time
from pathlib import Path
from typing import NoReturn

_TCP_LISTEN_STATE = "0A"
_POLL_INTERVAL_SECONDS = 0.01


def _parent_is_alive(parent_pid: int) -> bool:
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _process_socket_links(parent_pid: int) -> set[str]:
    """Return socket references held by the backend's host process."""
    try:
        descriptors = list(Path(f"/proc/{parent_pid}/fd").iterdir())
    except OSError:
        return set()
    sockets = set[str]()
    for descriptor in descriptors:
        try:
            target = os.readlink(descriptor)
        except OSError:
            continue
        if target.startswith("socket:["):
            sockets.add(target)
    return sockets


def _port_is_listening(port: int, parent_pid: int) -> bool:
    """Return whether the backend's host process owns a listener on ``port``.

    Linux exposes IPv4 and IPv6 socket tables in ``/proc/net/tcp`` and
    ``/proc/net/tcp6``. After one header line, each row describes a socket. The
    second whitespace-separated field is its local address in the form
    ``HEX_ADDRESS:HEX_PORT`` and the fourth field is its TCP state. State
    ``0A`` means ``TCP_LISTEN``.

    The sanitizer backend may bind either address family and any local
    interface. ``port`` is formatted as four hexadecimal digits, as used by
    procfs, and compared with the portion following the final colon in the
    local-address field.
    The tenth field is the socket inode, which must also appear in the parent
    process's descriptor links. A listener owned only by another process must
    never trigger attachment. Unreadable procfs entries fail closed.

    This is a readiness check, not connection authentication: if the backend
    closes its listener after verification, the port could still be reused.

    This function deliberately reads procfs instead of probing the port with
    ``connect()``. The backend accepts a single analyzer connection, so a probe
    connection could consume that slot before the real ``compute-sanitizer
    --mode attach`` frontend reaches it.
    """
    sockets = _process_socket_links(parent_pid)
    if not sockets:
        return False
    expected_port = f"{port:04X}"
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = table.read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 10:
                continue
            local_address = fields[1]
            state = fields[3]
            if (
                state == _TCP_LISTEN_STATE
                and local_address.rsplit(":", 1)[-1] == expected_port
                and fields[9] != "0"
                and f"socket:[{fields[9]}]" in sockets
            ):
                return True
    return False


def _exec_frontend(command: list[str]) -> NoReturn:
    os.execv(command[0], command)
    raise AssertionError("os.execv unexpectedly returned")


def main() -> int:
    if len(sys.argv) < 4:
        print(
            "usage: _compute_sanitizer_attach.py PARENT_PID PORT COMMAND...",
            file=sys.stderr,
        )
        return 2

    parent_pid = int(sys.argv[1])
    port = int(sys.argv[2])
    command = sys.argv[3:]

    while _parent_is_alive(parent_pid):
        if _port_is_listening(port, parent_pid):
            _exec_frontend(command)
        time.sleep(_POLL_INTERVAL_SECONDS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
