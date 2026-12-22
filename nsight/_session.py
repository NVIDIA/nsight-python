# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared collection ownership and annotation tracking."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Invocation:
    annotation: str
    config_index: int
    run_index: int


@dataclass
class Session:
    """Names for one collection, with optional decorator execution tracking."""

    invocations: dict[str, Invocation]
    track_runs: bool
    current_run: tuple[int, int] | None = None
    seen: set[tuple[threading.Thread, str]] = field(default_factory=set)


_lock = threading.RLock()
_active: Session | None = None


def acquire_collection(*, track_runs: bool = False) -> Session:
    """Start a shared name scope, rejecting an already active collection.

    Decorators enable run tracking to associate annotations with configurations
    and runs. Contexts keep the original annotation names for the whole capture.
    """
    global _active
    with _lock:
        if _active is not None:
            raise RuntimeError("Overlapping profiling sessions are not supported")
        session = Session({}, track_runs=track_runs)
        _active = session
        return session


def release_collection(session: Session) -> None:
    """Discard the acquired scope, rejecting stale or unrelated sessions."""
    global _active
    with _lock:
        if _active is not session:
            raise RuntimeError("Cannot release a collection that is not active")
        _active = None


def is_collecting() -> bool:
    """Return whether a decorator or context currently owns collection."""
    with _lock:
        return _active is not None


@contextmanager
def capture() -> Iterator[dict[str, Invocation]]:
    """Track decorator executions using the shared collection scope."""
    session = acquire_collection(track_runs=True)
    try:
        yield session.invocations
    finally:
        release_collection(session)


def get_invocations() -> dict[str, Invocation]:
    """Read identities while the collector's session context is still active."""
    with _lock:
        assert _active is not None
        return _active.invocations


@contextmanager
def run(config_index: int, run_index: int) -> Iterator[None]:
    with _lock:
        session = _active
        if session is not None and session.track_runs:
            session.current_run = (config_index, run_index)
            session.seen.clear()
    try:
        yield
    finally:
        with _lock:
            if session is not None and session.track_runs:
                session.current_run = None


def duplicate_annotation_message(annotation: str) -> str:
    """Describe a repeated name in the active step or profiling scope."""
    with _lock:
        if _active is not None and not _active.track_runs:
            return (
                f"Annotation name '{annotation}' has already been used in this step on this thread. "
                "Use unique annotation names within a step, or separate work using "
                "'with prof.step(...):' blocks."
            )
        return (
            f"Annotation name '{annotation}' has already been used in the current profiling scope. "
            "Each annotation must have a unique name within its thread and scope."
        )


def marker_name(annotation: str) -> str:
    """Register an annotation and return its NVTX marker name.

    Names must be unique per thread within a context step or decorator run.
    Context captures use the supplied name. Decorator runs append an
    identity linking the marker to its annotation, configuration and run.
    """
    with _lock:
        if _active is None:
            return annotation
        if _active.track_runs and _active.current_run is None:
            raise RuntimeError(
                f"Annotation {annotation!r} was entered outside a profiled config/run. "
                "Enter annotations inside the profiled function, and join worker "
                "threads before that function returns. Info-collector callbacks "
                "cannot enter annotations."
            )
        key = (threading.current_thread(), annotation)
        if key in _active.seen:
            raise ValueError(duplicate_annotation_message(annotation))
        _active.seen.add(key)
        if not _active.track_runs:
            return annotation
        assert _active.current_run is not None
        config_index, run_index = _active.current_run
        invocation = Invocation(annotation, config_index, run_index)
        marker = f"{annotation} [nspy:{len(_active.invocations)}]"
        _active.invocations[marker] = invocation
        return marker


def is_active_annotation(annotation: str) -> bool | None:
    """Read names used by this thread in the current context or decorator run."""
    with _lock:
        if _active is None:
            return None
        return (threading.current_thread(), annotation) in _active.seen


def finish_step(session: Session) -> frozenset[str]:
    """Return annotation names for a closed step and clear its name tracking."""
    with _lock:
        if _active is not session or session.track_runs:
            raise RuntimeError("Step boundaries require the active context collection")
        names = frozenset(name for _, name in session.seen)
        session.seen.clear()
        return names
