# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# Triton 3.9 warns when this is unset because its default changes in 3.10. Pin
# the current behavior (FP fusion enabled) so the Triton examples run without
# the warning. Set here, before any test module imports Triton, and inherited
# by pytest-isolated child processes.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

# How each --tool-init mode sets nsight up, as
# (NSPY_NCU_INIT_AT_IMPORT, tool to activate in pytest_configure).
_INIT_MODES = {
    # nsight activates NCU itself while `import nsight` runs.
    "ncu-at-import": ("1", None),
    # Nothing is active up front, so nsight.analyze.kernel activates NCU on the
    # first call to a decorated function.
    "ncu-lazy": ("0", None),
    # CUPTI is activated here instead; nsight must not claim NCU at import.
    "cupti": ("0", "cupti"),
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--tool-init",
        default="ncu-at-import",
        choices=sorted(_INIT_MODES),
        help=(
            "How the nsight tool is initialized for the suite. 'ncu-at-import' "
            "(the default) lets nsight activate NCU while it is imported. "
            "'ncu-lazy' leaves no tool active so the lazy NCU load in "
            "nsight.analyze.kernel is exercised on the first decorated call. "
            "'cupti' activates CUPTI before the suite runs. Only one tool can be "
            "active per process, so this mode fully determines both "
            "NSPY_NCU_INIT_AT_IMPORT and which tool is activated."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    # pytest-isolated re-runs selected tests in a fresh child pytest process
    # with the same arguments. That child must start with nsight unimported and
    # no tool active, since the isolated tests control import order themselves
    # (e.g. initializing CUDA before importing nsight). The parent's
    # NSPY_NCU_INIT_AT_IMPORT is inherited by the child through the environment,
    # so it is reset here: a test module that imports nsight at module scope must
    # not activate NCU before an isolated test can activate its own tool.
    if os.environ.get("PYTEST_RUNNING_IN_SUBPROCESS") == "1":
        os.environ["NSPY_NCU_INIT_AT_IMPORT"] = "0"
        return

    init_at_import, tool_name = _INIT_MODES[config.getoption("--tool-init")]

    # Set before nsight is imported: it reads this while importing, which is why
    # the import below is here rather than at module scope. pytest_configure
    # still runs before any test module is imported, so anything activated here
    # is ahead of CUDA initialization.
    os.environ["NSPY_NCU_INIT_AT_IMPORT"] = init_at_import

    import nsight

    if tool_name is not None:
        nsight.activate(nsight.Tool(tool_name))


@pytest.fixture  # type: ignore[untyped-decorator]
def ncu_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    from nsight.collection import ncu

    runtime = MagicMock()
    runtime.process.wait.return_value = 0
    report = runtime.load_report.return_value
    report.num_ranges.return_value = 1
    report.range_by_idx.return_value.num_actions.return_value = 1
    monkeypatch.setattr("ncu_report.load_report", runtime.load_report)
    runtime.temp_directory.return_value = str(tmp_path)
    # Observe settings passed to the session, while running its real lifecycle.
    runtime.session = MagicMock(wraps=ncu.NCUSession)

    def launch(report_path: str, *args: Any) -> tuple[Any, str, str]:
        return runtime.process, report_path, str(Path(report_path).with_suffix(".log"))

    runtime.launch.side_effect = launch
    monkeypatch.setattr(ncu, "NCUSession", runtime.session)
    monkeypatch.setattr(ncu, "_ensure_ncu_active", runtime.activate)
    monkeypatch.setattr(ncu, "begin_profiling", runtime.begin)
    monkeypatch.setattr(ncu, "end_profiling", runtime.end)
    monkeypatch.setattr(ncu, "launch_ncu", runtime.launch)
    monkeypatch.setattr(tempfile, "mkdtemp", runtime.temp_directory)
    return runtime
