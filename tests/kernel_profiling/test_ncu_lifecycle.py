# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCU adapter settings and integration with the shared NCUSession."""

from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import nvtx
import pytest

from nsight import NCUOptions, VerbosityLevel, utils
from nsight.collection.kernel_profiling._ncu_lifecycle import NCULifecycle
from nsight.collection.kernel_profiling._settings import KernelProfileSettings


@pytest.mark.parametrize("custom_options", [False, True])  # type: ignore[untyped-decorator]
def test_lifecycle_forwards_settings_and_finishes_collection(
    ncu_runtime: MagicMock, tmp_path: Path, custom_options: bool
) -> None:
    options = (
        NCUOptions(clock_control="base", cache_control="none", replay_mode="range")
        if custom_options
        else None
    )
    settings = KernelProfileSettings(
        metrics=("dram__bytes_read.sum",) if custom_options else None,
        annotations_only=False,
        ignore_kernel_list=("ignored_kernel",) if custom_options else (),
        verbosity=VerbosityLevel.INFO if custom_options else VerbosityLevel.SILENT,
        output_prefix=str(tmp_path / "nested" / "capture_") if custom_options else None,
        tool_options=options,
    )
    lifecycle = NCULifecycle(settings)
    assert ncu_runtime.mock_calls == []

    with lifecycle as entered:
        assert entered is lifecycle
        ncu_runtime.begin.assert_called_once_with()
        ncu_runtime.end.assert_not_called()
        ncu_runtime.process.wait.assert_not_called()

    report_path = ncu_runtime.launch.call_args.args[0]
    expected_options = options or NCUOptions()
    metrics = settings.metrics or ("gpu__time_duration.sum",)
    ncu_runtime.launch.assert_called_once_with(
        report_path,
        metrics,
        expected_options.cache_control,
        expected_options.clock_control,
        expected_options.replay_mode,
        settings.verbosity,
    )
    path = Path(report_path)
    assert path.parent.is_dir()
    assert path.suffix == ".ncu-rep"
    if custom_options:
        assert path.parent == tmp_path / "nested"
        assert path.name.startswith("capture_ncu-output-profile-")
        ncu_runtime.temp_directory.assert_not_called()
    else:
        assert path.parent == tmp_path
        assert path.name.startswith("ncu-output-profile-")
        ncu_runtime.temp_directory.assert_called_once_with(prefix="nspy_")
    ncu_runtime.end.assert_called_once_with()
    ncu_runtime.process.wait.assert_called_once_with()


def test_lifecycle_reuse_creates_distinct_reports(
    ncu_runtime: MagicMock, tmp_path: Path
) -> None:
    settings = KernelProfileSettings(
        metrics=None,
        annotations_only=False,
        ignore_kernel_list=(),
        verbosity=VerbosityLevel.SILENT,
        output_prefix=str(tmp_path / "capture_"),
        tool_options=None,
    )
    lifecycle = NCULifecycle(settings)
    paths = []

    for _ in range(2):
        with lifecycle:
            path = Path(ncu_runtime.launch.call_args.args[0])
            paths.append(path)
            calls = list(ncu_runtime.mock_calls)
            with pytest.raises(RuntimeError, match="already active"):
                with lifecycle:
                    pytest.fail("Nested entry must not execute its body")
            assert ncu_runtime.mock_calls == calls

    assert paths[0] != paths[1]
    assert ncu_runtime.launch.call_count == 2
    assert ncu_runtime.end.call_count == 2
    assert ncu_runtime.process.wait.call_count == 2


@pytest.mark.parametrize("failure_point", ["launch", "workload"])  # type: ignore[untyped-decorator]
def test_lifecycle_propagates_failures_through_session(
    ncu_runtime: MagicMock, failure_point: str
) -> None:
    settings = KernelProfileSettings(
        metrics=None,
        annotations_only=False,
        ignore_kernel_list=(),
        verbosity=VerbosityLevel.SILENT,
        output_prefix=None,
        tool_options=None,
    )
    error = ValueError(f"{failure_point} failed")
    launch = ncu_runtime.launch.side_effect
    if failure_point == "launch":
        ncu_runtime.launch.side_effect = error

    lifecycle = NCULifecycle(settings)
    with pytest.raises(ValueError) as caught:
        with lifecycle:
            ncu_runtime.workload()
            raise error

    assert caught.value is error
    ncu_runtime.end.assert_called_once_with()
    if failure_point == "launch":
        ncu_runtime.workload.assert_not_called()
    else:
        ncu_runtime.workload.assert_called_once_with()
    ncu_runtime.process.wait.assert_not_called()

    failed_path = ncu_runtime.launch.call_args.args[0]
    ncu_runtime.launch.side_effect = launch
    with lifecycle:
        pass
    assert ncu_runtime.launch.call_args.args[0] != failed_path
    assert ncu_runtime.begin.call_count == 2
    assert ncu_runtime.end.call_count == 2
    ncu_runtime.process.wait.assert_called_once_with()


@pytest.mark.parametrize("annotations_only", [False, True])  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("replay_mode", ["kernel", "range"])  # type: ignore[untyped-decorator]
def test_scopes_preserve_capture_coverage_without_restarting_collection(
    ncu_runtime: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    replay_mode: Literal["kernel", "range"],
    annotations_only: bool,
) -> None:
    start = MagicMock(side_effect=range(20))
    end = MagicMock()
    monkeypatch.setattr(nvtx, "start_range", start)
    monkeypatch.setattr(nvtx, "end_range", end)
    lifecycle = NCULifecycle(
        KernelProfileSettings(
            metrics=None,
            annotations_only=annotations_only,
            ignore_kernel_list=(),
            verbosity=VerbosityLevel.SILENT,
            output_prefix=None,
            tool_options=NCUOptions(replay_mode=replay_mode),
        )
    )
    for _ in range(2):
        with lifecycle:
            assert lifecycle.open_capture() == "__nspy_capture"
            for index in range(2):
                assert lifecycle.open_step(index) == f"__nspy_step_{index}"
                lifecycle.close_step()
                lifecycle.close_step()
            lifecycle.close_capture()
            lifecycle.close_capture()
    continuous_capture = replay_mode == "kernel" or annotations_only
    expected = (
        ["__nspy_capture", "__nspy_step_0", "__nspy_step_1"]
        if continuous_capture
        else [
            "__nspy_capture",
            "__nspy_step_0",
            "__nspy_capture",
            "__nspy_step_1",
            "__nspy_capture",
        ]
    )
    assert [call.args[0] for call in start.call_args_list] == expected * 2
    assert all(
        call.kwargs
        == {"domain": utils.NVTX_STEP_DOMAIN if annotations_only else utils.NVTX_DOMAIN}
        for call in start.call_args_list
    )
    assert [call.args[0] for call in end.call_args_list] == (
        [1, 2, 0, 4, 5, 3] if continuous_capture else list(range(10))
    )
    assert ncu_runtime.begin.call_count == ncu_runtime.end.call_count == 2
