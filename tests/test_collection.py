# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import io
import os
import re
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from nsight import (
    VerbosityLevel,
    _session,
    analyze,
    collection,
    exceptions,
    extraction,
    transformation,
    utils,
)
from nsight.collection import cupti as cupti_collection


def func_name(x: int, y: int, z: int) -> None:
    pass


@patch("shutil.which", return_value="resolved-ncu")
@patch("subprocess.Popen")
def test_launch_ncu_runs_with_ncu_available(
    mock_popen: MagicMock, mock_which: MagicMock
) -> None:
    mock_popen.return_value = MagicMock()

    target_pid = os.getpid()

    collection.ncu.launch_ncu(
        "report.ncu-rep",
        metrics=["sm__cycles_elapsed.avg"],
        cache_control="all",
        clock_control="base",
        replay_mode="kernel",
        verbosity=VerbosityLevel.SILENT,
    )

    assert mock_popen.call_count == 1
    cmd = mock_popen.call_args_list[0].args[0]
    assert cmd == [
        "resolved-ncu",
        "--mode",
        "attach",
        "--process-id",
        str(target_pid),
        "--nvtx-include",
        "regex:nsight-python@.+",
        "--log-file",
        "report.log",
        "--cache-control",
        "all",
        "--clock-control",
        "base",
        "--replay-mode",
        "kernel",
        "--metrics",
        "sm__cycles_elapsed.avg",
        "-f",
        "-o",
        "report.ncu-rep",
    ]


@pytest.fixture  # type: ignore[untyped-decorator]
def mocked_ncu_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[collection.ncu.NCUSession, MagicMock]:
    runtime = MagicMock()
    runtime.process.wait.return_value = 0
    runtime.launch.return_value = (
        runtime.process,
        str(tmp_path / "captured.ncu-rep"),
        str(tmp_path / "captured.log"),
    )
    monkeypatch.setattr(collection.ncu, "_ensure_ncu_active", runtime.activate)
    monkeypatch.setattr(collection.ncu, "begin_profiling", runtime.begin)
    monkeypatch.setattr(collection.ncu, "launch_ncu", runtime.launch)
    monkeypatch.setattr(collection.ncu, "end_profiling", runtime.stop)
    session = collection.ncu.NCUSession(
        report_path=str(tmp_path / "requested.ncu-rep"),
        metrics=["gpu__time_duration.sum"],
        cache_control="all",
        clock_control="none",
        replay_mode="range",
        verbosity=VerbosityLevel.SILENT,
    )
    return session, runtime


def test_ncu_session_success(
    mocked_ncu_session: tuple[collection.ncu.NCUSession, MagicMock],
) -> None:
    """Collect between start and stop, then wait for report finalization."""
    session, runtime = mocked_ncu_session
    requested_path = session.report_path

    with session as entered:
        assert entered is session
        assert session.process is runtime.process
        _, report_path, log_path = runtime.launch.return_value
        assert session.report_path == report_path
        assert session.log_path == log_path
        runtime.workload()

    assert runtime.mock_calls == [
        call.activate(),
        call.begin(),
        call.launch(
            requested_path,
            ["gpu__time_duration.sum"],
            "all",
            "none",
            "range",
            VerbosityLevel.SILENT,
        ),
        call.workload(),
        call.stop(),
        call.process.wait(),
    ]


def test_ncu_session_launch_failure(
    mocked_ncu_session: tuple[collection.ncu.NCUSession, MagicMock],
) -> None:
    """Stop profiling if NCU cannot start, without executing the workload."""
    session, runtime = mocked_ncu_session
    error = OSError("NCU launch failed")
    runtime.launch.side_effect = error

    with pytest.raises(OSError) as caught:
        with session:
            runtime.workload()

    assert caught.value is error
    runtime.begin.assert_called_once_with()
    runtime.launch.assert_called_once()
    runtime.stop.assert_called_once_with()
    assert runtime.mock_calls[-1] == call.stop()
    runtime.workload.assert_not_called()
    assert session.process is None
    assert runtime.process.mock_calls == []


def test_ncu_session_workload_failure(
    mocked_ncu_session: tuple[collection.ncu.NCUSession, MagicMock],
) -> None:
    """Stop profiling and propagate a workload failure without waiting for NCU."""
    session, runtime = mocked_ncu_session
    error = ValueError("workload failed")

    with pytest.raises(ValueError) as caught:
        with session:
            raise error

    assert caught.value is error
    runtime.stop.assert_called_once_with()
    assert runtime.process.mock_calls == []


def test_ncu_session_child_failure(
    mocked_ncu_session: tuple[collection.ncu.NCUSession, MagicMock],
) -> None:
    """Report an unsuccessful NCU exit with its log details."""
    session, runtime = mocked_ncu_session
    runtime.process.wait.return_value = 1

    with pytest.raises(exceptions.ProfilerException) as caught:
        with session:
            Path(session.log_path).write_text("==ERROR== Device profiling failed\n")

    runtime.stop.assert_called_once_with()
    assert runtime.process.mock_calls == [call.wait()]
    assert runtime.mock_calls[-2:] == [call.stop(), call.process.wait()]
    assert "Device profiling failed" in str(caught.value)
    assert session.log_path in str(caught.value)


def test_collector_passes_settings_to_session(
    mocked_ncu_session: tuple[collection.ncu.NCUSession, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Forward decorator settings through NCUCollector to the session."""
    _, runtime = mocked_ncu_session
    metric = "gpu__time_duration.sum"
    monkeypatch.setattr(
        extraction, "extract_df_from_report", MagicMock(return_value=None)
    )
    monkeypatch.setattr(analyze, "get_active_tool", lambda: None)

    @analyze.kernel(
        metrics=[f"  {metric}\t"],
        clock_control="base",
        cache_control="none",
        replay_mode="range",
        thermal_mode="off",
        verbosity=VerbosityLevel.SILENT,
        output_prefix=str(tmp_path / "legacy_"),
    )
    def workload() -> None:
        pass

    workload()

    runtime.launch.assert_called_once_with(
        str(tmp_path / "legacy_ncu-output-workload-0.ncu-rep"),
        [metric],
        "none",
        "base",
        "range",
        VerbosityLevel.SILENT,
    )


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("metrics", "expected"),
    [
        (["  gpu__time_duration.sum\t"], ["gpu__time_duration.sum"]),
        (
            ("dram__bytes_read.sum", " gpu__time_duration.sum "),
            ["dram__bytes_read.sum", "gpu__time_duration.sum"],
        ),
        ([], []),
        ([" "], [""]),
        (
            ["gpu__time_duration.sum", " gpu__time_duration.sum "],
            ["gpu__time_duration.sum", "gpu__time_duration.sum"],
        ),
    ],
)
def test_decorator_preserves_metric_normalization(
    metrics: list[str] | tuple[str, ...],
    expected: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep decorator normalization without introducing stricter rejection rules."""
    monkeypatch.setattr(analyze, "get_active_tool", lambda: None)
    original = tuple(metrics)
    decorator = analyze.kernel(metrics=metrics, output_prefix=str(tmp_path / "legacy_"))
    assert isinstance(decorator, collection.core.NsightProfiler)
    collector = decorator._get_collector()
    assert isinstance(collector, collection.ncu.NCUCollector)
    assert collector.metrics == expected
    assert tuple(metrics) == original
    if isinstance(metrics, list):
        metrics.clear()
        assert collector.metrics == expected


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "prefix",
    [None, "", "run_", os.path.join("nested", "run_"), os.path.join("nested", "")],
)
def test_prepare_output_prefix(
    prefix: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    prepared = utils._prepare_output_prefix(prefix)

    if prefix is None:
        directory = Path(prepared)
        assert directory.is_dir() and directory.parent == tmp_path
        assert directory.name.startswith("nspy_")
        assert prepared.endswith(os.sep)
        assert utils._prepare_output_prefix(None) != prepared
    else:
        assert prepared == prefix
        assert Path(os.path.dirname(prepared) or ".").is_dir()


# Optional: Add helpers if you want to cleanly test env vars or command strings
@pytest.fixture(autouse=True)  # type: ignore[untyped-decorator]
def patch_helpers(monkeypatch: Any) -> None:
    class Matcher(str):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, str) and "ncu" in other

    class EnvMatcher(dict[str, str]):
        def __eq__(self, other: object) -> bool:
            if not isinstance(other, dict):
                return False
            subset: dict[str, str] = self
            return all(item in other.items() for item in subset.items())

    pytest.helpers = type("helpers", (), {})()

    def mock_any_command_string() -> Matcher:
        return Matcher("any-ncu-command")

    def env_contains(expected_subset: dict[str, str]) -> EnvMatcher:
        return EnvMatcher(expected_subset)

    pytest.helpers.mock_any_command_string = mock_any_command_string
    pytest.helpers.env_contains = env_contains


# ==============================================================================
# CUPTI kernel attribution
#
# _attribute_kernels is pure, so these run without a GPU or CUPTI installed.
# ==============================================================================


def _marker(marker_id: int, timestamp: int, is_start: bool, name: str) -> Any:
    return cupti_collection._MarkerRecord(marker_id, timestamp, is_start, name)


def test_attribute_kernels_ignores_launches_outside_any_range() -> None:
    markers = [_marker(1, 100, True, "region"), _marker(1, 200, False, "")]
    launches = [
        cupti_collection._LaunchRecord(correlation_id=1, start=50),
        cupti_collection._LaunchRecord(correlation_id=2, start=150),
        cupti_collection._LaunchRecord(correlation_id=3, start=250),
    ]
    kernels = [
        cupti_collection._KernelRecord(correlation_id=i, name=f"k{i}", duration=i)
        for i in (1, 2, 3)
    ]

    assert cupti_collection._attribute_kernels(markers, launches, kernels) == [
        ("region", "k2", 2)
    ]


def test_attribute_kernels_orders_results_by_launch_time() -> None:
    """Position in the result encodes (config, run), so order must be launch order."""
    markers = [_marker(1, 0, True, "region"), _marker(1, 1000, False, "")]
    launches = [
        cupti_collection._LaunchRecord(correlation_id=1, start=300),
        cupti_collection._LaunchRecord(correlation_id=2, start=100),
        cupti_collection._LaunchRecord(correlation_id=3, start=200),
    ]
    # Kernel records deliberately supplied out of order, as CUPTI delivers them.
    kernels = [
        cupti_collection._KernelRecord(correlation_id=3, name="third", duration=3),
        cupti_collection._KernelRecord(correlation_id=1, name="first", duration=1),
        cupti_collection._KernelRecord(correlation_id=2, name="second", duration=2),
    ]

    assert cupti_collection._attribute_kernels(markers, launches, kernels) == [
        ("region", "second", 2),
        ("region", "third", 3),
        ("region", "first", 1),
    ]


def test_attribute_kernels_drops_unclosed_range() -> None:
    """An unclosed range is dropped rather than swallowing every later launch."""
    markers = [_marker(1, 100, True, "region")]
    launches = [cupti_collection._LaunchRecord(correlation_id=7, start=150)]
    kernels = [cupti_collection._KernelRecord(correlation_id=7, name="k", duration=42)]

    assert cupti_collection._attribute_kernels(markers, launches, kernels) == []


def test_attribute_kernels_drops_launch_without_a_kernel_record() -> None:
    markers = [_marker(1, 100, True, "region"), _marker(1, 200, False, "")]
    launches = [cupti_collection._LaunchRecord(correlation_id=7, start=150)]

    assert cupti_collection._attribute_kernels(markers, launches, []) == []


def test_attribute_kernels_pairs_sequential_ranges() -> None:
    """Each launch lands in the range open at the time, not a neighbouring one."""
    markers = []
    launches = []
    kernels = []
    for i in range(3):
        # Range i spans [100i, 100i + 50); the launch sits inside it.
        markers.append(_marker(i, 100 * i, True, f"region_{i}"))
        markers.append(_marker(i, 100 * i + 50, False, ""))
        launches.append(
            cupti_collection._LaunchRecord(correlation_id=i, start=100 * i + 10)
        )
        kernels.append(
            cupti_collection._KernelRecord(
                correlation_id=i, name=f"k{i}", duration=i + 1
            )
        )

    assert cupti_collection._attribute_kernels(markers, launches, kernels) == [
        ("region_0", "k0", 1),
        ("region_1", "k1", 2),
        ("region_2", "k2", 3),
    ]


@pytest.mark.parametrize("report_version", [(2026, 2), (2026, 3), (2027, 1)])  # type: ignore[untyped-decorator]
def test_check_ncu_report_version_accepts_same_or_newer(
    report_version: tuple[int, ...],
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        collection.ncu.check_ncu_report_version((2026, 2, 1, 0), report_version)


@pytest.mark.parametrize("report_version", [(2026, 1), (2025, 3)])  # type: ignore[untyped-decorator]
def test_check_ncu_report_version_warns_if_older(
    report_version: tuple[int, ...],
) -> None:
    with pytest.warns(RuntimeWarning, match=re.escape("2026.2.1.0")):
        collection.ncu.check_ncu_report_version((2026, 2, 1, 0), report_version)


def test_get_ncu_report_version_parses_major_and_minor() -> None:
    with patch("importlib.metadata.version", return_value="2026.2.0"):
        assert collection.ncu.get_ncu_report_version() == (2026, 2)


def test_get_ncu_report_version_returns_none_if_not_installed() -> None:
    with patch(
        "importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError,
    ):
        assert collection.ncu.get_ncu_report_version() is None


def test_get_ncu_report_version_returns_none_if_unparseable() -> None:
    with patch("importlib.metadata.version", return_value="unknown"):
        assert collection.ncu.get_ncu_report_version() is None


def _action_data(name: str) -> utils.ActionData:
    return utils.ActionData(
        name=name,
        values=np.array([1.0]),
        compute_clock=1,
        memory_clock=1,
        gpu="gpu",
        units=["ns"],
    )


def _profiled_func(n: int) -> None:
    pass


def test_extract_df_from_data_raises_if_no_kernel_was_attributed() -> None:
    # e.g. the CUPTI tool attributing no launch to any annotation
    with pytest.raises(RuntimeError, match="No kernels were profiled"):
        extraction.extract_df_from_data(
            {},
            ["gpu__time_duration.sum"],
            [(1,)],
            1,
            _profiled_func,
            None,
            VerbosityLevel.SILENT,
            invocations={},
        )


def test_extract_df_from_data_multiple_kernels_reports_per_run_count() -> None:
    profiling_data = {
        "run0": [_action_data("my_kernel")] * 3,
        "run1": [_action_data("my_kernel")] * 3,
    }
    with pytest.raises(RuntimeError) as exc_info:
        extraction.extract_df_from_data(
            profiling_data,
            ["gpu__time_duration.sum"],
            [(1,)],
            2,
            _profiled_func,
            None,
            VerbosityLevel.SILENT,
            invocations={
                "run0": _session.Invocation("autotuned", 0, 0),
                "run1": _session.Invocation("autotuned", 0, 1),
            },
        )
    message = str(exc_info.value)
    assert "More than one (total=3) kernel" in message
    assert "config 0, run 0" in message
    assert "autotunes" in message


def _failed_action_data() -> utils.ActionData:
    # What both tools record for a run that failed under ignore_failures=True
    return utils.ActionData(
        name=utils.DUMMY_KERNEL_NAME,
        values=None,
        compute_clock=1,
        memory_clock=1,
        gpu="gpu",
        units=["ns"],
    )


def test_extract_df_from_data_failed_run_keeps_derived_metric_unit() -> None:
    def throughput(time: float, n: int) -> tuple[float, str]:
        return n / time, "elem/ns"

    # The first run succeeds and the second one fails
    profiling_data = {
        "run0": [_action_data("my_kernel")],
        "run1": [_failed_action_data()],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = extraction.extract_df_from_data(
            profiling_data,
            ["gpu__time_duration.sum"],
            [(1,)],
            2,
            _profiled_func,
            throughput,
            VerbosityLevel.SILENT,
            invocations={
                "run0": _session.Invocation("add", 0, 0),
                "run1": _session.Invocation("add", 0, 1),
            },
        )

    derived = df[df["Metric"] == "throughput"]
    assert derived["Value"].isna().tolist() == [False, True]
    assert derived["Unit"].tolist() == ["elem/ns", "elem/ns"]
    # throughput returns a unit, so nothing must warn that it is missing
    assert [str(warning.message) for warning in caught] == []

    # Both runs share a unit, so they aggregate into one row
    aggregated = transformation.aggregate_data(
        df, _profiled_func, None, VerbosityLevel.SILENT
    )
    row = aggregated[aggregated["Metric"] == "throughput"].iloc[0]
    assert row["NumRuns"] == 1
    assert row["Unit"] == "elem/ns"


def test_extract_df_from_data_failed_run_keeps_derived_metric_names() -> None:
    def derived(time: float, n: int) -> dict[str, tuple[float, str]]:
        return {"throughput": (n / time, "elem/ns"), "cost": (time / n, "ns/elem")}

    # The first config succeeds and the second one fails
    profiling_data = {
        "config0": [_action_data("my_kernel")],
        "config1": [_failed_action_data()],
    }
    df = extraction.extract_df_from_data(
        profiling_data,
        ["gpu__time_duration.sum"],
        [(1,), (2,)],
        1,
        _profiled_func,
        derived,
        VerbosityLevel.SILENT,
        invocations={
            "config0": _session.Invocation("add", 0, 0),
            "config1": _session.Invocation("add", 1, 0),
        },
    )

    assert set(df["Metric"]) == {"gpu__time_duration.sum", "throughput", "cost"}
    failed = df[(df["n"] == 2) & (df["Metric"] != "gpu__time_duration.sum")]
    assert failed["Metric"].tolist() == ["throughput", "cost"]
    assert failed["Unit"].tolist() == ["elem/ns", "ns/elem"]
    assert failed["Value"].isna().all()


def test_extract_data_from_report_explains_missing_report(tmp_path: Any) -> None:
    report_path = os.path.join(tmp_path, "missing.ncu-rep")
    with pytest.raises(
        exceptions.ProfilerException, match="no kernel was launched inside any"
    ):
        extraction.extract_data_from_report(
            report_path,
            ["gpu__time_duration.sum"],
            _profiled_func,
            None,
            VerbosityLevel.SILENT,
        )


def test_stdout_is_terminal_false_when_redirected() -> None:
    with patch("sys.stdout", io.StringIO()):
        assert not utils.stdout_is_terminal()
        assert utils.purple("text") == "text"
