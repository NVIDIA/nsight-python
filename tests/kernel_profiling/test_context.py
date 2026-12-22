# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public context lifecycle checks without GPU collection or report parsing."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
from unittest.mock import MagicMock

import nvtx
import pytest

from nsight import (
    KernelProfileResults,
    NCUOptions,
    Tool,
    VerbosityLevel,
    _session,
    analyze,
    annotation,
    extraction,
    profile,
    tools_manager,
    utils,
)
from nsight.collection.kernel_profiling import _factory
from nsight.collection.kernel_profiling._contracts import ProfileStep, ResultsReader
from nsight.collection.kernel_profiling._settings import KernelProfileSettings


class MemoryLifecycle:
    def __init__(self, settings: KernelProfileSettings, runtime: MagicMock) -> None:
        self.settings = settings
        self.runtime = runtime

    def __enter__(self) -> "MemoryLifecycle":
        self.runtime.start(self)
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        self.runtime.stop(exc_type, exc_value, traceback)
        return False

    def open_capture(self) -> str:
        return "capture"

    def close_capture(self) -> None:
        pass

    def open_step(self, index: int) -> str:
        return f"memory-{index}"

    def close_step(self) -> None:
        pass

    def create_reader(
        self, steps: tuple[ProfileStep, ...], capture: ProfileStep
    ) -> ResultsReader:
        reader: ResultsReader = self.runtime.open_results(steps, capture)
        self.runtime.summary()
        return reader


@pytest.fixture  # type: ignore[untyped-decorator]
def backend(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    runtime = MagicMock()
    runtime.open_results.return_value.read.return_value = ()

    def create(settings: KernelProfileSettings) -> MemoryLifecycle:
        return MemoryLifecycle(settings, runtime)

    runtime.create.side_effect = create
    monkeypatch.setattr(_factory, "create_lifecycle", runtime.create)
    return runtime


def test_invalid_tool_options_fail_before_collection(backend: MagicMock) -> None:
    arguments: dict[str, Any] = {"tool_options": {}}
    with pytest.raises(TypeError, match="tool_options"):
        profile.kernel(**arguments)
    assert backend.mock_calls == []


def test_context_leaves_default_metrics_to_backend(backend: MagicMock) -> None:
    with profile.kernel(verbosity=VerbosityLevel.SILENT):
        pass
    assert backend.create.call_args.args[0].metrics is None


def test_context_snapshots_settings_and_supports_reuse(
    backend: MagicMock,
) -> None:
    metrics = ["  gpu__time_duration.sum\t"]
    ignored = ["setup_kernel"]
    options = NCUOptions(cache_control="none", replay_mode="range")
    prof = profile.kernel(
        metrics=metrics,
        ignore_kernel_list=ignored,
        verbosity=VerbosityLevel.SILENT,
        output_prefix="capture_",
        tool_options=options,
    )
    metrics.append("another_metric")
    ignored.clear()
    assert backend.mock_calls == []

    with pytest.raises(RuntimeError, match="successful"):
        _ = prof.results
    with prof as entered:
        assert entered is prof
        backend.start.assert_called_once()
        backend.stop.assert_not_called()

    settings = backend.create.call_args.args[0]
    assert settings == KernelProfileSettings(
        metrics=("gpu__time_duration.sum",),
        annotations_only=False,
        ignore_kernel_list=("setup_kernel",),
        verbosity=VerbosityLevel.SILENT,
        output_prefix="capture_",
        tool_options=options,
    )
    backend.stop.assert_called_once_with(None, None, None)
    backend.summary.assert_called_once_with()
    saved = prof.results
    assert isinstance(saved, KernelProfileResults)

    with prof:
        with pytest.raises(RuntimeError, match="successful"):
            _ = prof.results
    assert prof.results is not saved
    assert len(saved) == 0
    assert backend.create.call_count == 2
    assert (
        backend.start.call_args_list[0].args[0]
        is not backend.start.call_args_list[1].args[0]
    )


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "failure_point",
    ["factory", "entry", "banner", "workload", "exit", "reader", "summary"],
)
def test_failures_propagate_and_allow_a_later_capture(
    backend: MagicMock, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    error = KeyboardInterrupt() if failure_point == "workload" else ValueError("failed")
    banner = MagicMock()
    monkeypatch.setattr(utils, "print_header", banner)
    failing_call = {
        "factory": backend.create,
        "entry": backend.start,
        "banner": banner,
        "workload": backend.workload,
        "exit": backend.stop,
        "reader": backend.open_results,
        "summary": backend.summary,
    }[failure_point]
    previous_effect = failing_call.side_effect
    failing_call.side_effect = error
    prof = profile.kernel()

    with pytest.raises(type(error)) as caught:
        with prof:
            backend.workload()
    assert caught.value is error
    assert not _session.is_collecting()
    assert backend.stop.call_count == (
        0 if failure_point in ("factory", "entry", "banner") else 1
    )
    if failure_point in ("factory", "banner"):
        backend.start.assert_not_called()
    if failure_point == "workload":
        stop_args = backend.stop.call_args.args
        assert stop_args[0] is type(error)
        assert stop_args[1] is error
        assert stop_args[2] is not None
    if failure_point not in ("reader", "summary"):
        backend.open_results.assert_not_called()
    if failure_point != "summary":
        backend.summary.assert_not_called()
    with pytest.raises(RuntimeError, match="successful"):
        _ = prof.results

    with pytest.raises(RuntimeError, match="active"):
        prof.__exit__(None, None, None)

    failing_call.side_effect = previous_effect
    with _session.capture():
        assert _session.get_invocations() == {}
    with prof:
        backend.workload()
    assert backend.stop.call_args.args == (None, None, None)


@pytest.mark.parametrize("phase", ["entry", "workload", "exit"])  # type: ignore[untyped-decorator]
def test_overlapping_contexts_cannot_disturb_collection(
    backend: MagicMock, phase: str
) -> None:
    prof = profile.kernel(verbosity=VerbosityLevel.SILENT)
    other = profile.kernel(verbosity=VerbosityLevel.SILENT)

    def attempt_overlap(*args: Any) -> None:
        if phase != "workload":
            with pytest.raises(RuntimeError, match="active"):
                prof.__exit__(None, None, None)
        for context in (prof, other):
            with pytest.raises(RuntimeError, match="Overlapping"):
                with context:
                    pytest.fail("An overlapping context must not execute its body")

    if phase == "entry":
        backend.start.side_effect = attempt_overlap
    elif phase == "exit":
        backend.stop.side_effect = attempt_overlap
    with prof:
        if phase == "workload":
            attempt_overlap()
    backend.create.assert_called_once()
    backend.stop.assert_called_once_with(None, None, None)


def test_only_entering_thread_can_finish_capture(backend: MagicMock) -> None:
    prof = profile.kernel(verbosity=VerbosityLevel.SILENT)
    with pytest.raises(RuntimeError, match="active"):
        prof.__exit__(None, None, None)

    with ThreadPoolExecutor(max_workers=1) as executor:
        with prof:
            with pytest.raises(RuntimeError, match="entering thread"):
                executor.submit(prof.__exit__, None, None, None).result(timeout=5)
            with pytest.raises(RuntimeError, match="Overlapping"):
                executor.submit(prof.__enter__).result(timeout=5)
            backend.stop.assert_not_called()
        backend.stop.assert_called_once_with(None, None, None)

        def capture_on_worker() -> None:
            with prof:
                backend.workload()

        executor.submit(capture_on_worker).result(timeout=5)
    assert backend.stop.call_count == 2
    with pytest.raises(RuntimeError, match="active"):
        prof.__exit__(None, None, None)


def test_entry_inside_annotation_preserves_existing_annotation_state(
    backend: MagicMock,
) -> None:
    prof = profile.kernel(verbosity=VerbosityLevel.SILENT)
    annotation._set_in_annotation(True)
    try:
        with pytest.raises(RuntimeError, match="inside an annotation"):
            with prof:
                pytest.fail("Entry inside an annotation must fail")
        assert annotation._is_in_annotation()
        assert backend.mock_calls == []
    finally:
        annotation.clear_active_annotations()
    with prof:
        pass


def test_active_tool_is_checked_on_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", None)
    prof = profile.kernel(tool_options=NCUOptions(), verbosity=VerbosityLevel.SILENT)
    monkeypatch.setattr(tools_manager, "_active_tool", Tool.CUPTI)
    with pytest.raises(TypeError, match="cannot configure the active cupti"):
        with prof:
            pytest.fail("Incompatible options must fail before the workload")
    assert tools_manager.get_active_tool() == Tool.CUPTI


@pytest.mark.parametrize("verbosity", [VerbosityLevel.SILENT, VerbosityLevel.INFO])  # type: ignore[untyped-decorator]
def test_public_context_uses_ncu_lifecycle(
    ncu_runtime: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    verbosity: VerbosityLevel,
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", Tool.NCU)
    prof = profile.kernel(output_prefix=str(tmp_path / "capture_"), verbosity=verbosity)
    assert ncu_runtime.mock_calls == []
    paths = []
    for _ in range(2):
        with prof as entered:
            assert entered is prof
        paths.append(ncu_runtime.launch.call_args.args[0])
    assert paths[0] != paths[1]
    assert ncu_runtime.begin.call_count == ncu_runtime.end.call_count == 2
    assert ncu_runtime.process.wait.call_count == 2
    output = capsys.readouterr().out
    if verbosity == VerbosityLevel.SILENT:
        assert output == ""
    else:
        assert output.count("Profiling completed successfully") == 2
        for path in paths:
            assert path in output
            assert str(Path(path).with_suffix(".log")) in output


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("metrics", "expected"),
    [
        (None, ("gpu__time_duration.sum",)),
        ([], ()),
        ([" "], ("",)),
        (
            ["gpu__time_duration.sum", " gpu__time_duration.sum "],
            ("gpu__time_duration.sum", "gpu__time_duration.sum"),
        ),
    ],
)
def test_public_context_preserves_explicit_metrics(
    ncu_runtime: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    metrics: list[str] | None,
    expected: tuple[str, ...],
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", Tool.NCU)
    with profile.kernel(metrics=metrics, verbosity=VerbosityLevel.SILENT):
        pass
    assert ncu_runtime.launch.call_args.args[1] == expected


@pytest.mark.parametrize("outer_api", ["context", "decorator"])  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("other_thread", [False, True])  # type: ignore[untyped-decorator]
def test_mixed_collection_cannot_disturb_active_scope(
    ncu_runtime: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    outer_api: str,
    other_thread: bool,
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", Tool.NCU)
    monkeypatch.setattr(
        extraction, "extract_df_from_report", MagicMock(return_value=None)
    )
    monkeypatch.setattr(nvtx, "start_range", MagicMock(return_value=1))
    monkeypatch.setattr(nvtx, "end_range", MagicMock())
    prof = profile.kernel(verbosity=VerbosityLevel.SILENT)
    inner_body = MagicMock()

    @analyze.kernel(
        verbosity=VerbosityLevel.SILENT,
        thermal_mode="off",
        output_prefix=str(tmp_path / "inner_"),
    )
    def inner_decorated() -> None:
        inner_body()

    def inner_context() -> None:
        with prof:
            inner_body()

    inner: Callable[..., Any] = (
        inner_decorated if outer_api == "context" else inner_context
    )

    def reject_overlap() -> None:
        # A rejected call must not release ownership held by the outer scope.
        for _ in range(2):
            with pytest.raises(RuntimeError, match="Overlapping profiling sessions"):
                inner()

    def outer_workload() -> None:
        with annotation.annotate("outer"):
            identity = _session.is_active_annotation("outer")
            calls_before = list(ncu_runtime.mock_calls)
            if other_thread:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    executor.submit(reject_overlap).result(timeout=5)
            else:
                reject_overlap()
            assert annotation._is_in_annotation()
            assert annotation.is_active_annotation("outer")
            assert _session.is_active_annotation("outer") is identity
            assert ncu_runtime.mock_calls == calls_before
            inner_body.assert_not_called()

    if outer_api == "context":
        with prof:
            outer_workload()
    else:
        decorated = analyze.kernel(
            verbosity=VerbosityLevel.SILENT,
            thermal_mode="off",
            output_prefix=str(tmp_path / "outer_"),
        )(outer_workload)
        decorated()

    assert ncu_runtime.begin.call_count == ncu_runtime.end.call_count == 1
    assert _session.marker_name("outside") == "outside"
    inner_context()
    inner_decorated()
    assert inner_body.call_count == 2
    assert ncu_runtime.begin.call_count == ncu_runtime.end.call_count == 3


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "failure_point", ["launch", "workload", "shutdown", "report"]
)
def test_decorator_failure_releases_guard_for_either_api(
    ncu_runtime: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_point: str,
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", Tool.NCU)
    read_report = MagicMock(return_value=None)
    monkeypatch.setattr(extraction, "extract_df_from_report", read_report)
    error = ValueError("collection failed")
    failing = {
        "launch": ncu_runtime.launch,
        "workload": ncu_runtime.workload,
        "shutdown": ncu_runtime.end,
        "report": read_report,
    }[failure_point]
    previous_effect = failing.side_effect
    failing.side_effect = error

    @analyze.kernel(
        verbosity=VerbosityLevel.SILENT,
        thermal_mode="off",
        output_prefix=str(tmp_path / "capture_"),
    )
    def decorated() -> None:
        ncu_runtime.workload()

    with pytest.raises(ValueError) as caught:
        decorated()
    assert caught.value is error
    assert _session.marker_name("outside") == "outside"
    failing.side_effect = previous_effect
    with profile.kernel(verbosity=VerbosityLevel.SILENT):
        pass
    decorated()


@pytest.mark.parametrize("failure_point", [None, "workload", "shutdown"])  # type: ignore[untyped-decorator]
def test_context_annotation_names_reset_on_persistent_worker(
    backend: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str | None,
) -> None:
    monkeypatch.setattr(nvtx, "start_range", MagicMock(return_value=1))
    monkeypatch.setattr(nvtx, "end_range", MagicMock())
    prof = profile.kernel(verbosity=VerbosityLevel.SILENT)
    error = ValueError("capture failed")

    @annotation.annotate("worker")
    def workload() -> None:
        with pytest.raises(ValueError, match="Nested annotations"):
            with annotation.annotate("nested"):
                pytest.fail("Nested annotations must remain rejected")
        backend.workload()

    with ThreadPoolExecutor(max_workers=1) as executor:
        if failure_point is not None:
            failing = backend.workload if failure_point == "workload" else backend.stop
            failing.side_effect = error
            with pytest.raises(ValueError) as caught:
                with prof:
                    executor.submit(workload).result(timeout=5)
            assert caught.value is error
            failing.side_effect = None

        for _ in range(2):
            with prof:
                executor.submit(workload).result(timeout=5)
                with pytest.raises(ValueError, match="in this step on this thread"):
                    executor.submit(workload).result(timeout=5)
            assert not executor.submit(annotation._is_in_annotation).result(timeout=5)
            assert not executor.submit(
                annotation.is_active_annotation, "worker"
            ).result(timeout=5)


def test_context_names_are_separate_per_thread_and_from_decorator_runs(
    ncu_runtime: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", Tool.NCU)
    monkeypatch.setattr(nvtx, "start_range", MagicMock(return_value=1))
    monkeypatch.setattr(nvtx, "end_range", MagicMock())
    monkeypatch.setattr(
        extraction, "extract_df_from_report", MagicMock(return_value=None)
    )

    def workload() -> None:
        with annotation.annotate("shared"):
            pass

    with ThreadPoolExecutor(max_workers=1) as executor:

        @analyze.kernel(
            runs=2,
            verbosity=VerbosityLevel.SILENT,
            thermal_mode="off",
            output_prefix=str(tmp_path / "decorator_"),
        )
        def decorated() -> None:
            executor.submit(workload).result(timeout=5)

        for _ in range(2):
            decorated()
            with profile.kernel(verbosity=VerbosityLevel.SILENT):
                assert _session.is_active_annotation("shared") is False
                assert not executor.submit(
                    annotation.is_active_annotation, "shared"
                ).result(timeout=5)
                workload()
                executor.submit(workload).result(timeout=5)
                assert _session.marker_name("unchanged") == "unchanged"
                assert _session.get_invocations() == {}
            assert _session.is_active_annotation("shared") is None


@pytest.mark.parametrize("annotations_only", [False, True])  # type: ignore[untyped-decorator]
def test_annotations_only_is_forwarded_to_backend(
    backend: MagicMock, annotations_only: bool
) -> None:
    with profile.kernel(
        annotations_only=annotations_only, verbosity=VerbosityLevel.SILENT
    ):
        pass
    assert backend.create.call_args.args[0].annotations_only is annotations_only


@pytest.mark.parametrize("value", [None, 1, "True"])  # type: ignore[untyped-decorator]
def test_annotations_only_requires_boolean(backend: MagicMock, value: Any) -> None:
    with pytest.raises(TypeError, match="annotations_only must be a boolean"):
        profile.kernel(annotations_only=value)
    assert backend.mock_calls == []
