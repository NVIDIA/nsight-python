# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped collection and metadata using an in-memory backend."""

import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal
from unittest.mock import MagicMock

import nvtx
import pytest

from nsight import VerbosityLevel, _session, annotate, profile
from nsight.collection.kernel_profiling import _factory
from nsight.collection.kernel_profiling._contracts import (
    KernelRecord,
    ProfileStep,
    ResultsReader,
)
from nsight.collection.kernel_profiling._settings import KernelProfileSettings


class Capture:
    def __init__(self) -> None:
        self.marker: str | None = None
        self.capture_marker: str | None = None
        self.launches: list[tuple[str, int]] = []
        self.events: list[str] = []
        self.failure: str | None = None
        self.error = RuntimeError("boundary failed")
        self.stopped_with: BaseException | None = None

    def __enter__(self) -> "Capture":
        self.launches.clear()
        self.events.append("start")
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        self.events.append("stop")
        self.stopped_with = exc_value
        return False

    def open_capture(self) -> str:
        self.events.append("capture-open")
        if self.failure == "capture-open":
            raise self.error
        self.capture_marker = "capture"
        return self.capture_marker

    def close_capture(self) -> None:
        self.events.append("capture-close")
        self.capture_marker = None
        if self.failure == "capture-close":
            raise self.error

    def open_step(self, index: int) -> str:
        assert self.marker is None
        self.events.append("open")
        if self.failure == "open":
            raise self.error
        self.marker = f"step-{index}"
        return self.marker

    def close_step(self) -> None:
        assert self.marker is not None
        self.events.append("close")
        self.marker = None
        if self.failure == "close":
            raise self.error

    def create_reader(
        self, steps: tuple[ProfileStep, ...], capture: ProfileStep
    ) -> ResultsReader:
        self.events.append("reader")
        assert capture.range_name == "capture"
        assert capture.labels == {}
        by_marker = {step.range_name: step for step in (*steps, capture)}
        assert len(by_marker) == len(steps) + 1
        reader = MagicMock(spec=ResultsReader)
        records = tuple(
            KernelRecord(by_marker[marker], None, "kernel", {"value": value})
            for marker, value in self.launches
        )

        def read(
            step_ids: frozenset[int] | None, annotation: str | None
        ) -> tuple[KernelRecord, ...]:
            return tuple(
                record
                for record in records
                if (step_ids is None or record.step.index in step_ids)
                and (annotation is None or record.annotation == annotation)
            )

        reader.steps = (*steps, capture)
        reader.empty_capture = not records
        reader.read.side_effect = read
        return reader

    def emit(self, value: int) -> None:
        assert self.capture_marker is not None
        self.launches.append((self.marker or self.capture_marker, value))

    def labelled_launches(
        self, prof: profile.kernel
    ) -> list[tuple[int, dict[str, Any]]]:
        return [
            (record.identifiers["value"], dict(record.step.labels))
            for record in prof.results._records
        ]


@pytest.fixture  # type: ignore[untyped-decorator]
def capture(monkeypatch: pytest.MonkeyPatch) -> Iterator[Capture]:
    runtime = Capture()

    def create(settings: KernelProfileSettings) -> Capture:
        return runtime

    monkeypatch.setattr(_factory, "create_lifecycle", create)
    monkeypatch.setattr(nvtx, "start_range", lambda *args, **kwargs: 1)
    monkeypatch.setattr(nvtx, "end_range", lambda range_id: None)
    yield runtime
    assert not _session.is_collecting()
    assert runtime.marker is None and runtime.capture_marker is None


def profiler() -> profile.kernel:
    return profile.kernel(verbosity=VerbosityLevel.SILENT)


def test_scope_creation_is_inert_and_entry_labels_only_enclosed_work(
    capture: Capture,
) -> None:
    with (
        pytest.warns(RuntimeWarning, match=r"never entered.*with prof\.step") as caught,
        profiler() as prof,
    ):
        capture.emit(0)
        before = list(capture.events)
        prof.step()
        unused = prof.step(labels={"unused": True})
        scope = prof.step(labels={"run": 0})
        assert capture.events == before
        assert not prof._steps
        capture.emit(1)
        with scope:
            capture.emit(2)
        capture.emit(3)
        with prof.step(labels={"run": 1}):
            capture.emit(4)
        capture.emit(5)
        assert not caught
    assert len(caught) == 1
    assert capture.labelled_launches(prof) == [
        (0, {}),
        (1, {}),
        (2, {"run": 0}),
        (3, {}),
        (4, {"run": 1}),
        (5, {}),
    ]
    assert capture.events.count("open") == capture.events.count("close") == 2
    assert (
        capture.events.count("capture-open")
        == capture.events.count("capture-close")
        == 1
    )
    assert capture.events.count("start") == capture.events.count("stop") == 1
    with warnings.catch_warnings(), prof:
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeError, match="original capture"):
            with unused:
                pass
        first = prof.step()
        second = prof.step()
        with first:
            capture.emit(6)
        with second:
            capture.emit(7)


def test_labels_merge_and_snapshot_without_changing_ranges(capture: Capture) -> None:
    initial = {"config": 512}
    update = {"run": 0}
    with profiler() as prof:
        scope = prof.step(labels=initial)
        initial["config"] = 99
        with scope as step:
            assert step is scope
            before = list(capture.events)
            with annotate("work"):
                capture.emit(0)
                step.label(update)
                update["run"] = 99
                step.label({"run": 1})
                step.label({})
            assert capture.events == before
        with prof.step(labels={"config": 1024}) as step:
            capture.emit(1)
            step.label({"run": 2})
    assert capture.labelled_launches(prof) == [
        (0, {"config": 512, "run": 1}),
        (1, {"config": 1024, "run": 2}),
    ]
    assert len(prof.results.select(labels={"run": 1})) == 1
    assert not prof.results.select(labels={"run": 0})
    with pytest.raises(TypeError):
        prof._steps[0].labels["run"] = 3  # type: ignore[index]


@pytest.mark.parametrize("flow", ["continue", "break", "return"])  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("label_before_jump", [False, True])  # type: ignore[untyped-decorator]
def test_early_exits_close_scopes(
    capture: Capture, flow: str, label_before_jump: bool
) -> None:
    def loop(prof: profile.kernel) -> None:
        for run in range(3):
            with prof.step() as step:
                with annotate("work"):
                    capture.emit(run)
                if run != 1 or label_before_jump:
                    step.label({"run": run})
                if run == 1:
                    if flow == "continue":
                        continue
                    if flow == "break":
                        break
                    return

    with profiler() as prof:
        loop(prof)
        capture.emit(9)
    expected = [(0, {"run": 0}), (1, {"run": 1} if label_before_jump else {})]
    if flow == "continue":
        expected.append((2, {"run": 2}))
    assert capture.labelled_launches(prof) == expected + [(9, {})]
    assert (
        capture.events.count("open") == capture.events.count("close") == len(expected)
    )


def test_empty_scopes_and_implicit_capture(capture: Capture) -> None:
    with profiler() as prof:
        for _ in range(2):
            with prof.step():
                continue
    assert not capture.launches
    assert capture.events.count("open") == capture.events.count("close") == 2
    assert len(prof._steps) == 2
    assert len(prof.results) == 0
    with prof:
        capture.emit(7)
    assert not prof._steps
    assert capture.labelled_launches(prof) == [(7, {})]


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "labels,error",
    [
        ("bad", TypeError),
        ({"": 1}, ValueError),
        ({1: 2}, ValueError),
        ({"run": []}, TypeError),
        ({"run": float("nan")}, ValueError),
        ({"run": float("inf")}, ValueError),
    ],
)
def test_invalid_labels_do_not_modify_scope(
    capture: Capture, labels: Any, error: type[Exception]
) -> None:
    with profiler() as prof:
        before = list(capture.events)
        with pytest.raises(error):
            prof.step(labels=labels)
        assert capture.events == before
        with prof.step(labels={"run": 0}) as step:
            with pytest.raises(error):
                step.label(labels)
            capture.emit(1)
    assert capture.labelled_launches(prof) == [(1, {"run": 0})]


def test_labelled_and_unlabelled_scopes_can_be_mixed(capture: Capture) -> None:
    labels = {"Kernel": "user kernel", "Action": 42, "AvgValue": 1.5}
    with profiler() as prof:
        for value, supplied in enumerate((None, {}, labels, None, {"run": 1})):
            with prof.step(labels=supplied):
                capture.emit(value)
    assert capture.labelled_launches(prof) == [
        (0, {}),
        (1, {}),
        (2, labels),
        (3, {}),
        (4, {"run": 1}),
    ]


def test_scope_and_label_ownership(capture: Capture) -> None:
    prof = profiler()
    with pytest.raises(RuntimeError, match="active"):
        prof.step()
    with warnings.catch_warnings(), prof:
        warnings.simplefilter("error", RuntimeWarning)
        scope = prof.step()
        with pytest.raises(RuntimeError, match="active step scope"):
            scope.label({"run": 0})
        with annotate("outer"):
            with pytest.raises(RuntimeError, match="nsight.annotate"):
                with scope:
                    pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            operations: tuple[Callable[[], object], ...] = (prof.step, scope.__enter__)
            for operation in operations:
                with pytest.raises(RuntimeError, match="entering thread"):
                    pool.submit(operation).result(timeout=5)
            with scope:
                with pytest.raises(RuntimeError, match="Nested"):
                    with prof.step():
                        pass
                with pytest.raises(RuntimeError, match="entering thread"):
                    pool.submit(scope.label, {"run": 0}).result(timeout=5)
                with pytest.raises(RuntimeError, match="entering thread"):
                    pool.submit(scope.__exit__, None, None, None).result(timeout=5)
                with annotate("inside"):
                    with pytest.raises(RuntimeError, match="nsight.annotate"):
                        scope.__exit__(None, None, None)
                scope.label({"run": 0})
        with pytest.raises(RuntimeError, match="single-use"):
            with scope:
                pass
        with prof.step() as current:
            with pytest.raises(RuntimeError, match="active step scope"):
                scope.label({"run": 1})
            current.label({"run": 1})
    with pytest.raises(RuntimeError, match="active"):
        scope.label({"run": 2})


def test_annotations_are_unique_within_steps_and_reusable_across_steps(
    capture: Capture,
) -> None:
    @annotate("worker")
    def work() -> None:
        capture.emit(1)

    def repeated() -> None:
        work()
        with pytest.raises(ValueError, match="with prof.step"):
            work()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with profiler() as prof:
            for run in range(2):
                with prof.step(labels={"run": run}):
                    pool.submit(repeated).result(timeout=5)
    assert [s.annotations for s in prof._steps] == [frozenset({"worker"})] * 2


def test_capture_continues_after_invalid_label_update(capture: Capture) -> None:
    with profiler() as prof:
        with prof.step(labels={"config": 512, "run": 0}):
            capture.emit(0)
        with pytest.raises(ValueError, match="finite"):
            with prof.step(labels={"config": 1024}) as step:
                capture.emit(1)
                step.label({"batch": 32, "run": float("nan")})
        with prof.step() as step:
            capture.emit(2)
            step.label({"phase": "warmup"})

    assert capture.labelled_launches(prof) == [
        (0, {"config": 512, "run": 0}),
        (1, {"config": 1024}),
        (2, {"phase": "warmup"}),
    ]
    assert capture.stopped_with is None
    assert capture.events.count("open") == capture.events.count("close") == 3


@pytest.mark.parametrize("failure_point", ["capture-open", "open", "close", "capture-close"])  # type: ignore[untyped-decorator]
def test_range_failures_stop_collection_and_allow_reuse(
    capture: Capture, failure_point: str
) -> None:
    prof = profiler()
    capture.failure = failure_point
    with pytest.raises(RuntimeError) as caught:
        with prof:
            try:
                with prof.step():
                    capture.emit(1)
            except RuntimeError:
                with pytest.raises(RuntimeError, match="boundary failure"):
                    with prof.step():
                        pass
    assert caught.value is capture.error
    assert capture.stopped_with is capture.error
    assert "reader" not in capture.events
    capture.failure = None
    with prof:
        capture.emit(2)


@pytest.mark.parametrize("failure_point", [None, "close", "capture-close"])  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])  # type: ignore[untyped-decorator]
def test_workload_exception_survives_cleanup(
    capture: Capture, failure_point: str | None, error_type: type[BaseException]
) -> None:
    error = error_type("workload failed")
    with (
        warnings.catch_warnings(record=True) as reported,
        pytest.raises(error_type) as caught,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        with profiler() as prof:
            prof.step()
            with prof.step():
                capture.emit(1)
                capture.failure = failure_point
                raise error
    assert caught.value is error
    assert capture.stopped_with is error
    assert "reader" not in capture.events
    if failure_point is None:
        assert not reported
    else:
        assert len(reported) == 1
        assert reported[0].category is RuntimeWarning
        assert (
            str(reported[0].message)
            == "Profiling step cleanup also failed: boundary failed"
        )


def test_cleanup_warning_as_error_preserves_workload_exception(
    capture: Capture,
) -> None:
    error = ValueError("workload failed")
    with warnings.catch_warnings(), pytest.raises(ValueError) as caught:
        warnings.simplefilter("error", RuntimeWarning)
        with profiler() as prof:
            with prof.step():
                capture.failure = "close"
                raise error
    assert caught.value is error


def test_abandoned_manual_entry_is_closed_at_capture_exit(capture: Capture) -> None:
    with pytest.raises(RuntimeError, match="step is still active"):
        with profiler() as prof:
            scope = prof.step()
            scope.__enter__()
            capture.emit(1)
    assert capture.events[-3:] == ["close", "capture-close", "stop"]
