# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import numpy as np
import pytest

from nsight import _session, extraction, transformation, utils
from nsight.collection import cupti


def benchmark(size: int) -> None:
    pass


def action(value: float | None, name: str = "kernel") -> utils.ActionData:
    return utils.ActionData(
        name, None if value is None else np.array([value]), 1, 1, "GPU", ["ns"]
    )


def extract(
    data: dict[str, list[utils.ActionData]],
    identities: dict[str, _session.Invocation],
    **kwargs: Any,
) -> Any:
    return extraction.extract_df_from_data(
        data,
        ["time"],
        [(10,), (20,)],
        2,
        benchmark,
        None,
        utils.VerbosityLevel.SILENT,
        invocations=identities,
        **kwargs,
    )


@pytest.mark.parametrize("counts", [(2, 3), (2, 4)])  # type: ignore[untyped-decorator]
def test_variable_counts(counts: tuple[int, int]) -> None:
    identities = {
        f"c{c}r{r}": _session.Invocation("public", c, r)
        for c in range(2)
        for r in range(2)
    }
    data = {
        key: [action(float(inv.config_index + 1))] * counts[inv.config_index]
        for key, inv in identities.items()
    }
    # Collector delivery order must not assign samples to a different config.
    df = extract(
        dict(reversed(list(data.items()))),
        identities,
        combine_kernel_metrics=lambda a, b: a + b,
    )
    assert df.Annotation.tolist() == ["public"] * 4
    assert df.Value.tolist() == [counts[0]] * 2 + [2 * counts[1]] * 2
    result = transformation.aggregate_data(
        df, benchmark, None, utils.VerbosityLevel.SILENT
    )
    assert result.NumRuns.tolist() == [2, 2]


def test_variable_counts_within_config_and_reducer_order() -> None:
    identities = {
        "a": _session.Invocation("public", 0, 0),
        "b": _session.Invocation("public", 0, 1),
    }
    df = extract(
        {"a": [action(1), action(2)], "b": [action(3), action(4), action(5)]},
        identities,
        combine_kernel_metrics=lambda a, b: 10 * a + b,
    )
    assert df.Value.tolist() == [12, 345]


def test_missing_annotation_keeps_run_index_aligned() -> None:
    # Extraction uses this absolute index to select custom info for a skipped run.
    groups = extraction._group_samples(
        {"second": [action(9)]},
        [(10,), (20,)],
        2,
        {"second": _session.Invocation("public", 1, 1)},
    )
    index, config, kernels = groups["public"][0]
    assert index == 3
    assert config == (20,)
    assert kernels[0].values is not None
    assert kernels[0].values.tolist() == [9]


def test_unknown_execution_rejected() -> None:
    with pytest.raises(RuntimeError, match="unknown annotation executions"):
        extract({"unexpected": [action(1)]}, {})


def test_partial_failure_remains_missing() -> None:
    df = extract(
        {"a": [action(1), action(None, utils.DUMMY_KERNEL_NAME)]},
        {"a": _session.Invocation("public", 0, 0)},
        combine_kernel_metrics=lambda a, b: a + b,
    )
    assert df.Value.isna().all()


def test_session_identities_and_cleanup() -> None:
    def collect() -> dict[str, _session.Invocation]:
        with _session.capture() as identities:
            for c in range(2):
                with _session.run(c, 0):
                    _session.marker_name("same [nspy:looks-internal]")
        return identities

    first = collect()
    second = collect()
    # Reports have their own mapping, so labels can restart from zero each session.
    assert first == second
    assert first is not second
    assert list(first) == [
        "same [nspy:looks-internal] [nspy:0]",
        "same [nspy:looks-internal] [nspy:1]",
    ]
    assert [x.config_index for x in first.values()] == [0, 1]
    assert all(x.annotation == "same [nspy:looks-internal]" for x in first.values())
    assert _session.marker_name("outside") == "outside"

    def failing() -> None:
        with _session.capture():
            with _session.run(0, 0):
                _session.marker_name("a")
                raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        failing()
    assert _session.marker_name("outside") == "outside"
    collect()


def test_cupti_keeps_execution_labels() -> None:
    markers = [
        cupti._MarkerRecord(1, 0, True, "first"),
        cupti._MarkerRecord(1, 10, False, ""),
        cupti._MarkerRecord(2, 20, True, "second"),
        cupti._MarkerRecord(2, 30, False, ""),
    ]
    launches = [cupti._LaunchRecord(i, t) for i, t in enumerate([1, 2, 21, 22, 23])]
    kernels = [cupti._KernelRecord(i, "k", 1) for i in range(5)]
    attributed = cupti._attribute_kernels(markers, launches, kernels)
    data: dict[str, list[utils.ActionData]] = {}
    for label, name, duration in attributed:
        data.setdefault(label, []).append(action(float(duration), name))
    df = extract(
        data,
        {
            "first": _session.Invocation("public", 0, 0),
            "second": _session.Invocation("public", 1, 0),
        },
        combine_kernel_metrics=lambda a, b: a + b,
    )
    assert df.Value.tolist() == [2, 3]


def test_scalar_generator_configs_keep_values_aligned() -> None:
    configs: Any = list(x for x in (10, 20))
    df = extraction.extract_df_from_data(
        {"a": [action(1)], "b": [action(2)]},
        ["time"],
        configs,
        1,
        benchmark,
        None,
        utils.VerbosityLevel.SILENT,
        invocations={
            "a": _session.Invocation("public", 0, 0),
            "b": _session.Invocation("public", 1, 0),
        },
    )
    assert df["size"].tolist() == [10, 20]
    assert df.Value.tolist() == [1, 2]


def test_annotation_outside_run_fails_at_entry_and_session_recovers() -> None:
    from nsight import annotate

    for after_run in (False, True):
        with _session.capture() as identities:
            if after_run:
                with _session.run(0, 0):
                    _session.marker_name("inside")
            with pytest.raises(RuntimeError, match="outside a profiled config/run"):
                with annotate("outside"):
                    pytest.fail("annotation body must not execute")
            assert all(x.annotation != "outside" for x in identities.values())
    assert _session.marker_name("outside") == "outside"


def test_worker_annotation_after_run_has_clear_error() -> None:
    import threading

    errors: list[str] = []

    def worker() -> None:
        try:
            _session.marker_name("late worker")
        except RuntimeError as exc:
            errors.append(str(exc))

    with _session.capture():
        with _session.run(0, 0):
            pass
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
    assert len(errors) == 1
    assert "late worker" in errors[0]
    assert "join worker threads" in errors[0]


def test_collector_context_preserves_return_value_and_covers_teardown() -> None:
    value = object()

    @_session.capture()
    def collector() -> object:
        with _session.run(0, 0):
            _session.marker_name("inside")
        assert list(_session.get_invocations().values()) == [
            _session.Invocation("inside", 0, 0)
        ]
        with pytest.raises(RuntimeError, match="outside a profiled config/run"):
            _session.marker_name("during synchronization")
        return value

    assert collector() is value
    assert _session.marker_name("after collection") == "after collection"


def test_empty_execution_retains_valid_runs_and_metadata() -> None:
    identities = {str(i): _session.Invocation("public", 0, i) for i in range(2)}
    with pytest.warns(RuntimeWarning, match="config 0, run 0"):
        df = extract({"1": [action(7)]}, identities)
    assert df.Value.isna().tolist() == [True, False]
    assert df.Value.iloc[1] == 7
    assert df.GPU.tolist() == ["GPU", "GPU"]
    result = transformation.aggregate_data(
        df, benchmark, None, utils.VerbosityLevel.SILENT
    )
    assert result.NumRuns.tolist() == [1]
    assert result.AvgValue.tolist() == [7]


def test_empty_config_does_not_inherit_another_gpus_metadata() -> None:
    with pytest.warns(RuntimeWarning, match="config 1, run 0"):
        df = extract(
            {"valid": [action(7)]},
            {
                "valid": _session.Invocation("public", 0, 0),
                "empty": _session.Invocation("public", 1, 0),
            },
        )
    assert df.GPU.tolist() == ["GPU", ""]
    assert df.Value.isna().tolist() == [False, True]


def test_empty_sample_with_multiple_metrics() -> None:
    with pytest.warns(RuntimeWarning, match="annotation 'public', config 0, run 0"):
        df = extraction.extract_df_from_data(
            {},
            ["time", "other"],
            [(10,)],
            1,
            benchmark,
            None,
            utils.VerbosityLevel.SILENT,
            invocations={"empty": _session.Invocation("public", 0, 0)},
        )
    assert df.Metric.tolist() == ["time", "other"]
    assert df.Value.isna().all()
    assert df["size"].tolist() == [10, 10]


def test_multiple_kernels_require_reducer_and_list_sorted_unique_names() -> None:
    with pytest.raises(RuntimeError, match="Supply combine_kernel_metrics") as error:
        extract(
            {"a": [action(1, "z"), action(2, "a"), action(3, "z")]},
            {"a": _session.Invocation("public", 0, 0)},
        )
    assert "Kernels are:\na\nz" in str(error.value)


@pytest.mark.parametrize("reducer", [lambda: 0, lambda x: x, lambda x, y, z: x])  # type: ignore[untyped-decorator]
def test_invalid_reducer_reports_parameter(reducer: Any) -> None:
    with pytest.raises(
        TypeError, match="combine_kernel_metrics.*two positional arguments"
    ):
        extract(
            {"a": [action(1), action(2)]},
            {"a": _session.Invocation("public", 0, 0)},
            combine_kernel_metrics=reducer,
        )


def test_reducers_support_builtins_partials_callable_objects_and_ufuncs() -> None:
    import functools
    import operator

    class Adder:
        def __call__(self, x: Any, y: Any) -> Any:
            return x + y

    def add_with_offset(x: Any, y: Any, offset: int) -> Any:
        return x + y + offset

    for reducer in [
        operator.add,
        Adder(),
        functools.partial(add_with_offset, offset=0),
        np.add,
    ]:
        df = extract(
            {"a": [action(2), action(3)]},
            {"a": _session.Invocation("public", 0, 0)},
            combine_kernel_metrics=reducer,
        )
        assert df.Value.tolist() == [5]


def test_extension_reducer_error_names_parameter() -> None:
    from unittest.mock import patch

    def bad_reducer(x: Any) -> Any:
        return x

    # Model an extension callable that does not expose a Python signature.
    with patch("nsight.extraction._validate_reducer"):
        with pytest.raises(
            TypeError, match="combine_kernel_metrics failed.*config 0, run 0"
        ):
            extract(
                {"a": [action(1), action(2)]},
                {"a": _session.Invocation("public", 0, 0)},
                combine_kernel_metrics=bad_reducer,
            )


def test_same_annotation_in_persistent_worker_threads_combines_per_run() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    from nsight import annotate

    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait(timeout=5)
        with annotate("gemm"):
            pass

    with (
        patch("nsight.annotation.nvtx.start_range"),
        patch("nsight.annotation.nvtx.end_range"),
    ):
        with (
            _session.capture() as identities,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            for i in range(2):
                with _session.run(0, i):
                    futures = [pool.submit(worker) for _ in range(2)]
                    for future in futures:
                        future.result(timeout=10)
    assert len(identities) == 4
    df = extract(
        {key: [action(2)] for key in identities},
        identities,
        combine_kernel_metrics=lambda x, y: x + y,
    )
    assert df.Annotation.tolist() == ["gemm", "gemm"]
    assert df.Value.tolist() == [4, 4]
    result = transformation.aggregate_data(
        df, benchmark, None, utils.VerbosityLevel.SILENT
    )
    assert result.NumRuns.tolist() == [2]


@pytest.mark.parametrize("track_runs", [False, True])  # type: ignore[untyped-decorator]
def test_duplicate_annotations_rejected_until_the_next_step_or_run(
    track_runs: bool,
) -> None:
    session = _session.acquire_collection(track_runs=track_runs)
    try:
        with _session.run(0, 0):
            _session.marker_name("same")
            with pytest.raises(ValueError) as caught:
                _session.marker_name("same")
            if track_runs:
                assert str(caught.value) == (
                    "Annotation name 'same' has already been used in the current profiling scope. "
                    "Each annotation must have a unique name within its thread and scope."
                )
            else:
                assert "in this step on this thread" in str(caught.value)
                assert "with prof.step(...):" in str(caught.value)
                assert _session.finish_step(session) == frozenset({"same"})
                assert _session.marker_name("same") == "same"
        if track_runs:
            with _session.run(0, 1):
                _session.marker_name("same")
    finally:
        _session.release_collection(session)


def test_in_memory_custom_info_keeps_skipped_run_alignment() -> None:
    from nsight.collection import core

    counter = iter(range(4))

    def run_number(size: int) -> int:
        return next(counter)

    call = 0

    def profiled(size: int) -> None:
        nonlocal call
        if call == 3:
            _session.marker_name("public")
        call += 1

    with _session.capture() as identities:
        collected = core.run_profile_session(
            profiled,
            [(10,), (20,)],
            2,
            utils.VerbosityLevel.SILENT,
            "off",
            info_collectors_list=[("run_value", run_number, "run")],
        )
    marker = next(iter(identities))
    df = extract(
        {marker: [action(9)]},
        identities,
        info_collectors_list=[("run_value", run_number, "run")],
        collected_info_per_run=collected,
    )
    assert df["size"].tolist() == [20]
    assert df.run_value.tolist() == [3]


def test_collection_release_requires_the_acquired_session() -> None:
    assert not _session.is_collecting()
    session = _session.acquire_collection()
    lookalike = _session.Session({}, track_runs=False)
    assert lookalike == session and lookalike is not session
    try:
        with pytest.raises(RuntimeError, match="not active"):
            _session.release_collection(lookalike)
        assert _session.is_collecting()
        assert _session.get_invocations() is session.invocations
        with pytest.raises(RuntimeError, match="Overlapping"):
            _session.acquire_collection()
    finally:
        _session.release_collection(session)
    assert not _session.is_collecting()

    newer = _session.acquire_collection()
    try:
        with pytest.raises(RuntimeError, match="not active"):
            _session.release_collection(session)
        assert _session.is_collecting()
        assert _session.get_invocations() is newer.invocations
    finally:
        _session.release_collection(newer)
    with pytest.raises(RuntimeError, match="not active"):
        _session.release_collection(newer)
    assert not _session.is_collecting()
