# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCU report handoff and step association using synthetic PRI actions."""

import warnings
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

import nsight
from nsight import tools_manager, utils
from nsight.collection.kernel_profiling._contracts import ProfileStep, ResultsReader
from nsight.collection.kernel_profiling._ncu_results import NCUResultsReader
from nsight.exceptions import ProfilerException


@pytest.fixture  # type: ignore[untyped-decorator]
def runtime(ncu_runtime: MagicMock, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setattr(tools_manager, "_active_tool", nsight.Tool.NCU)
    return ncu_runtime


def _action(
    *names: str, kernel: str = "kernel", domain_name: str = utils.NVTX_DOMAIN
) -> MagicMock:
    action = MagicMock()
    action.name.return_value = kernel
    action.markers = {f"{domain_name}@{name}" for name in names}
    state = action.nvtx_state.return_value
    state.domains.return_value = [1]
    domain = state.domain_by_id.return_value
    domain.name.return_value = domain_name
    domain.start_end_ranges.return_value = names
    return action


def _report(*ranges: list[MagicMock]) -> MagicMock:
    report = MagicMock()
    report.num_ranges.return_value = len(ranges)

    def query(
        actions: list[MagicMock], includes: list[str], excludes: list[str]
    ) -> tuple[int, ...]:
        return tuple(
            index
            for index, action in reversed(list(enumerate(actions)))
            if action.markers.intersection(includes)
            and not action.markers.intersection(excludes)
        )

    report_ranges = []
    for actions in ranges:
        report_range = MagicMock()
        report_range.num_actions.return_value = len(actions)
        report_range.action_by_idx.side_effect = actions.__getitem__
        report_range.actions_by_nvtx.side_effect = partial(query, actions)
        report_ranges.append(report_range)
    report.range_by_idx.side_effect = report_ranges.__getitem__
    return report


def test_report_order_step_labels_and_reuse(runtime: MagicMock) -> None:
    capture = "__nspy_capture"
    step = "__nspy_step_0"
    first = _action(capture)
    annotated = _action(capture, step, "workload")
    ignored = _action(capture, step, kernel="setup")
    unannotated = _action(step, capture)
    runtime.load_report.side_effect = [
        _report(
            [
                first,
                annotated,
                ignored,
            ],
            [
                unannotated,
                _action(capture, "__nspy_step_2", "workload"),
                _action(capture),
            ],
        ),
        _report([_action(capture)]),
    ]
    prof = nsight.profile.kernel(ignore_kernel_list=["setup"])
    with prof:
        with prof.step(labels={"config": 512}) as scope:
            with nsight.annotate("workload"):
                scope.label({"run": 0})
        with prof.step(labels={"empty": True}):
            pass
        with prof.step(labels={"phase": "train"}):
            with nsight.annotate("workload"):
                pass
        runtime.load_report.assert_not_called()
    saved = prof.results
    first.nvtx_state.assert_not_called()
    selected = saved.select(labels={"config": 512})
    native = selected.ncu
    assert isinstance(native, nsight.NCUResults)
    path = runtime.launch.call_args.args[0]
    assert native.report_path == saved.ncu.report_path == path
    actions = native.actions()
    annotated.nvtx_state.assert_not_called()
    with prof:
        pass
    assert len(prof.results) == 1
    assert prof.results.ncu.report_path != path
    assert native.report_path == path
    assert list(actions) == [annotated, unannotated]
    assert len(selected) == 2
    empty = saved.select(labels={"empty": True})
    assert not empty
    assert list(empty.ncu.actions()) == []
    assert empty.ncu.report_path == path
    assert len(saved) == 5
    table = selected.kernels(metrics=[])
    assert table.columns.tolist() == [
        "config",
        "run",
        "empty",
        "phase",
        "Step",
        "Range",
        "Action",
        "Annotation",
        "Kernel",
    ]
    assert table["config"].tolist() == [512, 512]
    assert table["run"].tolist() == [0, 0]
    assert table[["empty", "phase"]].isna().all().all()
    assert table.loc[0, "Annotation"] == "workload"
    assert table["Annotation"].isna().tolist() == [False, True]
    assert table[["Range", "Action"]].values.tolist() == [[0, 1], [1, 0]]
    all_rows = saved.kernels(metrics=[])
    pd.testing.assert_series_equal(
        all_rows["Step"], pd.Series([pd.NA, 0, 0, 2, pd.NA], dtype="Int64", name="Step")
    )
    assert prof.results.kernels(metrics=[])["Step"].isna().all()
    assert all_rows["config"].isna().tolist() == [
        True,
        False,
        False,
        True,
        True,
    ]
    assert [(r.step.labels, r.annotation) for r in saved._records] == [
        ({}, None),
        ({"config": 512, "run": 0}, "workload"),
        ({"config": 512, "run": 0}, None),
        ({"phase": "train"}, "workload"),
        ({}, None),
    ]
    assert [
        (r.identifiers["Range"], r.identifiers["Action"]) for r in saved._records
    ] == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    first.nvtx_state.assert_called_once_with()
    first.metric_by_name.assert_not_called()
    ignored.name.assert_called_once_with()
    ignored.nvtx_state.assert_not_called()


def test_ncu_access_rejects_other_backends() -> None:
    reader = MagicMock(spec=ResultsReader)
    results = nsight.KernelProfileResults(reader)
    with pytest.raises(RuntimeError, match="Nsight Compute"):
        _ = results.ncu
    reader.read.assert_not_called()


@pytest.mark.parametrize("ignored,expected", [("matmul", 1), ("range", 0)])  # type: ignore[untyped-decorator]
def test_range_replay_filters_by_action_name(
    runtime: MagicMock, ignored: str, expected: int
) -> None:
    runtime.load_report.return_value = _report(
        [_action("__nspy_step_0", "matmul", kernel="range")]
    )
    with nsight.profile.kernel(
        tool_options=nsight.NCUOptions(replay_mode="range"),
        ignore_kernel_list=[ignored],
    ) as prof:
        with prof.step(labels={"run": 0}):
            with nsight.annotate("matmul"):
                pass
    with pytest.warns(RuntimeWarning, match="range replay.*annotations_only=True"):
        selected = prof.results.select(annotation="matmul")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert not selected
        assert selected.kernels().empty
        assert not prof.results.select(annotation="unknown")
        assert not prof.results.select(labels={"run": 1}, annotation="matmul")
    report_range = runtime.load_report.return_value.range_by_idx(0)
    report_range.actions_by_nvtx.assert_not_called()
    report_range.action_by_idx.assert_not_called()
    assert len(prof.results) == expected
    if expected:
        assert prof.results._records[0].annotation is None
        assert prof.results.kernels(metrics=[]).loc[0, "Annotation"] is pd.NA


@pytest.mark.parametrize("has_report", [False, True])  # type: ignore[untyped-decorator]
def test_empty_capture_warns_once_and_has_no_records(
    runtime: MagicMock, has_report: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime.load_report.return_value = _report([])
    with pytest.warns(RuntimeWarning, match="No kernels were profiled") as warnings:
        with nsight.profile.kernel(annotations_only=True) as prof:
            with prof.step(labels={"run": 1}):
                pass
            path = Path(runtime.launch.call_args.args[0])
            if has_report:
                path.touch()
            else:
                path.with_suffix(".log").write_text(
                    "==WARNING== No kernels were profiled.\n"
                )
        assert not prof.results
        assert len(prof.results) == 0
        assert list(prof.results.ncu.actions()) == []
        assert prof.results.ncu.report_path == (str(path) if has_report else None)
        table = prof.results.kernels()
        assert table.empty
        assert table["Step"].dtype == pd.Int64Dtype()
        assert table.columns.tolist() == [
            "run",
            "Step",
            "Range",
            "Action",
            "Annotation",
            "Kernel",
            "gpu__time_duration.sum",
        ]
        assert not prof.results.select(labels={"unknown": None})
        assert not prof.results.select(annotation="unknown")
        with pytest.raises(TypeError, match="scalar"):
            prof.results.select(labels={"unknown": []})
    assert len(warnings) == 1
    assert runtime.load_report.call_count == int(has_report)
    assert str(path) not in capsys.readouterr().out


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "failure", ["missing", "other_warning", "corrupt", "unreadable_range", "error_log"]
)
def test_failed_report_is_not_an_empty_capture(
    runtime: MagicMock, failure: str
) -> None:
    prof = nsight.profile.kernel()
    message = {
        "missing": "No NCU report",
        "other_warning": "No NCU report",
        "corrupt": "invalid data",
        "unreadable_range": "invalid action count",
        "error_log": "ERR_NVGPUCTRPERM",
    }[failure]
    if failure == "unreadable_range":
        report_range = runtime.load_report.return_value.range_by_idx.return_value
        report_range.num_actions.side_effect = RuntimeError("invalid action count")
    elif failure == "corrupt":
        runtime.load_report.side_effect = RuntimeError("invalid data")
    else:
        runtime.load_report.side_effect = FileNotFoundError()
    with pytest.raises(ProfilerException, match=message):
        with prof:
            path = Path(runtime.launch.call_args.args[0])
            if failure in ("corrupt", "unreadable_range"):
                path.touch()
            if failure == "other_warning":
                path.with_suffix(".log").write_text(
                    "==WARNING== No kernels were profiled. Unexpected failure.\n"
                )
            elif failure != "missing":
                path.with_suffix(".log").write_text(
                    "==WARNING== No kernels were profiled.\n"
                    + ("==ERROR== ERR_NVGPUCTRPERM\n" if failure == "error_log" else "")
                )
    with pytest.raises(RuntimeError, match="successful"):
        _ = prof.results
    runtime.process.wait.assert_called_once_with()


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "markers, annotations_only, message",
    [
        (("__nspy_step_0", "__nspy_step_1"), False, "multiple profiling steps"),
        (("__nspy_step_0", "a", "b"), False, "Overlapping annotations"),
        (("a",), False, "no matching profiling step"),
        ((), False, "no matching profiling step"),
        (("__nspy_step_0",), True, "no matching nsight.annotate region"),
    ],
)
def test_invalid_correlation_identifies_report_action(
    runtime: MagicMock, markers: tuple[str, ...], annotations_only: bool, message: str
) -> None:
    domain = utils.NVTX_STEP_DOMAIN if annotations_only else utils.NVTX_DOMAIN
    action = _action(*markers, domain_name=domain)
    runtime.load_report.return_value = _report([], [action])
    with nsight.profile.kernel(annotations_only=annotations_only) as prof:
        with prof.step():
            for name in ("a", "b"):
                with nsight.annotate(name):
                    pass
        with prof.step():
            pass
    action.nvtx_state.assert_not_called()
    with pytest.raises(ProfilerException, match=f"range 1, action 0.*{message}"):
        len(prof.results)


def test_selection_matches_all_labels_and_narrows_the_view(runtime: MagicMock) -> None:
    capture = "__nspy_capture"
    runtime.load_report.return_value = _report(
        [
            _action(capture, "outside"),
            _action(capture, "__nspy_step_0", "a"),
            _action(capture, "__nspy_step_0", "b"),
            _action(capture, "__nspy_step_1", "a"),
            _action(capture, "__nspy_step_2"),
            _action(capture, "__nspy_step_3"),
        ]
    )
    with nsight.profile.kernel() as prof:
        with nsight.annotate("outside"):
            pass
        for run in (0, 1):
            with prof.step(labels={"config": 512}) as step:
                with nsight.annotate("a"):
                    pass
                if run == 0:
                    with nsight.annotate("b"):
                        pass
                step.label({"run": run})
        with prof.step(labels={"config": 512, "run": 1}):
            pass
        with prof.step(labels={"run": None}):
            pass

    results = prof.results
    filters = {"config": 512}
    config = results.select(labels=filters)
    filters["config"] = 1024
    assert isinstance(config, nsight.KernelProfileResults)
    assert len(config) == 4
    assert len(config.select(labels={"run": 1})) == 2
    assert len(results.select(labels={"run": None})) == 1
    assert not config.select(labels={"run": None})
    assert not config.select(labels={"config": "512"})
    assert len(config.select(annotation="a").select(labels={"run": 1})) == 1
    assert len(results.select(labels={"config": 512, "run": 0}, annotation="b")) == 1
    assert len(results.select(annotation="outside")) == 1
    assert not config.select(annotation="outside")
    assert len(results.select(labels={})) == len(results) == 6


def test_step_groups_repeated_labels_and_unlabelled_work(runtime: MagicMock) -> None:
    actions = [
        _action("__nspy_step_0"),
        _action("__nspy_step_1"),
        _action("__nspy_step_1"),
        _action("__nspy_step_2"),
    ]
    for action, duration in zip(actions, (5, 10, 20, 40), strict=True):
        metric = action.metric_by_name.return_value
        metric.value.return_value = duration
        metric.unit.return_value = "ns"
    runtime.load_report.return_value = _report(actions)
    prof = nsight.profile.kernel()
    with prof:
        with prof.step():
            pass
        for _ in range(2):
            with prof.step(labels={"config": 512}):
                pass

    saved = prof.results
    assert saved.kernels(metrics=[])["Step"].tolist() == [0, 1, 1, 2]
    table = saved.select(labels={"config": 512}).kernels()
    per_step = table.groupby(["Step", "config", "Annotation"], dropna=False)[
        "gpu__time_duration.sum"
    ].sum()
    assert per_step.index.get_level_values("Step").tolist() == [1, 2]
    assert per_step.tolist() == [30, 40]

    runtime.load_report.return_value = _report([_action("__nspy_step_0")])
    with prof:
        with prof.step():
            pass
    assert prof.results.kernels(metrics=[])["Step"].tolist() == [0]


def test_boolean_labels_are_distinct_from_numeric_values(runtime: MagicMock) -> None:
    values = (True, 1, False, 0, 512, 512.0)
    runtime.load_report.return_value = _report(
        [_action(f"__nspy_step_{i}") for i in range(len(values))]
    )
    with nsight.profile.kernel() as prof:
        for value in values:
            with prof.step(labels={"value": value}):
                pass

    results = prof.results
    for index, value in enumerate(values[:4]):
        selected = results.select(labels={"value": value})
        assert len(selected) == 1
        assert selected._records[0].step.index == index
    assert len(results.select(labels={"value": 512})) == 2
    assert len(results.select(labels={"value": 512.0})) == 2


@pytest.mark.parametrize("include_step", [False, True])  # type: ignore[untyped-decorator]
def test_capture_read_skips_unselected_steps(
    runtime: MagicMock, include_step: bool
) -> None:
    capture = ProfileStep(2, "__nspy_capture", {}, frozenset(), is_explicit=False)
    steps = tuple(ProfileStep(i, f"__nspy_step_{i}", {}, frozenset()) for i in range(2))
    report = _report(
        [
            _action(capture.range_name),
            _action(capture.range_name, steps[0].range_name),
            _action(capture.range_name, steps[1].range_name),
            _action(capture.range_name),
        ]
    )
    runtime.load_report.return_value = report
    reader = NCUResultsReader(
        "test.ncu-rep",
        steps,
        capture,
        metrics=(),
        step_domain=utils.NVTX_DOMAIN,
        whole_step_replay=False,
        ignore_kernel_list=(),
    )
    step_ids = {capture.index}
    if include_step:
        step_ids.add(steps[1].index)
    records = reader.read(frozenset(step_ids), None)
    expected = [0, 2, 3] if include_step else [0, 3]
    assert [r.identifiers["Action"] for r in records] == expected
    assert report.range_by_idx(0).action_by_idx.call_count == len(expected)


def test_overlapping_selections_share_launch_reads_in_report_order(
    runtime: MagicMock,
) -> None:
    first = _action("__nspy_step_0", "a")
    second = _action("__nspy_step_0", "b")
    unrelated = _action("__nspy_step_2", "a")
    other_run = _action("__nspy_step_1", "a")
    ranges = [[first, second, unrelated], [other_run]]
    report = _report(*ranges)
    runtime.load_report.return_value = report
    with nsight.profile.kernel() as prof:
        for run, config in enumerate((512, 512, 1024)):
            with prof.step(labels={"config": config, "run": run}):
                for name in ("a", "b", "empty"):
                    with nsight.annotate(name):
                        pass

    results = prof.results
    config_view = results.select(labels={"config": 512})
    one = config_view.select(annotation="a").select(labels={"run": 0})
    first_range = report.range_by_idx(0)
    actions = one.ncu.actions()
    assert one.ncu.report_path == runtime.launch.call_args.args[0]
    missing = results.select(labels={"run": -1})
    assert not missing
    assert list(missing.ncu.actions()) == []
    assert not one.select(annotation="b")
    assert not config_view.select(annotation="unknown")
    first_range.actions_by_nvtx.assert_not_called()
    assert not config_view.select(annotation="empty")
    first_range.action_by_idx.assert_not_called()

    assert next(actions) is first
    assert len(one) == 1
    first_range.action_by_idx.assert_called_once_with(0)
    repeated = results.select(labels={"run": 0}, annotation="a")
    assert len(repeated) == 1
    assert repeated._records[0] is one._records[0]
    first_range.action_by_idx.assert_called_once_with(0)
    assert len(config_view) == 3
    assert list(config_view.ncu.actions()) == [first, second, other_run]
    assert config_view._records[0] is one._records[0]
    assert [r.annotation for r in config_view._records] == ["a", "b", "a"]
    unrelated.nvtx_state.assert_not_called()
    assert len(results.select(labels={"run": 1})) == 1
    assert len(results) == 4
    selected = results.select(annotation="a")
    assert len(selected) == 3
    assert [r.step.index for r in selected._records] == [0, 2, 1]
    assert list(selected.ncu.actions()) == [first, unrelated, other_run]
    for view, runs in ((results, [0, 0, 2, 1]), (selected, [0, 2, 1])):
        table = view.kernels(metrics=[])
        assert table["run"].tolist() == runs
        assert table["Kernel"].tolist() == ["kernel"] * len(view)
        for row, action in zip(table.itertuples(), view.ncu.actions(), strict=True):
            assert ranges[row.Range][row.Action] is action
    assert first_range.action_by_idx.call_count == 3
    for action in (first, second, unrelated, other_run):
        action.nvtx_state.assert_called_once_with()
        action.metric_by_name.assert_not_called()


def test_unfiltered_view_checks_actions_without_step_markers(
    runtime: MagicMock,
) -> None:
    runtime.load_report.return_value = _report([_action("__nspy_step_0"), _action()])
    with nsight.profile.kernel() as prof:
        with prof.step(labels={"run": 0}):
            pass

    with pytest.raises(ProfilerException, match="no matching profiling step"):
        len(prof.results.select())
    assert len(prof.results.select(labels={"run": 0}).select()) == 1


def test_failed_read_does_not_poison_other_selections(runtime: MagicMock) -> None:
    valid = _action("__nspy_step_0")
    broken = _action("__nspy_step_1", "a", "b")
    other = _action("__nspy_step_1", "other")
    runtime.load_report.return_value = _report([valid, broken, other])
    with nsight.profile.kernel() as prof:
        with prof.step(labels={"run": 0}):
            pass
        with prof.step(labels={"run": 1}):
            for name in ("a", "b", "other"):
                with nsight.annotate(name):
                    pass
    results = prof.results
    assert len(results.select(annotation="other")) == 1
    broken.nvtx_state.assert_not_called()
    with pytest.raises(ProfilerException, match="range 0, action 1"):
        len(results)
    assert len(results.select(annotation="other")) == 1
    assert list(results.select(annotation="other").ncu.actions()) == [other]
    other.nvtx_state.assert_called_once_with()
    assert len(results.select(labels={"run": 0})) == 1
    with pytest.raises(ProfilerException, match="Overlapping annotations"):
        len(results.select(labels={"run": 1}))
    valid.nvtx_state.assert_called_once_with()


def test_filter_validation_and_empty_matches_require_no_report_access(
    runtime: MagicMock,
) -> None:
    report = _report([_action("__nspy_step_0")])
    runtime.load_report.return_value = report
    with nsight.profile.kernel() as prof:
        with prof.step(labels={"run": 0}):
            pass
    results = prof.results
    missing = results.select(labels={"run": 99})
    assert not missing
    table = missing.kernels(metrics=[])
    assert table.empty
    assert table.columns.tolist() == [
        "run",
        "Step",
        "Range",
        "Action",
        "Annotation",
        "Kernel",
    ]
    assert not results.select(annotation="matmul")
    with pytest.raises(TypeError, match="mapping"):
        results.select(labels="run")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown labels.*typo"):
        results.select(labels={"run": 2}).select(labels={"typo": 0})
    with pytest.raises(ValueError, match="finite"):
        results.select(labels={"run": float("inf")})
    with pytest.raises(TypeError, match="annotation"):
        results.select(annotation=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="annotation"):
        results.select(annotation="")
    report.range_by_idx(0).actions_by_nvtx.assert_not_called()
    report.range_by_idx(0).action_by_idx.assert_not_called()


def test_empty_tables_skip_report_reads_before_and_after_metric_access(
    runtime: MagicMock,
) -> None:
    action = _action("__nspy_step_0")
    duration = "gpu__time_duration.sum"
    metric = MagicMock()
    metric.unit.return_value = "ns"
    metric.value.return_value = 12
    action.metric_by_name.side_effect = {duration: metric}.get
    report = _report([action])
    runtime.load_report.return_value = report
    with nsight.profile.kernel() as prof:
        with prof.step(labels={"run": 0}):
            pass

    results = prof.results
    empty = results.select(labels={"run": 99})
    table = empty.kernels()
    assert table.empty
    assert table.attrs["units"] == {}
    assert table.columns.tolist() == [
        "run",
        "Step",
        "Range",
        "Action",
        "Annotation",
        "Kernel",
        duration,
    ]
    requested = ["launch__grid_size", duration, "typo"]
    explicit = results.select(annotation="unused").kernels(metrics=requested)
    assert explicit.empty and explicit.columns[-3:].tolist() == requested
    report.range_by_idx(0).actions_by_nvtx.assert_not_called()
    report.range_by_idx(0).action_by_idx.assert_not_called()
    action.metric_by_name.assert_not_called()

    populated = results.kernels()
    assert populated.columns.equals(table.columns)
    assert populated.attrs["units"] == {duration: "ns"}
    assert populated[duration].tolist() == [12]
    combined = pd.concat([table, populated], ignore_index=True)
    assert combined.columns.equals(populated.columns)
    assert combined[duration].tolist() == [12]
    assert empty.kernels().columns.equals(table.columns)
    assert empty.kernels().attrs["units"] == {}
    assert empty.kernels(metrics=requested).columns.equals(explicit.columns)
    action.metric_by_name.assert_called_once_with(duration)
    metric.unit.assert_called_once_with()
    metric.value.assert_called_once_with()
    with pytest.raises(
        ProfilerException, match="typo.*not collected.*gpu__time_duration.sum"
    ):
        results.kernels(metrics=["typo"])


def test_metric_reads_are_limited_to_the_selected_actions(runtime: MagicMock) -> None:
    first = _action("__nspy_step_0")
    other = _action("__nspy_step_1")
    metric = first.metric_by_name.return_value
    metric.value.return_value = 12
    metric.unit.return_value = "ns"
    other.metric_by_name.return_value = None
    runtime.load_report.return_value = _report([first, other])
    with nsight.profile.kernel() as prof:
        for run in range(2):
            with prof.step(labels={"run": run}):
                pass

    results = prof.results
    selected = results.select(labels={"run": 0})
    table = selected.kernels()
    table.loc[0, "gpu__time_duration.sum"] = 99
    table.attrs["units"].clear()
    fresh = selected.kernels()
    assert fresh["gpu__time_duration.sum"].tolist() == [12]
    assert fresh.attrs["units"] == {"gpu__time_duration.sum": "ns"}
    other.nvtx_state.assert_not_called()
    assert results.kernels()["gpu__time_duration.sum"].isna().tolist() == [
        False,
        True,
    ]
    with pytest.raises(
        ProfilerException, match="gpu__time_duration.sum.*unavailable for all"
    ):
        results.select(labels={"run": 1}).kernels()
    first.metric_by_name.assert_called_once_with("gpu__time_duration.sum")
    other.metric_by_name.assert_called_once_with("gpu__time_duration.sum")
    metric.value.assert_called_once_with()


def test_metric_read_failure_can_be_retried(runtime: MagicMock) -> None:
    action = _action("__nspy_capture")
    metric = action.metric_by_name.return_value
    metric.value.side_effect = [RuntimeError("read failed"), None]
    metric.unit.return_value = "ns"
    runtime.load_report.return_value = _report([action])
    with nsight.profile.kernel() as prof:
        pass
    with pytest.raises(
        ProfilerException,
        match="gpu__time_duration.sum.*range 0, action 0.*read failed",
    ):
        prof.results.kernels()
    assert len(prof.results.kernels(metrics=[])) == 1
    with pytest.raises(
        ProfilerException, match="gpu__time_duration.sum.*unavailable for all"
    ):
        prof.results.kernels()
    assert metric.value.call_count == 2
