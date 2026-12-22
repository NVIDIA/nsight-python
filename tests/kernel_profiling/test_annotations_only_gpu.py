# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCU collection filtering and scope markers in the generated report."""

import warnings
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import ncu_report
import nvtx
import pandas as pd
import pytest

import nsight
from nsight import utils

pytestmark = pytest.mark.skipif(
    nsight.get_active_tool() == nsight.Tool.CUPTI,
    reason="Collection filtering requires NCU",
)


def _actions(report: Any) -> list[Any]:
    return [
        report.range_by_idx(r).action_by_idx(a)
        for r in range(report.num_ranges())
        for a in range(report.range_by_idx(r).num_actions())
    ]


@pytest.mark.isolated  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("replay_mode", ["kernel", "range"])  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("annotations_only", [False, True])  # type: ignore[untyped-decorator]
def test_collection_filter_preserves_scope_markers(
    tmp_path: Path,
    replay_mode: Literal["kernel", "range"],
    annotations_only: bool,
) -> None:
    import torch

    if nsight.get_active_tool() is None:
        nsight.activate(nsight.Tool.NCU)
    values = torch.ones(32, device="cuda")
    output = torch.empty_like(values)

    def launch() -> None:
        torch.add(values, 1, out=output)

    launch()
    torch.cuda.synchronize()
    decorated = nsight.annotate("decorated")(launch)
    with nsight.profile.kernel(
        annotations_only=annotations_only,
        tool_options=nsight.NCUOptions(replay_mode=replay_mode),
        output_prefix=str(tmp_path / "capture_"),
        verbosity=nsight.VerbosityLevel.SILENT,
    ) as prof:
        launch()
        with nsight.annotate("before"):
            launch()
        for run in range(2):
            with prof.step() as step:
                launch()
                with nsight.annotate("named"):
                    launch()
                decorated()
                with nvtx.annotate("external", domain="another-library"):
                    launch()
                launch()
                step.label({"run": run})
        with prof.step(labels={"run": 2}):
            with nsight.annotate("empty"):
                pass
        launch()
        with nsight.annotate("after"):
            launch()

    paths = list(tmp_path.glob("*.ncu-rep"))
    assert len(paths) == 1
    domain_name = utils.NVTX_STEP_DOMAIN if annotations_only else utils.NVTX_DOMAIN
    counts: Counter[str] = Counter()
    annotations: Counter[str] = Counter()
    report = ncu_report.load_report(str(paths[0]))
    for action in _actions(report):
        state = action.nvtx_state()
        domains = {
            state.domain_by_id(d).name(): set(state.domain_by_id(d).start_end_ranges())
            for d in state.domains()
        }
        names = domains.get(domain_name, set())
        scopes = names.intersection({"__nspy_step_0", "__nspy_step_1", "__nspy_step_2"})
        assert len(scopes) <= 1
        if scopes:
            counts[next(iter(scopes))] += 1
        else:
            assert "__nspy_capture" in names
            counts["__nspy_capture"] += 1
        annotations.update(domains.get(utils.NVTX_DOMAIN, set()))
        duration = action.metric_by_name("gpu__time_duration.sum")
        assert duration is not None and duration.value() > 0
    per_step = 2 if annotations_only else (5 if replay_mode == "kernel" else 1)
    unscoped = 4 if replay_mode == "kernel" and not annotations_only else 2
    assert counts == {
        "__nspy_step_0": per_step,
        "__nspy_step_1": per_step,
        "__nspy_capture": unscoped,
    }
    if annotations_only:
        assert annotations == {"before": 1, "named": 2, "decorated": 2, "after": 1}

    results = prof.results
    one_run = results.select(labels={"run": 1})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        named = one_run.select(annotation="named")
        before = results.select(annotation="before")
    if replay_mode == "range" and not annotations_only:
        assert len(caught) == 2
        assert all(w.category is RuntimeWarning for w in caught)
    else:
        assert not caught
    assert named.ncu.report_path == results.ncu.report_path == str(paths[0])
    assert len(named) == int(annotations_only or replay_mode == "kernel")
    assert len(list(named.ncu.actions())) == len(named)
    assert len(one_run) == per_step
    actions = list(one_run.ncu.actions())
    assert len(actions) == per_step
    empty = results.select(labels={"run": 2}).kernels()
    table = one_run.kernels()
    assert empty.empty
    assert empty.columns.equals(table.columns)
    assert empty["Step"].dtype == table["Step"].dtype == pd.Int64Dtype()
    assert table["Step"].tolist() == [1] * per_step
    assert empty.attrs["units"] == {}
    assert table.attrs["units"] == {"gpu__time_duration.sum": "ns"}
    assert empty["Annotation"].dtype == table["Annotation"].dtype
    assert isinstance(table["Annotation"].dtype, pd.StringDtype)
    assert table["run"].tolist() == [1] * per_step
    for row, action in zip(table.to_dict("records"), actions, strict=True):
        assert isinstance(action, ncu_report.IAction)
        duration = action.metric_by_name("gpu__time_duration.sum")
        assert duration is not None and duration.value() > 0
        assert row["Kernel"] == action.name()
        assert row["gpu__time_duration.sum"] == duration.value()
        assert table.attrs["units"]["gpu__time_duration.sum"] == duration.unit()
        original = report.range_by_idx(row["Range"]).action_by_idx(row["Action"])
        assert (
            original.metric_by_name("gpu__time_duration.sum").value()
            == duration.value()
        )
    assert not results.select(labels={"run": 2})
    assert len(before) == len(named)
    assert len(results) == sum(counts.values())
    full = results.kernels()
    assert len(full) == len(results)
    assert full["Step"].isna().sum() == unscoped
    assert full["Step"].value_counts().to_dict() == {0: per_step, 1: per_step}
    assert Counter(r.step.range_name for r in results._records) == counts
    for run in range(2):
        names_in_step = Counter(
            r.annotation for r in results._records if r.step.labels == {"run": run}
        )
        if annotations_only:
            assert names_in_step == {"named": 1, "decorated": 1}
        elif replay_mode == "range":
            assert names_in_step == {None: 1}
        else:
            assert names_in_step == {"named": 1, "decorated": 1, None: 3}
    assert sum(not r.step.labels for r in results._records) == unscoped
    torch.testing.assert_close(output, values + 1)


@pytest.mark.isolated  # type: ignore[untyped-decorator]
def test_filter_without_steps_and_later_default_capture(tmp_path: Path) -> None:
    import torch

    if nsight.get_active_tool() is None:
        nsight.activate(nsight.Tool.NCU)
    values = torch.ones(32, device="cuda")
    output = torch.empty_like(values)
    torch.add(values, 1, out=output)
    torch.cuda.synchronize()

    cases: tuple[tuple[str, dict[str, Any], int], ...] = (
        ("empty", {"annotations_only": True}, 0),
        ("annotated", {"annotations_only": True}, 1),
        ("default", {}, 2),
    )
    for name, options, expected in cases:
        warning = (
            nullcontext()
            if expected
            else pytest.warns(RuntimeWarning, match="No kernels")
        )
        with (
            warning,
            nsight.profile.kernel(
                **options,
                output_prefix=str(tmp_path / f"{name}_"),
                verbosity=nsight.VerbosityLevel.SILENT,
            ) as prof,
        ):
            torch.add(values, 1, out=output)
            with nsight.annotate("@-operator"):
                if name != "empty":
                    torch.add(values, 1, out=output)
        paths = list(tmp_path.glob(f"{name}_*.ncu-rep"))
        if expected:
            assert len(paths) == 1
        report = ncu_report.load_report(str(paths[0])) if paths else None
        actions = _actions(report) if report is not None else []
        assert len(actions) == expected
        assert prof.results.ncu.report_path == (str(paths[0]) if paths else None)
        assert len(list(prof.results.ncu.actions())) == expected
        assert len(prof.results.kernels()) == expected
        if expected:
            metrics = ["gpu__time_duration.sum", "launch__grid_size"]
            empty = prof.results.select(annotation="unused").kernels(metrics=metrics)
            table = prof.results.kernels(metrics=metrics)
            assert empty.empty
            assert empty.columns.equals(table.columns)
            assert empty.attrs["units"] == {}
            assert table.columns[-2:].tolist() == metrics
            assert table.attrs["units"] == {
                "gpu__time_duration.sum": "ns",
                "launch__grid_size": "",
            }
            assert table["launch__grid_size"].tolist() == [
                action.metric_by_name("launch__grid_size").value() for action in actions
            ]
        assert len(prof.results.select(annotation="@-operator")) == int(bool(expected))
        assert len(prof.results) == expected


@pytest.mark.isolated  # type: ignore[untyped-decorator]
def test_annotation_filters_match_literal_names(tmp_path: Path) -> None:
    import torch

    if nsight.get_active_tool() is None:
        nsight.activate(nsight.Tool.NCU)
    values = torch.ones(32, device="cuda")
    values.add_(1)
    torch.cuda.synchronize()

    names = (
        "a;b",
        r"a\;b",
        r"a\b",
        r"a\\b",
        "a@b",
        r"a\@b",
        r"a\,b",
        r"a\/b",
        "a[b]+*,/c",
        "a.b",
        "aXb",
    )
    with nsight.profile.kernel(
        annotations_only=True,
        output_prefix=str(tmp_path / "literal_"),
        verbosity=nsight.VerbosityLevel.SILENT,
    ) as prof:
        with prof.step():
            for name in names:
                with nsight.annotate(name):
                    values.add_(1)

    for name in names:
        assert len(prof.results.select(annotation=name)) == 1, name
    assert len(prof.results) == len(names)
