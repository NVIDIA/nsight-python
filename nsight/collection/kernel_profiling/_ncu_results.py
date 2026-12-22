# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCU report access for kernel profiling contexts."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import ncu_report

from nsight import exceptions, utils
from nsight.results import KernelProfileResults

from ._contracts import KernelRecord, ProfileStep


def _annotation_filter(name: str) -> str:
    """Match a literal annotation name in an NVTX include expression."""
    # An exact regex preserves literal backslashes before NVTX separators.
    # Escape the separators separately because re.escape() leaves them alone.
    escaped = re.sub(r"([@/,])", r"\\\1", re.escape(name))
    if escaped == name:
        return f"{utils.NVTX_DOMAIN}@{name}"
    return f"regex:^{utils.NVTX_DOMAIN}$@^{escaped}$"


@dataclass(frozen=True)
class _NCURecord(KernelRecord):
    """A measurement and its native NCU action."""

    action: ncu_report.IAction = field(repr=False, compare=False)
    measurements: dict[str, tuple[Any, str] | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )


class NCUResultsReader:
    """Read NCU measurements by profiling step and annotation."""

    identifier_columns = ("Range", "Action")

    def __init__(
        self,
        path: str | None,
        steps: tuple[ProfileStep, ...],
        capture: ProfileStep,
        *,
        metrics: Sequence[str],
        step_domain: str,
        whole_step_replay: bool,
        ignore_kernel_list: Sequence[str],
    ) -> None:
        self.report_path = path
        self.metrics = tuple(metrics)
        self.steps = (*steps, capture)
        self._steps_by_marker = {step.range_name: step for step in steps}
        # Each cached record retains its native action for the reader's lifetime
        # to avoid a second action_by_idx() call. None marks an ignored kernel.
        self._records: dict[tuple[int, int], _NCURecord | None] = {}
        self._capture = capture
        self._step_domain = step_domain
        self._whole_step_replay = whole_step_replay
        self._ignored = frozenset(ignore_kernel_list)
        self._ranges: list[tuple[ncu_report.IRange, int]] = []
        if path is None:
            return
        try:
            self._report = ncu_report.load_report(path)
            for index in range(self._report.num_ranges()):
                report_range = self._report.range_by_idx(index)
                self._ranges.append((report_range, report_range.num_actions()))
        except FileNotFoundError as error:
            raise exceptions.ProfilerException(
                f"No NCU report found at {path}. Check the session log and GPU workload."
            ) from error
        except Exception as error:
            raise exceptions.ProfilerException(
                f"Could not load NCU report {path}: {error}"
            ) from error

    @property
    def empty_capture(self) -> bool:
        """Return whether the report has no actions before filtering."""
        return not any(count for _, count in self._ranges)

    @property
    def annotation_filter_warning(self) -> str | None:
        """Explain the limitation of whole-step range replay."""
        if not self._whole_step_replay:
            return None
        return (
            "Annotation-level measurements are unavailable in range replay "
            "with annotations_only=False. Collect again with annotations_only=True "
            "or use kernel replay."
        )

    def _match(self, state: ncu_report.INvtxState) -> tuple[ProfileStep, str | None]:
        """Return the step and optional annotation for an action."""
        markers: set[str] = set()
        annotations: set[str] = set()
        for domain_id in state.domains():
            domain = state.domain_by_id(domain_id)
            name = domain.name()
            if name not in (self._step_domain, utils.NVTX_DOMAIN):
                continue
            names = domain.start_end_ranges()
            if name == self._step_domain:
                markers.update(names)
            if name == utils.NVTX_DOMAIN:
                annotations.update(names)

        # In kernel replay the capture and step markers can both be present.
        matches = self._steps_by_marker.keys() & markers
        if len(matches) > 1:
            raise exceptions.ProfilerException(
                "Action belongs to multiple profiling steps"
            )
        if matches:
            step = self._steps_by_marker[next(iter(matches))]
        elif self._capture.range_name in markers:
            step = self._capture
        else:
            raise exceptions.ProfilerException(
                "Action has no matching profiling step or capture marker"
            )

        # An outer range measurement includes all inner regions.
        if self._whole_step_replay:
            return step, None
        explicit = step.annotations & annotations
        if len(explicit) > 1:
            raise exceptions.ProfilerException(
                "Overlapping annotations within a profiling step"
            )
        if not explicit and self._step_domain == utils.NVTX_STEP_DOMAIN:
            raise exceptions.ProfilerException(
                "Action has no matching nsight.annotate region with annotations_only=True"
            )
        return step, next(iter(explicit), None)

    def _indices(
        self,
        report_range: ncu_report.IRange,
        count: int,
        step_ids: frozenset[int] | None,
        annotation: str | None,
    ) -> Sequence[int]:
        """Return candidate action indices in report order."""
        if step_ids is None:
            return range(count)
        markers = [
            f"{self._step_domain}@{self.steps[index].range_name}"
            for index in sorted(step_ids)
        ]
        # The capture marker can also surround explicit steps in kernel replay.
        # Exclude only the steps outside this selection.
        excludes = []
        if self._capture.index in step_ids:
            excludes = [
                f"{self._step_domain}@{step.range_name}"
                for step in self._steps_by_marker.values()
                if step.index not in step_ids
            ]
        indices: set[int] = set(report_range.actions_by_nvtx(markers, excludes))
        if annotation is not None and indices:
            annotated = report_range.actions_by_nvtx(
                [_annotation_filter(annotation)], []
            )
            indices.intersection_update(annotated)
        return sorted(indices)

    def _record(
        self, report_range: ncu_report.IRange, range_index: int, action_index: int
    ) -> _NCURecord | None:
        """Return the record for an action, or ``None`` if the action is ignored."""
        key = (range_index, action_index)
        if key in self._records:
            return self._records[key]

        try:
            action = report_range.action_by_idx(action_index)
            kernel = action.name()
            if kernel in self._ignored:
                record = None
            else:
                step, annotation = self._match(action.nvtx_state())
                identifiers = MappingProxyType(
                    {"Range": range_index, "Action": action_index}
                )
                record = _NCURecord(step, annotation, kernel, identifiers, action)
        except Exception as error:
            raise exceptions.ProfilerException(
                f"Cannot read NCU range {range_index}, action {action_index}: {error}"
            ) from error

        self._records[key] = record
        return record

    def metric(self, record: KernelRecord, name: str) -> tuple[Any, str] | None:
        """Read a metric once per action, sharing the result across views."""
        assert isinstance(record, _NCURecord)
        if name in record.measurements:
            return record.measurements[name]
        try:
            metric = record.action.metric_by_name(name)
            measurement = None
            if metric is not None:
                value = (
                    float("nan")
                    if utils.DUMMY_KERNEL_NAME in record.kernel
                    else metric.value()
                )
                measurement = (value, metric.unit() or "")
        except Exception as error:
            raise exceptions.ProfilerException(
                f"Cannot read metric {name!r} from NCU range "
                f"{record.identifiers['Range']}, action {record.identifiers['Action']}: "
                f"{error}"
            ) from error
        record.measurements[name] = measurement
        return measurement

    def read(
        self, step_ids: frozenset[int] | None, annotation: str | None
    ) -> tuple[KernelRecord, ...]:
        """Return the selected records in report order."""
        if step_ids is not None and not step_ids:
            return ()
        if step_ids is None and annotation is not None:
            step_ids = frozenset(step.index for step in self.steps)

        records = []
        for range_index, (report_range, count) in enumerate(self._ranges):
            if not count:
                continue
            try:
                indices = self._indices(report_range, count, step_ids, annotation)
            except Exception as error:
                raise exceptions.ProfilerException(
                    f"Cannot query NCU range {range_index}: {error}"
                ) from error
            for action_index in indices:
                record = self._record(report_range, range_index, action_index)
                if record is None:
                    continue
                if step_ids is not None and record.step.index not in step_ids:
                    continue
                if annotation is None or record.annotation == annotation:
                    records.append(record)
        return tuple(records)


class NCUResults:
    """Native Nsight Compute results for a profiling view."""

    def __init__(self, view: KernelProfileResults) -> None:
        reader = view._reader
        if not isinstance(reader, NCUResultsReader):
            raise RuntimeError(
                "results.ncu is only available for Nsight Compute captures"
            )
        self._view = view
        self._reader = reader

    @property
    def report_path(self) -> str | None:
        """Path to the full report, or ``None`` if no report was generated."""
        return self._reader.report_path

    def actions(self) -> Iterator[ncu_report.IAction]:
        """Yield the selected native PRI actions in report order.

        Any view of the capture keeps the report loaded. The iterator holds
        a view during iteration. If you save actions for later use, keep a
        view or its ``.ncu`` accessor alive too.
        """
        for record in self._view._records:
            assert isinstance(record, _NCURecord)
            yield record.action
