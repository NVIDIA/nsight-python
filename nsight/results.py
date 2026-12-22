# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Results of application-controlled kernel profiling."""

import warnings
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import pandas as pd

import nsight
from nsight import exceptions, utils
from nsight.collection.kernel_profiling._contracts import (
    KernelRecord,
    ProfileStep,
    ResultsReader,
)
from nsight.collection.kernel_profiling._labels import label_key, snapshot_labels


def _metric_names(metrics: Sequence[str]) -> list[str]:
    """Validate the requested columns before reading any measurements."""
    if isinstance(metrics, (str, bytes)) or not isinstance(metrics, Sequence):
        raise TypeError("metrics must be a sequence of metric names")
    if any(not isinstance(name, str) or not name.strip() for name in metrics):
        raise ValueError("metrics must contain nonempty strings")
    names = utils._normalize_metric_names(metrics)
    if len(set(names)) != len(names):
        raise ValueError("metrics must contain unique metric names")
    return names


def _label_columns(
    steps: Sequence[ProfileStep], result_columns: set[str]
) -> dict[str, str]:
    """Map label keys to distinct headings in first-seen order."""
    keys = dict.fromkeys(key for step in steps for key in step.labels)
    used = result_columns.union(keys)
    columns = {}
    for key in keys:
        heading = key
        if key in result_columns:
            heading = f"label.{key}"
            while heading in used:
                heading = f"label.{heading}"
            used.add(heading)
        columns[key] = heading
    return columns


def _matches(
    step: ProfileStep, labels: Mapping[str, Any], annotation: str | None
) -> bool:
    """Check whether a step matches every supplied filter."""
    if annotation is not None and annotation not in step.annotations:
        return False
    return all(
        key in step.labels and label_key(step.labels[key]) == label_key(value)
        for key, value in labels.items()
    )


class KernelProfileResults:
    """Measurements from a completed profiling context.

    Use ``select()`` to filter measurements, ``len()`` to count them and
    ``kernels()`` to inspect them as a table. Saved results remain valid when
    you reuse the profiler. Access views of one capture from one thread at a time.
    """

    def __init__(self, reader: ResultsReader) -> None:
        self._reader = reader
        self._step_ids: frozenset[int] | None = None
        self._annotation: str | None = None

    @property
    def ncu(self) -> "nsight.NCUResults":
        """Access the selected NCU actions and the full report path.

        Raises:
            RuntimeError: The capture was collected with another tool.
        """
        return nsight.NCUResults(self)

    def select(
        self,
        *,
        labels: Mapping[str, Any] | None = None,
        annotation: str | None = None,
    ) -> "KernelProfileResults":
        """Return a view filtered by step labels and annotation name.

        All filters must match. Chained calls narrow the selection.
        Unmatched label values or annotation names return an empty view.
        Unknown label keys raise ``ValueError`` unless the capture is empty.
        If a matching annotation has no separate measurements in whole-step
        range replay, selection warns and returns an empty view.
        """
        filters = snapshot_labels(labels) if labels is not None else {}
        if annotation is not None and not isinstance(annotation, str):
            raise TypeError("annotation must be a string")
        if annotation == "":
            raise ValueError("annotation must be a nonempty string")

        if self._reader.empty_capture:
            return self._view(frozenset(), None)
        if not filters and annotation is None:
            return self._view(self._step_ids, self._annotation)

        unknown = set(filters)
        matches = set()
        for step in self._reader.steps:
            if unknown:
                unknown.difference_update(step.labels)
            if self._step_ids is not None and step.index not in self._step_ids:
                continue
            if _matches(step, filters, annotation):
                matches.add(step.index)

        if unknown:
            raise ValueError(f"Unknown labels: {sorted(unknown)}")
        if annotation is not None and self._annotation not in (None, annotation):
            return self._view(frozenset(), None)
        if annotation is not None and matches:
            warning = self._reader.annotation_filter_warning
            if warning is not None:
                warnings.warn(warning, RuntimeWarning, stacklevel=2)
                return self._view(frozenset(), None)
        return self._view(frozenset(matches), annotation or self._annotation)

    def _view(
        self, step_ids: frozenset[int] | None, annotation: str | None
    ) -> "KernelProfileResults":
        """Return a view of the same capture with the given filters."""
        view = KernelProfileResults(self._reader)
        view._step_ids = step_ids
        view._annotation = annotation
        return view

    @cached_property
    def _records(self) -> tuple[KernelRecord, ...]:
        """Return the selected measurements in report order."""
        if self._step_ids is not None and not self._step_ids:
            return ()
        return self._reader.read(self._step_ids, self._annotation)

    def __len__(self) -> int:
        """Count the kernel launches or measured ranges in this view.

        Raises:
            ProfilerException: A measurement cannot be read or matched to
                its profiling scope.
        """
        return len(self._records)

    def kernels(self, *, metrics: Sequence[str] | None = None) -> pd.DataFrame:
        """Return one row per selected kernel launch or measured range in report order.

        The DataFrame includes step labels, ``Step``, report identifiers,
        annotation, kernel name and metric values. ``Step`` is the zero-based
        index of the enclosing step in the original capture. It uses pandas
        nullable ``Int64`` with ``pd.NA`` for work outside step blocks.
        Filtering preserves step numbers. Repeated launches remain separate.
        Missing labels and explicit ``None`` labels both display as ``pd.NA``.
        Fixed column names take precedence over labels, which take precedence
        over metrics. Conflicts use ``label.`` and ``metric.`` prefixes.
        Metric columns use the same names for empty and populated views.
        ``df.attrs["units"]`` maps each metric column to its unit, or ``""``
        for a unitless metric. Empty views skip metric lookup and return
        an empty mapping.

        Args:
            metrics: Metric names in display order. By default, show every
                distinct metric requested during collection, in request order.
                Pass an empty list for metadata only.

        Raises:
            TypeError: The metrics argument is not a sequence of names.
            ValueError: Names are invalid, repeated or produce ambiguous headings.
            ProfilerException: A metric cannot be read, has conflicting units
                or has no value in any row of a nonempty selection.
        """
        if metrics is None:
            names = list(dict.fromkeys(self._reader.metrics))
        else:
            names = _metric_names(metrics)

        records = self._records
        data: dict[str, Any] = {
            "Step": pd.array(
                [
                    record.step.index if record.step.is_explicit else pd.NA
                    for record in records
                ],
                dtype="Int64",
            )
        }
        for key in self._reader.identifier_columns:
            data[key] = [record.identifiers[key] for record in records]
        data["Annotation"] = pd.array(
            [record.annotation for record in records], dtype="string"
        )
        data["Kernel"] = [record.kernel for record in records]
        labels = _label_columns(self._reader.steps, set(data))
        label_data = {}
        for key, heading in labels.items():
            values = (record.step.labels.get(key) for record in records)
            label_data[heading] = pd.array(
                [pd.NA if value is None else value for value in values]
            )

        reserved = data.keys() | label_data.keys()
        units: dict[str, str] = {}
        for name in names:
            heading = name
            while heading in reserved:
                heading = f"metric.{heading}"
            if heading in data:
                raise ValueError(
                    f"Metric column {heading!r} conflicts with another column"
                )
            cells, unit = self._metric_values(name)
            data[heading] = pd.array(cells)
            if unit is not None:
                units[heading] = unit

        table = pd.DataFrame({**label_data, **data})
        table.attrs["units"] = units
        return table

    def _metric_values(self, name: str) -> tuple[list[Any], str | None]:
        """Return a metric's values in row order and their common unit."""
        records = self._records
        if not records:
            return [], None

        cells: list[Any] = [pd.NA] * len(records)
        unit: str | None = None
        found = False
        for index, record in enumerate(records):
            measurement = self._reader.metric(record, name)
            if measurement is None:
                continue
            found = True
            value, reported_unit = measurement
            if value is None:
                continue
            if unit is not None and unit != reported_unit:
                raise exceptions.ProfilerException(
                    f"Metric {name!r} has conflicting units {unit!r} and "
                    f"{reported_unit!r}. Select measurements with a single unit."
                )
            unit = reported_unit
            cells[index] = value
        if unit is not None:
            return cells, unit

        if not found and name not in self._reader.metrics:
            requested = ", ".join(self._reader.metrics) or "(none)"
            raise exceptions.ProfilerException(
                f"Metric {name!r} was not collected for the selected launches or ranges. "
                f"Requested collection metrics: {requested}."
            )
        raise exceptions.ProfilerException(
            f"Metric {name!r} is unavailable for all selected launches or ranges."
        )
