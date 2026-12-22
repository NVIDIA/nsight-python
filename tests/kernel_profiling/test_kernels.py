# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel tables built from a backend-independent reader."""

from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from nsight import KernelProfileResults
from nsight.collection.kernel_profiling._contracts import (
    KernelRecord,
    ProfileStep,
    ResultsReader,
)
from nsight.exceptions import ProfilerException


@pytest.fixture  # type: ignore[untyped-decorator]
def reader() -> MagicMock:
    reader = MagicMock(spec=ResultsReader)
    step = ProfileStep(0, "step", {"run": 1}, frozenset({"op"}))
    reader.steps = (step,)
    reader.identifier_columns = ("Launch",)
    reader.metrics = ("time", "bytes", "size", "rate", "gpu__time_duration.sum")
    reader.read.return_value = (
        KernelRecord(step, "op", "add", {"Launch": 0}),
        KernelRecord(step, "op", "add", {"Launch": 1}),
    )
    return reader


def test_all_collected_metrics_and_explicit_selection(reader: MagicMock) -> None:
    results = KernelProfileResults(reader)
    reader.metric.side_effect = lambda record, name: (record.identifiers["Launch"], "")
    metadata = results.kernels(metrics=[])
    assert metadata.columns.tolist() == [
        "run",
        "Step",
        "Launch",
        "Annotation",
        "Kernel",
    ]
    assert metadata.attrs["units"] == {}
    reader.metric.assert_not_called()

    default = results.kernels()
    assert default.columns.tolist() == [*metadata.columns, *reader.metrics]
    assert default["time"].tolist() == [0, 1]
    assert default["gpu__time_duration.sum"].tolist() == [0, 1]
    assert {call.args[1] for call in reader.metric.call_args_list} == set(
        reader.metrics
    )
    default.loc[0, "run"] = 99
    table = results.kernels(metrics=("gpu__time_duration.sum", " time "))
    assert table.columns.tolist() == [
        *metadata.columns,
        "gpu__time_duration.sum",
        "time",
    ]
    assert table["run"].tolist() == [1, 1]
    reader.read.assert_called_once_with(None, None)


def test_metrics_keep_units_and_missing_cells(reader: MagicMock) -> None:
    reader.metric.side_effect = [(7, "ns"), (None, ""), None, ("GPU", "")]
    table = KernelProfileResults(reader).kernels(metrics=["time", "device"])
    assert table.columns[-2:].tolist() == ["time", "device"]
    assert table.attrs["units"] == {"time": "ns", "device": ""}
    assert pd.api.types.is_numeric_dtype(table["time"])
    assert table.loc[0, "time"] == 7
    assert table.loc[1, "device"] == "GPU"
    assert pd.isna(table.loc[1, "time"])
    assert pd.isna(table.loc[0, "device"])


def test_conflicting_units_raise(reader: MagicMock) -> None:
    reader.metric.side_effect = [(7, "ns"), (3, "us")]
    with pytest.raises(ProfilerException, match="time.*conflicting units.*ns.*us"):
        KernelProfileResults(reader).kernels(metrics=["time"])


def test_ambiguous_metric_headings_raise(reader: MagicMock) -> None:
    reader.metric.return_value = (1, "ns")
    with pytest.raises(ValueError, match="conflicts"):
        KernelProfileResults(reader).kernels(metrics=["run", "metric.run"])


def test_conflicting_labels_preserve_original_keys(reader: MagicMock) -> None:
    labels = {
        "Kernel": 1,
        "label.Kernel": 2,
        "Launch": 3,
        "AvgValue": 4,
        "time": 5,
        "Step": 6,
    }
    step = ProfileStep(0, "step", labels, frozenset())
    reader.steps = (step,)
    reader.empty_capture = False
    reader.read.return_value = (KernelRecord(step, None, "add", {"Launch": 0}),)
    reader.metric.return_value = (42, "ns")
    results = KernelProfileResults(reader).select(labels={"Kernel": 1, "Step": 6})
    metadata = results.kernels(metrics=[])
    table = results.kernels(metrics=["time"])
    assert table.columns[:-1].equals(metadata.columns)
    assert table.columns.is_unique
    assert table.attrs["units"] == {"metric.time": "ns"}
    empty = results.select(labels={"Kernel": 0}).kernels(metrics=["time"])
    assert empty.columns.equals(table.columns)
    assert empty.attrs["units"] == {}
    assert table.iloc[0].to_dict() == {
        "label.label.Kernel": 1,
        "label.Kernel": 2,
        "label.Launch": 3,
        "AvgValue": 4,
        "time": 5,
        "label.Step": 6,
        "Step": 0,
        "Launch": 0,
        "Annotation": None,
        "Kernel": "add",
        "metric.time": 42,
    }
    assert step.labels == labels


def test_missing_and_explicit_none_labels_share_table_representation(
    reader: MagicMock,
) -> None:
    reader.steps = (
        ProfileStep(0, "step0", {"none": None, "numeric": None}, frozenset()),
        ProfileStep(1, "step1", {}, frozenset()),
        ProfileStep(2, "step2", {"numeric": 5}, frozenset()),
    )
    reader.read.return_value = tuple(
        KernelRecord(step, None, "add", {"Launch": step.index}) for step in reader.steps
    )
    table = KernelProfileResults(reader).kernels(metrics=[])
    for column in ("none", "numeric", "Annotation"):
        assert table.loc[0, column] is pd.NA
        assert table.loc[1, column] is pd.NA
    assert table.loc[2, "numeric"] == 5


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    "metrics,error",
    [
        ("time", TypeError),
        ([" "], ValueError),
        ([1], ValueError),
        (["time", " time"], ValueError),
    ],
)
def test_invalid_metric_requests_do_not_read_actions(
    reader: MagicMock, metrics: Any, error: type[Exception]
) -> None:
    with pytest.raises(error, match="metrics"):
        KernelProfileResults(reader).kernels(metrics=metrics)
    reader.read.assert_not_called()
