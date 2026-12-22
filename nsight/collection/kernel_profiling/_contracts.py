# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared contracts for kernel collection and reading completed captures."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ProfileStep:
    """Metadata for an explicit step or for work outside all step blocks."""

    index: int
    range_name: str
    labels: Mapping[str, Any]
    annotations: frozenset[str]
    is_explicit: bool = True


@dataclass(frozen=True)
class KernelRecord:
    """A measured launch or range with its step and backend identifiers.

    The annotation is ``None`` when the measurement has no explicit annotation.
    """

    step: ProfileStep
    annotation: str | None
    kernel: str
    identifiers: Mapping[str, int]


class ResultsReader(Protocol):
    """Read measurements from a completed capture."""

    @property
    def steps(self) -> tuple[ProfileStep, ...]:
        """Return metadata for each step and for work outside steps."""
        ...

    @property
    def metrics(self) -> tuple[str, ...]:
        """Metric names requested at collection, in order."""
        ...

    @property
    def identifier_columns(self) -> tuple[str, ...]:
        """Report identifiers available even when a selection is empty."""
        ...

    def metric(self, record: KernelRecord, name: str) -> tuple[Any, str] | None:
        """Return a metric's value and unit, or None if the metric is absent."""
        ...

    @property
    def empty_capture(self) -> bool:
        """Return whether the capture was empty before filtering."""
        ...

    @property
    def annotation_filter_warning(self) -> str | None:
        """Explain why annotation filtering is unavailable, or return None."""
        ...

    def read(
        self, step_ids: frozenset[int] | None, annotation: str | None
    ) -> tuple[KernelRecord, ...]:
        """Return matching measurements in report order.

        Use ``step_ids=None`` to include all steps.
        """
        ...


class KernelProfilingLifecycle(Protocol):
    """Manage collection, step boundaries, and access to completed results."""

    def __enter__(self) -> "KernelProfilingLifecycle":
        """Start collection, or raise if collection cannot start."""
        ...

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        """Stop collection and propagate collection or workload failures."""
        ...

    def open_capture(self) -> str:
        """Open a marker for work outside explicit profiling steps."""
        ...

    def close_capture(self) -> None:
        """Close the capture marker after all steps have ended."""
        ...

    def open_step(self, index: int) -> str:
        """Start a step and return its marker."""
        ...

    def close_step(self) -> None:
        """Close the current step if one is open."""
        ...

    def create_reader(
        self, steps: tuple[ProfileStep, ...], capture: ProfileStep
    ) -> ResultsReader:
        """Create a reader for the completed capture and its steps."""
        ...
