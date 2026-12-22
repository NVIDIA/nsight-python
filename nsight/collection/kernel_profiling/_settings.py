# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable configuration passed to the selected capture implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .options import ToolOptions

if TYPE_CHECKING:
    from nsight.utils import VerbosityLevel


@dataclass(frozen=True)
class KernelProfileSettings:
    """Immutable settings passed to the selected profiling backend.

    Attributes:
        metrics: Metric names to collect; ``None`` uses the backend's defaults.
        annotations_only: Collect only explicitly annotated work when true.
        ignore_kernel_list: Kernel names to exclude from results; an empty tuple
            excludes none.
        verbosity: Output verbosity level.
        output_prefix: Prefix for generated files; ``None`` lets the backend
            choose the output location.
        tool_options: Options for the active tool; ``None`` uses its defaults.
    """

    metrics: tuple[str, ...] | None
    annotations_only: bool
    ignore_kernel_list: tuple[str, ...]
    verbosity: VerbosityLevel
    output_prefix: str | None
    tool_options: ToolOptions | None
