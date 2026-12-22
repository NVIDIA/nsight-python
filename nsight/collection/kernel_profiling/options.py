# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed tool-specific kernel profiling options, exported through nsight."""

from dataclasses import dataclass
from typing import Literal


def _validate_options(
    *,
    clock_control: Literal["base", "none"],
    cache_control: Literal["all", "none"],
    replay_mode: Literal["kernel", "range"],
) -> None:
    """Validate NCU options shared by the decorator and context APIs."""
    if clock_control not in ("base", "none"):
        raise ValueError(
            f"Invalid clock_control {clock_control!r}. Expected 'base' or 'none'."
        )
    if cache_control not in ("all", "none"):
        raise ValueError(
            f"Invalid cache_control {cache_control!r}. Expected 'all' or 'none'."
        )
    if replay_mode not in ("kernel", "range"):
        raise ValueError(
            f"Invalid replay_mode {replay_mode!r}. Expected 'kernel' or 'range'."
        )


class ToolOptions:
    """Base for tool-specific options passed to ``nsight.profile.kernel``."""


@dataclass(frozen=True, kw_only=True)
class NCUOptions(ToolOptions):
    """Immutable NCU options for ``nsight.profile.kernel(tool_options=...)``.

    Args:
        clock_control: Control the behavior of the GPU clocks during profiling.
            Allowed values:

            - ``"base"``: Lock GPC and memory clocks to their respective base
              frequencies. Actual clocks depend on driver support, and thermal
              throttling still applies. As an alternative, use nvidia-smi to
              lock the clocks externally and set this option to ``"none"``.
            - ``"none"``: Do not change GPC or memory frequencies.

            Default: ``"none"``

            Refer to the `NVIDIA Nsight Compute documentation on Clock Control
            <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#clock-control>`_
            for more details.

        cache_control: Control the behavior of the GPU caches during profiling.
            Allowed values:

            - ``"all"``: Flush all GPU caches before each kernel replay
              iteration for more reproducible metric results.
            - ``"none"``: Do not flush GPU caches. Metric values can depend on
              prior GPU work and vary between replay iterations.

            Default: ``"all"``

            Refer to the `NVIDIA Nsight Compute documentation on Cache Control
            <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control>`_
            for more details.

        replay_mode: Mechanism used for replaying GPU work to collect the
            selected metrics. Allowed values:

            - ``"kernel"``: Replay individual kernel launches during execution
              of the application.
            - ``"range"``: Replay a range of kernel launches and measure the
              range as a whole.

            Default: ``"kernel"``

            Refer to the `NVIDIA Nsight Compute documentation on Replay
            <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay>`_
            for more details.

    Raises:
        ValueError: An option has an unsupported value. Python ``None`` is not
            accepted; omit an option to use its default.
    """

    clock_control: Literal["none", "base"] = "none"
    cache_control: Literal["all", "none"] = "all"
    replay_mode: Literal["kernel", "range"] = "kernel"

    def __post_init__(self) -> None:
        _validate_options(
            clock_control=self.clock_control,
            cache_control=self.cache_control,
            replay_mode=self.replay_mode,
        )
