# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create backend lifecycle objects through a common profiling interface.

The factory maps the active tool to its options type and lifecycle
implementation, keeping backend selection out of the profiling context.
"""

from collections.abc import Callable

from nsight.tools_manager import Tool

from ._contracts import KernelProfilingLifecycle
from ._settings import KernelProfileSettings
from .options import NCUOptions, ToolOptions


def _create_ncu(settings: KernelProfileSettings) -> KernelProfilingLifecycle:
    from ._ncu_lifecycle import NCULifecycle

    return NCULifecycle(settings)


# Keep adapter imports lazy. An options object configures the active tool.
_BACKENDS: dict[
    Tool,
    tuple[
        type[ToolOptions], Callable[[KernelProfileSettings], KernelProfilingLifecycle]
    ],
] = {Tool.NCU: (NCUOptions, _create_ncu)}


def create_lifecycle(settings: KernelProfileSettings) -> KernelProfilingLifecycle:
    """Return a lifecycle for the active tool, or NCU if no tool is active.

    Validate the supplied options against the selected backend and construct
    an object implementing ``KernelProfilingLifecycle``. The caller starts
    collection by entering that object; this function does not activate or
    switch tools, or start profiling.

    Args:
        settings: Shared collection settings and tool-specific options.

    Returns:
        A backend lifecycle ready for the caller to enter and exit.

    Raises:
        TypeError: The supplied options type is unsupported or incompatible
            with the active tool.
        NotImplementedError: No profiling backend supports the active tool.
    """
    from nsight import tools_manager

    tool = tools_manager.get_active_tool() or Tool.NCU
    backend = _BACKENDS.get(tool)
    options = settings.tool_options
    if options is not None:
        supported_option_types = tuple(
            option_type for option_type, _ in _BACKENDS.values()
        )
        if not isinstance(options, supported_option_types):
            raise TypeError(
                f"Unsupported profiling options type: {type(options).__name__}"
            )

        expected_type = backend[0] if backend is not None else None
        if expected_type is None or not isinstance(options, expected_type):
            raise TypeError(
                f"{type(options).__name__} cannot configure the active {tool.value} tool"
            )

    if backend is None:
        raise NotImplementedError(
            f"nsight.profile.kernel does not support the active {tool.value} tool."
        )

    _, build_lifecycle = backend
    return build_lifecycle(settings)
