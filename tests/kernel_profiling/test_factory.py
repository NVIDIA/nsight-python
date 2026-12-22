# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend selection must respect the active tool without starting collection."""

from unittest.mock import MagicMock

import pytest

from nsight import NCUOptions, Tool, ToolOptions, VerbosityLevel, tools_manager
from nsight.collection import ncu
from nsight.collection.kernel_profiling import _factory
from nsight.collection.kernel_profiling._ncu_lifecycle import NCULifecycle
from nsight.collection.kernel_profiling._settings import KernelProfileSettings


@pytest.fixture  # type: ignore[untyped-decorator]
def forbid_collection(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    forbidden = MagicMock(side_effect=AssertionError("Factory started collection"))
    monkeypatch.setattr(tools_manager, "activate", forbidden)
    monkeypatch.setattr(ncu, "begin_profiling", forbidden)
    monkeypatch.setattr(ncu, "launch_ncu", forbidden)
    return forbidden


def settings_for(options: ToolOptions | None) -> KernelProfileSettings:
    return KernelProfileSettings(
        metrics=None,
        annotations_only=False,
        ignore_kernel_list=(),
        verbosity=VerbosityLevel.SILENT,
        output_prefix=None,
        tool_options=options,
    )


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("active_tool", "options"), [(None, None), (Tool.NCU, NCUOptions())]
)
def test_factory_selects_ncu_without_starting_collection(
    monkeypatch: pytest.MonkeyPatch,
    forbid_collection: MagicMock,
    active_tool: Tool | None,
    options: ToolOptions | None,
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", active_tool)
    settings = settings_for(options)

    lifecycle = _factory.create_lifecycle(settings)

    assert isinstance(lifecycle, NCULifecycle)
    assert lifecycle._settings is settings
    assert tools_manager.get_active_tool() is active_tool
    forbid_collection.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("active_tool", "options", "error_type", "message"),
    [
        (Tool.CUPTI, None, NotImplementedError, "active cupti"),
        (Tool.COMPUTE_SANITIZER, None, NotImplementedError, "active compute_sanitizer"),
        (Tool.CUPTI, NCUOptions(), TypeError, "cannot configure the active cupti"),
        (Tool.NCU, ToolOptions(), TypeError, "Unsupported profiling options type"),
    ],
)
def test_factory_rejects_unsupported_tools_and_options(
    monkeypatch: pytest.MonkeyPatch,
    forbid_collection: MagicMock,
    active_tool: Tool,
    options: ToolOptions | None,
    error_type: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr(tools_manager, "_active_tool", active_tool)

    with pytest.raises(error_type, match=message):
        _factory.create_lifecycle(settings_for(options))

    assert tools_manager.get_active_tool() is active_tool
    forbid_collection.assert_not_called()
