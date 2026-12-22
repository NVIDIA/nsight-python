# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public NCU option defaults, supported values, and validation."""

from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import patch

import pytest

from nsight import NCUOptions, ToolOptions, VerbosityLevel, analyze
from nsight.collection import ncu


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("options", "expected"),
    [
        (NCUOptions(), ("none", "all", "kernel")),
        (
            NCUOptions(clock_control="base", cache_control="none", replay_mode="range"),
            ("base", "none", "range"),
        ),
    ],
)
def test_options_are_public_and_immutable(
    options: NCUOptions, expected: tuple[str, str, str]
) -> None:
    assert isinstance(options, ToolOptions)
    assert (
        options.clock_control,
        options.cache_control,
        options.replay_mode,
    ) == expected
    with pytest.raises(FrozenInstanceError):
        setattr(options, "cache_control", "none")


@pytest.mark.parametrize("name", ["clock_control", "cache_control", "replay_mode"])  # type: ignore[untyped-decorator]
@pytest.mark.parametrize("value", ["unsupported", None])  # type: ignore[untyped-decorator]
def test_invalid_options_identify_the_parameter(name: str, value: object) -> None:
    # Exercise runtime validation for inputs that static typing would reject.
    arguments: dict[str, Any] = {name: value}
    with pytest.raises(ValueError, match=name) as decorator_error:
        analyze.kernel(**arguments)
    with pytest.raises(ValueError, match=name) as options_error:
        NCUOptions(**arguments)
    with pytest.raises(ValueError, match=name) as collector_error:
        ncu.NCUCollector(**arguments)

    controls: dict[str, Any] = {
        "clock_control": "none",
        "cache_control": "all",
        "replay_mode": "kernel",
        **arguments,
    }
    with patch("nsight.collection.ncu.subprocess.Popen") as process:
        with pytest.raises(ValueError, match=name) as launch_error:
            ncu.launch_ncu(
                report_path="report.ncu-rep",
                metrics=["gpu__time_duration.sum"],
                verbosity=VerbosityLevel.SILENT,
                **controls,
            )
        process.assert_not_called()

    assert str(options_error.value) == str(decorator_error.value)
    assert str(collector_error.value) == str(decorator_error.value)
    assert str(launch_error.value) == str(decorator_error.value)
