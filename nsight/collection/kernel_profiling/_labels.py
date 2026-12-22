# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Label validation and comparison for profiling steps and selections."""

import math
from collections.abc import Mapping
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any


def snapshot_labels(labels: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the labels and return a read-only copy."""
    if not isinstance(labels, Mapping):
        raise TypeError("labels must be a mapping")
    values = dict(labels)
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid label name: {key!r}")
        if value is not None and not isinstance(value, (str, Real)):
            raise TypeError(f"Label {key!r} must be a scalar label")
        if (
            isinstance(value, Real)
            and not isinstance(value, Integral)
            and not math.isfinite(value)
        ):
            raise ValueError(f"Label {key!r} must be finite")
    return MappingProxyType(values)


def label_key(value: Any) -> tuple[bool, Any]:
    """Return a comparison key that distinguishes booleans from numbers."""
    return isinstance(value, bool), value
