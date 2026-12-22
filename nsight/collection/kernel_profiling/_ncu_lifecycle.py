# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCU collection lifecycle and NVTX step boundaries."""

import os
import threading
import uuid
import warnings
from typing import Any, Literal, cast

import nvtx

from nsight import exceptions, utils
from nsight.collection import ncu

from ._contracts import ProfileStep
from ._ncu_results import NCUResultsReader
from ._settings import KernelProfileSettings
from .options import NCUOptions


class NCULifecycle:
    """Manage NCU collection, profiling steps, and access to the report."""

    def __init__(self, settings: KernelProfileSettings) -> None:
        self._options = (
            NCUOptions()
            if settings.tool_options is None
            else cast(NCUOptions, settings.tool_options)
        )
        self._settings = settings
        self._domain = (
            utils.NVTX_STEP_DOMAIN if settings.annotations_only else utils.NVTX_DOMAIN
        )
        # A matching outer capture would combine all steps into one replay range.
        self._suspend_capture = (
            self._options.replay_mode == "range" and not settings.annotations_only
        )
        self._range_id: Any = None
        self._capture_range_id: Any = None
        self._entry_lock = threading.Lock()
        self._session: ncu.NCUSession | None = None

    def __enter__(self) -> "NCULifecycle":
        if not self._entry_lock.acquire(blocking=False):
            raise RuntimeError("This profiling lifecycle is already active")
        try:
            token = uuid.uuid4().hex
            prefix = utils._prepare_output_prefix(self._settings.output_prefix)
            session = ncu.NCUSession(
                report_path=f"{prefix}ncu-output-profile-{token}.ncu-rep",
                metrics=(
                    self._settings.metrics
                    if self._settings.metrics is not None
                    else ("gpu__time_duration.sum",)
                ),
                cache_control=self._options.cache_control,
                clock_control=self._options.clock_control,
                replay_mode=self._options.replay_mode,
                verbosity=self._settings.verbosity,
            )
            session.__enter__()
            self._session = session
        except BaseException:
            self._entry_lock.release()
            raise
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        if not self._entry_lock.locked() or self._session is None:
            raise RuntimeError("This profiling lifecycle is not active")
        try:
            return self._session.__exit__(exc_type, exc_value, traceback)
        finally:
            self._entry_lock.release()

    def open_capture(self) -> str:
        """Open the marker used to identify work outside explicit steps.

        With ``annotations_only=True``, this marker does not enable collection.
        """
        assert self._session is not None
        marker = "__nspy_capture"
        self._capture_range_id = nvtx.start_range(marker, domain=self._domain)
        return marker

    def close_capture(self) -> None:
        if self._capture_range_id is not None:
            range_id, self._capture_range_id = self._capture_range_id, None
            nvtx.end_range(range_id)

    def open_step(self, index: int) -> str:
        assert self._session is not None
        if self._suspend_capture:
            self.close_capture()
        marker = f"__nspy_step_{index}"
        self._range_id = nvtx.start_range(marker, domain=self._domain)
        return marker

    def close_step(self) -> None:
        if self._range_id is not None:
            range_id, self._range_id = self._range_id, None
            nvtx.end_range(range_id)
            if self._suspend_capture:
                self.open_capture()

    def create_reader(
        self, steps: tuple[ProfileStep, ...], capture: ProfileStep
    ) -> NCUResultsReader:
        """Create a reader for the completed NCU capture.

        A confirmed empty capture produces a warning and an empty reader.
        """
        assert self._session is not None
        session = self._session
        path: str | None = session.report_path
        if not os.path.exists(session.report_path) and os.path.isfile(session.log_path):
            logs = utils.NCULogParser().parse_logs(session.log_path)
            if logs["ERROR"]:
                context = exceptions.NCUErrorContext(
                    errors=logs["ERROR"],
                    log_file_path=session.log_path,
                    metrics=session.metrics,
                )
                raise exceptions.ProfilerException(
                    utils.format_ncu_error_message(context)
                )
            if "No kernels were profiled." in logs["WARNING"]:
                path = None

        reader = NCUResultsReader(
            path,
            steps,
            capture,
            metrics=session.metrics,
            step_domain=self._domain,
            whole_step_replay=self._suspend_capture,
            ignore_kernel_list=self._settings.ignore_kernel_list,
        )
        if reader.empty_capture:
            warnings.warn(
                "No kernels were profiled. Profiling results are empty.",
                RuntimeWarning,
                stacklevel=3,
            )
        else:
            session.print_summary()
        return reader
