# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-controlled collection using the active profiling tool."""

import threading
import warnings
from collections.abc import Mapping, Sequence
from contextlib import suppress
from types import MappingProxyType
from typing import Any, Literal

from nsight import _session, annotation, utils
from nsight.collection.kernel_profiling import _factory
from nsight.collection.kernel_profiling._contracts import (
    KernelProfilingLifecycle,
    ProfileStep,
)
from nsight.collection.kernel_profiling._labels import snapshot_labels
from nsight.collection.kernel_profiling._settings import KernelProfileSettings
from nsight.collection.kernel_profiling.options import ToolOptions
from nsight.results import KernelProfileResults
from nsight.utils import VerbosityLevel


class kernel:
    """Collect GPU measurements for work inside a profiling context.

    Import ``nsight`` before initializing CUDA. The profiler saves the supplied
    settings at construction. Collection starts when you enter the context and
    stops when you leave it. Read ``prof.results`` after a successful exit.

    You can reuse a profiler for successive captures. Enter and exit each
    context on the same thread. Collections cannot overlap, including those
    started by ``@nsight.analyze.kernel``.

    Note:
        The ``annotations_only`` setting applies both inside and outside steps.
        Use ``with prof.step(...)`` to label the enclosed work. Annotation names
        must be unique per thread within a step and may be reused in later
        steps. Nested annotations are unsupported. Join workload threads before
        each step boundary and before exiting the context. At INFO or DEBUG
        verbosity, Nsight Python prints the report and log paths after loading
        a nonempty report.

    Args:
        metrics: The metrics to collect. ``None`` selects the active tool's
            defaults (``["gpu__time_duration.sum"]``, kernel runtimes in
            nanoseconds, for NCU). Use ``ncu --query-metrics`` to list available
            NCU metrics. Surrounding whitespace is removed from each name;
            order and duplicates are preserved. NCU checks metric support
            during collection.
        annotations_only: If ``True``, collect only launches inside regions marked
            with ``nsight.annotate`` as a context manager or decorator. The default
            (``False``) collects all launches in the profiling context.
        ignore_kernel_list: Kernel names to exclude from profiling results.
            Individual kernels cannot be excluded in range replay.
            Default: ``None``.
        verbosity: Output verbosity. Default: ``VerbosityLevel.INFO``.

            - ``SILENT``: Suppress Nsight Python status messages.
            - ``INFO``: Show the profiling banner, completion message and paths.
            - ``DEBUG``: Also show the NCU command and enable NCU verbose output.

        output_prefix: Prefix for generated profiler files. For example,
            ``"/tmp/run_"`` produces
            ``/tmp/run_ncu-output-profile-<token>.ncu-rep`` and a matching log.
            A fresh token identifies each capture, including sequential reuse.
            Default: ``None``, creating a new ``nspy_`` temporary directory.
        tool_options: Options matching the active tool, currently
            ``nsight.NCUOptions``. Options never activate or switch tools.
            Default: ``None``, using the tool's defaults. NCU is selected when
            no tool is active.

    Raises:
        TypeError: ``annotations_only`` is not a boolean, or tool options have
            an invalid type or are incompatible with the selected backend.
        RuntimeError: Collections overlap, entry occurs inside an annotation, or
            exit occurs without an active context or from another thread.
        ProfilerException: Collection fails or the report cannot be loaded.
        NotImplementedError: The active tool has no kernel-profiling backend.
    """

    def __init__(
        self,
        *,
        metrics: Sequence[str] | None = None,
        annotations_only: bool = False,
        ignore_kernel_list: Sequence[str] | None = None,
        verbosity: VerbosityLevel = VerbosityLevel.INFO,
        output_prefix: str | None = None,
        tool_options: ToolOptions | None = None,
    ) -> None:
        if metrics is not None:
            metrics = utils._normalize_metric_names(metrics)
        if tool_options is not None and not isinstance(tool_options, ToolOptions):
            raise TypeError("tool_options must be ToolOptions or None")

        if not isinstance(annotations_only, bool):
            raise TypeError("annotations_only must be a boolean")

        self._settings = KernelProfileSettings(
            metrics=tuple(metrics) if metrics is not None else None,
            annotations_only=annotations_only,
            ignore_kernel_list=tuple(ignore_kernel_list or ()),
            verbosity=verbosity,
            output_prefix=output_prefix,
            tool_options=tool_options,
        )
        self._lifecycle: KernelProfilingLifecycle | None = None
        self._collection: _session.Session | None = None
        self._owner: int | None = None
        self._capture_marker: str | None = None
        self._unscoped_annotations: set[str] = set()
        self._steps: list[ProfileStep] = []
        self._active_step: _StepContext | None = None
        self._pending_steps = 0
        self._boundary_error: BaseException | None = None
        self._results: KernelProfileResults | None = None

    @property
    def results(self) -> KernelProfileResults:
        """Return the results of the latest capture.

        Raises:
            RuntimeError: The capture has not started, is still active, or failed.
        """
        if self._results is None:
            raise RuntimeError(
                "Results are available only after successful profiling context exit"
            )
        return self._results

    def __enter__(self) -> "kernel":
        collection = _session.acquire_collection()
        self._results = None
        try:
            if annotation._is_in_annotation():
                raise RuntimeError(
                    "Cannot start a profiling context inside an annotation"
                )
            lifecycle = _factory.create_lifecycle(self._settings)
            annotation.clear_active_annotations()
            if self._settings.verbosity >= VerbosityLevel.INFO:
                utils.print_header("Profiling")
            lifecycle.__enter__()
            try:
                marker = lifecycle.open_capture()
            except BaseException as error:
                lifecycle.__exit__(type(error), error, error.__traceback__)
                raise
        except BaseException:
            _session.release_collection(collection)
            raise
        self._lifecycle = lifecycle
        self._collection = collection
        self._owner = threading.get_ident()
        self._capture_marker = marker
        self._steps = []
        self._unscoped_annotations = set()
        self._active_step = None
        self._pending_steps = 0
        self._boundary_error = None
        return self

    def _check_active(self) -> None:
        if self._lifecycle is None:
            raise RuntimeError("This operation requires an active profiling context")
        if self._owner != threading.get_ident():
            raise RuntimeError(
                "The profiling context must be used from its entering thread"
            )

    def step(self, *, labels: Mapping[str, Any] | None = None) -> "_StepContext":
        """Create a scope for use as ``with prof.step(labels=...):``.

        Each step can have different labels or none at all. Only work inside
        the scope receives its labels. Use ``as step`` and ``step.label({...})``
        to add or update labels before leaving the scope. A successful capture
        warns once if any step scopes were left unused.
        """
        self._check_active()
        values = snapshot_labels(labels if labels is not None else {})
        self._pending_steps += 1
        return _StepContext(self, values)

    def _enter_step(self, context: "_StepContext") -> None:
        self._check_active()
        if self._boundary_error is not None:
            raise RuntimeError(
                "Profiling cannot continue after a step boundary failure"
            ) from self._boundary_error
        if context._used or context._collection is not self._collection:
            raise RuntimeError(
                "A step context is single-use within its original capture"
            )
        # A rejected entry already reports its own error and may be retried.
        if not context._entry_attempted:
            context._entry_attempted = True
            self._pending_steps -= 1
        if self._active_step is not None:
            raise RuntimeError("Nested profiling steps are not supported")
        if annotation._is_in_annotation():
            raise RuntimeError("Enter a step after leaving all nsight.annotate regions")
        assert self._lifecycle is not None and self._collection is not None
        self._unscoped_annotations.update(_session.finish_step(self._collection))
        context._used = True
        try:
            context._marker = self._lifecycle.open_step(len(self._steps))
        except BaseException as error:
            self._boundary_error = error
            raise
        self._active_step = context

    def _finish_step(self, context: "_StepContext") -> ProfileStep:
        """Close the scope and snapshot its labels and annotation names."""
        assert self._lifecycle is not None and self._collection is not None
        assert context._marker is not None
        marker, context._marker = context._marker, None
        try:
            self._lifecycle.close_step()
        finally:
            self._active_step = None
        step = ProfileStep(
            index=len(self._steps),
            range_name=marker,
            labels=MappingProxyType(dict(context._labels)),
            annotations=_session.finish_step(self._collection),
        )
        self._steps.append(step)
        return step

    def _exit_step(self, context: "_StepContext") -> None:
        self._check_active()
        if self._active_step is not context:
            raise RuntimeError("This step context is not active")
        if annotation._is_in_annotation():
            raise RuntimeError("Exit a step after leaving all nsight.annotate regions")
        try:
            self._finish_step(context)
        except BaseException as error:
            self._boundary_error = error
            raise

    def _close_capture(self) -> tuple[ProfileStep | None, BaseException | None]:
        """Close open ranges and return the capture metadata and first boundary error."""
        assert self._lifecycle is not None and self._collection is not None
        capture = None
        error = self._boundary_error
        if self._active_step is not None:
            error = error or RuntimeError(
                "A step is still active; use 'with prof.step(...):'"
            )
            try:
                self._finish_step(self._active_step)
            except BaseException as cleanup_error:
                error = error or cleanup_error
        try:
            self._lifecycle.close_capture()
            assert self._capture_marker is not None
            self._unscoped_annotations.update(_session.finish_step(self._collection))
            capture = ProfileStep(
                index=len(self._steps),
                range_name=self._capture_marker,
                labels=MappingProxyType({}),
                annotations=frozenset(self._unscoped_annotations),
                is_explicit=False,
            )
        except BaseException as cleanup_error:
            error = error or cleanup_error
        finally:
            self._capture_marker = None
        return capture, error

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        self._check_active()
        assert self._lifecycle is not None and self._collection is not None
        lifecycle, collection = self._lifecycle, self._collection
        capture, error = self._close_capture()
        self._lifecycle = None
        self._collection = None
        self._owner = None
        self._active_step = None
        stop_args = (exc_type, exc_value, traceback)
        if exc_type is None and error is not None:
            stop_args = (type(error), error, error.__traceback__)
        try:
            lifecycle.__exit__(*stop_args)
            if exc_type is not None:
                if error is not None and error is not exc_value:
                    # Preserve the workload exception even with -W error.
                    with suppress(RuntimeWarning):
                        warnings.warn(
                            f"Profiling step cleanup also failed: {error}",
                            category=RuntimeWarning,
                            stacklevel=2,
                        )
                return False
            if error is not None:
                raise error
            assert capture is not None
            reader = lifecycle.create_reader(tuple(self._steps), capture)
            if self._pending_steps:
                warnings.warn(
                    "A prof.step() scope was created but never entered. "
                    "Use 'with prof.step(...):' to label the enclosed work.",
                    category=RuntimeWarning,
                    stacklevel=2,
                )
            self._results = KernelProfileResults(reader)
        finally:
            try:
                annotation.clear_active_annotations()
            finally:
                _session.release_collection(collection)
        return False


class _StepContext:
    """Label work enclosed by a single step context."""

    def __init__(
        self,
        owner: kernel,
        labels: Mapping[str, Any],
    ) -> None:
        self._owner = owner
        self._labels = labels
        self._collection = owner._collection
        self._entry_attempted = False
        self._used = False
        self._marker: str | None = None

    def __enter__(self) -> "_StepContext":
        self._owner._enter_step(self)
        return self

    def label(self, labels: Mapping[str, Any]) -> None:
        """Add labels to the active step and update values for existing keys."""
        self._owner._check_active()
        if self._owner._active_step is not self:
            raise RuntimeError(
                "Labels can only be updated inside the active step scope"
            )
        values = dict(self._labels)
        values.update(snapshot_labels(labels))
        self._labels = MappingProxyType(values)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        try:
            self._owner._exit_step(self)
        except BaseException:
            if exc_type is None or self._owner._boundary_error is None:
                raise
        return False
