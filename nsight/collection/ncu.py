# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Collection utilities for profiling Nsight Python runs using NVIDIA Nsight Compute (ncu).

This module contains logic for launching NVIDIA Nsight Compute with appropriate settings.
NCU is instructed to profile specific code sections marked by NVTX ranges - the
Nsight Python annotations.
"""

import ctypes
import importlib.metadata
import os
import re
import shutil
import subprocess
import warnings
from collections.abc import Callable, Collection, Iterable, Sequence
from enum import IntEnum
from typing import Any, Literal

import pandas as pd

from nsight import _session, exceptions, extraction, info_collector, utils
from nsight.collection import core
from nsight.collection.kernel_profiling.options import _validate_options
from nsight.exceptions import NCUErrorContext
from nsight.utils import VerbosityLevel

BEGIN_SYMBOL = "nvInjBeginProfiling"
STOP_SYMBOL = "nvInjEndProfiling"
MIN_NCU_VERSION = (2026, 2, 1, 0)

injection_load_error: (
    exceptions.ProfilerException | exceptions.NCUNotAvailableError | None
) = None

begin_profiling_symbol: Callable[..., Any] | None = None
end_profiling_symbol: Callable[..., Any] | None = None


# Parameter structs matching nvComputeInj.h
class ProfilingParams(ctypes.Structure):
    _fields_ = [
        ("structSize", ctypes.c_size_t),
        ("pPriv", ctypes.c_void_p),
    ]


PROFILING_PARAMS = ProfilingParams(
    structSize=ctypes.sizeof(ProfilingParams),
    pPriv=None,
)


class NvInjResult(IntEnum):
    NV_INJ_SUCCESS = 0
    NV_INJ_ERROR_UNKNOWN = 1
    NV_INJ_ERROR_INVALID_PARAMS = 2
    NV_INJ_ERROR_NOT_INITIALIZED = 3


def get_ncu_version(ncu_path: str) -> tuple[int, ...] | None:
    """Query the version of the installed ncu.

    Returns:
        The four numeric components of the installed ncu version, or ``None`` if
        it could not be determined.
    """
    try:
        result = subprocess.run(
            [ncu_path, "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        return None

    # Matches e.g. "Version 2026.2.1.0" and captures the four numeric components
    match = re.search(r"Version\s+(\d+)\.(\d+)\.(\d+)\.(\d+)", result.stdout)
    if match is None:
        return None
    return tuple(int(x) for x in match.groups())


def check_ncu_version(ncu_version: tuple[int, ...]) -> None:
    """Raise ProfilerException if ncu_version is older than MIN_NCU_VERSION."""
    if ncu_version < MIN_NCU_VERSION:
        min_str = ".".join(str(x) for x in MIN_NCU_VERSION)
        got_str = ".".join(str(x) for x in ncu_version)
        raise exceptions.ProfilerException(
            f"NVIDIA Nsight Compute {min_str} or later is required, "
            f"but found {got_str}. "
            f"Please upgrade NVIDIA Nsight Compute."
        )


def get_ncu_report_version() -> tuple[int, ...] | None:
    """Return the major and minor version of the installed ncu-report.

    Returns:
        The ``(major, minor)`` version, or ``None`` if it could not be determined:
        ncu-report has no package metadata (e.g. it is the ``ncu_report`` module
        shipped with NVIDIA Nsight Compute, added to ``PYTHONPATH``), or its
        version string could not be parsed.
    """
    try:
        report_version = importlib.metadata.version("ncu-report")
    except importlib.metadata.PackageNotFoundError:
        return None

    match = re.match(r"(\d+)\.(\d+)", report_version)
    if match is None:
        return None
    return tuple(int(x) for x in match.groups())


def check_ncu_report_version(
    ncu_version: tuple[int, ...], report_version: tuple[int, ...]
) -> None:
    """Warn if ncu-report is older than the installed ncu.

    Only the major and minor components are compared. An older ncu-report reads
    reports written by a newer NVIDIA Nsight Compute on a best-effort basis.
    """
    if report_version[:2] < ncu_version[:2]:
        report_str = ".".join(str(x) for x in report_version)
        ncu_str = ".".join(str(x) for x in ncu_version)
        warnings.warn(
            f"The installed ncu-report {report_str} is older than NVIDIA Nsight "
            f"Compute {ncu_str}, so reading the profiling results is best effort. "
            f"ncu-report>={ncu_version[0]}.{ncu_version[1]} is recommended.",
            category=RuntimeWarning,
            stacklevel=3,
        )


def format_injection_error_message(code: int, action: str) -> str:
    try:
        name = NvInjResult(code).name
    except ValueError:
        name = "<unknown>"

    return f"Failed to {action} profiling via Nsight Compute injection: {name} (code={code})."


def get_injection_library_path(ncu_path: str) -> str:
    result = subprocess.run(
        [ncu_path, "--list-injection-path-64"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = result.stdout.splitlines()
    if not lines:
        raise exceptions.ProfilerException("Failed to query the NCU injection library")
    path = lines[0].strip()
    if not path or not os.path.isdir(path):
        raise exceptions.ProfilerException(
            f"Failed to find the NCU injection library at {path}"
        )
    return path


def load_library(path: str) -> ctypes.CDLL:
    """Load the injection shared library."""
    if os.name not in ("posix", "nt"):
        raise exceptions.ProfilerException(f"Unsupported operating system: {os.name}")
    try:
        return ctypes.CDLL(path)
    except OSError as exc:
        raise exceptions.ProfilerException(
            f"Failed to load the NCU injection library at {path}"
        ) from exc


def init_injection() -> None:
    """Load the injection library callables, raising if that is not possible.

    Raises:
        exceptions.NCUNotAvailableError: If the ``ncu`` CLI is not on ``$PATH``.
        exceptions.ProfilerException: If the injection library is too old, or
            cannot be found or loaded.
    """
    global begin_profiling_symbol
    global end_profiling_symbol

    try:
        ncu_path = shutil.which("ncu")
        if ncu_path is None:
            raise exceptions.NCUNotAvailableError(
                "Nsight Compute CLI (ncu) is not available on this system. Profiling will not be performed.\n"
                "Please install Nsight Compute CLI."
            )

        ncu_version = get_ncu_version(ncu_path)
        if ncu_version is None:
            warnings.warn(
                "Could not determine the NVIDIA Nsight Compute version.",
                category=RuntimeWarning,
                stacklevel=2,
            )
        else:
            check_ncu_version(ncu_version)
            report_version = get_ncu_report_version()
            if report_version is None:
                warnings.warn(
                    "Could not determine the ncu-report version.",
                    category=RuntimeWarning,
                    stacklevel=2,
                )
            else:
                check_ncu_report_version(ncu_version, report_version)

        inj_dir = get_injection_library_path(ncu_path)

        if os.name == "posix":
            inj_lib_path = os.path.join(inj_dir, "libcuda-injection.so")
        elif os.name == "nt":
            inj_lib_path = os.path.join(inj_dir, "cuda-injection.dll")
        else:
            raise exceptions.ProfilerException(
                f"Unsupported operating system: {os.name}"
            )

        if not os.path.isfile(inj_lib_path):
            raise exceptions.ProfilerException("Failed to find NCU injection library")

        os.environ["NVTX_INJECTION64_PATH"] = inj_lib_path
        os.environ["NV_COMPUTE_PROFILER_PERFWORKS_DIR"] = inj_dir
        os.environ["NV_COMPUTE_PROFILER_IN_PROCESS"] = "1"

        lib = load_library(inj_lib_path)

        begin_profiling_symbol = getattr(lib, BEGIN_SYMBOL, None)
        end_profiling_symbol = getattr(lib, STOP_SYMBOL, None)
        if begin_profiling_symbol is None or end_profiling_symbol is None:
            raise exceptions.ProfilerException(
                "Failed to find symbols in the NCU injection library: "
                f"need {BEGIN_SYMBOL!r} and {STOP_SYMBOL!r}"
            )

    except (exceptions.ProfilerException, exceptions.NCUNotAvailableError):
        raise

    except Exception as exc:
        raise exceptions.ProfilerException(
            "Failed to load NCU injection library"
        ) from exc


def launch_ncu(
    report_path: str,
    metrics: Sequence[str],
    cache_control: Literal["none", "all"],
    clock_control: Literal["none", "base"],
    replay_mode: Literal["kernel", "range"],
    verbosity: VerbosityLevel,
) -> tuple[subprocess.Popen[Any], str, str]:
    """
    Launch NVIDIA Nsight Compute to profile the current script with specified options.

    Args:
        report_path: Path to write report file to.
        metrics: Specific metrics to collect.
        cache_control: Select cache control option
        clock_control: Select clock control option
        replay_mode: Select replay mode option
        verbosity: Controls output verbosity. ``SILENT`` disables NCU logs
            (``--quiet``), which reduces detail in ``ProfilerException`` on failure.
            ``DEBUG`` prints the NCU command and enables ``--verbose`` NCU output.

    Raises:
        ValueError: If invalid values are provided for cache_control, clock_control, or replay_mode.

    Note:
        The attach command uses the ``ncu`` name on ``$PATH`` (no resolved full path).
        Whether NCU is usable is determined in :func:`init_injection` when the tool
        is activated; ``NCUCollector.collect`` raises if the CLI was not found.

    Returns:
        path to the NVIDIA Nsight Compute log file
        Produces NVIDIA Nsight Compute report file with profiling data.
    """
    assert report_path.endswith(".ncu-rep")

    _validate_options(
        clock_control=clock_control,
        cache_control=cache_control,
        replay_mode=replay_mode,
    )

    log_path = os.path.splitext(report_path)[0] + ".log"

    # Resolve the full path to the executable. On Windows, CreateProcess does
    # not reliably resolve a bare "ncu" against PATH (it needs "ncu.exe"), so we
    # resolve it explicitly here. Falls back to the bare name if not found.
    ncu_exe = shutil.which("ncu") or "ncu"

    # Ensures ncu attaches to the correct process when multiple attachable processes exist
    target_pid = os.getpid()

    ncu_cmd = [
        ncu_exe,
        "--mode",
        "attach",
        "--process-id",
        str(target_pid),
        "--nvtx-include",
        f"regex:{utils.NVTX_DOMAIN}@.+",
        "--log-file",
        log_path,
        "--cache-control",
        cache_control,
        "--clock-control",
        clock_control,
        "--replay-mode",
        replay_mode,
        *(["--verbose"] if verbosity >= VerbosityLevel.DEBUG else []),
        "--metrics",
        ",".join(metrics),
        "-f",
        "-o",
        report_path,
    ]

    if verbosity >= VerbosityLevel.DEBUG:
        print(f"[NSIGHT-PYTHON] NCU command: {' '.join(ncu_cmd)}")

    # Start ncu in the background so this process can run the profile session
    ncu_process = subprocess.Popen(ncu_cmd)
    return ncu_process, report_path, log_path


def begin_profiling() -> None:
    assert begin_profiling_symbol is not None
    rc = int(begin_profiling_symbol(ctypes.byref(PROFILING_PARAMS)))
    if rc != int(NvInjResult.NV_INJ_SUCCESS):
        raise exceptions.ProfilerException(format_injection_error_message(rc, "begin"))


def end_profiling() -> None:
    assert end_profiling_symbol is not None
    rc = int(end_profiling_symbol(ctypes.byref(PROFILING_PARAMS)))
    if rc != int(NvInjResult.NV_INJ_SUCCESS):
        raise exceptions.ProfilerException(format_injection_error_message(rc, "end"))


def _ensure_ncu_active() -> None:
    """Load NCU before configuration generators can initialize CUDA."""
    # Deferred import: nsight.tools_manager imports this module, so it
    # cannot be imported at module level here.
    from nsight.tools_manager import Tool, activate, get_active_tool

    # Only set when the default NSPY_NCU_INIT_AT_IMPORT=1 activation failed
    # during `import nsight`, which records the error rather than raising so
    # that importing stays safe. This is where it finally surfaces.
    if injection_load_error is not None:
        raise injection_load_error

    # Nothing is active under NSPY_NCU_INIT_AT_IMPORT=0, so load the
    # injection now. Raises if the load fails.
    if get_active_tool() is None:
        activate(Tool.NCU)
    elif get_active_tool() != Tool.NCU:
        raise RuntimeError("This profiling session requires the NCU backend")


class NCUSession:
    """Start NCU in attach mode on entry and wait for it to finish on exit."""

    def __init__(
        self,
        report_path: str,
        *,
        metrics: Sequence[str],
        cache_control: Literal["none", "all"],
        clock_control: Literal["none", "base"],
        replay_mode: Literal["kernel", "range"],
        verbosity: VerbosityLevel,
    ) -> None:
        self.report_path = report_path
        self.log_path = os.path.splitext(report_path)[0] + ".log"
        self.metrics = metrics
        self.cache_control = cache_control
        self.clock_control = clock_control
        self.replay_mode = replay_mode
        self.verbosity = verbosity
        self.process: subprocess.Popen[Any] | None = None

    def __enter__(self) -> "NCUSession":
        _ensure_ncu_active()
        begin_profiling()
        try:
            # Launch NVIDIA Nsight Compute
            self.process, self.report_path, self.log_path = launch_ncu(
                self.report_path,
                self.metrics,
                self.cache_control,
                self.clock_control,
                self.replay_mode,
                self.verbosity,
            )
        except BaseException:
            # __exit__ is not called if entry fails.
            end_profiling()
            raise
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Literal[False]:
        end_profiling()
        if exc_type is not None:
            return False
        assert self.process is not None
        return_code = self.process.wait()
        if return_code != 0:
            errors = utils.NCULogParser().get_logs(self.log_path, "ERROR")
            context = NCUErrorContext(
                errors=errors,
                log_file_path=self.log_path,
                metrics=self.metrics,
            )
            raise exceptions.ProfilerException(utils.format_ncu_error_message(context))
        return False

    def print_summary(self) -> None:
        """Print the completion message and the report and log paths."""
        if self.verbosity >= VerbosityLevel.INFO:
            print("[NSIGHT-PYTHON] Profiling completed successfully !")
            print(
                f"[NSIGHT-PYTHON] Refer to {self.report_path} for the NVIDIA Nsight Compute CLI report"
            )
            print(
                f"[NSIGHT-PYTHON] Refer to {self.log_path} for the NVIDIA Nsight Compute CLI logs"
            )


class NCUCollector(core.NsightCollector):
    """
    NCU collector for Nsight Python.

    Args:
        metrics: Metrics to collect from
            NVIDIA Nsight Compute. By default we collect kernel runtimes in nanoseconds.
            A list of supported metrics can be found with ``ncu --list-metrics``.
        ignore_kernel_list: List of kernel names to ignore.
            If you call a library within a ``annotation`` context, you might not have
            precise control over which and how many kernels are being launched.
            If some of these kernels should be ignored in the Nsight Python profile, their
            their names can be blacklisted. Default: ``None``
        combine_kernel_metrics: By default, Nsight Python
            expects one kernel launch per annotation. In case an annotated region launches
            multiple kernels, instead of failing the profiling run, you can specify
            how to summarize the collected metrics into a single number. For example,
            if we profile runtime and want to sum the times of all kernels we can specify
            ``combine_kernel_metrics = lambda x, y: x + y``. The function should take
            two arguments and return a single value. Default: ``None``.
            Kernels are combined independently for each annotation execution.
            The number of kernels may vary across configurations and runs.
            An executed annotation with no remaining kernels (including after
            filtering) raises an error; skipped annotations produce no sample.
        clock_control: Select clock_control option
            control in NVIDIA Nsight Compute. If ``None``, we launch ``ncu --clock-control none ...``.
            For more details, see the NVIDIA Nsight Compute Profiling Guide:
            https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#clock-control
            Default: ``None``
        cache_control: Select cache_control option
            control in NVIDIA Nsight Compute. If ``None``, we launch ``ncu --cache-control none ...``.
            For more details, see the NVIDIA Nsight Compute Profiling Guide:
            https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control
            Default: ``all``
        replay_mode: Select replay mode option
            control in NVIDIA Nsight Compute. If ``None``, we launch ``ncu --replay-mode kernel ...``.
            For more details, see the NVIDIA Nsight Compute Profiling Guide:
            https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay
            Default: ``kernel``
    """

    def __init__(
        self,
        metrics: Sequence[str] = ["gpu__time_duration.sum"],
        ignore_kernel_list: Sequence[str] | None = None,
        combine_kernel_metrics: Callable[[float, float], float] | None = None,
        clock_control: Literal["base", "none"] = "none",
        cache_control: Literal["all", "none"] = "all",
        replay_mode: Literal["kernel", "range"] = "kernel",
    ):
        _validate_options(
            clock_control=clock_control,
            cache_control=cache_control,
            replay_mode=replay_mode,
        )

        self.metrics = metrics
        self.ignore_kernel_list = ignore_kernel_list or []
        self.combine_kernel_metrics = combine_kernel_metrics
        self.clock_control = clock_control
        self.cache_control = cache_control
        self.replay_mode = replay_mode

    @_session.capture()
    def collect(
        self,
        func: Callable[..., None],
        configs: Iterable[Sequence[Any]],
        settings: core.ProfileSettings,
    ) -> pd.DataFrame | None:
        """
        Collects profiling data using NVIDIA Nsight Compute.

        Args:
            func: The function to profile.
            configs: iterable of configurations to run the function with.
            settings: Profiling settings.

        Returns:
            Collected profiling data.

        Raises:
            exceptions.NCUNotAvailableError:
                Nsight Compute was not found on ``$PATH`` when the tool was activated
                (see :func:`init_injection`).
            exceptions.ProfilerException:
                Injection could not be loaded or NVTX injection failed around the
                profiled region; the ``ncu`` attach process exited with an error; the
                profiled function or ``configs`` are invalid (see
                :func:`nsight.collection.core.run_profile_session`); or the report
                file was missing or could not be parsed (see
                :func:`nsight.extraction.extract_df_from_report`).
            RuntimeError:
                Report extraction found no annotation executions, unknown labels, or
                several kernels in one annotation without
                ``combine_kernel_metrics`` (see :func:`nsight.extraction.extract_df_from_report`).
            TypeError, ValueError:
                From report extraction if ``settings.derive_metric`` is not a valid
                callable or its signature does not match the metrics and config tuple.
            exceptions.CoolingTimeoutError:
                If thermal throttling is enabled and the GPU does not reach the
                target headroom within ``thermal_timeout`` (see
                :class:`nsight.thermovision.ThermalController`).

        Note:
            Exceptions raised by ``func`` or by code it calls propagate to the
            caller unchanged.
        """

        # Config generators may initialize CUDA while preparing inputs.
        _ensure_ncu_active()

        # Materialize the configs
        configs_list = list(configs)

        tag = f"{func.__name__}-{func._nspy_run_id}"  # type: ignore[attr-defined]
        report_path = f"{settings.output_prefix}ncu-output-{tag}.ncu-rep"

        session = NCUSession(
            report_path=report_path,
            metrics=self.metrics,
            cache_control=self.cache_control,
            clock_control=self.clock_control,
            replay_mode=self.replay_mode,
            verbosity=settings.verbosity,
        )
        try:
            with session:
                if settings.verbosity >= VerbosityLevel.INFO:
                    utils.print_header(
                        f"Profiling {func.__name__}",
                        f"{len(configs_list)} configurations, {settings.runs} runs each",
                    )

                collected_info_per_run = core.run_profile_session(
                    func,
                    configs_list,
                    settings.runs,
                    settings.verbosity,
                    settings.thermal_mode,
                    settings.thermal_wait,
                    settings.thermal_cont,
                    settings.thermal_timeout,
                    settings.thermal_device,
                    settings.info_collectors,
                )
        finally:
            info_collector.set_annotation_collectors([], ())
            info_collector.clear_annotation_data()

        session.print_summary()

        # Numeric values collected per configuration, run, or annotation vary
        # across raw rows and are aggregated alongside profiling metrics.
        config_scope_columns = []
        annotation_scope_columns = []
        if settings.info_collectors:
            for name, _callback, scope in settings.info_collectors:
                if scope in ("config", "run"):
                    config_scope_columns.append(name)
                elif scope == "annotation":
                    annotation_scope_columns.append(name)

        df = extraction.extract_df_from_report(
            report_path,
            self.metrics,
            configs_list,  # type: ignore[arg-type]
            settings.runs,
            func,
            settings.derive_metric,
            self.ignore_kernel_list,  # type: ignore[arg-type]
            settings.verbosity,
            self.combine_kernel_metrics,
            settings.info_collectors,
            config_scope_columns,
            annotation_scope_columns,
            collected_info_per_run=collected_info_per_run,
            invocations=_session.get_invocations(),
        )

        return df
