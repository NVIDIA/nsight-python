# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
import os
import tempfile
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, Mapping, overload

import matplotlib
import matplotlib.figure
import numpy as np
from numpy.typing import NDArray

import nsight.collection as collection
import nsight.exceptions as exceptions
import nsight.visualization as visualization
from nsight.info_collector import CollectionScope, InfoCollector
from nsight.tools_manager import Tool, activate, get_active_tool
from nsight.utils import VerbosityLevel


# Overload 1: When used without parentheses: @kernel
@overload
def kernel(
    _func: Callable[..., None],
) -> Callable[..., collection.core.ProfileResults]: ...


# Overload 2: When used with parentheses: @kernel() or @kernel(args)
@overload
def kernel(
    _func: None = None,
    *,
    configs: Iterable[Any] | None = None,
    runs: int = 1,
    derive_metric: (
        Callable[
            ..., float | tuple[float, str] | Mapping[str, float | tuple[float, str]]
        ]
        | None
    ) = None,
    normalize_against: str | None = None,
    verbosity: VerbosityLevel = VerbosityLevel.INFO,
    metrics: Sequence[str] = ["gpu__time_duration.sum"],
    ignore_kernel_list: Sequence[str] | None = None,
    clock_control: Literal["base", "none"] = "none",
    cache_control: Literal["all", "none"] = "all",
    replay_mode: Literal["kernel", "range"] = "kernel",
    thermal_mode: Literal["auto", "manual", "off"] = "auto",
    thermal_wait: int | None = None,
    thermal_cont: int | None = None,
    thermal_timeout: int | None = None,
    thermal_device: int | None = None,
    combine_kernel_metrics: Callable[[float, float], float] | None = None,
    output_prefix: str | None = None,
    output_csv: bool = False,
    info_collectors: (
        Sequence[
            InfoCollector
            | tuple[str, Callable[..., Any], str | CollectionScope]
            | Callable[..., Any]
        ]
        | None
    ) = None,
) -> Callable[[Callable[..., None]], Callable[..., collection.core.ProfileResults]]: ...


# Implementation
def kernel(
    _func: Callable[..., None] | None = None,
    *,
    configs: Iterable[Any] | None = None,
    runs: int = 1,
    derive_metric: (
        Callable[
            ..., float | tuple[float, str] | Mapping[str, float | tuple[float, str]]
        ]
        | None
    ) = None,
    normalize_against: str | None = None,
    verbosity: VerbosityLevel = VerbosityLevel.INFO,
    metrics: Sequence[str] = ["gpu__time_duration.sum"],
    ignore_kernel_list: Sequence[str] | None = None,
    clock_control: Literal["base", "none"] = "none",
    cache_control: Literal["all", "none"] = "all",
    replay_mode: Literal["kernel", "range"] = "kernel",
    thermal_mode: Literal["auto", "manual", "off"] = "auto",
    thermal_wait: int | None = None,
    thermal_cont: int | None = None,
    thermal_timeout: int | None = None,
    thermal_device: int | None = None,
    combine_kernel_metrics: Callable[[float, float], float] | None = None,
    output_prefix: str | None = None,
    output_csv: bool = False,
    info_collectors: (
        Sequence[
            InfoCollector
            | tuple[str, Callable[..., Any], str | CollectionScope]
            | Callable[..., Any]
        ]
        | None
    ) = None,
) -> (
    Callable[..., collection.core.ProfileResults]
    | Callable[[Callable[..., None]], Callable[..., collection.core.ProfileResults]]
):
    """
    A decorator that collects profiling data from GPU kernels.

    Can be used with or without parentheses:
        - ``@nsight.analyze.kernel`` (no parentheses)
        - ``@nsight.analyze.kernel()`` (empty parentheses)
        - ``@nsight.analyze.kernel(configs=..., runs=10)`` (with arguments)

    The decorator returns a wrapped version of your function with the following signature::

        def wrapped_function(*args, configs=None, **kwargs) -> ProfileResults

    Where:
        - ``*args``: Original function arguments (when providing a single config)
        - ``configs``: Optional iterable of configurations. Only allowed if no configs were
          given at decoration time; providing both raises ``ProfilerException``
        - ``**kwargs``: Not supported yet. Passing keyword arguments raises
          ``ProfilerException``; pass the values positionally or via ``configs``
        - Returns ``ProfileResults`` object containing profiling data

    .. warning::
        Decorating a function changes its return value. Any value returned by the
        original function is ignored, and calling the decorated function returns a
        ``ProfileResults`` object instead. If the original function returns a
        non-``None`` value, Nsight Python emits a ``RuntimeWarning``. Keep any
        computation whose result you need in an undecorated helper and use the
        decorated function only as a profiling wrapper.

    .. note::
        Configs are passed to the decorated function as positional arguments.
        Both positional and keyword-only parameters are supported in the function
        signature. If the function has ``*args`` or ``**kwargs``, they are tolerated
        but will always be empty during profiling. Parameters with default values
        may be omitted from configs — missing values will be filled from the defaults.

    Profiling uses NVIDIA Nsight Compute by default. Activating it is automatic
    -- it happens during ``import nsight`` -- and needs no attention from you.
    For more control over when NVIDIA Nsight Compute is loaded, see the
    :doc:`/tools` page.

    ``@nsight.analyze.kernel`` supports collection of
    ``"gpu__time_duration.sum"`` via the low-overhead, experimental CUPTI
    backend. See the :doc:`/tools` page for how to enable it.

    Parameters:
        configs: An iterable of configurations to run the function with. Each configuration can be either:

            - A sequence of arguments to pass to the decorated function:

                   configs = [ [1, 2], [3, 4], ]

            - If the decorated function takes only one argument, it can be a scalar value:

                   configs = [1, 2, 3, 4]

            If configs provide fewer values than the function has parameters,
            the remaining parameters must have default values, which will be used
            automatically.

            Configs must be provided either at decoration time or when calling the
            decorated function, but not both; providing both raises ``ProfilerException``.
        runs:  Number of times each configuration should be executed. Must be >= 1.
        derive_metric:
            A function to transform the collected metrics.
            This can be used to compute derived metrics like TFLOPs that cannot
            be captured directly. The function takes the metric values and
            the arguments of the profile-decorated function and returns the new
            metrics. Return value can be either:

            - A single value (float/int): Will be added as a new metric with the function name as the metric name. For lambda functions, the metric name will be ``"<lambda>"``.
            - A tuple (value, unit): A single metric value with its unit specified. The value will be added with the function name as the metric name, and the unit will be stored in the ``Unit`` column of the dataframe. Example: ``(tflops_value, "TFLOPS")``.
            - A dictionary: Keys will be used as metric names, values can be either:
                - Scalar values (float/int): Metric values without units. ``np.nan`` will be added to the ``Unit`` column and a warning will be issued.
                - Tuples (value, unit): Metric values with units specified. The unit will be stored in the ``Unit`` column of the dataframe. Example: ``{"TFLOPS": (tflops_value, "TFLOPS"), "ArithIntensity": (intensity_value, "FLOP/byte")}``.

            The parameter order requirements for the custom function:

            - First several arguments: Must exactly match the order of metrics declared in the @kernel decorator. These arguments will receive the actual measured values of those metrics.
            - Remaining arguments: Must exactly match the signature of the decorated function. In other words, the original function's parameters are passed in order.

            **Note on units**: When units are not provided (returning scalar values instead of tuples), ``np.nan`` will be added to the ``Unit`` column in the dataframe and a warning will be issued. To avoid warnings and ensure proper unit tracking, return tuples ``(value, unit)`` for all derived metrics.

            **Note on failed runs**: ``derive_metric`` is not called for a run that failed under ``ignore_failures=True``; its derived metrics are NaN, under the metric names and units of a successful run. If no run succeeded, they are labelled with the function name and have no unit.

            See the examples for concrete use cases.
        normalize_against:
            Annotation name to normalize metrics against (computes current / baseline).
            Combine with ``derive_metric`` to compute speedup (reciprocal of normalized value).
        metrics: The metrics to collect. By default, kernel runtimes in nanoseconds
            are collected. Default: ``["gpu__time_duration.sum"]``. To see the available
            metrics on your system when using ncu, use the command: ``ncu --query-metrics``.
        ignore_kernel_list:
            List of kernel names to ignore. If you call a library within an annotated range context, you might not have precise control over which and how many kernels are being launched.
            If some of these kernels should be ignored in the profile, their names can be provided in this parameter. Default: ``None``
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
        clock_control: Control the behavior of the GPU clocks during profiling. Allowed values:

            - ``"base"``: GPC and memory clocks are locked to their respective base frequency during profiling. This has no impact on thermal throttling. Note that actual clocks might still vary, depending on the level of driver support for this feature. As an alternative, use nvidia-smi to lock the clocks externally and set this option to ``"none"``.
            - ``"none"``: No GPC or memory frequencies are changed during profiling.

            Default: ``"none"``

            Refer the `NVIDIA Nsight Compute documentation on Clock Control <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#clock-control>`_ for more details.

            Ignored when the CUPTI backend is active.
        cache_control: Control the behavior of the GPU caches during profiling. Allowed values:

            - ``"all"``: All GPU caches are flushed before each kernel replay iteration during profiling. While metric values in the execution environment of the application might be slightly different without invalidating the caches, this mode offers the most reproducible metric results across the replay passes and also across multiple runs of the target application.
            - ``"none"``: No GPU caches are flushed during profiling. This can improve performance and better replicates the application behavior if only a single kernel replay pass is necessary for metric collection. However, some metric results will vary depending on prior GPU work, and between replay iterations. This can lead to inconsistent and out-of-bounds metric values.

            Default: ``"all"``

            Ignored when the CUPTI backend is active.

        replay_mode: Mechanism used for replaying a kernel launch multiple times to collect selected metrics. Allowed values:

            - ``"kernel"``:  Replay individual kernel launches  during the execution of the application.
            - ``"range"``: Replay range of  kernel launches during the execution of the application. Ranges are defined using nsight.annotate.

            Default: ``"kernel"``

            Ignored when the CUPTI backend is active.

        thermal_mode: Controls GPU thermal management mode. Default: ``"auto"``

            Monitors GPU thermal headroom (T.Limit) and pauses profiling when GPU gets
            too hot, resuming after cooling. Prevents thermal throttling from affecting
            profiling accuracy.

            **Modes:**

            - ``"auto"``: Adaptive mode - automatically adjusts thermal_cont threshold based on GPU heating behavior.
            - ``"manual"``: Fixed mode - uses specified thermal_wait and thermal_cont thresholds without adaptation.
            - ``"off"``: Thermal control disabled - no monitoring or pausing.

        thermal_wait: Thermal headroom threshold (T.Limit in °C) that triggers cooling pause.

            When GPU thermal headroom drops to this value, profiling pauses and waits
            for the GPU to cool down. Lower values allow the GPU to run hotter before
            pausing (more aggressive, faster profiling, higher throttling risk).

            If ``None``, uses default value (10°C). Applied in both "auto" and "manual" modes.

        thermal_cont: Thermal headroom threshold (T.Limit in °C) to resume profiling after cooling.

            After a cooling pause, profiling resumes once GPU thermal headroom reaches
            this value. Higher values mean the GPU cools more before resuming (safer,
            fewer cooling cycles, but slower overall profiling time).

            If ``None``, uses default value (20°C). In "auto" mode, this value adapts based on
            workload characteristics. In "manual" mode, it remains fixed.

            **Requirement:** Must be greater than thermal_wait.

        thermal_timeout: Maximum wait time in seconds for GPU to cool down.
            Default: 180 seconds

        thermal_device: CUDA device ordinal to monitor for thermal throttling.

            If set, monitor that CUDA device. If ``None``, monitor the current
            CUDA device context. Device numbering follows CUDA runtime ordinals and
            honors ``CUDA_VISIBLE_DEVICES``.

            Default: ``None``

        verbosity: Controls the verbosity level of the output. Selecting level N
            enables output at all levels with value <= N. Default: ``VerbosityLevel.INFO``.

            - ``VerbosityLevel.SILENT``: Suppresses all output.
            - ``VerbosityLevel.INFO``: Shows a progress bar, profiling completion messages,
              and report file paths.
            - ``VerbosityLevel.DEBUG``: Adds configuration-specific logs, the full NCU CLI
              command, and enables NCU verbose output.

        output_prefix: When specified, all intermediate profiler files are created with this prefix.
            For example, if `output_prefix="/home/user/run1_"`, the profiler will generate:

            - /home/user/run1_ncu-output-<name_of_decorated_function>-<run_id>.log
            - /home/user/run1_ncu-output-<name_of_decorated_function>-<run_id>.ncu-rep
            - /home/user/run1_processed_data-<name_of_decorated_function>-<run_id>.csv
            - /home/user/run1_profiled_data-<name_of_decorated_function>-<run_id>.csv

            Where ``<run_id>`` is a counter that increments each time the decorated function is called
            within the same Python process (0, 1, 2, ...). This allows calling the same decorated function
            multiple times without overwriting previous results.

            if ``None``, the intermediate profiler files are created in a directory under <TEMP_DIR> prefixed with nspy. <TEMP_DIR> is the system's temporary directory (`$TMPDIR` or `/tmp` on Linux, `%TEMP%` on Windows).

        output_csv: Controls whether to dump raw and processed profiling data to CSV files. Default: ``False``.
            When enabled, two CSV files are generated:

            **Raw Data CSV** (``profiled_data-<function_name>-<run_id>.csv``): Contains unprocessed profiling data with one row per run per configuration. Columns include:

                - ``Annotation``: Name of the annotated region being profiled
                - ``Value``: Raw metric values collected by the profiler
                - ``Metric``: The metrics being collected (e.g., ``gpu__time_duration.sum``) and the metrics being derived
                - ``Unit``: Unit of measurement for the metric value (e.g., ``ns`` for nanoseconds)
                - ``Kernel``: Name of the GPU kernel(s) launched
                - ``GPU``: GPU device name
                - ``Host``: Host machine name
                - ``ComputeClock``: GPU compute clock frequency during profiling
                - ``MemoryClock``: GPU memory clock frequency during profiling
                - ``<param_name>``: One column for each parameter of the decorated function

            **Processed Data CSV** (``processed_data-<function_name>-<run_id>.csv``): Contains aggregated statistics across multiple runs. Columns include:

                - ``Annotation``: Name of the annotated region being profiled
                - ``<param_name>``: One column for each parameter of the decorated function
                - ``AvgValue``: Average metric values across all runs
                - ``StdDev``: Standard deviation of the metrics across runs
                - ``MinValue``: Minimum metric values observed
                - ``MaxValue``: Maximum metric values observed
                - ``NumRuns``: Number of runs used for aggregation
                - ``CI95_Lower``: Lower bound of the 95% confidence interval
                - ``CI95_Upper``: Upper bound of the 95% confidence interval
                - ``RelativeStdDevPct``: Standard deviation as a percentage of the absolute mean
                - ``StableMeasurement``: Nullable Boolean: true if ``RelativeStdDevPct`` < 2%, false otherwise, and ``pd.NA`` when relative variability is undefined (for example, with one valid sample or a zero mean).
                - ``Metric``: The metrics being collected and the metrics being derived
                - ``Unit``: Unit of measurement for the metric value (e.g., ``ns`` for nanoseconds)
                - ``Kernel``: Name of the GPU kernel(s) launched
                - ``GPU``: GPU device name
                - ``Host``: Host machine name
                - ``ComputeClock``: GPU compute clock frequency
                - ``MemoryClock``: GPU memory clock frequency
        info_collectors: Optional list of custom information collectors.
            Collectors should be functions decorated with
            ``@nsight.experimental.collect(scope=...)``.
            The function name will be used as the column name in the DataFrame.

            **Decorated functions** (recommended)::

                @nsight.experimental.collect(scope=nsight.CollectionScope.ONCE)
                def driver_version():
                    from cuda.core import system
                    return ".".join(
                        str(part) for part in system.get_user_mode_driver_version()
                    )

                @nsight.experimental.collect(scope=nsight.CollectionScope.CONFIG)
                def matrix_elements(n, dtype):
                    return n * n

                @nsight.experimental.collect(scope=nsight.CollectionScope.RUN)
                def gpu_temp_c(n, dtype):
                    return get_gpu_temperature()

                @nsight.experimental.collect(
                    scope=nsight.CollectionScope.ANNOTATION
                )
                def ann_timestamp(annotation_name, *config_args):
                    return time.time()

                @nsight.analyze.kernel(
                    info_collectors=[
                        driver_version, matrix_elements, gpu_temp_c, ann_timestamp
                    ]
                )
                def my_benchmark(n, dtype):
                    ...

            Collectors may also be supplied as ``(name, callback, scope)``
            tuples, where ``scope`` is ``"once"``, ``"config"``, ``"run"``,
            or ``"annotation"`` (or a :class:`nsight.CollectionScope`).

            Column naming: ``once``-scope and non-numeric collectors produce a
            single column named after the function. Numeric ``config``/``run``/
            ``annotation``-scope collectors are aggregated across runs into four
            columns ``<name>_Avg``, ``<name>_Std``, ``<name>_Min``, ``<name>_Max``.
    """
    # Strip whitespace
    metrics = [m.strip() for m in metrics]

    # These are decorator parameters, so reject illegal values now rather than
    # when the decorated function is first called. Whether the active tool
    # supports a legal value is a separate check, made by the collector.
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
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

    # Validate thermal parameters if both are provided
    if thermal_wait is not None and thermal_cont is not None:
        if thermal_cont <= thermal_wait:
            raise ValueError(
                f"Invalid thermal control parameters: thermal_cont ({thermal_cont}°C) "
                f"must be greater than thermal_wait ({thermal_wait}°C). "
                f"thermal_cont is the target thermal headroom after cooling, "
                f"thermal_wait is the threshold that triggers cooling."
            )

    def _create_profiler() -> collection.core.NsightProfiler:
        """Helper to create the profiler with the given settings."""
        # Create the output paths needed for the ncu report, ncu logs and the CSVs
        prefix = output_prefix
        if prefix is None:
            prefix = tempfile.mkdtemp(prefix="nspy_")
            prefix = os.path.join(prefix, "")  # Adds a trailing path separator
        else:
            os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)

        # Normalize info_collectors: convert decorated functions to
        # (name, callback, scope) tuples with a canonical string scope.
        valid_scopes = {s.value for s in CollectionScope}

        def _canonical_scope(scope: Any, label: str) -> str:
            if isinstance(scope, CollectionScope):
                return scope.value
            if isinstance(scope, str) and scope in valid_scopes:
                return scope
            raise ValueError(
                f"Invalid scope {scope!r} for collector {label}. "
                f"Expected one of {sorted(valid_scopes)} or a CollectionScope."
            )

        normalized_collectors = None
        if info_collectors:
            normalized_collectors = []
            for collector in info_collectors:
                if isinstance(collector, InfoCollector):
                    # An InfoCollector instance (the exported public class).
                    normalized_collectors.append(
                        (
                            collector.name,
                            collector.callback,
                            _canonical_scope(collector.scope, repr(collector.name)),
                        )
                    )
                elif isinstance(collector, tuple):
                    # Raw tuple format: (name, callback, scope)
                    if len(collector) != 3:
                        raise ValueError(
                            "Tuple-format info collector must be "
                            f"(name, callback, scope); got {collector!r}."
                        )
                    name, callback, scope = collector
                    if not isinstance(name, str) or not callable(callback):
                        raise TypeError(
                            "Tuple-format info collector must be "
                            f"(str name, callable callback, scope); got {collector!r}."
                        )
                    normalized_collectors.append(
                        (name, callback, _canonical_scope(scope, repr(name)))
                    )
                elif callable(collector):
                    # Decorated function: extract metadata
                    if hasattr(collector, "_nsight_collector_scope"):
                        name = getattr(collector, "_nsight_collector_name")
                        scope = getattr(collector, "_nsight_collector_scope")
                        normalized_collectors.append(
                            (name, collector, _canonical_scope(scope, repr(name)))
                        )
                    else:
                        raise ValueError(
                            f"Collector function {collector.__name__} is missing "
                            "@nsight.experimental.collect(scope=...) decorator"
                        )
                else:
                    raise TypeError(
                        f"Invalid collector type: {type(collector)}. "
                        "Expected tuple (name, callback, scope) or decorated function."
                    )

        settings = collection.core.ProfileSettings(
            configs=configs,
            runs=runs,
            verbosity=verbosity,
            derive_metric=derive_metric,
            normalize_against=normalize_against,
            thermal_mode=thermal_mode,
            thermal_wait=thermal_wait,
            thermal_cont=thermal_cont,
            thermal_timeout=thermal_timeout,
            thermal_device=thermal_device,
            output_prefix=prefix,
            output_csv=output_csv,
            info_collectors=normalized_collectors,
        )

        def get_collector() -> collection.core.NsightCollector:
            active_tool = get_active_tool()
            if active_tool == Tool.CUPTI:
                # clock_control, cache_control and replay_mode have no
                # meaning for CUPTI, so the collector does not take them.
                return collection.cupti.CUPTICollector(
                    metrics=metrics,
                    ignore_kernel_list=ignore_kernel_list,
                    combine_kernel_metrics=combine_kernel_metrics,
                )
            # NCU is the active tool, or nothing is active yet and the NCU
            # collector loads it on first use.
            if active_tool is None or active_tool == Tool.NCU:
                return collection.ncu.NCUCollector(
                    metrics=metrics,
                    ignore_kernel_list=ignore_kernel_list,
                    combine_kernel_metrics=combine_kernel_metrics,
                    clock_control=clock_control,
                    cache_control=cache_control,
                    replay_mode=replay_mode,
                )
            # Only NCU and CUPTI are supported; error out for any other tool.
            raise exceptions.ProfilerException(
                f"nsight.analyze.kernel is not supported under {active_tool.name}."
            )

        return collection.core.NsightProfiler(settings, get_collector)

    # Support both @kernel and @kernel() syntax
    if _func is None:
        # Called with parentheses: @kernel() or @kernel(args)
        return _create_profiler()  # type: ignore[return-value]
    else:
        # Called without parentheses: @kernel
        # _func is the decorated function, so we need to apply the profiler to it
        profiler = _create_profiler()
        return profiler(_func)  # type: ignore[return-value]


def _legalize_metric(result: collection.core.ProfileResults, metric: str | None) -> str:
    """
    Legalize the metric parameter for plotting.

    This function ensures that the provided metric parameter is valid for plotting.
    If the metric is None, it verifies there is exactly one metric available and
    returns that metric's name. If a metric is specified, it validates that the
    metric exists in the profile results and returns itself.

    Args:
        result: ProfileResults object containing profiling data.
        metric: The name of the metric to plot, or None to use the single metric
            if only one exists.

    Returns:
        The validated metric name for plotting.

    Raises:
        ValueError: Raised in the following cases:
            1. When `metric` is None and multiple metrics are found.
            2. When `metric` is None and no metrics are found.
            3. When `metric` is specified but not present in the results.
    """
    df = result.to_dataframe()

    # Extract unique metric names from the DataFrame
    unique_metrics: NDArray[Any] = df["Metric"].unique()
    n_metrics = len(unique_metrics)

    if metric is None:
        # Case: No metric specified - ensure there is exactly one metric
        if n_metrics > 1:
            raise ValueError(
                f"Cannot visualize multiple metrics ({n_metrics} > 1) with the "
                "@nsight.analyze.plot decorator. Please specify a metric to plot. "
                f"The metrics found are: {unique_metrics.tolist()}"
            )
        elif n_metrics == 0:
            raise ValueError(
                "No metrics found in the profile results. Please ensure that the "
                "profiler is configured correctly."
            )
        else:  # n_metrics == 1
            return str(unique_metrics[0])
    else:
        # Case: Metric specified - ensure it exists in the results
        if metric not in unique_metrics:
            raise ValueError(
                f"Metric '{metric}' not found in the profile results. Please check "
                f"the metric name and try again. The metrics found are: {unique_metrics.tolist()}."
            )
        return metric


def plot(
    filename: str = "plot.png",
    metric: str | None = None,
    *,
    title: str = "Nsight Analyze Kernel Plot Results",
    ylabel: str | None = None,
    annotate_points: bool = False,
    show_aggregate: str | None = None,
    plot_type: Literal["line", "bar"] = "line",
    plot_width: int = 6,
    plot_height: int = 4,
    row_panels: Sequence[str] | None = None,
    col_panels: Sequence[str] | None = None,
    x_keys: Sequence[str] | None = None,
    print_data: bool = False,
    variant_fields: Sequence[str] | None = None,
    variant_annotations: Sequence[str] | None = None,
    plot_callback: Callable[[matplotlib.figure.Figure], None] | None = None,
) -> Callable[
    [Callable[..., collection.core.ProfileResults]],
    Callable[..., collection.core.ProfileResults],
]:
    """
    A decorator that plots the result of a profile-decorated function.
    This decorator is intended to be only used on functions that have been
    decorated with `@nsight.analyze.kernel`.

    The decorator returns a wrapped version of your function that maintains the same
    signature as the underlying ``@nsight.analyze.kernel`` decorated function::

        def wrapped_function(*args, configs=None, **kwargs) -> ProfileResults

    The function returns ``ProfileResults`` and generates a plot as a side effect.

    Example usage::

        @nsight.analyze.plot(title="My Plot")
        @nsight.analyze.kernel
        def my_func(...):

    Args:
        metric: The specific metric to plot (e.g., ``gpu__time_duration.sum``).
            If None (default), the function will plot the single metric found in
            the ``ProfileResults`` object containing profiling data, if only one exists,
            otherwise it will raise an error if multiple metrics are present. Default: ``None``
        filename: Filename to save the plot. Default: ``'plot'``
        title: Title for the plot. Default: ``'Nsight Analyze Kernel Plot Results'``
        ylabel: Label for the y-axis in the generated plot.
            Default: ``f'{metric} (avg: {runs} runs)'``
        annotate_points: If True, annotate the points with
            their numeric value in the plot.
            Default: ``False``
        show_aggregate: If “avg”, show the average value in the plot. If “geomean”, show the geometric mean value in the plot.
            Default: None
        plot_type: Type of plot to generate. Options are
            'line' or 'bar'. Default: ``'line'``
        plot_width: Width of the plot in inches. Default: ``6``
        plot_height: Height of the plot in inches. Default: ``4``
        row_panels: Enables generating subplots along
            the horizontal axis for each unique values of the listed function parameters.
            The provided strings must each match one argument of the
            nsight.analyze.kernel-decorated function. Default: ``None``
        col_panels: Enables generating subplots along
            the vertical axis for each unique values of the listed function parameters.
            The provided strings must each match one argument of the
            nsight.analyze.kernel-decorated function. Default: ``None``
        x_keys: List of fields to use for the x-axis. By
            default, we use all parameters of the decorated function except those
            specified in `row_panels` and `col_panels`.
        print_data: If True, print the data used for plotting.
            Default: ``False``
        variant_fields: List of config fields to use as variant fields (lines).
        variant_annotations: List of annotated range names for which to apply variant splitting. The provided strings must each match one of the names defined using nsight.annotate.
    """
    # Reject illegal values now rather than when the decorated function is
    # first called.
    if plot_type not in ("line", "bar"):
        raise ValueError(f"Invalid plot_type {plot_type!r}. Expected 'line' or 'bar'.")

    show_avg = show_aggregate == "avg"
    show_geomean = show_aggregate == "geomean"

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = func(*args, **kwargs)

            # Legalize the user-provided metric for plotting
            legalized_metric = _legalize_metric(result, metric)

            visualization.visualize(
                result.to_dataframe(),
                metric=legalized_metric,
                row_panels=row_panels,
                col_panels=col_panels,
                x_keys=x_keys,
                print_data=print_data,
                title=title,
                filename=filename,
                ylabel=ylabel or "",
                annotate_points=annotate_points,
                show_avg=show_avg,
                show_geomean=show_geomean,
                plot_type=plot_type,
                plot_width=plot_width,
                plot_height=plot_height,
                variant_fields=variant_fields,
                variant_annotations=variant_annotations,
                plot_callback=plot_callback,
            )
            return result

        return wrapper

    return decorator


# ------------------------------------------------------------------------------
# nsight.analyze.ignore_failures context manager
# For ignoring errors in warmup runs outside nsight.annotate
# ------------------------------------------------------------------------------
@contextlib.contextmanager
def ignore_failures() -> Any:
    """
    Context manager that ignores errors in a code block.

    Useful when you want failures in the block to be suppressed so they
    do not propagate and cause the decorated function to fail.
    """
    try:
        yield
    except Exception:
        pass
