"""High-level in-memory workflow for ordinary Neural Fragility analyses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

try:
    from .config import (
        DEFAULT_EPSILON,
        DEFAULT_GAMMA,
        DEFAULT_GRID_POINTS,
        DEFAULT_MAX_ITER,
        DEFAULT_METHOD,
        DEFAULT_RIDGE,
        DEFAULT_STEP_MS,
        DEFAULT_WINDOW_MS,
    )
    from .csv_io import (
        PathLikeStr,
        SamplingFrequencySource,
        TimeSeriesData,
        load_csv_timeseries,
    )
    from .eeg_fragility import (
        calculate_neural_fragility,
        compute_stability_radius_heatmap,
    )
    from .fragility_algorithm import FragilityMethod
except ImportError:
    from config import (
        DEFAULT_EPSILON,
        DEFAULT_GAMMA,
        DEFAULT_GRID_POINTS,
        DEFAULT_MAX_ITER,
        DEFAULT_METHOD,
        DEFAULT_RIDGE,
        DEFAULT_STEP_MS,
        DEFAULT_WINDOW_MS,
    )
    from csv_io import (
        PathLikeStr,
        SamplingFrequencySource,
        TimeSeriesData,
        load_csv_timeseries,
    )
    from eeg_fragility import (
        calculate_neural_fragility,
        compute_stability_radius_heatmap,
    )
    from fragility_algorithm import FragilityMethod


FloatArray: TypeAlias = NDArray[np.floating]


@dataclass(frozen=True)
class AnalysisParameters:
    """Numerical settings used for one ordinary analysis."""

    window_ms: float = DEFAULT_WINDOW_MS
    step_ms: float = DEFAULT_STEP_MS
    ridge: float = DEFAULT_RIDGE
    gamma: float = DEFAULT_GAMMA
    epsilon: float = DEFAULT_EPSILON
    method: FragilityMethod = DEFAULT_METHOD
    grid_points: int = DEFAULT_GRID_POINTS
    max_iter: int = DEFAULT_MAX_ITER


@dataclass(frozen=True)
class FragilityResult:
    """In-memory outputs and provenance for a Neural Fragility analysis."""

    raw_stability_radius: FloatArray
    neural_fragility: FloatArray
    window_times: FloatArray
    channel_names: tuple[str, ...]
    sampling_frequency: float
    parameters: AnalysisParameters
    source_path: Path | None
    time_column: str | None
    sampling_frequency_source: SamplingFrequencySource
    n_samples: int
    source_sha256: str | None = None

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    @property
    def n_windows(self) -> int:
        return int(self.window_times.size)


def analyze_timeseries(
    timeseries: TimeSeriesData,
    *,
    window_ms: float = DEFAULT_WINDOW_MS,
    step_ms: float = DEFAULT_STEP_MS,
    ridge: float = DEFAULT_RIDGE,
) -> FragilityResult:
    """Compute Neural Fragility from validated in-memory time-series data.

    No filtering, re-referencing, resampling, missing-data repair, or other
    preprocessing is performed.
    """

    _validate_timeseries(timeseries)
    parameters = AnalysisParameters(
        window_ms=_positive_finite(window_ms, "window_ms"),
        step_ms=_positive_finite(step_ms, "step_ms"),
        ridge=_nonnegative_finite(ridge, "ridge"),
    )
    _validate_window_length(timeseries, parameters)

    raw_stability_radius, relative_window_times = compute_stability_radius_heatmap(
        timeseries.data,
        fs=timeseries.sampling_frequency,
        window_sec=parameters.window_ms / 1000.0,
        step_sec=parameters.step_ms / 1000.0,
        gamma=parameters.gamma,
        verbose=False,
        method=parameters.method,
        grid_points=parameters.grid_points,
        max_iter=parameters.max_iter,
        epsilon=parameters.epsilon,
        l2_lambda=parameters.ridge,
    )
    neural_fragility = calculate_neural_fragility(raw_stability_radius)
    window_times = np.asarray(relative_window_times, dtype=float) + float(
        timeseries.sample_times[0]
    )

    return FragilityResult(
        raw_stability_radius=np.asarray(raw_stability_radius, dtype=float),
        neural_fragility=np.asarray(neural_fragility, dtype=float),
        window_times=window_times,
        channel_names=timeseries.channel_names,
        sampling_frequency=timeseries.sampling_frequency,
        parameters=parameters,
        source_path=timeseries.source_path,
        time_column=timeseries.time_column,
        sampling_frequency_source=timeseries.sampling_frequency_source,
        n_samples=timeseries.n_samples,
        source_sha256=timeseries.source_sha256,
    )


def analyze_csv(
    path: PathLikeStr,
    *,
    fs: float | None = None,
    window_ms: float = DEFAULT_WINDOW_MS,
    step_ms: float = DEFAULT_STEP_MS,
    ridge: float = DEFAULT_RIDGE,
) -> FragilityResult:
    """Load a CSV and run the ordinary in-memory Neural Fragility workflow."""

    timeseries = load_csv_timeseries(path, fs=fs)
    return analyze_timeseries(
        timeseries,
        window_ms=window_ms,
        step_ms=step_ms,
        ridge=ridge,
    )


def _validate_timeseries(timeseries: TimeSeriesData) -> None:
    data = np.asarray(timeseries.data)
    if data.ndim != 2:
        raise ValueError("Time-series data must have shape (n_channels, n_times).")
    if data.shape[0] < 1:
        raise ValueError("Time-series data must contain at least one channel.")
    if data.shape[1] < 2:
        raise ValueError("Time-series data must contain at least two samples.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Time-series data must contain only finite numeric values.")
    if len(timeseries.channel_names) != data.shape[0]:
        raise ValueError("Channel-name count does not match the data channel count.")
    if np.asarray(timeseries.sample_times).shape != (data.shape[1],):
        raise ValueError("Sample-time count does not match the data sample count.")
    _positive_finite(timeseries.sampling_frequency, "sampling_frequency")


def _validate_window_length(
    timeseries: TimeSeriesData,
    parameters: AnalysisParameters,
) -> None:
    window_samples = int(
        round(parameters.window_ms * timeseries.sampling_frequency / 1000.0)
    )
    step_samples = int(
        round(parameters.step_ms * timeseries.sampling_frequency / 1000.0)
    )
    if window_samples < 2:
        raise ValueError(
            "The selected window is shorter than two samples at the sampling frequency."
        )
    if step_samples < 1:
        raise ValueError(
            "The selected step is shorter than one sample at the sampling frequency."
        )
    if timeseries.n_samples < window_samples:
        raise ValueError(
            f"The recording has {timeseries.n_samples} samples, but a "
            f"{parameters.window_ms:g} ms window at "
            f"{timeseries.sampling_frequency:g} Hz requires {window_samples} samples."
        )


def _positive_finite(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return number


def _nonnegative_finite(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be non-negative and finite.")
    return number
