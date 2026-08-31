"""Tests for the Phase 2 high-level in-memory analysis workflow."""

from __future__ import annotations

import numpy as np
import pytest

from NeuralFragility.config import (
    DEFAULT_EPSILON,
    DEFAULT_GAMMA,
    DEFAULT_GRID_POINTS,
    DEFAULT_MAX_ITER,
    DEFAULT_METHOD,
)
from NeuralFragility.csv_io import load_csv_timeseries
from NeuralFragility.eeg_fragility import (
    calculate_neural_fragility,
    compute_stability_radius_heatmap,
)
from NeuralFragility.workflow import FragilityResult, analyze_csv, analyze_timeseries


def _deterministic_signal(n_samples: int, fs: float) -> np.ndarray:
    times = np.arange(n_samples, dtype=float) / fs
    return np.vstack(
        [
            np.sin(2 * np.pi * 3 * times) + 0.2 * np.cos(2 * np.pi * times),
            np.cos(2 * np.pi * 2 * times) - 0.1 * np.sin(2 * np.pi * times),
        ]
    )


def _write_signal_csv(tmp_path, signal: np.ndarray, fs: float, with_time=False):
    path = tmp_path / "signal.csv"
    lines = ["time,ch1,ch2" if with_time else "ch1,ch2"]
    for index in range(signal.shape[1]):
        values = [f"{signal[0, index]:.17g}", f"{signal[1, index]:.17g}"]
        if with_time:
            values.insert(0, f"{index / fs:.17g}")
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_analyze_csv_matches_direct_numerical_api(tmp_path) -> None:
    fs = 100.0
    signal = _deterministic_signal(n_samples=40, fs=fs)
    path = _write_signal_csv(tmp_path, signal, fs)

    result = analyze_csv(
        path,
        fs=fs,
        window_ms=100.0,
        step_ms=50.0,
        ridge=0.05,
    )
    direct_raw, direct_times = compute_stability_radius_heatmap(
        signal,
        fs=fs,
        window_sec=0.1,
        step_sec=0.05,
        gamma=DEFAULT_GAMMA,
        verbose=False,
        method=DEFAULT_METHOD,
        grid_points=DEFAULT_GRID_POINTS,
        max_iter=DEFAULT_MAX_ITER,
        epsilon=DEFAULT_EPSILON,
        l2_lambda=0.05,
    )
    direct_neural_fragility = calculate_neural_fragility(direct_raw)

    assert isinstance(result, FragilityResult)
    np.testing.assert_allclose(result.raw_stability_radius, direct_raw)
    np.testing.assert_allclose(result.neural_fragility, direct_neural_fragility)
    np.testing.assert_allclose(result.window_times, direct_times)
    assert result.channel_names == ("ch1", "ch2")
    assert result.sampling_frequency == fs
    assert result.parameters.window_ms == 100.0
    assert result.parameters.step_ms == 50.0
    assert result.parameters.ridge == 0.05


def test_analyze_timeseries_preserves_absolute_time_origin(tmp_path) -> None:
    fs = 100.0
    signal = _deterministic_signal(n_samples=20, fs=fs)
    path = tmp_path / "offset.csv"
    lines = ["time,ch1,ch2"]
    for index in range(signal.shape[1]):
        lines.append(
            f"{10 + index / fs:.5f},{signal[0, index]:.17g},{signal[1, index]:.17g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_csv_timeseries(path)
    result = analyze_timeseries(
        loaded,
        window_ms=100.0,
        step_ms=50.0,
        ridge=0.05,
    )

    assert result.window_times[0] == pytest.approx(10.05)
    assert result.source_path == path
    assert result.time_column == "time"
    assert result.sampling_frequency_source == "time"
    assert result.n_samples == 20
    assert result.n_channels == 2
    assert result.n_windows == 3


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("window_ms", 0, "window_ms must be positive"),
        ("step_ms", -1, "step_ms must be positive"),
        ("ridge", -0.1, "ridge must be non-negative"),
    ],
)
def test_invalid_analysis_parameters_are_rejected(
    tmp_path,
    keyword,
    value,
    message,
) -> None:
    path = tmp_path / "signal.csv"
    path.write_text("ch1\n1\n2\n", encoding="utf-8")
    loaded = load_csv_timeseries(path)

    with pytest.raises(ValueError, match=message):
        analyze_timeseries(loaded, **{keyword: value})


def test_recording_must_be_long_enough_for_window(tmp_path) -> None:
    path = tmp_path / "short.csv"
    path.write_text("ch1\n1\n2\n3\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"requires 500 samples"):
        analyze_csv(path)
