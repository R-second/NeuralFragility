"""Tests for canonical ordinary-analysis defaults and package exports."""

from __future__ import annotations

import inspect

import numpy as np

import NeuralFragility as nf
from NeuralFragility import eeg_fragility
from NeuralFragility.config import (
    DEFAULT_EPSILON,
    DEFAULT_FS,
    DEFAULT_METHOD,
    DEFAULT_RIDGE,
    DEFAULT_STEP_MS,
    DEFAULT_WINDOW_MS,
)


def test_recommended_defaults_have_one_canonical_definition() -> None:
    assert DEFAULT_FS == 1000.0
    assert DEFAULT_WINDOW_MS == 500.0
    assert DEFAULT_STEP_MS == 125.0
    assert DEFAULT_RIDGE == 1e-3
    assert DEFAULT_EPSILON == 1e-6
    assert DEFAULT_METHOD == "branch filtering method"


def test_ordinary_api_signatures_use_recommended_defaults() -> None:
    window_parameters = inspect.signature(
        eeg_fragility.create_sliding_windows
    ).parameters
    single_matrix_parameters = inspect.signature(
        eeg_fragility.estimate_transition_matrix
    ).parameters
    multiple_matrix_parameters = inspect.signature(
        eeg_fragility.estimate_transition_matrices
    ).parameters
    stability_heatmap_parameters = inspect.signature(
        eeg_fragility.compute_stability_radius_heatmap
    ).parameters
    neural_heatmap_parameters = inspect.signature(
        eeg_fragility.compute_neural_fragility_heatmap
    ).parameters

    assert window_parameters["window_size_ms"].default == DEFAULT_WINDOW_MS
    assert window_parameters["step_size_ms"].default == DEFAULT_STEP_MS
    assert single_matrix_parameters["l2_lambda"].default == DEFAULT_RIDGE
    assert multiple_matrix_parameters["l2_lambda"].default == DEFAULT_RIDGE

    for parameters in (stability_heatmap_parameters, neural_heatmap_parameters):
        assert parameters["window_sec"].default == DEFAULT_WINDOW_MS / 1000.0
        assert parameters["step_sec"].default == DEFAULT_STEP_MS / 1000.0
        assert parameters["l2_lambda"].default == DEFAULT_RIDGE
        assert parameters["epsilon"].default == DEFAULT_EPSILON
        assert parameters["method"].default == DEFAULT_METHOD


def test_stability_heatmap_passes_default_ridge_to_estimator(monkeypatch) -> None:
    seen: dict[str, float] = {}

    def fake_estimate(windows: np.ndarray, l2_lambda: float) -> np.ndarray:
        seen["l2_lambda"] = l2_lambda
        n_windows, n_channels, _ = windows.shape
        return np.zeros((n_windows, n_channels, n_channels))

    def fake_radius(transition_matrices: np.ndarray, **_: object) -> np.ndarray:
        n_windows, n_channels, _ = transition_matrices.shape
        return np.ones((n_channels, n_windows))

    monkeypatch.setattr(
        eeg_fragility,
        "estimate_transition_matrices",
        fake_estimate,
    )
    monkeypatch.setattr(
        eeg_fragility,
        "compute_stability_radius_from_matrices",
        fake_radius,
    )

    eeg_fragility.compute_stability_radius_heatmap(
        np.ones((2, 600)),
        fs=DEFAULT_FS,
    )

    assert seen["l2_lambda"] == DEFAULT_RIDGE


def test_package_exports_high_level_api_and_defaults() -> None:
    assert nf.compute_neural_fragility_heatmap is (
        eeg_fragility.compute_neural_fragility_heatmap
    )
    for name in (
        "AnalysisParameters",
        "CSVValidationError",
        "DEFAULT_FS",
        "DEFAULT_WINDOW_MS",
        "DEFAULT_STEP_MS",
        "DEFAULT_RIDGE",
        "DEFAULT_EPSILON",
        "DEFAULT_METHOD",
        "FragilityResult",
        "SavedFragilityResult",
        "TimeSeriesData",
        "__version__",
        "analyze_csv",
        "analyze_timeseries",
        "compute_neural_fragility_heatmap",
        "load_csv_timeseries",
        "save_fragility_result",
    ):
        assert name in nf.__all__
