"""Stability check and the all-channel grid search."""

from __future__ import annotations

import numpy as np
import pytest

from NeuralFragility.eeg_fragility import (
    calculate_neural_fragility,
    compute_stability_radius_from_matrices,
)
from NeuralFragility.fragility_algorithm import (
    compute_stability_radius,
    compute_stability_radius_grid_search,
    compute_stability_radius_grid_search_all,
    is_schur_stable,
)


def _stable_matrix(n: int, spectral_radius: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, n))
    return spectral_radius / np.max(np.abs(np.linalg.eigvals(g))) * g


@pytest.mark.parametrize("method", ["branch filtering method", "grid search"])
def test_unstable_matrix_has_zero_radius(method):
    a = np.diag([1.1, 0.5])
    assert not is_schur_stable(a)
    radius, theta, log = compute_stability_radius(a, 1, print_progress=False, method=method)
    assert radius == 0.0
    assert np.isnan(theta)
    assert log[0]["unstable"]


def test_all_channel_grid_matches_single_channel_grid():
    a = _stable_matrix(15, 0.97, 2)
    radii, thetas = compute_stability_radius_grid_search_all(a, num_points=301, chunk_size=64)
    for k in range(a.shape[0]):
        expected = compute_stability_radius_grid_search(a, k, num_points=301)
        _, expected_theta, _ = compute_stability_radius(
            a, k, method="grid search", grid_points=301, print_progress=False
        )
        assert radii[k] == pytest.approx(expected, rel=1e-10)
        assert thetas[k] == pytest.approx(expected_theta, abs=1e-12)


def test_from_matrices_grid_uses_all_channel_search_and_marks_unstable_windows():
    stable = _stable_matrix(6, 0.9, 4)
    unstable = stable * (1.2 / 0.9)
    raw = compute_stability_radius_from_matrices(
        np.stack([stable, unstable]), method="grid search", grid_points=200
    )
    expected = [compute_stability_radius_grid_search(stable, k, num_points=200) for k in range(6)]
    np.testing.assert_allclose(raw[:, 0], expected, rtol=1e-10)
    np.testing.assert_array_equal(raw[:, 1], 0.0)
    fragility = calculate_neural_fragility(raw)
    assert np.all(np.isfinite(fragility[:, 0]))
    assert np.all(np.isnan(fragility[:, 1]))
