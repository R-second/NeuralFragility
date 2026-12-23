"""Relative ridge estimation and EZFragility-style first-quadrant sampling."""

from __future__ import annotations

import numpy as np
import pytest

from NeuralFragility.eeg_fragility import estimate_transition_matrix
from NeuralFragility.fragility_algorithm import (
    compute_stability_radius,
    compute_stability_radius_first_quadrant_all,
)


def _stable_matrix(n: int, spectral_radius: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, n))
    return spectral_radius / np.max(np.abs(np.linalg.eigvals(g))) * g


def test_relative_ridge_is_scale_invariant_and_matches_absolute_value():
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((200, 5)).cumsum(axis=0)
    a = estimate_transition_matrix(samples, relative_l2_lambda=0.3)
    a_scaled = estimate_transition_matrix(1e6 * samples, relative_l2_lambda=0.3)
    np.testing.assert_allclose(a, a_scaled, rtol=1e-8, atol=1e-12)
    x0 = samples[:-1].T
    absolute = 0.3 * np.trace(x0 @ x0.T) / samples.shape[1]
    np.testing.assert_allclose(a, estimate_transition_matrix(samples, l2_lambda=absolute), rtol=1e-12)


def _ezfragility_min_norm(a: np.ndarray, n_search: int) -> np.ndarray:
    """Direct translation of EZFragility 2.1.1 `fragilityRow` (unnormalized)."""
    n = a.shape[0]
    omega = np.linspace(0.0, 1.0, n_search + 1)[1:]
    lambdas = np.sqrt(1.0 - omega**2) + 1j * omega
    inverses = [np.linalg.inv(a - lam * np.eye(n)) for lam in lambdas]
    b = np.array([0.0, -1.0])
    out = np.empty(n)
    for i in range(n):
        norms = []
        for inv in inverses:
            row = inv[i]
            big_b = np.vstack([row.imag, row.real])
            prov = big_b.T @ np.linalg.solve(big_b @ big_b.T, b)
            norms.append(np.linalg.norm(prov))
        out[i] = min(norms)
    return out


def test_first_quadrant_sampling_matches_ezfragility_formula():
    a = _stable_matrix(8, 0.95, 5)
    radii, thetas = compute_stability_radius_first_quadrant_all(a, num_points=50)
    np.testing.assert_allclose(radii, _ezfragility_min_norm(a, 50), rtol=1e-8)
    assert np.all((thetas > 0.0) & (thetas <= np.pi / 2))


def test_first_quadrant_sampling_never_underestimates():
    a = _stable_matrix(10, 0.98, 6)
    radii, _ = compute_stability_radius_first_quadrant_all(a, num_points=100)
    for k in range(a.shape[0]):
        exact, _, _ = compute_stability_radius(a, k, print_progress=False, epsilon=1e-10)
        assert radii[k] >= exact * (1.0 - 1e-6)
