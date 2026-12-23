"""Branch filtering on matrices whose eigenvalues lie close to the unit circle.

Such matrices produce narrow, tall peaks of the objective. Rounding candidate
angles or verifying crossings with an absolute tolerance can drop one of the two
crossings that bracket the tallest peak, after which the iteration settles on a
lower peak (Gamma overestimated by several times).
"""

from __future__ import annotations

import numpy as np
import pytest

from NeuralFragility.fragility_algorithm import (
    compute_level_value,
    compute_regularized_singular_values,
    compute_stability_radius,
)


def _near_unstable_matrix(n: int, spectral_radius: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, n))
    return spectral_radius / np.max(np.abs(np.linalg.eigvals(g))) * g


@pytest.mark.parametrize(("spectral_radius", "seed"), [(0.999, 3), (0.99, 7)])
def test_branch_filtering_reaches_peaks_near_eigenvalue_angles(spectral_radius, seed):
    a = _near_unstable_matrix(30, spectral_radius, seed)
    angles = np.angle(np.linalg.eigvals(a))
    angles = angles[(angles >= 0.0) & (angles <= np.pi)]
    for k in range(a.shape[0]):
        radius, _, _ = compute_stability_radius(a, k, print_progress=False)
        lower_bound = max(compute_level_value(a, k, t) for t in angles)
        # The maximum over theta is at least the objective at any eigenvalue angle.
        assert 1.0 / radius >= lower_bound * (1.0 - 1e-6), k


def test_closed_form_singular_values_match_svd():
    rng = np.random.default_rng(0)
    a = _near_unstable_matrix(12, 0.9, 1)
    for _ in range(20):
        k = int(rng.integers(12))
        theta = float(rng.uniform(0.0, np.pi))
        gamma = float(rng.uniform(0.01, 1.0))
        g = np.linalg.solve((np.exp(1j * theta) * np.eye(12) - a).T, np.eye(12)[k])
        m = np.block([[g.real, -gamma * g.imag], [g.imag / gamma, g.real]])
        s = np.linalg.svd(m, compute_uv=False)
        sigma_1, sigma_2 = compute_regularized_singular_values(a, k, theta, gamma)
        assert sigma_1 == pytest.approx(s[0], rel=1e-9)
        assert sigma_2 == pytest.approx(s[1], rel=1e-7, abs=1e-12)
