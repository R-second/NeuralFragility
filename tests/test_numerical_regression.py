"""Regression tests for the existing Neural Fragility numerical behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from NeuralFragility.eeg_fragility import (
    calculate_neural_fragility,
    create_sliding_windows,
    estimate_transition_matrix,
)
from NeuralFragility.fragility_algorithm import (
    compute_stability_radius,
    compute_stability_radius_grid_search,
)


MATRIX_DATA = Path(__file__).resolve().parents[1] / "examples" / "matrix_data"


def _load_hard_matrix() -> np.ndarray:
    with np.load(MATRIX_DATA / "A_hard.npz", allow_pickle=False) as data:
        return data["A"]


@pytest.mark.parametrize(
    ("matrix", "expected_radius", "expected_theta"),
    [
        (
            np.array([[0.5, 0.2], [0.1, 0.4]]),
            0.4427188724235731,
            0.0,
        ),
        (
            pytest.param(
                _load_hard_matrix(),
                0.045643918165209386,
                # Candidate angles are no longer rounded to 5 decimals, so the
                # returned angle is the unrounded midpoint (radius unchanged).
                1.402118727255853,
                id="A_hard",
            )
        ),
    ],
)
def test_branch_filtering_stability_radius_regression(
    matrix: np.ndarray,
    expected_radius: float,
    expected_theta: float,
) -> None:
    """Protect branch filtering when every numerical parameter is explicit."""

    radius, theta, _ = compute_stability_radius(
        matrix,
        channel_index=0,
        gamma=0.01,
        max_iter=20,
        print_progress=False,
        epsilon=1e-6,
        method="branch filtering method",
        grid_points=1000,
    )

    assert radius == pytest.approx(expected_radius, rel=1e-8, abs=1e-12)
    assert theta == pytest.approx(expected_theta, rel=1e-8, abs=1e-8)


def test_grid_search_stability_radius_regression() -> None:
    """Protect the grid domain, construction, maximum, and reciprocal."""

    radius, theta, log = compute_stability_radius(
        _load_hard_matrix(),
        channel_index=0,
        gamma=0.01,
        max_iter=20,
        print_progress=False,
        epsilon=1e-6,
        method="grid search",
        grid_points=2049,
    )

    assert radius == pytest.approx(0.04564414321435662, rel=1e-10, abs=1e-12)
    assert theta == pytest.approx(1.402058440127476, rel=1e-12, abs=1e-12)
    assert log[0]["grid_points"] == 2049

    direct_radius = compute_stability_radius_grid_search(
        _load_hard_matrix(),
        channel_index=0,
        num_points=2049,
    )
    assert direct_radius == pytest.approx(radius, rel=1e-14, abs=1e-14)


def test_neural_fragility_normalizes_each_window_independently() -> None:
    raw_stability_radius = np.array(
        [
            [1.0, 2.0],
            [3.0, 2.0],
            [2.0, 1.0],
        ]
    )
    normalization_epsilon = 1e-14
    expected = np.array(
        [
            [2.0 / (3.0 + normalization_epsilon), 0.0],
            [0.0, 0.0],
            [1.0 / (3.0 + normalization_epsilon), 1.0 / (2.0 + normalization_epsilon)],
        ]
    )

    actual = calculate_neural_fragility(
        raw_stability_radius,
        eps=normalization_epsilon,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


def test_transition_matrix_estimation_orientation_lag_and_ridge() -> None:
    samples_by_time = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [1.0, 2.0],
        ]
    )
    expected = np.array(
        [
            [0.08839779005524862, 1.1491712707182318],
            [0.6629834254143647, 0.6187845303867401],
        ]
    )

    actual = estimate_transition_matrix(samples_by_time, l2_lambda=0.25)

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)


def test_sliding_window_count_samples_and_center_times() -> None:
    eeg = np.vstack(
        [
            np.arange(10, dtype=float),
            np.arange(10, dtype=float) + 100.0,
        ]
    )

    windows, times = create_sliding_windows(
        eeg,
        fs=10.0,
        window_size_ms=400.0,
        step_size_ms=200.0,
    )

    assert windows.shape == (4, 2, 4)
    np.testing.assert_array_equal(windows[0], eeg[:, 0:4])
    np.testing.assert_array_equal(windows[-1], eeg[:, 6:10])
    np.testing.assert_allclose(times, [0.2, 0.4, 0.6, 0.8], atol=1e-15)
