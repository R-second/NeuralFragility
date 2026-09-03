"""Shared collection code for manuscript comparison Figures 4--7."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from fragility_algorithm import compute_level_value, maximize_level_value


REFERENCE_GRID_POINTS = 10_000
ERROR_METRIC = "absolute_error_in_xi"
DEFAULT_GAMMA = 0.01


def generate_stable_matrix(
    size: int,
    rng: np.random.Generator,
    spectral_radius: float = 0.95,
) -> np.ndarray:
    matrix = rng.standard_normal((size, size))
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    if radius == 0.0:
        return matrix
    return matrix * (spectral_radius * rng.random() / radius)


def grid_search_xi(
    matrix: np.ndarray,
    channel_index: int,
    grid_points: int,
) -> tuple[float, float]:
    start = perf_counter()
    values = (
        compute_level_value(matrix, channel_index, theta)
        for theta in np.linspace(0.0, np.pi, grid_points)
    )
    maximum = max(values)
    return float(maximum), perf_counter() - start


def branch_filter_xi(
    matrix: np.ndarray,
    channel_index: int,
    epsilon: float,
    gamma: float = DEFAULT_GAMMA,
    max_iter: int = 20,
) -> tuple[float, float]:
    start = perf_counter()
    value, _, _ = maximize_level_value(
        matrix,
        channel_index,
        gamma,
        max_iter=max_iter,
        print_progress=False,
        epsilon=epsilon,
    )
    return float(value), perf_counter() - start


def collect_comparison(
    size: int,
    trials: int,
    grid_resolutions: tuple[int, ...],
    epsilon_values: tuple[float, ...],
    seed: int,
    reference_grid_points: int = REFERENCE_GRID_POINTS,
    max_iter: int = 20,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    grid_times = np.zeros(len(grid_resolutions))
    grid_errors = np.zeros(len(grid_resolutions))
    branch_times = np.zeros(len(epsilon_values))
    branch_errors = np.zeros(len(epsilon_values))

    for _ in range(trials):
        matrix = generate_stable_matrix(size, rng)
        reference_xi, _ = grid_search_xi(matrix, 0, reference_grid_points)
        for index, resolution in enumerate(grid_resolutions):
            xi, elapsed = grid_search_xi(matrix, 0, resolution)
            grid_times[index] += elapsed
            grid_errors[index] += abs(xi - reference_xi)
        for index, epsilon in enumerate(epsilon_values):
            xi, elapsed = branch_filter_xi(
                matrix,
                0,
                epsilon,
                max_iter=max_iter,
            )
            branch_times[index] += elapsed
            branch_errors[index] += abs(xi - reference_xi)

    return {
        "N": np.asarray(size),
        "num_trials": np.asarray(trials),
        "seed": np.asarray(seed),
        "rng": np.asarray(type(rng.bit_generator).__name__),
        "channel_index_zero_based": np.asarray(0),
        "reference_grid_points": np.asarray(reference_grid_points),
        "error_metric": np.asarray(ERROR_METRIC),
        "gamma": np.asarray(DEFAULT_GAMMA),
        "max_iter": np.asarray(max_iter),
        "grid_resolutions": np.asarray(grid_resolutions),
        "epsilon_values": np.asarray(epsilon_values),
        "avg_grid_times": grid_times / trials,
        "avg_grid_errors": grid_errors / trials,
        "avg_branch_times": branch_times / trials,
        "avg_branch_errors": branch_errors / trials,
    }


def collect_runtime_scatter(
    sizes: tuple[int, ...],
    trials: int,
    grid_points: int,
    epsilon: float,
    seed: int,
    max_iter: int = 20,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    grid_times = np.empty((len(sizes), trials))
    branch_times = np.empty((len(sizes), trials))
    for size_index, size in enumerate(sizes):
        for trial in range(trials):
            matrix = generate_stable_matrix(size, rng)
            _, grid_times[size_index, trial] = grid_search_xi(matrix, 0, grid_points)
            _, branch_times[size_index, trial] = branch_filter_xi(
                matrix,
                0,
                epsilon,
                max_iter=max_iter,
            )
    return {
        "sizes": np.asarray(sizes),
        "num_trials": np.asarray(trials),
        "seed": np.asarray(seed),
        "rng": np.asarray(type(rng.bit_generator).__name__),
        "grid_points": np.asarray(grid_points),
        "epsilon": np.asarray(epsilon),
        "channel_index_zero_based": np.asarray(0),
        "gamma": np.asarray(DEFAULT_GAMMA),
        "max_iter": np.asarray(max_iter),
        "grid_times": grid_times,
        "branch_times": branch_times,
    }
