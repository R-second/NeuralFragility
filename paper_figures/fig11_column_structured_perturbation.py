"""Figure 11: eigenvalues under real perturbations of the second matrix column."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from fragility_algorithm import compute_stability_radius_grid_search
from paper_figures.common import prepare_output, pyplot


MATRIX = np.asarray([[-0.99337068, 0.4035152], [-0.0060744, -0.26281332]])
COLUMN_INDEX_ZERO_BASED = 1
PLOT_RANGE = (-2.0, 1.0, -1.0, 1.0)


def sample_eigenvalues(samples: int, epsilon: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perturbations = rng.standard_normal((samples, MATRIX.shape[0]))
    norms = np.linalg.norm(perturbations, axis=1)
    radii = rng.random(samples) * epsilon
    perturbations *= (radii / norms)[:, None]
    eigenvalues = np.empty((samples, MATRIX.shape[0]), dtype=complex)
    for index, vector in enumerate(perturbations):
        perturbed = MATRIX.astype(complex)
        perturbed[:, COLUMN_INDEX_ZERO_BASED] += vector
        eigenvalues[index] = np.linalg.eigvals(perturbed)
    stability_radius = compute_stability_radius_grid_search(
        MATRIX,
        COLUMN_INDEX_ZERO_BASED,
        num_points=10_000,
    )
    return {
        "A": MATRIX,
        "perturbations": perturbations,
        "perturbed_eigenvalues": eigenvalues,
        "original_eigenvalues": np.linalg.eigvals(MATRIX),
        "column_index_zero_based": np.asarray(COLUMN_INDEX_ZERO_BASED),
        "column_index_one_based": np.asarray(2),
        "epsilon": np.asarray(epsilon),
        "stability_radius_grid_10000": np.asarray(stability_radius),
        "num_samples": np.asarray(samples),
        "seed": np.asarray(seed),
        "plot_range": np.asarray(PLOT_RANGE),
    }


def make_figure(output: str, data_output: str, samples: int, epsilon: float, seed: int) -> None:
    data = sample_eigenvalues(samples, epsilon, seed)
    points = np.asarray(
        data["perturbed_eigenvalues"],
        dtype=np.complex128,
    ).reshape(-1)
    original_eigenvalues = np.asarray(
        data["original_eigenvalues"],
        dtype=np.complex128,
    )
    plt = pyplot()
    figure, axes = plt.subplots(figsize=(9, 6))
    axes.scatter(points.real, points.imag, s=4, alpha=0.25, color="tab:blue", rasterized=True, label="Perturbed eigenvalues")
    axes.scatter(
        original_eigenvalues.real,
        original_eigenvalues.imag,
        marker="x",
        s=80,
        color="tab:red",
        label="Original eigenvalues",
    )
    theta = np.linspace(0, 2 * np.pi, 500)
    axes.plot(np.cos(theta), np.sin(theta), "k--", label="Unit circle")
    axes.set(xlabel="Real Part", ylabel="Imaginary Part", xlim=PLOT_RANGE[:2], ylim=PLOT_RANGE[2:])
    axes.set_aspect("equal")
    axes.axhline(0, color="0.5", lw=0.7)
    axes.axvline(0, color="0.5", lw=0.7)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(prepare_output(output), dpi=300)
    plt.close(figure)
    np.savez_compressed(prepare_output(data_output), **data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--epsilon", type=float, default=0.73)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(generated_path("fig11_column_structured_perturbation.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig11_column_structured_perturbation.npz")))
    args = parser.parse_args(argv)
    make_figure(args.output, args.data_output, args.samples, args.epsilon, args.seed)
    print(f"Saved Figure 11 to {args.output}")


if __name__ == "__main__":
    main()
