"""Figure 10: operator-2-norm epsilon-pseudospectrum of the manuscript matrix."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from paper_figures.common import prepare_output, pyplot


MATRIX = np.asarray([[-0.99337068, 0.4035152], [-0.0060744, -0.26281332]])
PLOT_RANGE = (-2.0, 1.0, -1.0, 1.0)


def compute_pseudospectrum(points: int, epsilon: float) -> dict[str, np.ndarray]:
    x = np.linspace(PLOT_RANGE[0], PLOT_RANGE[1], points)
    y = np.linspace(PLOT_RANGE[2], PLOT_RANGE[3], points)
    X, Y = np.meshgrid(x, y)
    sigma_min = np.empty_like(X)
    identity = np.eye(MATRIX.shape[0])
    for row in range(points):
        for column in range(points):
            z = X[row, column] + 1j * Y[row, column]
            sigma_min[row, column] = np.linalg.svd(z * identity - MATRIX, compute_uv=False)[-1]
    with np.errstate(divide="ignore"):
        resolvent_norm_2 = 1.0 / sigma_min
    return {
        "A": MATRIX,
        "x": x,
        "y": y,
        "X": X,
        "Y": Y,
        "sigma_min": sigma_min,
        "resolvent_norm_2": resolvent_norm_2,
        "eigenvalues": np.linalg.eigvals(MATRIX),
        "epsilon": np.asarray(epsilon),
        "grid_points_per_axis": np.asarray(points),
        "plot_range": np.asarray(PLOT_RANGE),
        "norm_order": np.asarray(2),
    }


def make_figure(output: str, data_output: str, points: int, epsilon: float) -> None:
    data = compute_pseudospectrum(points, epsilon)
    eigenvalues = np.asarray(data["eigenvalues"], dtype=np.complex128)
    plt = pyplot()
    figure, axes = plt.subplots(figsize=(9, 6))
    axes.contourf(data["X"], data["Y"], data["sigma_min"], levels=[0, epsilon], colors=["tab:blue"], alpha=0.3)
    axes.contour(data["X"], data["Y"], data["sigma_min"], levels=[epsilon], colors=["tab:blue"], linewidths=2)
    axes.scatter(
        eigenvalues.real,
        eigenvalues.imag,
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
    parser.add_argument("--points", type=int, default=300)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--output", default=str(generated_path("fig10_pseudospectrum.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig10_pseudospectrum.npz")))
    args = parser.parse_args(argv)
    make_figure(args.output, args.data_output, args.points, args.epsilon)
    print(f"Saved Figure 10 to {args.output}")


if __name__ == "__main__":
    main()
