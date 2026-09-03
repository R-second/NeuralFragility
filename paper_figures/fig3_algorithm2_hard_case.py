"""Figure 3: branch-filtering behavior on the published hard 9x9 matrix."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import DATA_DIR, generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import DATA_DIR, generated_path
from fragility_algorithm import compute_level_value, maximize_level_value
from paper_figures.common import prepare_output, pyplot


def make_figure(
    matrix_file: str,
    output: str,
    data_output: str,
    grid_points: int = 1000,
    gamma: float = 0.01,
    epsilon: float = 1e-10,
    max_iter: int = 20,
) -> None:
    with np.load(matrix_file, allow_pickle=False) as source:
        matrix = source["A"]
    if matrix.shape != (9, 9):
        raise ValueError(f"Expected the published 9x9 matrix, got {matrix.shape}.")
    theta = np.linspace(0.0, np.pi, grid_points)
    objective = np.asarray([compute_level_value(matrix, 0, value) for value in theta])
    final_xi, final_theta, log = maximize_level_value(
        matrix,
        0,
        gamma,
        max_iter=max_iter,
        print_progress=False,
        epsilon=epsilon,
    )

    plt = pyplot()
    figure, axes = plt.subplots(figsize=(10, 7))
    axes.plot(theta, objective, color="black", lw=2.5, label=r"$\phi_1(\theta)$")
    styles = ("--", ":", "-.", (0, (6, 2)), (0, (3, 1, 1, 1)))
    for index, entry in enumerate(log[1:]):
        axes.axhline(entry["level"], color="0.35", ls=styles[index % len(styles)], lw=1.5, label=fr"$\Xi_{index}={entry['level']:.3f}$")
        crossings = np.asarray(entry["crossings"])
        axes.scatter(crossings, np.full(crossings.size, entry["level"]), facecolor="white", edgecolor="black", zorder=5)
        axes.scatter(entry["next_theta"], entry["next_level"], marker="*", s=130, color="black", zorder=6)
    axes.scatter(final_theta, final_xi, marker="D", s=70, facecolor="white", edgecolor="black", linewidth=2, label="Final result", zorder=7)
    axes.set(xlabel=r"$\theta$ [rad]", ylabel=r"Objective value $\phi_1(\theta)$", xlim=(0, np.pi))
    axes.grid(True, alpha=0.3)
    axes.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(prepare_output(output), dpi=300)
    plt.close(figure)

    crossing_counts = np.asarray([len(entry["crossings"]) for entry in log], dtype=int)
    crossing_offsets = np.concatenate(([0], np.cumsum(crossing_counts)))
    all_crossings = np.concatenate([np.asarray(entry["crossings"], dtype=float) for entry in log]) if crossing_offsets[-1] else np.asarray([])
    np.savez_compressed(
        prepare_output(data_output),
        A=matrix,
        theta=theta,
        objective_xi=objective,
        iteration=np.asarray([entry["iter"] for entry in log]),
        iteration_level=np.asarray([entry["level"] for entry in log]),
        next_theta=np.asarray([entry["next_theta"] for entry in log]),
        next_level=np.asarray([entry.get("next_level", entry["level"]) for entry in log]),
        crossings=all_crossings,
        crossing_offsets=crossing_offsets,
        final_xi=np.asarray(final_xi),
        final_theta=np.asarray(final_theta),
        stability_radius=np.asarray(1.0 / final_xi),
        channel_index_zero_based=np.asarray(0),
        display_grid_points=np.asarray(grid_points),
        gamma=np.asarray(gamma),
        epsilon=np.asarray(epsilon),
        max_iter=np.asarray(max_iter),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", default=str(DATA_DIR / "hard_case_matrix2.npz"))
    parser.add_argument("--grid-points", type=int, default=1000)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--output", default=str(generated_path("fig3_algorithm2_hard_case.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig3_algorithm2_hard_case.npz")))
    args = parser.parse_args(argv)
    make_figure(args.matrix, args.output, args.data_output, args.grid_points, max_iter=args.max_iter)
    print(f"Saved Figure 3 to {args.output}")


if __name__ == "__main__":
    main()
