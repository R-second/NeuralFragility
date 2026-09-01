"""Figure 5: grid-search versus branch-filtering runtime scatter."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from paper_figures.common import prepare_output, pyplot
from paper_figures.comparison_experiments import collect_runtime_scatter


def make_figure(
    output: str,
    data_output: str,
    sizes: tuple[int, ...],
    trials: int,
    grid_points: int,
    epsilon: float,
    seed: int,
    max_iter: int,
) -> None:
    data = collect_runtime_scatter(sizes, trials, grid_points, epsilon, seed, max_iter)
    plt = pyplot()
    figure, axes = plt.subplots(figsize=(7.5, 6))
    for index, size in enumerate(sizes):
        axes.scatter(data["grid_times"][index], data["branch_times"][index], alpha=0.7, label=f"N={size}")
    maximum = float(max(np.max(data["grid_times"]), np.max(data["branch_times"])))
    axes.plot([0, maximum], [0, maximum], "k--", lw=1, label="equal runtime")
    axes.set(xlabel=f"Grid Search Time [s] (M={grid_points})", ylabel=fr"Branch Filtering Time [s] ($\epsilon={epsilon:.0e}$)")
    axes.grid(True, alpha=0.35)
    axes.legend()
    figure.tight_layout()
    figure.savefig(prepare_output(output), dpi=300)
    plt.close(figure)
    np.savez_compressed(prepare_output(data_output), **data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 50, 100])
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--grid-points", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--output", default=str(generated_path("fig5_runtime_scatter.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig5_runtime_scatter.npz")))
    args = parser.parse_args(argv)
    make_figure(args.output, args.data_output, tuple(args.sizes), args.trials, args.grid_points, args.epsilon, args.seed, args.max_iter)
    print(f"Saved Figure 5 to {args.output}")


if __name__ == "__main__":
    main()
