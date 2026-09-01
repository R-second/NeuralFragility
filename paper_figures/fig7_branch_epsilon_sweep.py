"""Figure 7: branch-filtering tolerance runtime and absolute-Xi-error sweep at N=50."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from paper_figures.common import prepare_output, pyplot
from paper_figures.comparison_experiments import collect_comparison


def make_figure(output: str, data_output: str, size: int, trials: int, epsilon_values: tuple[float, ...], reference: int, seed: int, max_iter: int) -> None:
    data = collect_comparison(size, trials, (), epsilon_values, seed, reference, max_iter)
    plt = pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    axes[0].loglog(epsilon_values, data["avg_branch_times"], "*-", color="tab:red", ms=9)
    axes[1].loglog(epsilon_values, data["avg_branch_errors"], "*-", color="tab:red", ms=9)
    axes[0].set(xlabel=r"Tolerance $\epsilon$", ylabel="Computation Time [s]")
    axes[1].set(xlabel=r"Tolerance $\epsilon$", ylabel=r"Absolute error in $\Xi$")
    for axis in axes:
        axis.invert_xaxis()
        axis.grid(True, which="both", ls="--", alpha=0.4)
    figure.tight_layout()
    figure.savefig(prepare_output(output), dpi=300)
    plt.close(figure)
    np.savez_compressed(prepare_output(data_output), **data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epsilon-values", type=float, nargs="+", default=[1e-1, 1e-2, 1e-3, 1e-4, 1e-6])
    parser.add_argument("--reference-grid-points", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--output", default=str(generated_path("fig7_branch_epsilon_sweep.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig7_branch_epsilon_sweep.npz")))
    args = parser.parse_args(argv)
    make_figure(args.output, args.data_output, args.size, args.trials, tuple(args.epsilon_values), args.reference_grid_points, args.seed, args.max_iter)
    print(f"Saved Figure 7 to {args.output}")


if __name__ == "__main__":
    main()
