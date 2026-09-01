"""Figure 6: grid-resolution runtime and absolute-Xi-error sweep at N=50."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from paper_figures.common import prepare_output, pyplot
from paper_figures.comparison_experiments import collect_comparison


def make_figure(output: str, data_output: str, size: int, trials: int, resolutions: tuple[int, ...], reference: int, seed: int) -> None:
    data = collect_comparison(size, trials, resolutions, (), seed, reference)
    plt = pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    axes[0].loglog(resolutions, data["avg_grid_times"], "o-", color="tab:blue")
    axes[1].loglog(resolutions, data["avg_grid_errors"], "o-", color="tab:blue")
    axes[0].set(xlabel="Grid Points M", ylabel="Computation Time [s]")
    axes[1].set(xlabel="Grid Points M", ylabel=r"Absolute error in $\Xi$")
    for axis in axes:
        axis.grid(True, which="both", ls="--", alpha=0.4)
    figure.tight_layout()
    figure.savefig(prepare_output(output), dpi=300)
    plt.close(figure)
    np.savez_compressed(prepare_output(data_output), **data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--grid-resolutions", type=int, nargs="+", default=[100, 300, 1000, 3000, 6000])
    parser.add_argument("--reference-grid-points", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", default=str(generated_path("fig6_grid_resolution_sweep.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig6_grid_resolution_sweep.npz")))
    args = parser.parse_args(argv)
    make_figure(args.output, args.data_output, args.size, args.trials, tuple(args.grid_resolutions), args.reference_grid_points, args.seed)
    print(f"Saved Figure 6 to {args.output}")


if __name__ == "__main__":
    main()
