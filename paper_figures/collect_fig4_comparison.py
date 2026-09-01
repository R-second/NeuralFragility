"""Recompute Figure 4 comparison data instead of using published timing assets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from paper_figures.comparison_experiments import collect_comparison


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 50, 100])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--grid-resolutions", type=int, nargs="+", default=[100, 300, 1000, 3000, 6000])
    parser.add_argument("--epsilon-values", type=float, nargs="+", default=[1e-1, 1e-3, 1e-6])
    parser.add_argument("--reference-grid-points", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--output-dir", default=str(generated_path("fig4_recomputed")))
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for offset, size in enumerate(args.sizes):
        data = collect_comparison(
            size,
            args.trials,
            tuple(args.grid_resolutions),
            tuple(args.epsilon_values),
            args.seed + offset,
            args.reference_grid_points,
            args.max_iter,
        )
        path = output_dir / f"comparison_results_N{size}.npz"
        np.savez_compressed(path, **data)
        print(f"Saved recomputed N={size} data to {path}")


if __name__ == "__main__":
    main()
