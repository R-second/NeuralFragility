"""Figure 4: render the published N=10,50,100 computation-time/error comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from paper_figures._bootstrap import DATA_DIR, generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import DATA_DIR, generated_path
from paper_figures.common import prepare_output, pyplot


def make_figure(
    output: str,
    data_output: str,
    data_dir: str | Path = DATA_DIR,
) -> None:
    data_dir = Path(data_dir)
    sizes = (10, 50, 100)
    records = []
    for size in sizes:
        with np.load(data_dir / f"comparison_results_N{size}.npz", allow_pickle=False) as data:
            record = {key: data[key].copy() for key in data.files}
        if int(record["reference_grid_points"]) != 10_000 or str(record["error_metric"]) != "absolute_error_in_xi":
            raise ValueError("Published comparison asset does not use the required reference/error definition.")
        records.append(record)

    plt = pyplot()
    figure, axes = plt.subplots(figsize=(9, 6.5))
    styles = ("-", "--", ":")
    for style, size, data in zip(styles, sizes, records):
        axes.loglog(data["avg_grid_times"], data["avg_grid_errors"], "o" + style, color="tab:blue", alpha=0.75, label=f"Grid Search N={size}")
        axes.loglog(data["avg_branch_times"], data["avg_branch_errors"], "*" + style, color="tab:red", ms=10, alpha=0.75, label=f"Branch Filtering N={size}")
    axes.set(xlabel="Computation Time [s]", ylabel=r"Absolute error in $\Xi$")
    axes.grid(True, which="both", ls="--", alpha=0.4)
    axes.legend(ncol=2, fontsize=9)
    figure.tight_layout()
    figure.savefig(prepare_output(output), dpi=300)
    plt.close(figure)

    np.savez_compressed(
        prepare_output(data_output),
        sizes=np.asarray(sizes),
        grid_resolutions=np.stack([data["grid_resolutions"] for data in records]),
        epsilon_values=np.stack([data["epsilon_values"] for data in records]),
        avg_grid_times=np.stack([data["avg_grid_times"] for data in records]),
        avg_grid_errors=np.stack([data["avg_grid_errors"] for data in records]),
        avg_branch_times=np.stack([data["avg_branch_times"] for data in records]),
        avg_branch_errors=np.stack([data["avg_branch_errors"] for data in records]),
        reference_grid_points=np.asarray(10_000),
        error_metric=np.asarray("absolute_error_in_xi"),
        source=np.asarray(
            "published_converted_assets"
            if data_dir.resolve() == DATA_DIR.resolve()
            else "recomputed_assets"
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output", default=str(generated_path("fig4_time_error_comparison.png")))
    parser.add_argument("--data-output", default=str(generated_path("fig4_time_error_comparison.npz")))
    args = parser.parse_args(argv)
    make_figure(args.output, args.data_output, args.data_dir)
    print(f"Saved Figure 4 to {args.output}")


if __name__ == "__main__":
    main()
