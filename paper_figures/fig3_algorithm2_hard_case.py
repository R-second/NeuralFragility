"""Figure 3: branch-filtering behavior on the published hard 9x9 matrix."""

from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures._bootstrap import DATA_DIR, generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import DATA_DIR, generated_path
from fragility_algorithm import DEFAULT_EPSILON, DEFAULT_GAMMA, compute_level_value, maximize_level_value
from paper_figures.common import prepare_output, pyplot


FONT_FILES = [
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf",
]


def _setup_style(plt) -> None:
    from matplotlib import font_manager

    for font_file in FONT_FILES:
        try:
            font_manager.fontManager.addfont(font_file)
        except (FileNotFoundError, RuntimeError):
            pass
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_figure(
    matrix_file: str,
    output: str,
    data_output: str,
    grid_points: int = 1000,
    gamma: float = DEFAULT_GAMMA,
    epsilon: float = DEFAULT_EPSILON,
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

    # Xi_t is the level used at iteration t + 1 (log[0] only records the start).
    levels = [float(entry["level"]) for entry in log[1:]]
    # Point at which each Xi_t was attained: the better endpoint for Xi_0,
    # and the midpoint chosen in the previous iteration for t >= 1.
    attained = [(float(log[0]["next_theta"]), levels[0])] if levels else []
    for entry in log[1:-1]:
        if "next_level" in entry:
            attained.append((float(entry["next_theta"]), float(entry["next_level"])))

    plt = pyplot()
    _setup_style(plt)
    figure, axes = plt.subplots(figsize=(5.77, 4.3))
    axes.plot(theta, objective, color="black", lw=1.4, label=r"$\varphi_1(\theta)$", zorder=3)
    styles = (":", "-.", "--", (0, (3, 1, 1, 1, 1, 1)), (0, (8, 2, 2, 2)))
    crossing_markers = ("s", "^", "o", "v", "D")
    for index, level in enumerate(levels):
        name = fr"\Xi_{{{index}}}"
        if index == len(levels) - 1:
            name += r"=\Xi_{\mathrm{final}}"
        axes.axhline(level, color="0.3", ls=styles[index % len(styles)], lw=1.0,
                     label=fr"${name}={level:.5f}$", zorder=2)
        crossings = np.asarray(log[index + 1]["crossings"], dtype=float)
        if index < len(levels) - 1 and crossings.size:
            axes.scatter(crossings, np.full(crossings.size, level), s=18,
                         marker=crossing_markers[index % len(crossing_markers)],
                         facecolor="white", edgecolor="black", linewidth=0.8, zorder=5)
    for index, (point_theta, point_level) in enumerate(attained[:-1] if len(attained) == len(levels) else attained):
        axes.scatter(point_theta, point_level, marker="*", s=70, color="black", zorder=6)
    axes.scatter(final_theta, final_xi, marker="D", s=40, facecolor="white", edgecolor="black",
                 linewidth=1.2, label="Final maximizer", zorder=7)
    offsets = [(-40, 22), (-45, 18), (40, -22), (-55, -18), (20, -12)]
    for index, (point_theta, point_level) in enumerate(attained):
        text = fr"$\Xi_{{{index}}}$"
        dx, dy = offsets[index % len(offsets)]
        axes.annotate(text, (point_theta, point_level), xytext=(dx, dy), textcoords="offset points",
                      ha="center", va="center",
                      bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="black", lw=0.6),
                      arrowprops=dict(arrowstyle="-", color="black", lw=0.6), zorder=8)
    axes.set_xlim(0, np.pi)
    axes.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    axes.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    axes.set_xlabel(r"$\theta$")
    axes.set_ylabel(r"$\varphi_1(\theta)$")
    axes.grid(True, color="0.85", lw=0.6)
    axes.legend(loc="upper left", fontsize=10, framealpha=1.0, edgecolor="black", handlelength=2.6)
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
    parser.add_argument("--output", default=str(generated_path("fig3_algorithm2_hard_case.pdf")))
    parser.add_argument("--data-output", default=str(generated_path("fig3_algorithm2_hard_case.npz")))
    args = parser.parse_args(argv)
    make_figure(args.matrix, args.output, args.data_output, args.grid_points, max_iter=args.max_iter)
    print(f"Saved Figure 3 to {args.output}")


if __name__ == "__main__":
    main()
