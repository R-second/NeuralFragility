"""Section 5 figure: neural fragility heatmaps of the iEEG recording.

Panels: Method 2 and Method 1 (M = 1000), both searching the whole upper
semicircle, and the first-quadrant sampling of EZFragility, all on the same
transition matrices.

Usage:
    python paper_figures/fig_real_ieeg_heatmaps.py --data real_ieeg_analysis.npz --output imgs/real_ieeg_heatmaps.pdf
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT_FILES = [
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf",
]


def setup_fonts() -> None:
    for f in FONT_FILES:
        try:
            font_manager.fontManager.addfont(f)
        except (FileNotFoundError, RuntimeError):
            pass
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "pdf.fonttype": 42,
    })


def make_figure(data: str, output: str) -> None:
    setup_fonts()
    d = np.load(data)
    t = d["times"] - d["onset"]
    panels = [("nf_m2", "(a) Method 2"),
              ("nf_m1_1000", r"(b) Method 1 ($M=10^3$)"),
              ("nf_ez", "(c) First-quadrant sampling of EZFragility")]
    fig, axes = plt.subplots(3, 1, figsize=(5.77, 6.6), sharex=True, constrained_layout=True)
    n = d["nf_m2"].shape[0]
    extent = (t[0], t[-1], n + 0.5, 0.5)
    for ax, (key, title) in zip(axes, panels):
        im = ax.imshow(d[key], aspect="auto", cmap="turbo", vmin=0.0, vmax=1.0,
                       extent=extent, interpolation="nearest", rasterized=True)
        ax.axvline(0.0, color="white", lw=1.0, ls="--")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Channel")
        ax.set_yticks([1, 20, 40, 60, 80])
    axes[-1].set_xlabel("Time relative to seizure onset (s)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Neural fragility")
    fig.savefig(output, dpi=300)
    print("wrote", output)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    make_figure(args.data, args.output)


if __name__ == "__main__":
    main()
