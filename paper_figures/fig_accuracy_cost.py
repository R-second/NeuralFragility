"""Section 4 figure: accuracy versus cost of Method 1 and Method 2.

Reads the result files of accuracy_cost_experiment.py and writes a pgfplots
figure with one panel per spectral-radius regime.  For every matrix size n,
Method 1 is a line over the grid sizes M and Method 2 is a single marker.
The vertical axis is the largest relative error of Gamma over all nodes and
matrices; the horizontal axis is the mean time to compute Gamma for all nodes
of one matrix.

Usage:
    python paper_figures/fig_accuracy_cost.py --results DIR --output imgs_tex/accuracy_cost.tex
"""
from __future__ import annotations

import argparse
import os

import numpy as np

REGIMES = (("uniform", r"$\rho(A)\sim 0.95\,U[0,1]$"),
           ("0.99", r"$\rho(A)=0.99$"),
           ("0.999", r"$\rho(A)=0.999$"))
SIZES = (10, 50, 100)
COLORS = {10: "nfblue", 50: "nforange", 100: "nfgreen"}
COLOR_DEFS = r"""\definecolor{nfblue}{HTML}{2A6FDB}
\definecolor{nforange}{HTML}{E07B39}
\definecolor{nfgreen}{HTML}{3A9A5B}
"""
FLOOR = 1e-14  # errors below this (including exact zeros) are drawn at the floor


def load(results: str, n: int, regime: str) -> dict:
    d = np.load(os.path.join(results, f"res_n{n}_{regime}.npz"))
    ref = d["ref_phi"]
    gammas = list(d["gammas"])
    main = f"g{gammas[0]:g}"
    e1 = (ref[:, None, :] / d["m1_phi"] - 1).max(axis=(0, 2))
    e2 = (ref / d[f"m2_level_{main}"] - 1).max()
    return {
        "grid_sizes": d["grid_sizes"],
        "m1_time": d["m1_time"].mean(axis=0),
        "m1_err": np.maximum(e1, FLOOR),
        "m2_time": d[f"m2_time_{main}"].sum(axis=1).mean(),
        "m2_err": max(e2, FLOOR),
    }


def coords(xs, ys) -> str:
    return " ".join(f"({x:.6g},{y:.6g})" for x, y in zip(xs, ys))


def make_tex(results: str) -> str:
    out = [COLOR_DEFS, r"\begin{tikzpicture}"]
    for p, (regime, title) in enumerate(REGIMES):
        opts = [
            "xmode=log", "ymode=log", "width=0.345\\linewidth", "height=0.37\\linewidth",
            f"xmin=1e-4, xmax=200, ymin={FLOOR / 3:g}, ymax=100",
            "ytick={1e-14,1e-10,1e-6,1e-2,1e2}",
            "xtick={1e-3,1e-1,1e1}",
            "tick label style={font=\\footnotesize}", "label style={font=\\small}",
            "title style={font=\\small}", f"title={{{title}}}",
            "xlabel={time per matrix (s)}",
            "grid=major", "major grid style={gray!25}",
            f"at={{({p * 0.325}\\linewidth,0)}}",
        ]
        if p == 0:
            opts.append("ylabel={max.\\ relative error}")
            opts.append("legend to name=accuracycostlegend")
            opts.append("legend columns=3")
            opts.append("legend style={font=\\footnotesize, draw=none, /tikz/every even column/.append style={column sep=6pt}}")
        else:
            opts.append("yticklabels={}")
        out.append("\\begin{axis}[" + ",\n  ".join(opts) + "]")
        out.append("\\addplot[gray, dashed, forget plot] coordinates {(1e-4,1e-2) (200,1e-2)};")
        data = {n: load(results, n, regime) for n in SIZES}
        for n in SIZES:
            r = data[n]
            out.append(f"\\addplot[{COLORS[n]}, thick, mark=*, mark size=1.4pt] coordinates "
                       f"{{{coords(r['m1_time'], r['m1_err'])}}};")
            if p == 0:
                out.append(f"\\addlegendentry{{Method 1, $n={n}$}}")
        for n in SIZES:
            r = data[n]
            out.append(f"\\addplot[{COLORS[n]}, only marks, mark=star, mark size=3.2pt, very thick] coordinates "
                       f"{{{coords([r['m2_time']], [r['m2_err']])}}};")
            if p == 0:
                out.append(f"\\addlegendentry{{Method 2, $n={n}$}}")
        out.append("\\end{axis}")
    out.append(r"\end{tikzpicture}")
    out.append(r"\par\smallskip\pgfplotslegendfromname{accuracycostlegend}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(make_tex(args.results))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
