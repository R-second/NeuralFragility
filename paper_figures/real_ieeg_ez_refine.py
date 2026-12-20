"""Section 5: first-quadrant sampling of EZFragility with more sample points.

Recomputes the first-quadrant estimate (s_j = sqrt(1 - w_j^2) + i w_j,
w_j = j / N) for a larger N on the same transition matrices as
real_ieeg_analysis.py and compares it with the reference stored in the output
of that script.  Used for the N = 1000 row of Table 3 and for the check with
N = 10000 on every tenth window.

Usage:
    python paper_figures/real_ieeg_ez_refine.py --analysis paper_figures/data/real_ieeg_analysis.npz --points 1000
    python paper_figures/real_ieeg_ez_refine.py --analysis paper_figures/data/real_ieeg_analysis.npz --points 10000 --stride 10
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import numpy as np

try:
    from paper_figures import _bootstrap  # noqa: F401
except ImportError:  # run as a script from the repository root
    import _bootstrap  # noqa: F401

from eeg_fragility import calculate_neural_fragility
from fragility_algorithm import compute_stability_radius_first_quadrant_all


def load_matrices(args, analysis) -> np.ndarray:
    if args.matrices:
        with np.load(args.matrices) as source:
            return source["transition_matrices"]
    from paper_figures.real_ieeg_analysis import load_windows

    ns = SimpleNamespace(data_dir=args.data_dir, seconds_before=30.0, seconds_after=30.0,
                         relative_ridge=float(analysis["relative_ridge"]))
    matrices = load_windows(ns)[0]
    return matrices[analysis["window_index"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True, help="output of real_ieeg_analysis.py")
    ap.add_argument("--points", type=int, default=1000)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--data-dir", default="data/MNE-epilepsy-ecog-data")
    ap.add_argument("--matrices", default=None,
                    help="optional npz with the transition matrices, to skip re-estimating them")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    analysis = np.load(args.analysis)
    matrices = load_matrices(args, analysis)
    idx = np.arange(0, matrices.shape[0], args.stride)
    phi = []
    t0 = time.perf_counter()
    for j in idx:
        radii, _ = compute_stability_radius_first_quadrant_all(matrices[j], num_points=args.points)
        phi.append(1.0 / radii)
    seconds = (time.perf_counter() - t0) / len(idx)
    phi = np.asarray(phi)

    ref = analysis["ref_phi"][idx]
    err = ref / phi - 1.0
    nf = calculate_neural_fragility((1.0 / phi).T)
    nf_ref = calculate_neural_fragility((1.0 / ref).T)
    agree = np.mean(nf.argmax(0) == nf_ref.argmax(0))
    print(f"N = {args.points}, {len(idx)} windows")
    print(f"  largest relative error of Gamma: {err.max():.1f}")
    print(f"  relative errors above 1%:        {100 * np.mean(err > 0.01):.1f}%")
    print(f"  most fragile channel agrees:     {100 * agree:.1f}%")
    print(f"  median ratio to the reference:   {np.median(1.0 + err):.2f}")
    print(f"  time per window:                 {seconds:.3f} s")
    if args.out:
        np.savez_compressed(args.out, window_index=idx, points=args.points, phi=phi, seconds_per_window=seconds)


if __name__ == "__main__":
    main()
