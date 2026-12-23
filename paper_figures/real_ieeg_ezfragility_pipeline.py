"""Appendix E: the default EZFragility pipeline on the Section 5 recording.

Reimplements calcAdjFrag of the R package EZFragility 2.1.1 with its default
settings (lambda = NULL, nSearch = 100):

* all signals are divided by 10^floor(log10(max(data))),
* row i of A is fitted by ridge regression with coefficient
  n * lambda / rms(y_i), where n is the number of time steps and y_i is the
  next-step signal of channel i,
* lambda starts at 1e-4 and is increased by 20 bisection steps in [1e-4, 10]
  only when A is unstable,
* the minimum-norm perturbation is searched on the first quadrant
  (s_j = sqrt(1 - w_j^2) + i w_j, w_j = j / 100),

on the same 500-ms windows (125-ms step) as real_ieeg_analysis.py.  The same
matrices are then searched over the whole upper semicircle with Method 1
(M = 1000).

Usage:
    python paper_figures/real_ieeg_ezfragility_pipeline.py --data-dir DATA --out ezfragility_pipeline.npz
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

try:
    from paper_figures import _bootstrap  # noqa: F401
except ImportError:  # run as a script from the repository root
    import _bootstrap  # noqa: F401

from config import DEFAULT_STEP_MS, DEFAULT_WINDOW_MS
from eeg_fragility import calculate_neural_fragility, create_sliding_windows
from examples.openneuro_real_data_pipeline import load_and_preprocess_raw
from fragility_algorithm import compute_stability_radius_first_quadrant_all, compute_stability_radius_grid_search_all


def ezfragility_ridge(xt: np.ndarray, xtp1: np.ndarray, lam: float) -> tuple[np.ndarray, bool]:
    """Ridge fit of EZFragility (R/rigde.r, function ridge)."""
    u, d, vt = np.linalg.svd(xt, full_matrices=False)
    p, n = xt.shape
    vty = vt @ xtp1.T
    a = np.empty((p, p))
    for i in range(p):
        coef = n * lam * np.sum(xtp1[i] ** 2 / n) ** -0.5
        a[i] = u @ ((d / (d ** 2 + coef)) * vty[:, i])
    return a, bool(np.max(np.abs(np.linalg.eigvals(a))) < 1.0)


def ezfragility_ridge_search(xt: np.ndarray, xtp1: np.ndarray) -> tuple[np.ndarray, float]:
    """Default lambda search of EZFragility (R/rigde.r, function ridgeSearch)."""
    low = lam = 1e-4
    high = 10.0
    a, stable = ezfragility_ridge(xt, xtp1, lam)
    if not stable:
        for _ in range(20):
            mid = 0.5 * (low + high)
            a_mid, stable_mid = ezfragility_ridge(xt, xtp1, mid)
            if stable_mid:
                high = lam = mid
                a = a_mid
            else:
                low = mid
    return a, lam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/MNE-epilepsy-ecog-data")
    ap.add_argument("--grid-points", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ns = SimpleNamespace(data_dir=args.data_dir, subject_prefix="auto", seconds_before=30.0, seconds_after=30.0,
                         notch_freq=60.0, notch_width=2.0, highpass_freq=0.5, no_car=False)
    raw, onset, crop_start = load_and_preprocess_raw(ns)
    scaling = 10.0 ** np.floor(np.log10(np.max(raw.get_data())))
    windows, rel_t = create_sliding_windows(raw, window_size_ms=DEFAULT_WINDOW_MS, step_size_ms=DEFAULT_STEP_MS)
    t = rel_t + crop_start - onset

    keys = ["lam", "rho", "r2", "phi_ez", "phi_full", "theta_full"]
    res = {k: [] for k in keys}
    for w in windows:
        w = w / scaling
        xt, xtp1 = w[:, :-1], w[:, 1:]
        a, lam = ezfragility_ridge_search(xt, xtp1)
        r_ez, _ = compute_stability_radius_first_quadrant_all(a, num_points=100)
        r_full, theta = compute_stability_radius_grid_search_all(a, args.grid_points)
        res["lam"].append(lam)
        res["rho"].append(np.max(np.abs(np.linalg.eigvals(a))))
        res["r2"].append(1 - np.sum((xtp1 - a @ xt) ** 2) / np.sum((xtp1 - xtp1.mean(1, keepdims=True)) ** 2))
        res["phi_ez"].append(1.0 / r_ez)
        res["phi_full"].append(1.0 / np.asarray(r_full))
        res["theta_full"].append(np.asarray(theta))
    res = {k: np.asarray(v) for k, v in res.items()}

    pre, post = t < 0, t >= 0
    ratio = res["phi_full"] / res["phi_ez"]
    nf_ez = calculate_neural_fragility((1.0 / res["phi_ez"]).T)
    nf_full = calculate_neural_fragility((1.0 / res["phi_full"]).T)
    agree = nf_ez.argmax(0) == nf_full.argmax(0)
    theta = res["theta_full"]
    print(f"lambda values: {np.unique(res['lam'])}, all stable: {bool(np.all(res['rho'] < 1))}")
    print(f"median spectral radius: before onset {np.median(res['rho'][pre]):.2f}, after {np.median(res['rho'][post]):.2f}")
    print(f"median R^2:             before onset {np.median(res['r2'][pre]):.2f}, after {np.median(res['r2'][post]):.2f}")
    print(f"maximum at theta = 0: {100 * np.mean(theta == 0):.1f}%, in (pi/2, pi]: {100 * np.mean(theta > np.pi / 2):.1f}%")
    print(f"first-quadrant overestimate of Gamma: median {np.median(ratio):.1f}, max {ratio.max():.3g}")
    print(f"most fragile channel agrees: {100 * agree.mean():.1f}% of windows")
    if args.out:
        np.savez_compressed(args.out, times=t, **res)


if __name__ == "__main__":
    main()
