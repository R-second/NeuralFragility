"""Section 5 analysis: neural fragility of the iEEG recording with both methods.

For every 500-ms window (125-ms step, 30 s before and after seizure onset) the
transition matrix is estimated by ridge regression with a relative coefficient
(lambda = c * trace(X0 X0^T) / n_channels, c = 0.3 by default).  For every
window the script computes, for all channels,

* Method 2 (branch filtering, gamma = 1e-3, at most 20 iterations) and its time,
* Method 1 (all-channel grid search) for the given grid sizes and its time,
* the first-quadrant sampling of EZFragility (s_j = sqrt(1 - w_j^2) + i w_j,
  w_j = j / N, N = 100),
* a reference value from a dense grid on [0, pi] that also contains the
  eigenvalue arguments, refined locally, combined with Method 2,

together with the spectral radius and the one-step R^2 of the fit.  Windows can
be split across processes with --offset/--stride and merged afterwards with
--merge.

Usage:
    python paper_figures/real_ieeg_analysis.py --data-dir DATA --offset 0 --stride 2 --out part0.npz
    python paper_figures/real_ieeg_analysis.py --merge part0.npz part1.npz --out real_ieeg_analysis.npz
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

from config import DEFAULT_GAMMA, DEFAULT_MAX_ITER, DEFAULT_STEP_MS, DEFAULT_WINDOW_MS, PAPER_RELATIVE_RIDGE
from eeg_fragility import calculate_neural_fragility, create_sliding_windows, estimate_transition_matrices
from examples.openneuro_real_data_pipeline import load_and_preprocess_raw
from fragility_algorithm import (
    compute_stability_radius_first_quadrant_all,
    compute_stability_radius_grid_search_all,
    maximize_level_value,
)
from paper_figures.accuracy_cost_experiment import grid_reference

PER_WINDOW = ["rho", "r2", "m2_time", "m1_time", "ez_time"]
PER_CHANNEL = ["m2_phi", "m2_theta", "m2_iters", "m1_phi", "ez_phi", "grid_phi", "grid_theta"]


def load_windows(args):
    ns = SimpleNamespace(data_dir=args.data_dir, subject_prefix="auto",
                         seconds_before=args.seconds_before, seconds_after=args.seconds_after,
                         notch_freq=60.0, notch_width=2.0, highpass_freq=0.5, no_car=False)
    raw, onset, crop_start = load_and_preprocess_raw(ns)
    windows, rel_t = create_sliding_windows(raw, window_size_ms=DEFAULT_WINDOW_MS, step_size_ms=DEFAULT_STEP_MS)
    a = estimate_transition_matrices(windows, relative_l2_lambda=args.relative_ridge)
    r2 = np.array([1 - np.sum((w[:, 1:] - m @ w[:, :-1]) ** 2)
                   / np.sum((w[:, 1:] - w[:, 1:].mean(1, keepdims=True)) ** 2) for w, m in zip(windows, a)])
    return a, rel_t + crop_start, onset, float(raw.info["sfreq"]), list(raw.ch_names), r2


def analyze(args) -> None:
    a_all, times, onset, fs, names, r2_all = load_windows(args)
    idx = np.arange(args.offset, len(a_all), args.stride)
    if args.max_windows:
        idx = idx[: args.max_windows]
    n = a_all.shape[1]
    res = {k: [] for k in PER_WINDOW + PER_CHANNEL}
    t_start = time.perf_counter()
    for count, j in enumerate(idx):
        a = a_all[j]
        rho = np.max(np.abs(np.linalg.eigvals(a)))
        res["rho"].append(rho)
        res["r2"].append(r2_all[j])
        if rho >= 1:
            for k in PER_CHANNEL:
                res[k].append(np.full((len(args.grid_sizes), n) if k == "m1_phi" else n, np.nan))
            for k in ["m2_time", "ez_time"]:
                res[k].append(np.nan)
            res["m1_time"].append(np.full(len(args.grid_sizes), np.nan))
            continue
        t0 = time.perf_counter()
        out = [maximize_level_value(a, k, args.gamma, max_iter=args.max_iter, print_progress=False, epsilon=0.0)
               for k in range(n)]
        res["m2_time"].append(time.perf_counter() - t0)
        res["m2_phi"].append(np.array([o[0] for o in out]))
        res["m2_theta"].append(np.array([o[1] for o in out]))
        res["m2_iters"].append(np.array([o[2][-1]["iter"] for o in out]))
        m1, m1t = [], []
        for m in args.grid_sizes:
            t0 = time.perf_counter()
            radii, _ = compute_stability_radius_grid_search_all(a, num_points=m)
            m1t.append(time.perf_counter() - t0)
            m1.append(1.0 / radii)
        res["m1_phi"].append(np.array(m1))
        res["m1_time"].append(np.array(m1t))
        t0 = time.perf_counter()
        radii_ez, _ = compute_stability_radius_first_quadrant_all(a, num_points=args.ez_points)
        res["ez_time"].append(time.perf_counter() - t0)
        res["ez_phi"].append(1.0 / radii_ez)
        gphi, gtheta = grid_reference(a, num=args.ref_grid)
        res["grid_phi"].append(gphi)
        res["grid_theta"].append(gtheta)
        if count % 20 == 0:
            print(f"window {j} ({count + 1}/{len(idx)}), rho={rho:.4f}, "
                  f"elapsed {time.perf_counter() - t_start:.0f}s", flush=True)
    np.savez_compressed(
        args.out, window_index=idx, times=times[idx], onset=onset, fs=fs,
        channel_names=np.array(names), grid_sizes=np.array(args.grid_sizes), gamma=args.gamma,
        max_iter=args.max_iter, ez_points=args.ez_points, relative_ridge=args.relative_ridge,
        ref_grid=args.ref_grid, transition_matrices=a_all[idx],
        **{k: np.array(v) for k, v in res.items()})
    print("saved", args.out)


def merge(parts: list[str], out: str) -> None:
    ds = [dict(np.load(p, allow_pickle=False)) for p in parts]
    idx = np.concatenate([d["window_index"] for d in ds])
    order = np.argsort(idx)
    merged = {k: v for k, v in ds[0].items() if np.ndim(v) == 0 or k in ("channel_names", "grid_sizes")}
    for k in ["window_index", "times", "transition_matrices"] + PER_WINDOW + PER_CHANNEL:
        merged[k] = np.concatenate([d[k] for d in ds])[order]
    ref = np.fmax(merged["grid_phi"], merged["m2_phi"])
    merged["ref_phi"] = ref
    merged["ref_theta"] = np.where(merged["m2_phi"] >= merged["grid_phi"], merged["m2_theta"], merged["grid_theta"])
    for name, phi in [("m2", merged["m2_phi"]), ("ez", merged["ez_phi"]), ("ref", ref)]:
        merged[f"nf_{name}"] = calculate_neural_fragility((1.0 / phi).T)
    for i, m in enumerate(merged["grid_sizes"]):
        merged[f"nf_m1_{m}"] = calculate_neural_fragility((1.0 / merged["m1_phi"][:, i, :]).T)
    np.savez_compressed(out, **merged)
    print("merged", len(idx), "windows into", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/MNE-epilepsy-ecog-data")
    ap.add_argument("--seconds-before", type=float, default=30.0)
    ap.add_argument("--seconds-after", type=float, default=30.0)
    ap.add_argument("--relative-ridge", type=float, default=PAPER_RELATIVE_RIDGE)
    ap.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    ap.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    ap.add_argument("--grid-sizes", type=int, nargs="+", default=[100, 1000])
    ap.add_argument("--ez-points", type=int, default=100)
    ap.add_argument("--ref-grid", type=int, default=2001)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--merge", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.merge:
        merge(args.merge, args.out)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
