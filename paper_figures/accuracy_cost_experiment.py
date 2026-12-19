"""Accuracy and cost of Method 1 (grid search) and Method 2 (branch filtering).

Random stable matrices A = c * G / rho(G) with standard Gaussian G and
  regime "uniform": c = 0.95 u, u ~ U[0, 1]
  regime "0.99":    c = 0.99
  regime "0.999":   c = 0.999
For every matrix, the stability radius Gamma(A, k) is computed for all nodes k.

Reference: phi*_k = max(Method 2 for all gamma values run, dense grid on [0, pi]
plus eigenvalue angles plus bounded local refinement), Gamma_ref = 1 / phi*_k.

Method 1: all-node grid search with one matrix inversion per grid point.
Method 2: branch filtering per node with the default stopping rule (stop when
no midpoint improves the level, at most DEFAULT_MAX_ITER iterations), for one or
more values of gamma; the first gamma is the main setting.

Usage:
    OPENBLAS_NUM_THREADS=1 python paper_figures/accuracy_cost_experiment.py \
        --n 50 --regime 0.99 --trials 20 --gammas 1e-3 1e-2 1e-1 --out results_n50_0.99.npz
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import minimize_scalar

try:
    from paper_figures import _bootstrap  # noqa: F401
except ImportError:  # run as a script from the repository root
    import _bootstrap  # noqa: F401

from config import DEFAULT_MAX_ITER
from fragility_algorithm import (
    _levels_all_channels,
    compute_level_value,
    compute_stability_radius_grid_search_all,
    maximize_level_value,
)

GRID_SIZES = (100, 300, 1000, 3000, 10000)
REF_GRID = 20001
SEEDS = {"uniform": 101, "0.99": 102, "0.999": 103}


def make_matrix(rng: np.random.Generator, n: int, regime: str) -> np.ndarray:
    g = rng.standard_normal((n, n))
    rho = np.max(np.abs(np.linalg.eigvals(g)))
    c = 0.95 * rng.uniform() if regime == "uniform" else float(regime)
    return c * g / rho


def grid_reference(a: np.ndarray, n_local: int = 3, num: int = REF_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Dense grid + eigenvalue angles + bounded refinement, all nodes."""
    n = a.shape[0]
    ang = np.angle(np.linalg.eigvals(a))
    ang = ang[(ang > 0) & (ang < np.pi)]
    extra = np.concatenate([ang, ang * (1 - 1e-4), np.minimum(ang * (1 + 1e-4), np.pi)])
    thetas = np.unique(np.concatenate([np.linspace(0.0, np.pi, num), extra]))
    points = np.exp(1j * thetas)
    points[0], points[-1] = 1.0, -1.0
    levels = _levels_all_channels(a, points)
    best = levels.max(axis=0)
    best_theta = thetas[levels.argmax(axis=0)]
    for k in range(n):
        col = levels[:, k]
        interior = np.where((col[1:-1] >= col[:-2]) & (col[1:-1] >= col[2:]))[0] + 1
        for i in interior[np.argsort(col[interior])[::-1][:n_local]]:
            res = minimize_scalar(
                lambda t: -compute_level_value(a, k, t),
                bounds=(thetas[i - 1], thetas[i + 1]),
                method="bounded",
                options={"xatol": 1e-13},
            )
            if -res.fun > best[k]:
                best[k], best_theta[k] = -res.fun, res.x
    return best, best_theta


def method2_runs(a: np.ndarray, gamma: float) -> dict:
    n = a.shape[0]
    lv, tm, it = np.empty(n), np.empty(n), np.empty(n)
    for k in range(n):
        level, _, log = maximize_level_value(a, k, gamma, max_iter=DEFAULT_MAX_ITER,
                                             print_progress=False, epsilon=0.0)
        lv[k], tm[k], it[k] = level, log[-1]["elapsed"], log[-1]["iter"]
    return {"level": lv, "time": tm, "iters": it}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--regime", choices=list(SEEDS), required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--gammas", type=float, nargs="*", default=[1e-3],
                    help="gamma values for Method 2; the first is the main setting")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(SEEDS[args.regime] * 1000 + args.n)
    res: dict[str, list] = {key: [] for key in
                            ["rho", "ref_phi", "ref_theta", "grid_phi", "m2ref_phi",
                             "m1_phi", "m1_time", "ref_time"]}
    for g in args.gammas:
        for key in ["m2_level", "m2_time", "m2_iters"]:
            res[f"{key}_g{g:g}"] = []
    for trial in range(args.trials):
        a = make_matrix(rng, args.n, args.regime)
        res["rho"].append(np.max(np.abs(np.linalg.eigvals(a))))
        t0 = time.perf_counter()
        gphi, gtheta = grid_reference(a)
        res["ref_time"].append(time.perf_counter() - t0)
        m1_phi, m1_time = [], []
        for m in GRID_SIZES:
            t0 = time.perf_counter()
            radii, _ = compute_stability_radius_grid_search_all(a, num_points=m)
            m1_time.append(time.perf_counter() - t0)
            m1_phi.append(1.0 / radii)
        res["m1_phi"].append(m1_phi)
        res["m1_time"].append(m1_time)
        m2ref = None
        for g in args.gammas:
            out = method2_runs(a, g)
            res[f"m2_level_g{g:g}"].append(out["level"])
            res[f"m2_time_g{g:g}"].append(out["time"])
            res[f"m2_iters_g{g:g}"].append(out["iters"])
            m2ref = out["level"] if m2ref is None else np.maximum(m2ref, out["level"])
        res["grid_phi"].append(gphi)
        res["m2ref_phi"].append(m2ref)
        ref = np.maximum(gphi, m2ref)
        res["ref_phi"].append(ref)
        res["ref_theta"].append(np.where(m2ref >= gphi, np.nan, gtheta))
        print(f"trial {trial}: rho={res['rho'][-1]:.4f}, "
              f"grid-vs-M2ref max rel diff {np.max(np.abs(gphi / m2ref - 1)):.1e}", flush=True)
    np.savez(args.out, n=args.n, regime=args.regime, grid_sizes=GRID_SIZES,
             gammas=np.array(args.gammas), **{k: np.array(v) for k, v in res.items()})


if __name__ == "__main__":
    main()
