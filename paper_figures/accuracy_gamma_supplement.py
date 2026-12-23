"""Add Method 2 runs for further gamma values to a result of accuracy_cost_experiment.py.

The random matrices are regenerated with the same seed, so the new runs use
exactly the matrices of the original file.  The reference is updated to the
larger of the stored reference and the new Method 2 levels (every level is a
value of phi_k at some angle, hence a lower bound of the maximum).

Usage:
    OPENBLAS_NUM_THREADS=1 python paper_figures/accuracy_gamma_supplement.py \
        --results results_n100_0.99.npz --gammas 1e-2 1e-1 --out results_n100_0.99.npz
"""
from __future__ import annotations

import argparse

import numpy as np

try:
    from paper_figures import _bootstrap  # noqa: F401
except ImportError:  # run as a script from the repository root
    import _bootstrap  # noqa: F401

from paper_figures.accuracy_cost_experiment import SEEDS, make_matrix, method2_runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--gammas", type=float, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with np.load(args.results) as source:
        res = {key: source[key] for key in source.files}
    n, regime = int(res["n"]), str(res["regime"])
    trials = len(res["rho"])
    rng = np.random.default_rng(SEEDS[regime] * 1000 + n)
    matrices = [make_matrix(rng, n, regime) for _ in range(trials)]
    rho = np.array([np.max(np.abs(np.linalg.eigvals(a))) for a in matrices])
    if not np.allclose(rho, res["rho"]):
        raise ValueError("Regenerated matrices do not match the stored ones.")

    for gamma in args.gammas:
        runs = [method2_runs(a, gamma) for a in matrices]
        for key in ["level", "time", "iters"]:
            res[f"m2_{key}_g{gamma:g}"] = np.array([run[key] for run in runs])
        res["m2ref_phi"] = np.maximum(res["m2ref_phi"], res[f"m2_level_g{gamma:g}"])
        res["ref_phi"] = np.maximum(res["ref_phi"], res[f"m2_level_g{gamma:g}"])
        error = np.max(np.abs(res["ref_phi"] / res[f"m2_level_g{gamma:g}"] - 1.0))
        print(f"n={n}, regime={regime}, gamma={gamma:g}: largest relative error {error:.2e}", flush=True)
    res["gammas"] = np.array(sorted(set(res["gammas"].tolist()) | set(args.gammas), reverse=False))
    np.savez(args.out, **res)


if __name__ == "__main__":
    main()
