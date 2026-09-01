# Reproducing numerical paper figures

[Documentation index](README.md) · [Algorithms and conventions](algorithms.md)

The reproducibility workflow covers Figures 3–11. Figures 1 and 2 are conceptual schematics and have no reproduction scripts.

Run scripts from the repository root after installing the package. Outputs default to `paper_figures/generated/`; most scripts save both a PNG and an NPZ containing the values used for plotting.

## Figure map

| Figure | Script and purpose | Inputs | Default outputs | Cost |
|---|---|---|---|---|
| 3 | [`fig3_algorithm2_hard_case.py`](../paper_figures/fig3_algorithm2_hard_case.py): branch-filtering levels on a hard 9×9 case | `paper_figures/data/hard_case_matrix2.npz` | `fig3_algorithm2_hard_case.png/.npz` | Fast |
| 4 | [`fig4_time_error_comparison.py`](../paper_figures/fig4_time_error_comparison.py): time/error comparison for `N=10,50,100` | Three curated `comparison_results_N*.npz` assets | `fig4_time_error_comparison.png/.npz` | Fast rendering |
| 5 | [`fig5_runtime_scatter.py`](../paper_figures/fig5_runtime_scatter.py): Grid Search versus Branch Filtering runtime scatter | Generated stable random matrices | `fig5_runtime_scatter.png/.npz` | Expensive; timings are machine-dependent |
| 6 | [`fig6_grid_resolution_sweep.py`](../paper_figures/fig6_grid_resolution_sweep.py): Grid Search resolution sweep | Generated stable random matrices | `fig6_grid_resolution_sweep.png/.npz` | Moderate to expensive; timings are machine-dependent |
| 7 | [`fig7_branch_epsilon_sweep.py`](../paper_figures/fig7_branch_epsilon_sweep.py): branch tolerance sweep | Generated stable random matrices | `fig7_branch_epsilon_sweep.png/.npz` | Moderate to expensive; timings are machine-dependent |
| 8 | [`fig8_real_ieeg_grid.py`](../paper_figures/fig8_real_ieeg_grid.py): real-iEEG heatmap using Grid Search | Local BrainVision/BIDS data | `fig8_real_ieeg_grid.png/.npz` | Expensive; real data required |
| 9 | [`fig9_real_ieeg_branch.py`](../paper_figures/fig9_real_ieeg_branch.py): real-iEEG heatmap using Branch Filtering | Local BrainVision/BIDS data | `fig9_real_ieeg_branch.png/.npz` | Expensive; real data required |
| 10 | [`fig10_pseudospectrum.py`](../paper_figures/fig10_pseudospectrum.py): operator-2-norm pseudospectrum | Matrix embedded in script | `fig10_pseudospectrum.png/.npz` | Fast to moderate |
| 11 | [`fig11_column_structured_perturbation.py`](../paper_figures/fig11_column_structured_perturbation.py): structured perturbation eigenvalues | Matrix embedded in script | `fig11_column_structured_perturbation.png/.npz` | Moderate |

Every script supports `--help`, `--output`, and `--data-output` where it renders a figure.

## Curated assets and Figure 4 recomputation

Safe curated assets live under [`paper_figures/data/`](../paper_figures/data/). [`SOURCES.json`](../paper_figures/data/SOURCES.json) records their conversion origins and SHA-256 digests.

Figure 4 normally renders the curated comparison assets, preserving measured timing data without rerunning the expensive experiment:

```bash
python paper_figures/fig4_time_error_comparison.py
```

To recompute comparison assets from scratch:

```bash
python paper_figures/collect_fig4_comparison.py
python paper_figures/fig4_time_error_comparison.py \
  --data-dir paper_figures/generated/fig4_recomputed
```

The collector defaults to 100 trials for each of `N=10,50,100`, Grid Search resolutions `100,300,1000,3000,6000`, branch tolerances `1e-1,1e-3,1e-6`, and a Grid Search reference of 10,000 points. Recomputed timings depend on hardware, software versions, and system load.

## Per-figure notes

- **Figure 3:** uses column index 0, a 1,000-point display grid, `gamma=0.01`, `epsilon=1e-10`, and `max_iter=20`.
- **Figure 4:** renders absolute error in the level value `Xi` relative to Grid Search with 10,000 points.
- **Figure 5:** defaults to 500 trials for each size, Grid Search `M=1000`, Branch Filtering `epsilon=1e-6`, and seed 0.
- **Figure 6:** defaults to `N=50`, 20 trials, five grid resolutions, reference `M=10000`, and seed 1.
- **Figure 7:** defaults to `N=50`, 20 trials, `epsilon=1e-1,1e-2,1e-3,1e-4,1e-6`, reference `M=10000`, and seed 2.
- **Figures 8 and 9:** share the preprocessing implementation described in [Real-data workflow](real_data.md), but their figure wrapper defaults to `data/MNE-epilepsy-ecog-data`, crops to 30 seconds before and after onset, and uses all windows. Figure 8 uses Grid Search with 100 points. Figure 9 uses Branch Filtering with `epsilon=1e-6`, `gamma=0.01`, and `max_iter=20`. Their NPZ files include the figure-specific analysis and preprocessing settings.
- **Figure 10:** computes the standard operator 2-norm resolvent through `1 / sigma_min(zI - A)` on a 300×300 grid with `epsilon=0.05`.
- **Figure 11:** perturbs Python column index 1, the mathematical second column, using 20,000 real samples with radius below 0.73 and seed 0. It also records a 10,000-point grid stability-radius check.

## Example commands

```bash
python paper_figures/fig3_algorithm2_hard_case.py
python paper_figures/fig10_pseudospectrum.py
python paper_figures/fig11_column_structured_perturbation.py
```

Use reduced trial/sample options for smoke testing expensive scripts. Do not compare runtime values across machines without recording the environment.
