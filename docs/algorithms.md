# Algorithms and numerical conventions

[Documentation index](README.md) · [Python API](python_api.md)

This page gives enough mathematical context to interpret package inputs and outputs. It is not a substitute for a complete derivation.

## Windowed discrete-time model

For each analysis window, the package estimates a first-order discrete-time linear model:

```text
x(t + 1) ≈ A x(t)
```

`x(t)` contains all channel values at one sample and `A` has shape `(n_channels, n_channels)`. Given current samples `X` and next samples `Y`, the ridge estimator implemented by `estimate_transition_matrix` is:

```text
A = Y Xᵀ (X Xᵀ + λI)⁺
```

where `λ` is `ridge`/`l2_lambda` and `⁺` denotes the pseudoinverse. No intercept is added. No centering or standardization is performed.

The high-level workflow uses 500-ms windows, 125-ms steps, and `λ=1e-3` unless overridden. Durations are converted to sample counts with Python/NumPy rounding.

## Column-structured stability radius

For channel `k`, perturbations are restricted to one column of `A`, conceptually:

```text
A + δ e_kᵀ
```

The raw stability radius is the minimum perturbation norm under this structure that brings the discrete-time system to the stability boundary. Python channel indices are zero-based. The low-level API is intended for stable transition matrices, but it does not independently reject a matrix based on its spectral radius.

A smaller raw stability radius means less structured perturbation is required, so the channel is more vulnerable under the fitted model.

## Neural Fragility normalization

Normalization is applied independently to every window. Let `r[k,w]` be the raw stability radius and:

```text
r_max[w] = max over channels k of r[k,w]
```

The implemented normalized Neural Fragility is:

```text
F[k,w] = (r_max[w] - r[k,w]) / (r_max[w] + 1e-14)
```

Thus a smaller radius maps to higher Neural Fragility, while the channel with the largest radius in each window maps to zero. The implementation does not clip values. With ordinary finite, non-negative radii and a positive maximum, values are within the expected 0-to-1 scale up to the denominator safeguard.

The `1e-14` above belongs only to normalization. It is distinct from the branch-filtering convergence default `epsilon=1e-6`.

## Stability-radius methods

Accepted method names are exactly:

| Method string | Role |
|---|---|
| `"branch filtering method"` | Ordinary workflow default; iteratively maximizes the level objective using generalized-eigenvalue candidates and branch filtering. |
| `"grid search"` | Uniform reference/comparison evaluation over `[0, π]`. |

Both methods ultimately return the reciprocal of the maximum level value. If that maximum is zero, the implementation returns infinity.

Current shared algorithm defaults are:

| Parameter | Default | Used by |
|---|---:|---|
| `gamma` | `0.01` | Branch filtering |
| `epsilon` | `1e-6` | Branch stopping criterion |
| `max_iter` | `20` | Branch iteration cap |
| `grid_points` | `1000` | Grid search |

The ordinary CLI deliberately hides these controls and records them in `metadata.json`. Advanced Python functions expose them explicitly. Numerical experiment scripts may use different values by design.

## Array and time conventions

| Quantity | Convention |
|---|---|
| User CSV | `(n_samples rows, n_channels columns)` |
| Generic in-memory signal | `(n_channels, n_times)` |
| One transition-estimation window | `(n_times, n_channels)` |
| Sliding windows | `(n_windows, n_channels, n_samples_per_window)` |
| Transition matrices | `(n_windows, n_channels, n_channels)` |
| Stability radius / Neural Fragility | `(n_channels, n_windows)` |

Window times are centers in seconds. A CSV time origin is preserved; without a time column, sample time begins at zero. The standard result CSVs transpose the internal arrays so each row is a window and each channel is a column.

## Scientific boundaries

- The generic workflow does not preprocess signals.
- Ridge regularization affects the estimated dynamics and therefore numerical results.
- Grid-search resolution and branch stopping settings can affect numerical accuracy and runtime.
- Neural Fragility is relative across channels within each window; its normalization does not make results across unrelated recordings automatically comparable.
- The software computes a research metric and does not provide clinical diagnosis.
