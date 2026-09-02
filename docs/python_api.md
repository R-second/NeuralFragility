# Python API

[Documentation index](README.md) · [Algorithms and conventions](algorithms.md) · [Result files](results.md)

The package exports a small high-level workflow plus lower-level numerical functions. Examples below assume repository installation with `python -m pip install .`.

## High-level API

### `load_csv_timeseries`

```python
load_csv_timeseries(path, *, fs=None) -> TimeSeriesData
```

Loads and validates a header-based CSV. Input rows are samples and columns are channels; `TimeSeriesData.data` is transposed to `(n_channels, n_samples)`. See the complete [CSV contract](csv_input.md).

```python
from NeuralFragility import load_csv_timeseries

data = load_csv_timeseries("data.csv", fs=1000)
print(data.data.shape)
print(data.channel_names)
print(data.sample_times)
print(data.sampling_frequency)
```

Important `TimeSeriesData` fields are `data`, `sampling_frequency`, `channel_names`, `sample_times`, `source_path`, `source_sha256`, `time_column`, and `sampling_frequency_source`. `source_sha256` is captured while loading and remains associated with the data if the source file later changes.

### `analyze_csv`

```python
analyze_csv(
    path,
    *,
    fs=None,
    window_ms=500.0,
    step_ms=125.0,
    ridge=0.001,
) -> FragilityResult
```

This is the preferred Python entry point for ordinary CSV analysis. It loads the CSV, creates windows, estimates a transition matrix per window, computes stability radii with the default branch-filtering method, and normalizes Neural Fragility. It performs no preprocessing.

```python
from NeuralFragility import analyze_csv, save_fragility_result

result = analyze_csv("data.csv", fs=1000)
saved = save_fragility_result(result)

print(result.raw_stability_radius.shape)
print(result.neural_fragility.shape)
print(result.window_times)
print(result.channel_names)
print(saved.run_directory)
```

Important `FragilityResult` fields:

| Field | Meaning |
|---|---|
| `raw_stability_radius` | `(n_channels, n_windows)` raw radii |
| `neural_fragility` | `(n_channels, n_windows)` normalized metric |
| `window_times` | Window centers in seconds |
| `channel_names` | Ordered tuple of names |
| `sampling_frequency` | Frequency actually used |
| `parameters` | `AnalysisParameters` used by the workflow |
| `source_path`, `source_sha256`, `time_column`, `sampling_frequency_source` | Input provenance captured during loading |
| `n_samples`, `n_channels`, `n_windows` | Dimensions |

### `analyze_timeseries`

```python
analyze_timeseries(
    timeseries,
    *,
    window_ms=500.0,
    step_ms=125.0,
    ridge=0.001,
) -> FragilityResult
```

Analyzes an existing validated `TimeSeriesData` object. A common pattern is to load once and choose explicit analysis settings:

```python
from NeuralFragility import analyze_timeseries, load_csv_timeseries

loaded = load_csv_timeseries("data.csv", fs=500)
result = analyze_timeseries(
    loaded,
    window_ms=500,
    step_ms=125,
    ridge=1e-3,
)
```

This API validates that data are finite, channels and times align, the frequency is positive, and the recording is long enough for the selected window.

### `save_fragility_result`

```python
save_fragility_result(result, output_dir="results") -> SavedFragilityResult
```

Atomically writes the standard five-file result directory. The returned object provides `run_directory`, `neural_fragility_csv`, `stability_radius_csv`, `npz`, `heatmap`, and `metadata` paths. See [Result files](results.md).

## Time-series and system-identification API

### Orientations at a glance

| Function | Input shape | Output shape |
|---|---|---|
| `create_sliding_windows` | `(n_channels, n_times)` | `(n_windows, n_channels, n_samples_per_window)` plus centers |
| `estimate_transition_matrix` | `(n_times, n_channels)` | `(n_channels, n_channels)` |
| `estimate_transition_matrices` | `(n_windows, n_channels, n_samples)` | `(n_windows, n_channels, n_channels)` |
| `compute_stability_radius_from_matrices` | `(n_windows, n_channels, n_channels)` | `(n_channels, n_windows)` |
| `calculate_neural_fragility` | `(n_channels, n_windows)` | `(n_channels, n_windows)` |

### `create_sliding_windows`

```python
create_sliding_windows(
    raw_or_data,
    fs=None,
    window_size_ms=500.0,
    step_size_ms=125.0,
) -> (windows, window_times)
```

`raw_or_data` may be an MNE Raw-like object with `get_data()`, `info["sfreq"]`, and `times`, or a NumPy channels-by-time array. `fs` is required for a NumPy array. Window and step sample counts use `round(duration_ms * fs / 1000)`.

```python
import numpy as np
from NeuralFragility import create_sliding_windows

signal = np.arange(20, dtype=float).reshape(2, 10)
windows, centers = create_sliding_windows(
    signal,
    fs=10,
    window_size_ms=400,
    step_size_ms=200,
)
# windows.shape == (4, 2, 4)
# centers == [0.2, 0.4, 0.6, 0.8]
```

### Transition estimation

```python
estimate_transition_matrix(samples_by_time, l2_lambda=0.001)
estimate_transition_matrices(windows, l2_lambda=0.001)
```

`estimate_transition_matrix` expects time along the first dimension. `estimate_transition_matrices` accepts window output directly and performs the transpose internally. Ridge value `0.0` produces the unregularized pseudoinverse form.

### Stability radii and normalization

```python
compute_stability_radius_from_matrices(
    transition_matrices,
    gamma=0.01,
    method="branch filtering method",
    grid_points=1000,
    max_iter=20,
    epsilon=1e-6,
    progress=False,
) -> raw_stability_radius

calculate_neural_fragility(raw_stability_radius, eps=1e-14)
```

Accepted methods are exactly `"branch filtering method"` and `"grid search"`. The progress bar is optional and uses `tqdm` when installed.

`compute_neural_fragility_heatmap(eeg, fs, ...)` is a lower-level convenience that accepts a channels-by-time array, uses window/step values in seconds, and returns only normalized Neural Fragility plus window centers. Unlike `analyze_csv`, it does not retain channel names or provenance.

## Low-level stability-radius API

### `compute_stability_radius`

```python
compute_stability_radius(
    transition_matrix,
    channel_index,
    gamma=0.01,
    max_iter=20,
    print_progress=True,
    epsilon=1e-6,
    method="branch filtering method",
    grid_points=1000,
) -> (stability_radius, theta, diagnostics)
```

- `transition_matrix` is square with shape `(n_channels, n_channels)`.
- `channel_index` is zero-based.
- `theta` is the selected angle on `[0, π]` in radians.
- `diagnostics` is a list of iteration dictionaries for branch filtering, or a one-entry summary for grid search.
- Set `print_progress=False` to suppress branch iteration messages.

```python
import numpy as np
from NeuralFragility import compute_stability_radius

A = np.array([[0.8, 0.1], [0.0, 0.7]])
radius, theta, diagnostics = compute_stability_radius(
    A,
    channel_index=0,
    print_progress=False,
)
```

### `compute_stability_radius_grid_search`

```python
compute_stability_radius_grid_search(
    transition_matrix,
    channel_index,
    num_points=1000,
) -> float
```

This dedicated reference implementation evaluates a uniform `np.linspace(0, π, num_points)` grid and returns only the reciprocal peak level. To obtain the selected angle and grid diagnostic summary, use `compute_stability_radius(..., method="grid search")`.

The remaining exported level-set helpers are primarily for numerical experiments and algorithm development; ordinary analyses should use the interfaces above.
