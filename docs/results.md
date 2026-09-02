# Result files

[Documentation index](README.md) · [CSV input](csv_input.md) · [Python API](python_api.md)

The ordinary CLI and [`save_fragility_result()`](python_api.md#save_fragility_result) create a self-contained run directory:

```text
results/
  <input-stem>/
    <YYYYMMDD-HHMMSS>/
      neural_fragility.csv
      stability_radius.csv
      results.npz
      heatmap.png
      metadata.json
```

`--output-dir` or the Python `output_dir` argument changes the top-level parent, not the `<input-stem>/<timestamp>` portion. A fileless in-memory result uses `analysis` as its stem.

## `neural_fragility.csv`

This table contains normalized Neural Fragility:

```csv
time,F1,F2
0.25,0.81234567890123457,0.32234567890123456
0.375,0.83456789012345678,0.30123456789012345
```

- rows: analysis windows;
- first column: window-center time in seconds;
- remaining columns: channels in original header order;
- values: `FragilityResult.neural_fragility` transposed from internal channels-by-windows orientation.

Values are serialized with 17 significant digits. The calculation is not clipped; for finite, non-negative stability radii with a positive window maximum, values lie between 0 and 1 up to the small denominator safeguard. See [normalization](algorithms.md#neural-fragility-normalization).

## `stability_radius.csv`

This table has the same orientation and time column, but contains `FragilityResult.raw_stability_radius`.

These are raw column-structured stability-radius values, not normalized Neural Fragility. A smaller radius means a smaller column perturbation is required to reach instability under the implemented model.

## `results.npz`

The compressed NumPy archive contains exactly:

| Key | Shape / type | Meaning |
|---|---|---|
| `raw_stability_radius` | `(n_channels, n_windows)` numeric | Raw stability radii |
| `neural_fragility` | `(n_channels, n_windows)` numeric | Normalized Neural Fragility |
| `window_times` | `(n_windows,)` numeric | Window centers in seconds |
| `channel_names` | `(n_channels,)` Unicode | Ordered channel labels |

Numeric arrays retain their NumPy precision. Channel names use a Unicode dtype, so loading requires no pickle:

```python
import numpy as np

with np.load("results/data/20260901-153000/results.npz", allow_pickle=False) as data:
    neural_fragility = data["neural_fragility"]
    stability_radius = data["raw_stability_radius"]
    window_times = data["window_times"]
    channel_names = data["channel_names"]
```

The archive does not include the raw recording, transition matrices, or iteration logs.

## `heatmap.png`

The generic plot shows normalized Neural Fragility with:

- channels on the vertical axis in input order;
- window-center time on the horizontal axis;
- channel labels from the input header;
- a fixed color scale from 0 to 1;
- no EEG- or seizure-specific annotations.

For a single window, the horizontal extent uses the requested window duration. For multiple windows, plot-cell boundaries are inferred from adjacent center times.

## `metadata.json`

The schema version is currently `1.0`. Important fields are:

| Field | Meaning |
|---|---|
| `result_format_version` | Output-schema version, independent of package version |
| `created_at` | Local run time as an ISO-8601 timestamp with timezone when available |
| `input_file`, `input_file_name` | Input filename only |
| `input_file_stem` | Filename without extension |
| `input_sha256` | SHA-256 of the exact input CSV bytes, captured when the CSV was loaded |
| `time_column` | `"time"`, `"time_ms"`, or `null` |
| `sampling_frequency_source` | `"time"`, `"time_ms"`, `"explicit"`, or `"default"` |
| `n_channels`, `n_samples`, `n_windows` | Data and result dimensions |
| `channel_names` | Ordered JSON list of channel labels |
| `sampling_frequency_hz` | Frequency actually used |
| `window_ms`, `step_ms` | Requested durations |
| `window_samples`, `step_samples` | Integer sample counts after rounding |
| `ridge` | Transition-estimation regularization |
| `gamma`, `epsilon`, `method`, `max_iter`, `grid_points` | Numerical algorithm settings, including defaults hidden by the ordinary CLI |
| `neuralfragility_version` | Installed package version |
| `python_version`, `numpy_version`, `scipy_version`, `platform` | Software/platform information |
| `generated_files` | Names of the Neural Fragility CSV, stability-radius CSV, NPZ, and heatmap |

The absolute input path is deliberately not stored. `input_sha256` is captured during CSV loading and carried with the analysis result; the source file is not re-hashed during saving. It identifies exact file bytes but does not by itself record data ownership, preprocessing history, or scientific provenance outside that file. For results created without a source file, file-specific fields and the hash are `null`.

## Atomic and non-overwriting behavior

Files are first written to a temporary directory inside the input-stem directory. The temporary directory is renamed to its final timestamp only after all five outputs succeed. If writing fails, no completed timestamped directory is presented as a successful run.

If the timestamp already exists, suffixes `-01`, `-02`, and so on are tried until an unused directory is found. Existing run directories are not silently overwritten.
