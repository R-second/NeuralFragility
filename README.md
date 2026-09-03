# NeuralFragility

Neural Fragility is a channel- or region-wise measure derived from the column-structured stability radius of an estimated discrete-time linear dynamical system. This repository provides a simple CSV-to-Neural-Fragility workflow, a Python API, numerical experiment and paper-figure tools, and a specialized real EEG/OpenNeuro workflow.

The software computes a research metric; it is not a clinical diagnostic system.

## Quick start

Clone the repository and install it into a virtual environment:

```bash
git clone https://github.com/R-second/NeuralFragility.git
cd NeuralFragility

python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Then analyze a multichannel CSV with one command:

```bash
neural-fragility data.csv
```

From the repository root, the equivalent command is:

```bash
python run_fragility.py data.csv
```

Both commands use the same CLI implementation. A successful run computes the stability radius and normalized Neural Fragility, saves a heatmap, and creates a timestamped result directory under `results/`.

## Documentation

See the [technical documentation](docs/README.md) for the complete CSV contract, result schemas, Python API, real-data workflow, numerical conventions, and Figure 3–11 reproduction guide.

## Input CSV format

The input convention is:

- A header row is required.
- Each row after the header is one time sample.
- Each non-time column is one channel.
- Channel names must be non-empty and unique.
- Channel values must be numeric and finite, with no missing cells, `NaN`, or infinity.
- At least two sample rows are required.

Example without a time column:

```csv
ch1,ch2,ch3
0.12,-0.04,1.03
0.11,-0.02,0.98
0.09,0.01,0.95
```

When a CSV has no time column, specifying the sampling frequency explicitly is recommended:

```bash
neural-fragility data.csv --fs 1000
```

If neither a time column nor `--fs` is supplied, the program continues with the default sampling frequency of 1000 Hz and prints a visible warning.

### Time columns

The only reserved time-column names are `time` and `time_ms`. Recognition is case-insensitive after surrounding whitespace is removed.

| Column | Interpretation |
|---|---|
| `time` | Seconds |
| `time_ms` | Milliseconds |

For example:

```csv
time,ch1,ch2
0.000,0.12,-0.04
0.001,0.11,-0.02
0.002,0.09,0.01
```

The sampling frequency is inferred from the median interval between time values. Times must be finite, strictly increasing, and approximately regularly sampled. Only one reserved time column may be present; names such as `timestamp`, `seconds`, and `t` are not detected automatically.

If `--fs` is supplied together with a time column, the supplied and inferred frequencies must agree. A material conflict causes the command to fail instead of silently choosing one value.

### Preprocessing responsibility

The generic CSV workflow analyzes the values exactly as supplied. It does **not** automatically apply EEG-specific preprocessing such as:

- notch, band-pass, or high-pass filtering;
- re-referencing;
- artifact rejection;
- bad-channel removal;
- resampling, interpolation, or standardization.

Prepare the data according to the scientific requirements of your study before running the generic workflow. The specialized real EEG example below implements a separate preprocessing pipeline.

## Output files

By default, an analysis of `data.csv` creates:

```text
results/
  data/
    20260901-153000/
      neural_fragility.csv
      stability_radius.csv
      results.npz
      heatmap.png
      metadata.json
```

The timestamp reflects the local run time. If two runs would use the same timestamp, a suffix such as `-01` is added; existing results are not overwritten.

| File | Contents |
|---|---|
| `neural_fragility.csv` | Normalized Neural Fragility values. The first column is window-center time in seconds; remaining columns are channels. |
| `stability_radius.csv` | Raw column-structured stability-radius values with the same table layout. |
| `results.npz` | Full-precision NumPy arrays: `raw_stability_radius`, `neural_fragility`, `window_times`, and `channel_names`. Loading does not require pickle. |
| `heatmap.png` | Automatically generated Neural Fragility heatmap with channels vertically and time horizontally. |
| `metadata.json` | Analysis settings, sample/window counts, channel names, software versions, generated filenames, input filename, and the input CSV SHA-256 digest. |

`metadata.json` does not store the absolute local path to the input file.

Data orientation is intentionally different at the file and array layers:

| Data | Rows / first dimension | Columns / second dimension |
|---|---|---|
| Input CSV | Time samples | Channels |
| Saved result CSVs | Analysis windows | `time`, then channels |
| Result NumPy arrays | Channels | Analysis windows |

Thus `result.neural_fragility` and `result.raw_stability_radius` both have shape `(n_channels, n_windows)`.

## Analysis parameters

The ordinary workflow uses these defaults:

| Parameter | Default | Notes |
|---|---:|---|
| Sampling frequency | 1000 Hz | Used only when there is no time column and no `--fs`. |
| Window | 500 ms | Sliding-window duration. |
| Step | 125 ms | Distance between window starts. |
| Ridge | `1e-3` | Regularization for transition-matrix estimation. |
| Method | Branch filtering | Default numerical stability-radius method. |

The researcher-facing CLI supports:

- `--fs`
- `--window-ms`
- `--step-ms`
- `--ridge`
- `--output-dir`

For example:

```bash
neural-fragility data.csv \
  --fs 1000 \
  --window-ms 500 \
  --step-ms 125 \
  --ridge 1e-3 \
  --output-dir results
```

Use `neural-fragility --help` for the current command reference. Low-level algorithm settings such as `gamma`, `epsilon`, `max_iter`, and grid resolution are intentionally not exposed by the ordinary CLI; the values actually used are recorded in `metadata.json`.

## Python API

The high-level Python API follows the same analysis and persistence workflow as the CLI:

```python
from NeuralFragility import analyze_csv, save_fragility_result

result = analyze_csv("data.csv", fs=1000)
saved = save_fragility_result(result)

print(result.neural_fragility.shape)
print(result.raw_stability_radius.shape)
print(result.window_times)
print(result.channel_names)
print(saved.run_directory)
```

Omit `fs=1000` when the CSV contains a valid `time` or `time_ms` column. The returned `FragilityResult` also contains the sampling frequency, source information, and complete `AnalysisParameters` used for the calculation.

Advanced users who already have transition matrices or channels-by-time NumPy arrays can use lower-level functions such as `compute_stability_radius`, `compute_stability_radius_from_matrices`, and `compute_neural_fragility_heatmap`.

## Real EEG / OpenNeuro workflow

The generic CSV workflow does not preprocess EEG. A separate BrainVision/OpenNeuro-style pipeline is available in `examples/openneuro_real_data_pipeline.py`.

Install its additional dependencies from the repository root:

```bash
python -m pip install -r requirements-realdata.txt
```

Raw OpenNeuro data are not included. The script recursively searches its data directory for one `*_ieeg.vhdr` recording and requires matching `*_events.tsv` and `*_channels.tsv` files. The BrainVision data and marker files referenced by the header must also be present. By default it searches under `data/`.

The helper below downloads MNE's small epilepsy ECoG sample into the git-ignored local `data/` directory:

```bash
python examples/download_mne_epilepsy_ecog.py
```

Run a small preprocessing and analysis smoke test with:

```bash
python examples/openneuro_real_data_pipeline.py --max-windows 5
```

The current script preserves literal `channels.tsv` names, retains only channels marked `type = ECOG` and `status = good`, then applies a 60-Hz notch filter, a fourth-order Butterworth high-pass filter at 0.5 Hz, and common-average reference over the retained channels. It saves a heatmap and NPZ output under `outputs/` by default. Use `--max-windows 0` for all available windows; full real-data analysis can be computationally expensive.

## Reproducing paper figures

Reproducible numerical figure scripts for Figures 3–11 are under `paper_figures/`. Figures 1 and 2 are conceptual manuscript schematics and are not part of this numerical reproduction workflow.

Each figure script is independently runnable. Curated numerical assets are stored under `paper_figures/data/`, and generated figures and arrays default to `paper_figures/generated/`.

For example:

```bash
python paper_figures/fig3_algorithm2_hard_case.py
python paper_figures/fig10_pseudospectrum.py
```

Runtime-comparison figures depend on the execution environment. Figures 8 and 9 require compatible local real EEG data and the additional real-data dependencies.

## Repository structure

```text
run_fragility.py          repository CLI entry point
cli.py                    shared CLI implementation
csv_io.py                 CSV loading and validation
workflow.py               high-level in-memory analysis workflow
fragility_algorithm.py    stability-radius algorithms
eeg_fragility.py          windowing and transition-matrix utilities
results.py                result persistence and metadata
examples/                 synthetic and real-data examples
paper_figures/            Figure 3–11 reproduction tools
tests/                    numerical regression and workflow tests
```

## Development and testing

Install the package in editable mode with its test dependency:

```bash
python -m pip install -e ".[dev]"
pytest
```

## Citation

A manuscript describing the stability-radius formulation and numerical methods is currently in preparation. Citation information will be added upon publication.
