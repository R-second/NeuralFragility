# Specialized real-data workflow

[Documentation index](README.md) · [Algorithms and conventions](algorithms.md)

[`examples/openneuro_real_data_pipeline.py`](../examples/openneuro_real_data_pipeline.py) is a specialized BrainVision/BIDS-style workflow. It is separate from the generic CSV command and performs explicit EEG preprocessing before Neural Fragility analysis.

## Installation and data

Install the package, then install the real-data dependencies:

```bash
python -m pip install .
python -m pip install -r requirements-realdata.txt
```

The additional dependencies are MNE, pandas, and tqdm. Raw EEG is not committed to this repository.

The helper script downloads or locates MNE's epilepsy ECoG sample under the git-ignored `data/` directory:

```bash
python examples/download_mne_epilepsy_ecog.py
```

## Expected files and prefix resolution

The pipeline recursively searches `--data-dir` (default `data`) for a BrainVision header named:

```text
<prefix>_ieeg.vhdr
```

The same directory must also contain:

```text
<prefix>_events.tsv
<prefix>_channels.tsv
```

The BrainVision signal and marker files referenced by the `.vhdr` file must be available as well.

With the default `--subject-prefix auto`:

- no matching header produces a file-not-found error;
- exactly one header is selected and its filename determines `<prefix>`;
- multiple headers produce an error listing candidates and requesting an explicit prefix.

With `--subject-prefix PREFIX`, the script recursively searches for `PREFIX_ieeg.vhdr` and uses the first sorted match.

## Event and channel metadata

Seizure onset is read from `<prefix>_events.tsv`. The script selects the first row whose `trial_type` contains `onset`, case-insensitively, and converts its `onset` field to seconds.

Bad channels are read from `<prefix>_channels.tsv`. Rows whose `status` value equals `bad`, case-insensitively, contribute their `name`; matching channels are dropped from the MNE recording. If the TSV lacks a `status` column, no channels are marked bad by this step.

## Current preprocessing sequence

The current script performs these operations in order:

1. Read the BrainVision recording with MNE.
2. Crop from `onset - seconds_before` to `onset + seconds_after`, clamped to recording bounds. Both defaults are 60 seconds.
3. Load the cropped samples into memory.
4. Drop bad channels that exist in the recording.
5. Apply a 60-Hz notch filter with `notch_widths=2.0`; `--notch-freq 0` disables it.
6. Apply an MNE IIR Butterworth high-pass filter at 0.5 Hz using design order 4 and no low-pass; `--highpass-freq 0` disables it.
7. Apply common-average reference without projection; `--no-car` disables it.

The script does not resample the recording.

## Analysis and outputs

After preprocessing, the script:

1. creates 500-ms windows with 125-ms steps by default;
2. estimates one transition matrix per window with ridge `1e-3`;
3. computes raw stability radii with the selected method;
4. normalizes Neural Fragility across channels per window;
5. saves arrays and a seizure-relative heatmap.

Default numerical settings are branch filtering, `gamma=0.01`, `epsilon=1e-6`, and `max_iter=20`. Grid Search can be selected with `--method "grid search"`; its default is 1,000 points.

`--max-windows` defaults to 5, so the script processes only the first five windows of the cropped segment unless changed. Use `--max-windows 0` to process all windows.

```bash
# Short check using the default five windows
python examples/openneuro_real_data_pipeline.py --max-windows 5

# Process all windows
python examples/openneuro_real_data_pipeline.py --max-windows 0
```

Default outputs are:

```text
outputs/openneuro_real_fragility.npz
outputs/openneuro_real_heatmap.png
```

This specialized script does not use the standard five-file timestamped result saver. Its NPZ contains `raw_stability_radius`, `neural_fragility`, `times`, and `channel_names`. `times` contains absolute window centers in recording seconds.

The heatmap labels time relative to seizure onset. A dashed onset marker is drawn only when onset falls within the displayed window-center range. With a small positive `--max-windows`, the selected early windows may not include onset.

Use `--help` for all specialized options:

```bash
python examples/openneuro_real_data_pipeline.py --help
```

## Known implementation note

If MNE or pandas is missing, the current script's error message refers to obsolete `requirements-openneuro.txt`. The repository's actual dependency file is `requirements-realdata.txt`, as used above. This message is intentionally documented rather than changed in this documentation-only phase.
