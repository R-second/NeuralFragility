"""Report spectral radii of the transition matrices used by Figures 8 and 9.

This utility intentionally stops after system identification. It does not compute
stability radii or Neural Fragility.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from eeg_fragility import create_sliding_windows, estimate_transition_matrices
from examples.openneuro_real_data_pipeline import (
    load_and_preprocess_raw,
    resolve_openneuro_files,
)
from paper_figures.common import prepare_output


DATASET_ACCESSION = "OpenNeuro ds003029"
CANONICAL_SUBJECT = "sub-pt01"
CANONICAL_RUN = "run-01"
DEFAULT_DATA_DIR = "data/MNE-epilepsy-ecog-data"
SECONDS_BEFORE = 30.0
SECONDS_AFTER = 30.0
WINDOW_MS = 500.0
STEP_MS = 125.0
RIDGE = 1e-3
NOTCH_FREQUENCY_HZ = 60.0
NOTCH_WIDTH_HZ = 2.0
HIGHPASS_FREQUENCY_HZ = 0.5
FILTER_ORDER = 4


def compute_spectral_radii(transition_matrices: np.ndarray) -> np.ndarray:
    """Return ``max(abs(eigvals(A)))`` for every transition matrix."""
    matrices = np.asarray(transition_matrices)
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError(
            "transition_matrices must have shape "
            "(n_windows, n_channels, n_channels)."
        )
    return np.asarray(
        [np.max(np.abs(np.linalg.eigvals(matrix))) for matrix in matrices],
        dtype=float,
    )


def summarize_spectral_radii(spectral_radii: np.ndarray) -> dict[str, float | int]:
    """Compute the summary statistics printed and saved by this utility."""
    radii = np.asarray(spectral_radii, dtype=float)
    if radii.ndim != 1 or radii.size == 0:
        raise ValueError("spectral_radii must be a non-empty one-dimensional array.")
    unstable_count = int(np.count_nonzero(radii >= 1.0))
    return {
        "n_windows": int(radii.size),
        "min_rho": float(np.min(radii)),
        "median_rho": float(np.median(radii)),
        "mean_rho": float(np.mean(radii)),
        "percentile_95_rho": float(np.percentile(radii, 95)),
        "percentile_99_rho": float(np.percentile(radii, 99)),
        "max_rho": float(np.max(radii)),
        "unstable_count": unstable_count,
        "unstable_fraction": unstable_count / radii.size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--subject-prefix",
        default="auto",
        help="Local MNE file prefix, or 'auto' when exactly one recording exists.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=0,
        help="Limit fitted windows for a smoke check; 0 fits the complete segment.",
    )
    parser.add_argument(
        "--output",
        default=str(generated_path("real_ieeg_stability_report.npz")),
    )
    return parser


def run(args: argparse.Namespace) -> Path:
    if args.max_windows < 0:
        raise ValueError("--max-windows must be non-negative.")

    vhdr_file, _, _, resolved_prefix = resolve_openneuro_files(
        args.data_dir,
        args.subject_prefix,
    )
    preprocessing_args = argparse.Namespace(
        data_dir=args.data_dir,
        subject_prefix=args.subject_prefix,
        seconds_before=SECONDS_BEFORE,
        seconds_after=SECONDS_AFTER,
        notch_freq=NOTCH_FREQUENCY_HZ,
        notch_width=NOTCH_WIDTH_HZ,
        highpass_freq=HIGHPASS_FREQUENCY_HZ,
        no_car=False,
    )
    raw, onset_time, crop_start_time = load_and_preprocess_raw(preprocessing_args)
    windows, relative_window_times = create_sliding_windows(
        raw,
        window_size_ms=WINDOW_MS,
        step_size_ms=STEP_MS,
    )
    window_times = relative_window_times + crop_start_time
    if args.max_windows:
        windows = windows[: args.max_windows]
        window_times = window_times[: args.max_windows]

    transition_matrices = estimate_transition_matrices(windows, l2_lambda=RIDGE)
    spectral_radii = compute_spectral_radii(transition_matrices)
    summary = summarize_spectral_radii(spectral_radii)
    unstable_indices = np.flatnonzero(spectral_radii >= 1.0)
    relative_to_onset = window_times - onset_time

    output = prepare_output(args.output)
    np.savez_compressed(
        output,
        spectral_radii=spectral_radii,
        window_times=window_times,
        window_times_relative_to_onset=relative_to_onset,
        unstable_indices=unstable_indices,
        unstable_window_times=window_times[unstable_indices],
        unstable_window_times_relative_to_onset=relative_to_onset[unstable_indices],
        **{key: np.asarray(value) for key, value in summary.items()},
        sampling_frequency_hz=np.asarray(raw.info["sfreq"]),
        n_channels=np.asarray(len(raw.ch_names)),
        channel_names=np.asarray(raw.ch_names, dtype=np.str_),
        window_ms=np.asarray(WINDOW_MS),
        step_ms=np.asarray(STEP_MS),
        window_samples=np.asarray(round(WINDOW_MS * raw.info["sfreq"] / 1000.0)),
        step_samples=np.asarray(round(STEP_MS * raw.info["sfreq"] / 1000.0)),
        ridge=np.asarray(RIDGE),
        seconds_before=np.asarray(SECONDS_BEFORE),
        seconds_after=np.asarray(SECONDS_AFTER),
        notch_frequency_hz=np.asarray(NOTCH_FREQUENCY_HZ),
        notch_width_hz=np.asarray(NOTCH_WIDTH_HZ),
        highpass_frequency_hz=np.asarray(HIGHPASS_FREQUENCY_HZ),
        highpass_filter_order=np.asarray(FILTER_ORDER),
        lowpass_frequency_hz=np.asarray(np.nan),
        common_average_reference=np.asarray(True),
        channel_selection=np.asarray("channels.tsv type=ECOG status=good"),
        resampled=np.asarray(False),
        dataset_accession=np.asarray(DATASET_ACCESSION),
        canonical_subject=np.asarray(CANONICAL_SUBJECT),
        canonical_run=np.asarray(CANONICAL_RUN),
        local_subject_prefix=np.asarray(resolved_prefix),
        source_file_name=np.asarray(vhdr_file.name),
        seizure_onset_time=np.asarray(onset_time),
        crop_start_time=np.asarray(crop_start_time),
    )

    print(f"Windows fitted: {summary['n_windows']}")
    print(f"min rho: {summary['min_rho']:.12g}")
    print(f"median rho: {summary['median_rho']:.12g}")
    print(f"mean rho: {summary['mean_rho']:.12g}")
    print(f"95th percentile rho: {summary['percentile_95_rho']:.12g}")
    print(f"99th percentile rho: {summary['percentile_99_rho']:.12g}")
    print(f"max rho: {summary['max_rho']:.12g}")
    print(
        "Windows with rho >= 1: "
        f"{summary['unstable_count']} ({summary['unstable_fraction']:.6%})"
    )
    for index in unstable_indices:
        print(
            f"  window {index}: time={window_times[index]:.6f} s, "
            f"relative_to_onset={relative_to_onset[index]:+.6f} s, "
            f"rho={spectral_radii[index]:.12g}"
        )
    print(f"Saved stability report to {output}")
    return output


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
