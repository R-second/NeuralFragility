"""Shared OpenNeuro/BrainVision implementation for manuscript Figures 8 and 9."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import DEFAULT_EPSILON, DEFAULT_GAMMA, DEFAULT_MAX_ITER, DEFAULT_RIDGE, DEFAULT_STEP_MS, DEFAULT_WINDOW_MS
from eeg_fragility import calculate_neural_fragility, compute_stability_radius_from_matrices, create_sliding_windows, estimate_transition_matrices
from examples.openneuro_real_data_pipeline import (
    load_and_preprocess_raw,
    plot_heatmap,
    resolve_openneuro_files,
)
from paper_figures._bootstrap import generated_path
from paper_figures.common import prepare_output


DEFAULT_DATA_DIR = "data/MNE-epilepsy-ecog-data"
DEFAULT_SECONDS_BEFORE = 30.0
DEFAULT_SECONDS_AFTER = 30.0


def build_parser(figure_number: int, method: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Figure {figure_number}: real-iEEG Neural Fragility using {method}.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--subject-prefix", default="auto")
    parser.add_argument("--seconds-before", type=float, default=DEFAULT_SECONDS_BEFORE)
    parser.add_argument("--seconds-after", type=float, default=DEFAULT_SECONDS_AFTER)
    parser.add_argument("--window-ms", type=float, default=DEFAULT_WINDOW_MS)
    parser.add_argument("--step-ms", type=float, default=DEFAULT_STEP_MS)
    parser.add_argument("--ridge", type=float, default=DEFAULT_RIDGE)
    parser.add_argument("--grid-points", type=int, default=100)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--max-windows", type=int, default=0, help="0 uses the complete 60-second segment.")
    parser.add_argument("--notch-freq", type=float, default=60.0)
    parser.add_argument("--notch-width", type=float, default=2.0)
    parser.add_argument("--highpass-freq", type=float, default=0.5)
    parser.add_argument("--no-car", action="store_true")
    parser.add_argument("--output", default=str(generated_path(f"fig{figure_number}_real_ieeg_{'grid' if method == 'grid search' else 'branch'}.png")))
    parser.add_argument("--data-output", default=str(generated_path(f"fig{figure_number}_real_ieeg_{'grid' if method == 'grid search' else 'branch'}.npz")))
    return parser


def run(args: argparse.Namespace, method: str) -> None:
    vhdr_file, _, _, resolved_subject_prefix = resolve_openneuro_files(
        args.data_dir,
        args.subject_prefix,
    )
    raw, onset_time, crop_start_time = load_and_preprocess_raw(args)
    windows, relative_times = create_sliding_windows(
        raw,
        window_size_ms=args.window_ms,
        step_size_ms=args.step_ms,
    )
    window_times = relative_times + crop_start_time
    if args.max_windows > 0:
        windows = windows[: args.max_windows]
        window_times = window_times[: args.max_windows]

    transition_matrices = estimate_transition_matrices(windows, l2_lambda=args.ridge)
    raw_stability_radius = compute_stability_radius_from_matrices(
        transition_matrices,
        gamma=args.gamma,
        method=method,
        grid_points=args.grid_points,
        max_iter=args.max_iter,
        epsilon=args.epsilon,
        progress=True,
    )
    neural_fragility = calculate_neural_fragility(raw_stability_radius)
    np.savez_compressed(
        prepare_output(args.data_output),
        raw_stability_radius=raw_stability_radius,
        neural_fragility=neural_fragility,
        window_times=window_times,
        channel_names=np.asarray(raw.ch_names, dtype=np.str_),
        seizure_onset_time=np.asarray(onset_time),
        sampling_frequency_hz=np.asarray(raw.info["sfreq"]),
        window_ms=np.asarray(args.window_ms),
        step_ms=np.asarray(args.step_ms),
        ridge=np.asarray(args.ridge),
        method=np.asarray(method),
        grid_points=np.asarray(args.grid_points),
        gamma=np.asarray(args.gamma),
        epsilon=np.asarray(args.epsilon),
        max_iter=np.asarray(args.max_iter),
        seconds_before=np.asarray(args.seconds_before),
        seconds_after=np.asarray(args.seconds_after),
        notch_freq_hz=np.asarray(args.notch_freq),
        notch_width_hz=np.asarray(args.notch_width),
        highpass_freq_hz=np.asarray(args.highpass_freq),
        common_average_reference=np.asarray(not args.no_car),
        channel_selection=np.asarray("channels.tsv type=ECOG status=good"),
        dataset_accession=np.asarray("OpenNeuro ds003029 version 1.0.7"),
        source_file_name=np.asarray(Path(vhdr_file).name),
        subject_prefix=np.asarray(resolved_subject_prefix),
        crop_start_time_seconds=np.asarray(crop_start_time),
        window_samples=np.asarray(round(args.window_ms * raw.info["sfreq"] / 1000.0)),
        step_samples=np.asarray(round(args.step_ms * raw.info["sfreq"] / 1000.0)),
        n_windows=np.asarray(neural_fragility.shape[1]),
    )
    plot_heatmap(neural_fragility, window_times, onset_time, raw.ch_names, args.output)
    print(f"Saved underlying Figure data to {args.data_output}")
