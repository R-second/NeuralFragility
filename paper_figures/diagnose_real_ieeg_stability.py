"""Diagnose periodic transition-matrix instability without computing fragility.

The four conditions differ only in exact G11/G12 inclusion and the requested
window/ridge settings. All conditions share the current Figure 8/9 crop and
preprocessing sequence. This module never invokes a stability-radius solver.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, welch

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from eeg_fragility import create_sliding_windows, estimate_transition_matrices
from examples.openneuro_real_data_pipeline import (
    detect_seizure_onset,
    load_bad_channels,
    require_optional_dependencies,
    resolve_openneuro_files,
)
from paper_figures.common import prepare_output, pyplot, save_json


DATASET_ACCESSION = "OpenNeuro ds003029"
CANONICAL_SUBJECT = "sub-pt01"
CANONICAL_RUN = "run-01"
DEFAULT_DATA_DIR = "data/MNE-epilepsy-ecog-data"
DEFAULT_SUBJECT_PREFIX = "sub-pt1_ses-presurgery_task-ictal"
TARGET_CHANNELS = ("G11", "G12")
SECONDS_BEFORE = 30.0
SECONDS_AFTER = 30.0
STEP_MS = 125.0
NOTCH_FREQUENCY_HZ = 60.0
NOTCH_WIDTH_HZ = 2.0
HIGHPASS_FREQUENCY_HZ = 0.5
FILTER_ORDER = 4


@dataclass(frozen=True)
class Condition:
    label: str
    description: str
    remove_target_channels: bool
    window_ms: float
    ridge: float


CONDITIONS = (
    Condition("A", "current", False, 500.0, 1e-3),
    Condition("B", "current + G11/G12 removed", True, 500.0, 1e-3),
    Condition("C", "legacy system-identification settings", False, 250.0, 1e-4),
    Condition(
        "D",
        "legacy settings + G11/G12 removed",
        True,
        250.0,
        1e-4,
    ),
)


def apply_channel_selection_and_car(
    filtered_raw: Any,
    remove_target_channels: bool,
) -> tuple[Any, list[str]]:
    """Copy filtered data, optionally remove exact G11/G12, then apply CAR."""
    raw = filtered_raw.copy()
    removed = (
        [name for name in TARGET_CHANNELS if name in raw.ch_names]
        if remove_target_channels
        else []
    )
    if removed:
        raw.drop_channels(removed)
    raw.set_eeg_reference(ref_channels="average", projection=False)
    return raw, removed


def load_filtered_pre_car(
    data_dir: str,
    subject_prefix: str,
) -> tuple[Any, Any, float, float, Path, Path, str, list[str]]:
    """Apply the shared crop/drop/filter sequence and stop immediately before CAR."""
    mne, pd = require_optional_dependencies()
    vhdr_file, events_file, channels_file, resolved_prefix = resolve_openneuro_files(
        data_dir,
        subject_prefix,
    )
    onset_time = detect_seizure_onset(events_file)
    bad_channels = load_bad_channels(channels_file)
    raw_header = mne.io.read_raw_brainvision(vhdr_file, preload=False, verbose=False)
    crop_start = max(0.0, onset_time - SECONDS_BEFORE)
    crop_end = min(float(raw_header.times[-1]), onset_time + SECONDS_AFTER)
    raw = raw_header.crop(tmin=crop_start, tmax=crop_end)
    raw.load_data()

    channels_to_drop = [name for name in bad_channels if name in raw.ch_names]
    if channels_to_drop:
        raw.drop_channels(channels_to_drop)
    raw.notch_filter(freqs=NOTCH_FREQUENCY_HZ, notch_widths=NOTCH_WIDTH_HZ)
    raw.filter(
        l_freq=HIGHPASS_FREQUENCY_HZ,
        h_freq=None,
        method="iir",
        iir_params={"order": FILTER_ORDER, "ftype": "butter"},
    )

    # Read exact TSV strings for reporting; production bad-channel loading above
    # intentionally remains unchanged.
    channel_table = pd.read_csv(channels_file, sep="\t", keep_default_na=False)
    return (
        raw,
        channel_table,
        onset_time,
        crop_start,
        vhdr_file,
        channels_file,
        resolved_prefix,
        channels_to_drop,
    )


def channel_metadata(
    raw_header: Any,
    filtered_raw: Any,
    channel_table: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return G11/G12 details and retained non-ECOG TSV channels."""
    mne_types = dict(zip(raw_header.ch_names, raw_header.get_channel_types()))
    target_records: list[dict[str, Any]] = []
    for requested_name in TARGET_CHANNELS:
        matches = channel_table[channel_table["name"] == requested_name]
        row = matches.iloc[0] if len(matches) else None
        target_records.append(
            {
                "requested_name": requested_name,
                "exists_in_brainvision": requested_name in raw_header.ch_names,
                "mne_name": requested_name if requested_name in raw_header.ch_names else None,
                "tsv_type": None if row is None else str(row.get("type", "")),
                "tsv_status": None if row is None else str(row.get("status", "")),
                "status_description": (
                    None
                    if row is None or not str(row.get("status_description", "")).strip()
                    else str(row.get("status_description"))
                ),
                "mne_channel_type": mne_types.get(requested_name),
                "retained_by_current_pipeline": requested_name in filtered_raw.ch_names,
            }
        )

    retained_names = set(filtered_raw.ch_names)
    non_ecog: list[dict[str, Any]] = []
    for _, row in channel_table.iterrows():
        name = str(row.get("name", ""))
        if name in retained_names and str(row.get("type", "")).upper() != "ECOG":
            non_ecog.append(
                {
                    "name": name,
                    "tsv_type": str(row.get("type", "")),
                    "tsv_status": str(row.get("status", "")),
                    "status_description": (
                        str(row.get("status_description", "")).strip() or None
                    ),
                    "mne_channel_type": mne_types.get(name),
                }
            )
    return target_records, non_ecog


def _safe_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) <= np.finfo(float).eps or np.std(second) <= np.finfo(float).eps:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def compute_signal_diagnostics(
    current_raw: Any,
    pre_car_raw: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Calculate compact waveform, frequency, and five-second diagnostics."""
    fs = float(current_raw.info["sfreq"])
    channel_data = {
        name: current_raw.get_data(picks=[name])[0]
        for name in TARGET_CHANNELS
        if name in current_raw.ch_names
    }
    pre_car_channel_data = {
        name: pre_car_raw.get_data(picks=[name])[0]
        for name in TARGET_CHANNELS
        if name in pre_car_raw.ch_names
    }
    pre_car_average = np.mean(pre_car_raw.get_data(), axis=0)
    post_car_average = np.mean(current_raw.get_data(), axis=0)
    diagnostics: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {
        "signal_times_relative_to_crop_start": np.asarray(current_raw.times),
    }
    for name, signal in channel_data.items():
        frequencies, psd = welch(
            signal,
            fs=fs,
            nperseg=min(signal.size, int(round(20 * fs))),
            detrend="constant",
        )
        positive = frequencies > 0
        below_five = positive & (frequencies < 5.0)
        low_band = (frequencies >= 0.05) & (frequencies <= 1.0)
        index_02 = int(np.argmin(np.abs(frequencies - 0.2)))
        lag = int(round(5.0 * fs))
        envelope = np.sqrt(
            uniform_filter1d(
                signal**2,
                size=max(1, int(round(0.25 * fs))),
                mode="nearest",
            )
        )
        envelope_frequencies, envelope_psd = welch(
            envelope,
            fs=fs,
            nperseg=min(envelope.size, int(round(20 * fs))),
            detrend="constant",
        )
        envelope_band = (envelope_frequencies > 0) & (envelope_frequencies < 1.0)
        envelope_low_band = (
            (envelope_frequencies >= 0.05) & (envelope_frequencies <= 1.0)
        )
        envelope_index_02 = int(
            np.argmin(np.abs(envelope_frequencies - 0.2))
        )
        diagnostics[name] = {
            "mean": float(np.mean(signal)),
            "standard_deviation": float(np.std(signal)),
            "minimum": float(np.min(signal)),
            "maximum": float(np.max(signal)),
            "rms": float(np.sqrt(np.mean(signal**2))),
            "dominant_frequency_below_5_hz": float(
                frequencies[np.flatnonzero(below_five)[np.argmax(psd[below_five])]]
            ),
            "dominant_frequency_full_spectrum": float(
                frequencies[np.flatnonzero(positive)[np.argmax(psd[positive])]]
            ),
            "psd_frequency_nearest_0_2_hz": float(frequencies[index_02]),
            "psd_at_0_2_hz": float(psd[index_02]),
            "psd_0_2_to_median_0_05_1_hz": float(
                psd[index_02] / (np.median(psd[low_band]) + np.finfo(float).tiny)
            ),
            "autocorrelation_at_5_seconds": _safe_correlation(
                signal[:-lag], signal[lag:]
            ),
            "rms_envelope_dominant_frequency_below_1_hz": float(
                envelope_frequencies[
                    np.flatnonzero(envelope_band)[np.argmax(envelope_psd[envelope_band])]
                ]
            ),
            "rms_envelope_psd_at_0_2_hz": float(
                envelope_psd[envelope_index_02]
            ),
            "rms_envelope_psd_0_2_to_median_0_05_1_hz": float(
                envelope_psd[envelope_index_02]
                / (
                    np.median(envelope_psd[envelope_low_band])
                    + np.finfo(float).tiny
                )
            ),
            "rms_envelope_autocorrelation_at_5_seconds": _safe_correlation(
                envelope[:-lag], envelope[lag:]
            ),
            "post_car_signal_correlation_with_pre_car_retained_average": _safe_correlation(
                signal, pre_car_average
            ),
            "pre_car_signal_correlation_with_pre_car_retained_average": _safe_correlation(
                pre_car_channel_data[name], pre_car_average
            ),
            "correlation_with_post_car_retained_average": _safe_correlation(
                signal, post_car_average
            ),
        }
        arrays[f"{name}_signal"] = signal
        arrays[f"{name}_psd_frequencies"] = frequencies
        arrays[f"{name}_psd"] = psd
        arrays[f"{name}_rms_envelope"] = envelope
        arrays[f"{name}_rms_envelope_psd_frequencies"] = envelope_frequencies
        arrays[f"{name}_rms_envelope_psd"] = envelope_psd

    if all(name in channel_data for name in TARGET_CHANNELS):
        diagnostics["G11_G12_post_car_correlation"] = _safe_correlation(
            channel_data["G11"], channel_data["G12"]
        )
        diagnostics["G11_G12_pre_car_correlation"] = _safe_correlation(
            pre_car_channel_data["G11"], pre_car_channel_data["G12"]
        )
    return diagnostics, arrays


def compute_spectral_radii(transition_matrices: np.ndarray) -> np.ndarray:
    return np.asarray(
        [np.max(np.abs(np.linalg.eigvals(matrix))) for matrix in transition_matrices],
        dtype=float,
    )


def _consecutive_groups(indices: np.ndarray) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
    return [group for group in np.split(indices, boundaries) if group.size]


def summarize_condition(
    spectral_radii: np.ndarray,
    times_relative_to_onset: np.ndarray,
    step_seconds: float,
) -> dict[str, Any]:
    unstable_indices = np.flatnonzero(spectral_radii >= 1.0)
    groups = _consecutive_groups(unstable_indices)
    group_start_indices = np.asarray(
        [int(group[0]) for group in groups],
        dtype=int,
    )
    group_start_times = times_relative_to_onset[group_start_indices]
    group_spacings = np.diff(group_start_times)
    peaks, _ = find_peaks(spectral_radii)
    near_one_peak_indices = peaks[spectral_radii[peaks] >= 0.99]
    unstable_peak_indices, _ = find_peaks(
        spectral_radii,
        height=1.0,
        distance=max(1, int(round(4.0 / step_seconds))),
    )
    unstable_peak_times = times_relative_to_onset[unstable_peak_indices]
    unstable_peak_spacings = np.diff(unstable_peak_times)
    repeating_spacing = bool(
        group_spacings.size >= 2
        and np.allclose(
            group_spacings,
            np.median(group_spacings),
            atol=step_seconds / 2,
            rtol=0.0,
        )
    )
    return {
        "min_rho": float(np.min(spectral_radii)),
        "median_rho": float(np.median(spectral_radii)),
        "mean_rho": float(np.mean(spectral_radii)),
        "percentile_95_rho": float(np.percentile(spectral_radii, 95)),
        "percentile_99_rho": float(np.percentile(spectral_radii, 99)),
        "max_rho": float(np.max(spectral_radii)),
        "unstable_count": int(unstable_indices.size),
        "unstable_fraction": float(unstable_indices.size / spectral_radii.size),
        "unstable_indices": unstable_indices,
        "unstable_times_relative_to_onset": times_relative_to_onset[unstable_indices],
        "unstable_group_start_indices": group_start_indices,
        "unstable_group_start_times_relative_to_onset": group_start_times,
        "unstable_group_spacings_seconds": group_spacings,
        "median_unstable_group_spacing_seconds": (
            float(np.median(group_spacings)) if group_spacings.size else None
        ),
        "repeating_unstable_group_spacing": repeating_spacing,
        "near_one_local_maximum_indices": near_one_peak_indices,
        "near_one_local_maximum_times_relative_to_onset": times_relative_to_onset[
            near_one_peak_indices
        ],
        "near_one_local_maximum_radii": spectral_radii[near_one_peak_indices],
        "principal_unstable_peak_indices": unstable_peak_indices,
        "principal_unstable_peak_times_relative_to_onset": unstable_peak_times,
        "principal_unstable_peak_radii": spectral_radii[unstable_peak_indices],
        "principal_unstable_peak_spacings_seconds": unstable_peak_spacings,
        "repeating_principal_peak_spacing": bool(
            unstable_peak_spacings.size >= 2
            and np.allclose(
                unstable_peak_spacings,
                np.median(unstable_peak_spacings),
                atol=step_seconds / 2,
                rtol=0.0,
            )
        ),
    }


def analyze_condition(
    raw: Any,
    condition: Condition,
    onset_time: float,
    crop_start: float,
) -> dict[str, Any]:
    windows, relative_times = create_sliding_windows(
        raw,
        window_size_ms=condition.window_ms,
        step_size_ms=STEP_MS,
    )
    times_relative_to_onset = relative_times + crop_start - onset_time
    matrices = estimate_transition_matrices(windows, l2_lambda=condition.ridge)
    spectral_radii = compute_spectral_radii(matrices)
    summary = summarize_condition(
        spectral_radii,
        times_relative_to_onset,
        STEP_MS / 1000.0,
    )
    return {
        "spectral_radii": spectral_radii,
        "window_times_relative_to_onset": times_relative_to_onset,
        "channel_count": len(raw.ch_names),
        "n_windows": len(windows),
        **summary,
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_comparison_npz(
    path: str | Path,
    results: dict[str, dict[str, Any]],
    signal_arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> Path:
    payload: dict[str, np.ndarray] = {}
    for label, result in results.items():
        for key, value in result.items():
            if value is not None:
                payload[f"{label}_{key}"] = np.asarray(value)
    for key, value in signal_arrays.items():
        payload[f"signal_{key}"] = np.asarray(value)
    for key, value in metadata.items():
        if value is not None and not isinstance(value, (dict, list)):
            payload[f"metadata_{key}"] = np.asarray(value)
    output = prepare_output(path)
    np.savez_compressed(output, **payload)
    return output


def save_signal_plot(
    path: str | Path,
    signal_arrays: dict[str, np.ndarray],
    onset_offset: float,
) -> Path | None:
    if not all(f"{name}_signal" in signal_arrays for name in TARGET_CHANNELS):
        return None
    plt = pyplot()
    figure, axes = plt.subplots(2, 2, figsize=(12, 7))
    times = signal_arrays["signal_times_relative_to_crop_start"] - onset_offset
    for row, name in enumerate(TARGET_CHANNELS):
        signal = signal_arrays[f"{name}_signal"]
        frequencies = signal_arrays[f"{name}_psd_frequencies"]
        psd = signal_arrays[f"{name}_psd"]
        envelope_frequencies = signal_arrays[
            f"{name}_rms_envelope_psd_frequencies"
        ]
        envelope_psd = signal_arrays[f"{name}_rms_envelope_psd"]
        axes[row, 0].plot(times, signal, lw=0.7)
        axes[row, 0].set(
            ylabel=name,
            xlabel="Time relative to onset (s)",
            xlim=(times[0], times[-1]),
        )
        low = (frequencies > 0) & (frequencies <= 5.0)
        envelope_low = (envelope_frequencies > 0) & (envelope_frequencies <= 1.0)
        axes[row, 1].semilogy(
            frequencies[low],
            psd[low],
            lw=1.0,
            alpha=0.65,
            label="Signal PSD",
        )
        axes[row, 1].semilogy(
            envelope_frequencies[envelope_low],
            envelope_psd[envelope_low],
            lw=1.5,
            label="250-ms RMS-envelope PSD",
        )
        axes[row, 1].axvline(0.2, color="tab:red", ls="--", label="0.2 Hz")
        axes[row, 1].set(xlabel="Frequency (Hz)", ylabel="PSD")
        axes[row, 1].legend()
        for axis in axes[row]:
            axis.grid(True, alpha=0.3)
    figure.tight_layout()
    output = prepare_output(path)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def save_comparison_plot(
    path: str | Path,
    results: dict[str, dict[str, Any]],
) -> Path:
    plt = pyplot()
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for axis, condition in zip(axes.flat, CONDITIONS):
        result = results[condition.label]
        axis.plot(
            result["window_times_relative_to_onset"],
            result["spectral_radii"],
            lw=1.0,
        )
        axis.axhline(1.0, color="tab:red", ls="--", lw=1.2)
        axis.set(
            title=(
                f"{condition.label}: {condition.description}\n"
                f"window={condition.window_ms:g} ms, ridge={condition.ridge:g}"
            ),
            xlabel="Time relative to onset (s)",
            ylabel=r"Spectral radius $\rho(A_j)$",
        )
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    output = prepare_output(path)
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--subject-prefix", default=DEFAULT_SUBJECT_PREFIX)
    parser.add_argument(
        "--output",
        default=str(generated_path("real_ieeg_stability_comparison.npz")),
    )
    parser.add_argument(
        "--summary-output",
        default=str(generated_path("real_ieeg_stability_comparison.json")),
    )
    parser.add_argument(
        "--plot-output",
        default=str(generated_path("real_ieeg_stability_comparison.png")),
    )
    parser.add_argument(
        "--signal-plot-output",
        default=str(generated_path("real_ieeg_g11_g12_diagnostics.png")),
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    (
        filtered_pre_car,
        channel_table,
        onset_time,
        crop_start,
        vhdr_file,
        channels_file,
        resolved_prefix,
        dropped_bad_channels,
    ) = load_filtered_pre_car(args.data_dir, args.subject_prefix)
    mne, _ = require_optional_dependencies()
    raw_header = mne.io.read_raw_brainvision(vhdr_file, preload=False, verbose=False)
    target_metadata, non_ecog = channel_metadata(
        raw_header,
        filtered_pre_car,
        channel_table,
    )

    current_raw, _ = apply_channel_selection_and_car(filtered_pre_car, False)
    removed_raw, additionally_removed = apply_channel_selection_and_car(
        filtered_pre_car,
        True,
    )
    signal_diagnostics, signal_arrays = compute_signal_diagnostics(
        current_raw,
        filtered_pre_car,
    )

    results: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        raw = removed_raw if condition.remove_target_channels else current_raw
        print(
            f"Condition {condition.label}: {condition.description}; "
            f"channels={len(raw.ch_names)}, window={condition.window_ms:g} ms, "
            f"ridge={condition.ridge:g}"
        )
        results[condition.label] = analyze_condition(
            raw,
            condition,
            onset_time,
            crop_start,
        )

    metadata = {
        "dataset_accession": DATASET_ACCESSION,
        "canonical_subject": CANONICAL_SUBJECT,
        "canonical_run": CANONICAL_RUN,
        "local_subject_prefix": resolved_prefix,
        "source_file_name": vhdr_file.name,
        "channels_file_name": channels_file.name,
        "sampling_frequency_hz": float(filtered_pre_car.info["sfreq"]),
        "seconds_before": SECONDS_BEFORE,
        "seconds_after": SECONDS_AFTER,
        "step_ms": STEP_MS,
        "notch_frequency_hz": NOTCH_FREQUENCY_HZ,
        "notch_width_hz": NOTCH_WIDTH_HZ,
        "highpass_frequency_hz": HIGHPASS_FREQUENCY_HZ,
        "highpass_filter_order": FILTER_ORDER,
        "lowpass_applied": False,
        "common_average_reference": True,
        "resampled": False,
        "bad_channels_dropped": dropped_bad_channels,
        "extra_channels_removed_before_car": additionally_removed,
    }
    save_comparison_npz(args.output, results, signal_arrays, metadata)
    save_comparison_plot(args.plot_output, results)
    save_signal_plot(
        args.signal_plot_output,
        signal_arrays,
        onset_time - crop_start,
    )

    summary_payload = {
        "metadata": metadata,
        "target_channel_metadata": target_metadata,
        "retained_non_ecog_channels": non_ecog,
        "signal_diagnostics": signal_diagnostics,
        "conditions": {
            condition.label: {
                "description": condition.description,
                "remove_target_channels": condition.remove_target_channels,
                "window_ms": condition.window_ms,
                "step_ms": STEP_MS,
                "ridge": condition.ridge,
                "channel_count": results[condition.label]["channel_count"],
                "n_windows": results[condition.label]["n_windows"],
                **{
                    key: _json_value(value)
                    for key, value in results[condition.label].items()
                    if key
                    not in {
                        "spectral_radii",
                        "window_times_relative_to_onset",
                        "channel_count",
                        "n_windows",
                    }
                },
            }
            for condition in CONDITIONS
        },
    }
    save_json(args.summary_output, _json_value(summary_payload))

    print("\ncondition | channels | window_ms | ridge | unstable | max_rho")
    for condition in CONDITIONS:
        result = results[condition.label]
        print(
            f"{condition.label:>9} | {result['channel_count']:>8} | "
            f"{condition.window_ms:>9g} | {condition.ridge:>7g} | "
            f"{result['unstable_count']:>8} | {result['max_rho']:.12g}"
        )
        print(
            "  rho summary: "
            f"min={result['min_rho']:.12g}, "
            f"median={result['median_rho']:.12g}, "
            f"mean={result['mean_rho']:.12g}, "
            f"p95={result['percentile_95_rho']:.12g}, "
            f"p99={result['percentile_99_rho']:.12g}"
        )
        print(f"  unstable indices: {result['unstable_indices'].tolist()}")
        print(
            "  unstable times relative to onset: "
            f"{result['unstable_times_relative_to_onset'].tolist()}"
        )
        print(
            "  unstable-group spacings (s): "
            f"{result['unstable_group_spacings_seconds'].tolist()}"
        )
        print(
            "  principal unstable peaks: "
            f"{result['principal_unstable_peak_indices'].tolist()}"
        )
        print(
            "  principal-peak spacings (s): "
            f"{result['principal_unstable_peak_spacings_seconds'].tolist()}"
        )
    return results


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
