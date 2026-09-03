"""Compare real-iEEG channel selection and CAR without computing fragility."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import detrend, find_peaks, welch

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
from paper_figures.diagnose_real_ieeg_stability import (
    _json_value,
    compute_spectral_radii,
    summarize_condition,
)


DATASET_ACCESSION = "OpenNeuro ds003029"
CANONICAL_SUBJECT = "sub-pt01"
CANONICAL_RUN = "run-01"
DEFAULT_DATA_DIR = "data/MNE-epilepsy-ecog-data"
DEFAULT_SUBJECT_PREFIX = "sub-pt1_ses-presurgery_task-ictal"
SECONDS_BEFORE = 30.0
SECONDS_AFTER = 30.0
WINDOW_MS = 500.0
STEP_MS = 125.0
RIDGE = 1e-3
NOTCH_FREQUENCY_HZ = 60.0
NOTCH_WIDTH_HZ = 2.0
HIGHPASS_FREQUENCY_HZ = 0.5
FILTER_ORDER = 4


@dataclass(frozen=True)
class ChannelCondition:
    label: str
    description: str
    selection: str
    use_car: bool


CONDITIONS = (
    ChannelCondition("A", "current production behavior", "current", True),
    ChannelCondition("E", "robust bad-channel removal", "robust", True),
    ChannelCondition("F", "good ECOG only", "good_ecog", True),
    ChannelCondition("G", "good ECOG only, no CAR", "good_ecog", False),
    ChannelCondition("H", "robust bad-channel removal, no CAR", "robust", False),
)


def read_channel_table_literal(path: str | Path) -> list[dict[str, str]]:
    """Read channels.tsv without treating literal values such as ``N/A`` as NA."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def select_channel_names(
    raw_names: list[str],
    channel_rows: list[dict[str, str]],
    selection: str,
    production_bad_channels: list[Any],
) -> list[str]:
    """Select channels in raw order for one diagnostic condition."""
    if selection == "current":
        return [name for name in raw_names if name not in production_bad_channels]

    rows_by_name = {row["name"]: row for row in channel_rows}
    if selection == "robust":
        return [
            name
            for name in raw_names
            if rows_by_name.get(name, {}).get("status", "").strip().lower() != "bad"
        ]
    if selection == "good_ecog":
        return [
            name
            for name in raw_names
            if rows_by_name.get(name, {}).get("status", "").strip().lower()
            == "good"
            and rows_by_name.get(name, {}).get("type", "").strip().upper()
            == "ECOG"
        ]
    raise ValueError(f"Unknown channel selection: {selection}")


def apply_selection_and_reference(
    filtered_raw: Any,
    selected_names: list[str],
    use_car: bool,
) -> tuple[Any, list[str]]:
    """Apply channel selection before the optional common-average reference."""
    raw = filtered_raw.copy()
    removed = [name for name in raw.ch_names if name not in selected_names]
    if removed:
        raw.drop_channels(removed)
    if use_car:
        raw.set_eeg_reference(ref_channels="average", projection=False)
    return raw, removed


def load_filtered_all_channels(
    data_dir: str,
    subject_prefix: str,
) -> tuple[Any, float, float, Path, Path, Path, str, list[Any]]:
    """Crop and independently filter every raw channel, stopping before selection/CAR."""
    mne, _ = require_optional_dependencies()
    vhdr_file, events_file, channels_file, resolved_prefix = resolve_openneuro_files(
        data_dir,
        subject_prefix,
    )
    onset_time = detect_seizure_onset(events_file)
    production_bad_channels = load_bad_channels(channels_file)
    raw_header = mne.io.read_raw_brainvision(vhdr_file, preload=False, verbose=False)
    crop_start = max(0.0, onset_time - SECONDS_BEFORE)
    crop_end = min(float(raw_header.times[-1]), onset_time + SECONDS_AFTER)
    raw = raw_header.crop(tmin=crop_start, tmax=crop_end)
    raw.load_data()
    raw.notch_filter(freqs=NOTCH_FREQUENCY_HZ, notch_widths=NOTCH_WIDTH_HZ)
    raw.filter(
        l_freq=HIGHPASS_FREQUENCY_HZ,
        h_freq=None,
        method="iir",
        iir_params={"order": FILTER_ORDER, "ftype": "butter"},
    )
    return (
        raw,
        onset_time,
        crop_start,
        events_file,
        channels_file,
        vhdr_file.with_suffix(".vmrk"),
        resolved_prefix,
        production_bad_channels,
    )


def analyze_condition(
    raw: Any,
    onset_time: float,
    crop_start: float,
) -> tuple[dict[str, Any], np.ndarray]:
    windows, relative_times = create_sliding_windows(
        raw,
        window_size_ms=WINDOW_MS,
        step_size_ms=STEP_MS,
    )
    times = relative_times + crop_start - onset_time
    matrices = estimate_transition_matrices(windows, l2_lambda=RIDGE)
    radii = compute_spectral_radii(matrices)
    return (
        {
            "spectral_radii": radii,
            "window_times_relative_to_onset": times,
            "channel_count": len(raw.ch_names),
            "channel_names": np.asarray(raw.ch_names, dtype=np.str_),
            "n_windows": len(windows),
            **summarize_condition(radii, times, STEP_MS / 1000.0),
        },
        windows,
    )


def _safe_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) <= np.finfo(float).eps or np.std(second) <= np.finfo(float).eps:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def compute_global_envelope(
    windows: np.ndarray,
    window_times: np.ndarray,
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize pre-CAR good-ECOG RMS envelopes on the analysis windows."""
    per_channel_rms = np.sqrt(np.mean(windows**2, axis=2))
    mean_rms = np.mean(per_channel_rms, axis=1)
    median_rms = np.median(per_channel_rms, axis=1)
    q25_rms = np.percentile(per_channel_rms, 25, axis=1)
    q75_rms = np.percentile(per_channel_rms, 75, axis=1)
    envelope_fs = 1000.0 / STEP_MS
    frequencies, mean_psd = welch(
        mean_rms,
        fs=envelope_fs,
        nperseg=min(len(mean_rms), 160),
        detrend="constant",
    )
    _, median_psd = welch(
        median_rms,
        fs=envelope_fs,
        nperseg=min(len(median_rms), 160),
        detrend="constant",
    )
    positive_below_one = (frequencies > 0) & (frequencies < 1.0)
    index_02 = int(np.argmin(np.abs(frequencies - 0.2)))
    low_band = (frequencies >= 0.05) & (frequencies <= 1.0)
    lag = int(round(5.0 * envelope_fs))
    detrended_mean_rms = detrend(mean_rms, type="linear")
    detrended_median_rms = detrend(median_rms, type="linear")
    pre_onset = window_times < 0.0
    pre_mean_rms = detrend(mean_rms[pre_onset], type="linear")
    pre_median_rms = detrend(median_rms[pre_onset], type="linear")
    pre_frequencies, pre_mean_psd = welch(
        pre_mean_rms,
        fs=envelope_fs,
        nperseg=min(len(pre_mean_rms), 160),
        detrend="constant",
    )
    _, pre_median_psd = welch(
        pre_median_rms,
        fs=envelope_fs,
        nperseg=min(len(pre_median_rms), 160),
        detrend="constant",
    )
    pre_positive_below_one = (pre_frequencies > 0) & (pre_frequencies < 1.0)
    pre_index_02 = int(np.argmin(np.abs(pre_frequencies - 0.2)))
    pre_low_band = (pre_frequencies >= 0.05) & (pre_frequencies <= 1.0)
    prominence = max(float(np.std(mean_rms)) * 0.2, np.finfo(float).eps)
    envelope_peaks, _ = find_peaks(
        mean_rms,
        distance=int(round(4.0 * envelope_fs)),
        prominence=prominence,
    )
    rho_peaks = np.asarray(results["A"]["principal_unstable_peak_indices"])
    if envelope_peaks.size and rho_peaks.size:
        alignment = np.asarray(
            [
                window_times[envelope_peaks][
                    np.argmin(np.abs(window_times[envelope_peaks] - window_times[index]))
                ]
                - window_times[index]
                for index in rho_peaks
            ]
        )
    else:
        alignment = np.asarray([], dtype=float)
    return {
        "per_channel_rms": per_channel_rms,
        "mean_rms": mean_rms,
        "median_rms": median_rms,
        "q25_rms": q25_rms,
        "q75_rms": q75_rms,
        "frequencies": frequencies,
        "mean_rms_psd": mean_psd,
        "median_rms_psd": median_psd,
        "detrended_mean_rms": detrended_mean_rms,
        "detrended_median_rms": detrended_median_rms,
        "pre_onset_frequencies": pre_frequencies,
        "pre_onset_detrended_mean_rms_psd": pre_mean_psd,
        "pre_onset_detrended_median_rms_psd": pre_median_psd,
        "psd_frequency_nearest_0_2_hz": float(frequencies[index_02]),
        "mean_rms_dominant_frequency_below_1_hz": float(
            frequencies[
                np.flatnonzero(positive_below_one)[
                    np.argmax(mean_psd[positive_below_one])
                ]
            ]
        ),
        "median_rms_dominant_frequency_below_1_hz": float(
            frequencies[
                np.flatnonzero(positive_below_one)[
                    np.argmax(median_psd[positive_below_one])
                ]
            ]
        ),
        "mean_rms_psd_0_2_to_low_band_median": float(
            mean_psd[index_02] / (np.median(mean_psd[low_band]) + np.finfo(float).tiny)
        ),
        "median_rms_psd_0_2_to_low_band_median": float(
            median_psd[index_02]
            / (np.median(median_psd[low_band]) + np.finfo(float).tiny)
        ),
        "mean_rms_autocorrelation_at_5_seconds": _safe_correlation(
            mean_rms[:-lag], mean_rms[lag:]
        ),
        "median_rms_autocorrelation_at_5_seconds": _safe_correlation(
            median_rms[:-lag], median_rms[lag:]
        ),
        "detrended_mean_rms_autocorrelation_at_5_seconds": _safe_correlation(
            detrended_mean_rms[:-lag], detrended_mean_rms[lag:]
        ),
        "detrended_median_rms_autocorrelation_at_5_seconds": _safe_correlation(
            detrended_median_rms[:-lag], detrended_median_rms[lag:]
        ),
        "pre_onset_detrended_mean_rms_autocorrelation_at_5_seconds": _safe_correlation(
            pre_mean_rms[:-lag], pre_mean_rms[lag:]
        ),
        "pre_onset_detrended_median_rms_autocorrelation_at_5_seconds": _safe_correlation(
            pre_median_rms[:-lag], pre_median_rms[lag:]
        ),
        "pre_onset_mean_rms_dominant_frequency_below_1_hz": float(
            pre_frequencies[
                np.flatnonzero(pre_positive_below_one)[
                    np.argmax(pre_mean_psd[pre_positive_below_one])
                ]
            ]
        ),
        "pre_onset_median_rms_dominant_frequency_below_1_hz": float(
            pre_frequencies[
                np.flatnonzero(pre_positive_below_one)[
                    np.argmax(pre_median_psd[pre_positive_below_one])
                ]
            ]
        ),
        "pre_onset_mean_rms_psd_0_2_to_low_band_median": float(
            pre_mean_psd[pre_index_02]
            / (np.median(pre_mean_psd[pre_low_band]) + np.finfo(float).tiny)
        ),
        "pre_onset_median_rms_psd_0_2_to_low_band_median": float(
            pre_median_psd[pre_index_02]
            / (np.median(pre_median_psd[pre_low_band]) + np.finfo(float).tiny)
        ),
        **{
            f"mean_rms_rho_correlation_{label}": _safe_correlation(
                mean_rms,
                result["spectral_radii"],
            )
            for label, result in results.items()
        },
        **{
            f"median_rms_rho_correlation_{label}": _safe_correlation(
                median_rms,
                result["spectral_radii"],
            )
            for label, result in results.items()
        },
        "envelope_peak_indices": envelope_peaks,
        "envelope_peak_times_relative_to_onset": window_times[envelope_peaks],
        "rho_peak_indices": rho_peaks,
        "rho_peak_times_relative_to_onset": window_times[rho_peaks],
        "nearest_envelope_peak_minus_rho_peak_seconds": alignment,
        "median_absolute_peak_alignment_seconds": (
            float(np.median(np.abs(alignment))) if alignment.size else None
        ),
    }


def compute_misc_signal_diagnostics(
    filtered_raw: Any,
    channel_names: list[str],
) -> dict[str, dict[str, float]]:
    """Measure five-second structure in retained good-MISC channels before CAR."""
    fs = float(filtered_raw.info["sfreq"])
    lag = int(round(5.0 * fs))
    diagnostics: dict[str, dict[str, float]] = {}
    for name in channel_names:
        signal = filtered_raw.get_data(picks=[name])[0]
        envelope = np.sqrt(
            np.maximum(
                0.0,
                np.convolve(
                    signal**2,
                    np.ones(int(round(0.25 * fs))) / int(round(0.25 * fs)),
                    mode="same",
                ),
            )
        )
        frequencies, psd = welch(
            envelope,
            fs=fs,
            nperseg=min(signal.size, int(round(20.0 * fs))),
            detrend="constant",
        )
        below_one = (frequencies > 0.0) & (frequencies < 1.0)
        low_band = (frequencies >= 0.05) & (frequencies <= 1.0)
        index_02 = int(np.argmin(np.abs(frequencies - 0.2)))
        diagnostics[name] = {
            "mean": float(np.mean(signal)),
            "standard_deviation": float(np.std(signal)),
            "minimum": float(np.min(signal)),
            "maximum": float(np.max(signal)),
            "raw_autocorrelation_at_5_seconds": _safe_correlation(
                signal[:-lag],
                signal[lag:],
            ),
            "rms_envelope_dominant_frequency_below_1_hz": float(
                frequencies[
                    np.flatnonzero(below_one)[np.argmax(psd[below_one])]
                ]
            ),
            "rms_envelope_psd_0_2_to_low_band_median": float(
                psd[index_02] / (np.median(psd[low_band]) + np.finfo(float).tiny)
            ),
            "rms_envelope_autocorrelation_at_5_seconds": _safe_correlation(
                envelope[:-lag],
                envelope[lag:],
            ),
        }
    return diagnostics


def read_events_literal(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_brainvision_markers(
    path: str | Path,
    sampling_frequency: float,
    onset_time: float,
) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("Mk") or "=" not in line:
            continue
        marker_id, fields_text = line.split("=", maxsplit=1)
        fields = fields_text.split(",")
        if len(fields) < 3:
            continue
        position = int(fields[2])
        time_seconds = (position - 1) / sampling_frequency
        markers.append(
            {
                "marker_id": marker_id,
                "marker_type": fields[0],
                "description": fields[1].replace("\\1", ","),
                "sample_position_one_based": position,
                "time_seconds": time_seconds,
                "time_relative_to_onset": time_seconds - onset_time,
            }
        )
    return markers


def marker_alignment(
    events: list[dict[str, str]],
    markers: list[dict[str, Any]],
    rho_peak_times: np.ndarray,
) -> dict[str, Any]:
    event_records = [
        {
            **row,
            "onset": float(row["onset"]),
            "time_relative_to_onset": float(row["onset"]) - float(events[0]["onset"]),
        }
        for row in events
    ]
    crop_markers = [
        marker
        for marker in markers
        if -SECONDS_BEFORE <= marker["time_relative_to_onset"] <= SECONDS_AFTER
    ]
    marker_times = np.asarray(
        [marker["time_relative_to_onset"] for marker in crop_markers],
        dtype=float,
    )
    nearest_marker_deltas = (
        np.asarray(
            [
                marker_times[np.argmin(np.abs(marker_times - peak))] - peak
                for peak in rho_peak_times
            ]
        )
        if marker_times.size
        else np.asarray([], dtype=float)
    )
    return {
        "events": event_records,
        "markers_in_crop": crop_markers,
        "nearest_marker_minus_rho_peak_seconds": nearest_marker_deltas,
        "rho_peaks_with_marker_within_0_25_seconds": int(
            np.count_nonzero(np.abs(nearest_marker_deltas) <= 0.25)
        ),
    }


def save_npz(
    path: str | Path,
    results: dict[str, dict[str, Any]],
    removed: dict[str, list[str]],
    envelope: dict[str, Any],
    markers: dict[str, Any],
    metadata: dict[str, Any],
    misc_diagnostics: dict[str, dict[str, float]] | None = None,
) -> Path:
    payload: dict[str, np.ndarray] = {}
    for label, result in results.items():
        for key, value in result.items():
            if value is not None:
                payload[f"{label}_{key}"] = np.asarray(value)
        payload[f"{label}_removed_channel_names"] = np.asarray(
            removed[label],
            dtype=np.str_,
        )
    for key, value in envelope.items():
        if value is not None:
            payload[f"envelope_{key}"] = np.asarray(value)
    for key, value in metadata.items():
        if value is not None:
            payload[f"metadata_{key}"] = np.asarray(value)
    marker_records = markers["markers_in_crop"]
    payload["marker_types"] = np.asarray(
        [record["marker_type"] for record in marker_records],
        dtype=np.str_,
    )
    payload["marker_descriptions"] = np.asarray(
        [record["description"] for record in marker_records],
        dtype=np.str_,
    )
    payload["marker_times_relative_to_onset"] = np.asarray(
        [record["time_relative_to_onset"] for record in marker_records],
        dtype=float,
    )
    payload["nearest_marker_minus_rho_peak_seconds"] = np.asarray(
        markers["nearest_marker_minus_rho_peak_seconds"],
        dtype=float,
    )
    for channel_name, diagnostics in (misc_diagnostics or {}).items():
        safe_name = channel_name.replace("$", "dollar_")
        for key, value in diagnostics.items():
            payload[f"misc_{safe_name}_{key}"] = np.asarray(value)
    output = prepare_output(path)
    np.savez_compressed(output, **payload)
    return output


def save_plot(
    path: str | Path,
    times: np.ndarray,
    envelope: dict[str, Any],
    results: dict[str, dict[str, Any]],
) -> Path:
    plt = pyplot()
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(times, envelope["mean_rms"], label="Mean channel RMS", lw=1.2)
    axes[0].plot(times, envelope["median_rms"], label="Median channel RMS", lw=1.2)
    axes[0].fill_between(
        times,
        envelope["q25_rms"],
        envelope["q75_rms"],
        alpha=0.2,
        label="Channel IQR",
    )
    peak_indices = envelope["envelope_peak_indices"]
    axes[0].scatter(
        times[peak_indices],
        envelope["mean_rms"][peak_indices],
        s=24,
        color="black",
        label="Envelope peaks",
    )
    for label, result in results.items():
        axes[1].plot(
            result["window_times_relative_to_onset"],
            result["spectral_radii"],
            lw=1.0,
            label=label,
        )
    for axis in axes:
        axis.axvline(0.0, color="0.3", ls=":", label="Seizure onset")
        axis.grid(True, alpha=0.3)
        axis.legend(ncol=3, fontsize=9)
    axes[0].set(ylabel="Good-ECOG RMS envelope")
    axes[1].axhline(1.0, color="tab:red", ls="--", label=r"$\rho=1$")
    axes[1].set(
        xlabel="Time relative to onset (s)",
        ylabel=r"Spectral radius $\rho(A_j)$",
    )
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
        default=str(generated_path("real_ieeg_channel_car_diagnostic.npz")),
    )
    parser.add_argument(
        "--summary-output",
        default=str(generated_path("real_ieeg_channel_car_diagnostic.json")),
    )
    parser.add_argument(
        "--plot-output",
        default=str(generated_path("real_ieeg_channel_car_diagnostic.png")),
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    (
        filtered_all,
        onset_time,
        crop_start,
        events_file,
        channels_file,
        marker_file,
        resolved_prefix,
        production_bad_channels,
    ) = load_filtered_all_channels(args.data_dir, args.subject_prefix)
    rows = read_channel_table_literal(channels_file)
    raw_names = list(filtered_all.ch_names)
    literal_na_row = next(row for row in rows if row["name"] == "N/A")
    good_misc_names = [
        row["name"]
        for row in rows
        if row["type"].strip().upper() == "MISC"
        and row["status"].strip().lower() == "good"
        and row["name"] in raw_names
    ]
    misc_diagnostics = compute_misc_signal_diagnostics(
        filtered_all,
        good_misc_names,
    )

    results: dict[str, dict[str, Any]] = {}
    removed: dict[str, list[str]] = {}
    good_ecog_windows: np.ndarray | None = None
    for condition in CONDITIONS:
        selected = select_channel_names(
            raw_names,
            rows,
            condition.selection,
            production_bad_channels,
        )
        raw, removed[condition.label] = apply_selection_and_reference(
            filtered_all,
            selected,
            condition.use_car,
        )
        print(
            f"Condition {condition.label}: {condition.description}; "
            f"channels={len(raw.ch_names)}, CAR={condition.use_car}"
        )
        result, windows = analyze_condition(raw, onset_time, crop_start)
        results[condition.label] = result
        if condition.label == "G":
            good_ecog_windows = windows

    if good_ecog_windows is None:
        raise RuntimeError("Condition G windows were not generated.")
    envelope = compute_global_envelope(
        good_ecog_windows,
        results["G"]["window_times_relative_to_onset"],
        results,
    )
    events = read_events_literal(events_file)
    markers = marker_alignment(
        events,
        read_brainvision_markers(
            marker_file,
            float(filtered_all.info["sfreq"]),
            onset_time,
        ),
        results["A"]["principal_unstable_peak_times_relative_to_onset"],
    )
    metadata = {
        "dataset_accession": DATASET_ACCESSION,
        "canonical_subject": CANONICAL_SUBJECT,
        "canonical_run": CANONICAL_RUN,
        "local_subject_prefix": resolved_prefix,
        "sampling_frequency_hz": float(filtered_all.info["sfreq"]),
        "seconds_before": SECONDS_BEFORE,
        "seconds_after": SECONDS_AFTER,
        "window_ms": WINDOW_MS,
        "step_ms": STEP_MS,
        "ridge": RIDGE,
        "notch_frequency_hz": NOTCH_FREQUENCY_HZ,
        "notch_width_hz": NOTCH_WIDTH_HZ,
        "highpass_frequency_hz": HIGHPASS_FREQUENCY_HZ,
        "highpass_filter_order": FILTER_ORDER,
        "lowpass_applied": False,
        "resampled": False,
    }
    save_npz(
        args.output,
        results,
        removed,
        envelope,
        markers,
        metadata,
        misc_diagnostics,
    )
    save_plot(
        args.plot_output,
        results["G"]["window_times_relative_to_onset"],
        envelope,
        results,
    )
    summary = {
        "na_parsing": {
            "literal_tsv_row": literal_na_row,
            "production_pandas_value_type": type(production_bad_channels[-1]).__name__,
            "production_pandas_value_repr": repr(production_bad_channels[-1]),
            "literal_reader_value": literal_na_row["name"],
            "raw_contains_literal_name": "N/A" in raw_names,
        },
        "metadata": metadata,
        "conditions": {
            condition.label: {
                "description": condition.description,
                "selection": condition.selection,
                "use_car": condition.use_car,
                "removed_channel_names": removed[condition.label],
                **{
                    key: value
                    for key, value in results[condition.label].items()
                    if key not in {"spectral_radii", "channel_names"}
                },
            }
            for condition in CONDITIONS
        },
        "global_good_ecog_envelope": {
            key: value
            for key, value in envelope.items()
            if key not in {
                "per_channel_rms",
                "mean_rms",
                "median_rms",
                "q25_rms",
                "q75_rms",
                "frequencies",
                "mean_rms_psd",
                "median_rms_psd",
                "detrended_mean_rms",
                "detrended_median_rms",
                "pre_onset_frequencies",
                "pre_onset_detrended_mean_rms_psd",
                "pre_onset_detrended_median_rms_psd",
            }
        },
        "retained_good_misc_signal_diagnostics": misc_diagnostics,
        "markers": markers,
    }
    save_json(args.summary_output, _json_value(summary))

    print("\ncondition | channels | CAR | unstable | max_rho")
    for condition in CONDITIONS:
        result = results[condition.label]
        print(
            f"{condition.label:>9} | {result['channel_count']:>8} | "
            f"{str(condition.use_car):>5} | {result['unstable_count']:>8} | "
            f"{result['max_rho']:.12g}"
        )
    return results


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
