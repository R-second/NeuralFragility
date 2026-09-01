"""Persistence for self-contained Neural Fragility result directories."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import datetime
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import scipy

try:
    from ._version import __version__
    from .heatmap_plotting import save_fragility_heatmap
    from .workflow import FragilityResult
except ImportError:
    from _version import __version__
    from heatmap_plotting import save_fragility_heatmap
    from workflow import FragilityResult


RESULT_FORMAT_VERSION = "1.0"
NEURAL_FRAGILITY_CSV = "neural_fragility.csv"
STABILITY_RADIUS_CSV = "stability_radius.csv"
RESULTS_NPZ = "results.npz"
HEATMAP_PNG = "heatmap.png"
METADATA_JSON = "metadata.json"


@dataclass(frozen=True)
class SavedFragilityResult:
    """Paths created by :func:`save_fragility_result`."""

    run_directory: Path
    neural_fragility_csv: Path
    stability_radius_csv: Path
    npz: Path
    heatmap: Path
    metadata: Path


def save_fragility_result(
    result: FragilityResult,
    output_dir: str | PathLike[str] = "results",
) -> SavedFragilityResult:
    """Atomically save a complete, timestamped Neural Fragility result set."""

    _validate_result(result)
    created_at = _local_now()
    timestamp = created_at.strftime("%Y%m%d-%H%M%S")
    input_stem = result.source_path.stem if result.source_path is not None else "analysis"
    run_parent = Path(output_dir).expanduser() / input_stem
    run_parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        prefix=f".{timestamp}-incomplete-",
        dir=run_parent,
    ) as temporary_name:
        temporary_directory = Path(temporary_name)
        _write_result_csv(
            temporary_directory / NEURAL_FRAGILITY_CSV,
            result.window_times,
            result.channel_names,
            result.neural_fragility,
        )
        _write_result_csv(
            temporary_directory / STABILITY_RADIUS_CSV,
            result.window_times,
            result.channel_names,
            result.raw_stability_radius,
        )
        _write_result_npz(temporary_directory / RESULTS_NPZ, result)
        save_fragility_heatmap(result, temporary_directory / HEATMAP_PNG)
        metadata = _build_metadata(result, created_at)
        _write_metadata(temporary_directory / METADATA_JSON, metadata)

        run_directory = _unique_run_directory(run_parent, timestamp)
        temporary_directory.rename(run_directory)

    return SavedFragilityResult(
        run_directory=run_directory,
        neural_fragility_csv=run_directory / NEURAL_FRAGILITY_CSV,
        stability_radius_csv=run_directory / STABILITY_RADIUS_CSV,
        npz=run_directory / RESULTS_NPZ,
        heatmap=run_directory / HEATMAP_PNG,
        metadata=run_directory / METADATA_JSON,
    )


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _unique_run_directory(parent: Path, timestamp: str) -> Path:
    candidate = parent / timestamp
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = parent / f"{timestamp}-{suffix:02d}"
    return candidate


def _validate_result(result: FragilityResult) -> None:
    expected_shape = (result.n_channels, result.n_windows)
    if np.asarray(result.raw_stability_radius).shape != expected_shape:
        raise ValueError(
            "Raw stability radius shape does not match channel and window counts."
        )
    if np.asarray(result.neural_fragility).shape != expected_shape:
        raise ValueError(
            "Neural Fragility shape does not match channel and window counts."
        )
    if np.asarray(result.window_times).shape != (result.n_windows,):
        raise ValueError("Window-time count does not match the result window count.")
    if result.n_windows < 1:
        raise ValueError("At least one analysis window is required to save results.")


def _write_result_csv(
    path: Path,
    window_times: np.ndarray,
    channel_names: tuple[str, ...],
    values: np.ndarray,
) -> None:
    values_by_channel = np.asarray(values, dtype=float)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", *channel_names])
        for window_index, window_time in enumerate(window_times):
            writer.writerow(
                [
                    _format_float(window_time),
                    *(
                        _format_float(value)
                        for value in values_by_channel[:, window_index]
                    ),
                ]
            )


def _format_float(value: float) -> str:
    return format(float(value), ".17g")


def _write_result_npz(path: Path, result: FragilityResult) -> None:
    np.savez_compressed(
        path,
        raw_stability_radius=np.asarray(result.raw_stability_radius),
        neural_fragility=np.asarray(result.neural_fragility),
        window_times=np.asarray(result.window_times),
        channel_names=np.asarray(result.channel_names, dtype=np.str_),
    )


def _build_metadata(
    result: FragilityResult,
    created_at: datetime,
) -> dict[str, Any]:
    parameters = result.parameters
    sampling_frequency_source = result.sampling_frequency_source
    if sampling_frequency_source == "time":
        sampling_frequency_source = result.time_column or "time"

    if result.source_path is None:
        input_file = None
        input_file_name = None
        input_file_stem = None
        input_sha256 = None
    else:
        input_file = result.source_path.name
        input_file_name = result.source_path.name
        input_file_stem = result.source_path.stem
        input_sha256 = _sha256_file(result.source_path)

    return {
        "result_format_version": RESULT_FORMAT_VERSION,
        "created_at": created_at.isoformat(timespec="seconds"),
        "input_file": input_file,
        "input_file_name": input_file_name,
        "input_file_stem": input_file_stem,
        "input_sha256": input_sha256,
        "time_column": result.time_column,
        "sampling_frequency_source": sampling_frequency_source,
        "n_channels": result.n_channels,
        "n_samples": result.n_samples,
        "n_windows": result.n_windows,
        "channel_names": list(result.channel_names),
        "sampling_frequency_hz": result.sampling_frequency,
        "window_samples": int(
            round(parameters.window_ms * result.sampling_frequency / 1000.0)
        ),
        "step_samples": int(
            round(parameters.step_ms * result.sampling_frequency / 1000.0)
        ),
        "window_ms": parameters.window_ms,
        "step_ms": parameters.step_ms,
        "ridge": parameters.ridge,
        "gamma": parameters.gamma,
        "epsilon": parameters.epsilon,
        "method": parameters.method,
        "max_iter": parameters.max_iter,
        "grid_points": parameters.grid_points,
        "neuralfragility_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "generated_files": {
            "neural_fragility_csv": NEURAL_FRAGILITY_CSV,
            "stability_radius_csv": STABILITY_RADIUS_CSV,
            "npz": RESULTS_NPZ,
            "heatmap": HEATMAP_PNG,
        },
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
