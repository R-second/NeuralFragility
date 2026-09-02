"""Tests for complete, reproducible Phase 3 result persistence."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import NeuralFragility as nf
from NeuralFragility import results as results_module
from NeuralFragility.workflow import AnalysisParameters, FragilityResult


FIXED_TIME = datetime(
    2026,
    8,
    31,
    23,
    5,
    12,
    tzinfo=timezone(timedelta(hours=9)),
)
EXPECTED_FILES = {
    "neural_fragility.csv",
    "stability_radius.csv",
    "results.npz",
    "heatmap.png",
    "metadata.json",
}


@pytest.fixture
def result(tmp_path) -> FragilityResult:
    source_path = tmp_path / "patient01.csv"
    source_path.write_bytes(b"time_ms,F1,F2\n0,1,2\n1,3,4\n")
    raw_stability_radius = np.asarray(
        [
            [0.12345678901234566, 0.9, 1.0 / 3.0],
            [0.9876543210987654, 0.2, np.nextafter(0.5, 1.0)],
        ],
        dtype=np.float64,
    )
    neural_fragility = np.asarray(
        [
            [0.8750000000000001, 0.0, 0.25],
            [0.0, 0.7777777777777778, 0.6250000000000001],
        ],
        dtype=np.float64,
    )
    return FragilityResult(
        raw_stability_radius=raw_stability_radius,
        neural_fragility=neural_fragility,
        window_times=np.asarray([10.1, 10.2, 10.3], dtype=np.float64),
        channel_names=("F1", "F2"),
        sampling_frequency=100.0,
        parameters=AnalysisParameters(
            window_ms=200.0,
            step_ms=100.0,
            ridge=0.002,
        ),
        source_path=source_path,
        time_column="time_ms",
        sampling_frequency_source="time",
        n_samples=40,
        source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
    )


@pytest.fixture(autouse=True)
def fixed_local_time(monkeypatch) -> None:
    monkeypatch.setattr(results_module, "_local_now", lambda: FIXED_TIME)


def test_default_structure_and_collision_do_not_overwrite(
    tmp_path,
    monkeypatch,
    result,
) -> None:
    monkeypatch.chdir(tmp_path)

    first = nf.save_fragility_result(result)
    second = nf.save_fragility_result(result)

    assert first.run_directory == (
        tmp_path / "results" / "patient01" / "20260831-230512"
    ).relative_to(tmp_path)
    assert second.run_directory.name == "20260831-230512-01"
    assert {path.name for path in first.run_directory.iterdir()} == EXPECTED_FILES
    assert {path.name for path in second.run_directory.iterdir()} == EXPECTED_FILES


def test_csv_outputs_preserve_schema_order_and_float64_values(tmp_path, result) -> None:
    original_raw = result.raw_stability_radius.copy()
    original_neural_fragility = result.neural_fragility.copy()
    saved = nf.save_fragility_result(result, output_dir=tmp_path / "custom")

    neural_times, neural_values, neural_header = _read_result_csv(
        saved.neural_fragility_csv
    )
    raw_times, raw_values, raw_header = _read_result_csv(
        saved.stability_radius_csv
    )

    assert neural_header == ["time", "F1", "F2"]
    assert raw_header == ["time", "F1", "F2"]
    np.testing.assert_array_equal(neural_times, result.window_times)
    np.testing.assert_array_equal(raw_times, result.window_times)
    np.testing.assert_array_equal(neural_values, result.neural_fragility)
    np.testing.assert_array_equal(raw_values, result.raw_stability_radius)
    np.testing.assert_array_equal(result.raw_stability_radius, original_raw)
    np.testing.assert_array_equal(
        result.neural_fragility,
        original_neural_fragility,
    )


def test_npz_has_pickle_free_exact_schema_and_full_precision(tmp_path, result) -> None:
    saved = nf.save_fragility_result(result, output_dir=tmp_path / "results")

    with np.load(saved.npz, allow_pickle=False) as bundle:
        assert set(bundle.files) == {
            "raw_stability_radius",
            "neural_fragility",
            "window_times",
            "channel_names",
        }
        np.testing.assert_array_equal(
            bundle["raw_stability_radius"],
            result.raw_stability_radius,
        )
        np.testing.assert_array_equal(
            bundle["neural_fragility"],
            result.neural_fragility,
        )
        np.testing.assert_array_equal(bundle["window_times"], result.window_times)
        np.testing.assert_array_equal(bundle["channel_names"], ["F1", "F2"])
        assert bundle["channel_names"].dtype.kind == "U"


def test_metadata_describes_actual_run(tmp_path, result) -> None:
    saved = nf.save_fragility_result(result, output_dir=tmp_path / "results")
    metadata_text = saved.metadata.read_text(encoding="utf-8")
    metadata = json.loads(metadata_text)

    assert metadata == {
        "channel_names": ["F1", "F2"],
        "created_at": "2026-08-31T23:05:12+09:00",
        "epsilon": result.parameters.epsilon,
        "generated_files": {
            "heatmap": "heatmap.png",
            "neural_fragility_csv": "neural_fragility.csv",
            "npz": "results.npz",
            "stability_radius_csv": "stability_radius.csv",
        },
        "gamma": result.parameters.gamma,
        "grid_points": result.parameters.grid_points,
        "input_file": "patient01.csv",
        "input_file_name": "patient01.csv",
        "input_file_stem": "patient01",
        "input_sha256": result.source_sha256,
        "max_iter": result.parameters.max_iter,
        "method": result.parameters.method,
        "n_channels": 2,
        "n_samples": 40,
        "n_windows": 3,
        "neuralfragility_version": nf.__version__,
        "numpy_version": np.__version__,
        "platform": metadata["platform"],
        "python_version": metadata["python_version"],
        "result_format_version": "1.0",
        "ridge": 0.002,
        "sampling_frequency_hz": 100.0,
        "sampling_frequency_source": "time_ms",
        "scipy_version": metadata["scipy_version"],
        "step_ms": 100.0,
        "step_samples": 10,
        "time_column": "time_ms",
        "window_ms": 200.0,
        "window_samples": 20,
    }
    assert metadata["platform"]
    assert metadata["python_version"]
    assert metadata["scipy_version"]
    assert str(tmp_path) not in metadata_text


def test_metadata_uses_hash_captured_before_source_changes(tmp_path) -> None:
    input_path = tmp_path / "source.csv"
    original_bytes = b"ch1,ch2\n1,2\n2,3\n3,4\n4,5\n"
    input_path.write_bytes(original_bytes)

    analysis = nf.analyze_csv(
        input_path,
        fs=100.0,
        window_ms=20.0,
        step_ms=10.0,
    )
    expected_sha256 = hashlib.sha256(original_bytes).hexdigest()
    assert analysis.source_sha256 == expected_sha256

    input_path.write_bytes(b"ch1,ch2\n100,200\n200,300\n")
    saved = nf.save_fragility_result(analysis, output_dir=tmp_path / "results")
    metadata = json.loads(saved.metadata.read_text(encoding="utf-8"))

    assert metadata["input_sha256"] == expected_sha256
    assert metadata["input_sha256"] != hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest()


def test_fileless_result_uses_null_file_metadata(tmp_path, result) -> None:
    fileless_result = replace(
        result,
        source_path=None,
        source_sha256=None,
        time_column=None,
        sampling_frequency_source="explicit",
    )

    saved = nf.save_fragility_result(
        fileless_result,
        output_dir=tmp_path / "results",
    )
    metadata = json.loads(saved.metadata.read_text(encoding="utf-8"))

    assert saved.run_directory.parent == tmp_path / "results" / "analysis"
    assert metadata["input_file"] is None
    assert metadata["input_file_name"] is None
    assert metadata["input_file_stem"] is None
    assert metadata["input_sha256"] is None


def test_heatmap_is_nonempty_png(tmp_path, result) -> None:
    saved = nf.save_fragility_result(result, output_dir=tmp_path / "results")

    assert saved.heatmap.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert saved.heatmap.stat().st_size > 1000


def test_python_api_analyze_then_save(tmp_path) -> None:
    input_path = tmp_path / "signal.csv"
    lines = ["time,A,B"]
    for index in range(20):
        time = index / 100.0
        lines.append(
            f"{time:.2f},{np.sin(2 * np.pi * time):.17g},"
            f"{np.cos(2 * np.pi * time):.17g}"
        )
    input_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    analysis = nf.analyze_csv(
        input_path,
        window_ms=100.0,
        step_ms=50.0,
    )
    saved = nf.save_fragility_result(analysis, output_dir=tmp_path / "api-results")

    assert saved.run_directory.parent == tmp_path / "api-results" / "signal"
    assert {path.name for path in saved.run_directory.iterdir()} == EXPECTED_FILES


def test_failed_write_leaves_no_complete_or_temporary_run(
    tmp_path,
    monkeypatch,
    result,
) -> None:
    def fail_heatmap(*_args, **_kwargs):
        raise OSError("simulated heatmap failure")

    monkeypatch.setattr(results_module, "save_fragility_heatmap", fail_heatmap)
    output_dir = tmp_path / "results"

    with pytest.raises(OSError, match="simulated heatmap failure"):
        nf.save_fragility_result(result, output_dir=output_dir)

    run_parent = output_dir / "patient01"
    assert run_parent.is_dir()
    assert list(run_parent.iterdir()) == []


def _read_result_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    numeric = np.asarray(rows[1:], dtype=float)
    return numeric[:, 0], numeric[:, 1:].T, header
