"""Tests for the shared Phase 2 command-line interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from NeuralFragility import cli


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_default_length_csv(tmp_path, name="signal.csv") -> Path:
    path = tmp_path / name
    times = np.arange(500, dtype=float) / 1000.0
    lines = ["ch1,ch2"]
    for time in times:
        lines.append(
            f"{np.sin(2 * np.pi * 4 * time):.17g},"
            f"{np.cos(2 * np.pi * 7 * time):.17g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_cli_default_command_computes_and_warns_about_default_fs(
    tmp_path,
    capsys,
) -> None:
    path = _write_default_length_csv(tmp_path)
    output_dir = tmp_path / "results"

    return_code = cli.main([str(path), "--output-dir", str(output_dir)])
    captured = capsys.readouterr()

    assert return_code == 0
    assert "Loaded 2 channels × 500 samples" in captured.out
    assert "Sampling frequency: 1000 Hz" in captured.out
    assert "Window: 500 ms" in captured.out
    assert "Step: 125 ms" in captured.out
    assert "Ridge: 0.001" in captured.out
    assert "Computed 1 windows." in captured.out
    assert "Raw Stability Radius shape: (2, 1)" in captured.out
    assert "Neural Fragility shape: (2, 1)" in captured.out
    assert "Saving results..." in captured.out
    assert "Analysis complete." in captured.out
    assert "Results saved to:" in captured.out
    assert "WARNING: No time column" in captured.err
    assert "Use --fs <Hz>" in captured.err
    run_directories = list((output_dir / "signal").iterdir())
    assert len(run_directories) == 1
    assert {path.name for path in run_directories[0].iterdir()} == {
        "neural_fragility.csv",
        "stability_radius.csv",
        "results.npz",
        "heatmap.png",
        "metadata.json",
    }


def test_cli_reports_time_derived_fs_without_default_warning(tmp_path, capsys) -> None:
    path = tmp_path / "timed.csv"
    lines = ["time,ch1,ch2"]
    for index in range(20):
        lines.append(f"{index / 100:.2f},{index},{index + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return_code = cli.main(
        [
            str(path),
            "--window-ms",
            "100",
            "--step-ms",
            "50",
            "--ridge",
            "0.02",
            "--output-dir",
            str(tmp_path / "custom-results"),
        ]
    )
    captured = capsys.readouterr()

    assert return_code == 0
    assert "Detected sampling frequency: 100 Hz from column 'time'." in captured.out
    assert "Ridge: 0.02" in captured.out
    assert "WARNING" not in captured.err


def test_cli_invalid_csv_returns_concise_error(tmp_path, capsys) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("ch1,ch2\n1,bad\n2,3\n", encoding="utf-8")

    return_code = cli.main([str(path)])
    captured = capsys.readouterr()

    assert return_code == 2
    assert "Error: Non-numeric value at CSV row 2, column 'ch2'" in captured.err
    assert "Traceback" not in captured.err


def test_root_run_fragility_script_uses_shared_cli(tmp_path) -> None:
    path = _write_default_length_csv(tmp_path)
    output_dir = tmp_path / "script-results"

    completed = subprocess.run(
        [
            sys.executable,
            "run_fragility.py",
            str(path),
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Loaded 2 channels × 500 samples" in completed.stdout
    assert "Neural Fragility shape: (2, 1)" in completed.stdout
    assert "Analysis complete." in completed.stdout
    assert "WARNING: No time column" in completed.stderr
    run_directories = list((output_dir / "signal").iterdir())
    assert len(run_directories) == 1
    assert len(list(run_directories[0].iterdir())) == 5


def test_installed_console_entry_point_saves_complete_result(tmp_path) -> None:
    executable = Path(sys.executable).with_name("neural-fragility")
    if not executable.exists():
        return

    path = _write_default_length_csv(tmp_path, name="installed.csv")
    output_dir = tmp_path / "installed-results"
    completed = subprocess.run(
        [
            str(executable),
            str(path),
            "--output-dir",
            str(output_dir),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Analysis complete." in completed.stdout
    run_directories = list((output_dir / "installed").iterdir())
    assert len(run_directories) == 1
    assert {path.name for path in run_directories[0].iterdir()} == {
        "neural_fragility.csv",
        "stability_radius.csv",
        "results.npz",
        "heatmap.png",
        "metadata.json",
    }


def test_cli_help_keeps_algorithm_internals_hidden(capsys) -> None:
    try:
        cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    help_text = capsys.readouterr().out

    assert "--fs" in help_text
    assert "--window-ms" in help_text
    assert "--step-ms" in help_text
    assert "--ridge" in help_text
    assert "--output-dir" in help_text
    assert "--gamma" not in help_text
    assert "--grid-points" not in help_text
    assert "--max-iter" not in help_text
