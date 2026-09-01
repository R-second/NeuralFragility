"""Smoke and numerical-definition tests for the reproducible paper figures."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from paper_figures import comparison_experiments
from paper_figures.fig3_algorithm2_hard_case import make_figure as make_figure_3
from paper_figures.fig4_time_error_comparison import make_figure as make_figure_4
from paper_figures.fig10_pseudospectrum import MATRIX, compute_pseudospectrum
from paper_figures.fig11_column_structured_perturbation import (
    COLUMN_INDEX_ZERO_BASED,
    sample_eigenvalues,
)
from paper_figures.real_ieeg import build_parser


PAPER_DIR = REPOSITORY_ROOT / "paper_figures"
DATA_DIR = PAPER_DIR / "data"


def test_repository_figure_assets_are_safe_numpy_files() -> None:
    assert not list(PAPER_DIR.rglob("*.pkl"))
    with np.load(DATA_DIR / "hard_case_matrix2.npz", allow_pickle=False) as data:
        assert data.files == ["A"]
        assert data["A"].shape == (9, 9)

    for size in (10, 50, 100):
        with np.load(DATA_DIR / f"comparison_results_N{size}.npz", allow_pickle=False) as data:
            assert int(data["N"]) == size
            assert int(data["reference_grid_points"]) == 10_000
            assert str(data["error_metric"]) == "absolute_error_in_xi"

    sources = json.loads((DATA_DIR / "SOURCES.json").read_text(encoding="utf-8"))
    assert sources["hard_case_matrix2.npz"]["converted_from"] == "hard_case_matrix2.pkl"
    for asset_name, provenance in sources.items():
        digest = hashlib.sha256((DATA_DIR / asset_name).read_bytes()).hexdigest()
        assert digest == provenance["asset_sha256"]


def test_hard_case_figure_uses_safe_matrix_and_core_algorithm(tmp_path: Path) -> None:
    figure = tmp_path / "fig3.png"
    data_file = tmp_path / "fig3.npz"
    make_figure_3(
        str(DATA_DIR / "hard_case_matrix2.npz"),
        str(figure),
        str(data_file),
        grid_points=31,
        epsilon=1e-6,
        max_iter=2,
    )
    assert figure.stat().st_size > 0
    with np.load(data_file, allow_pickle=False) as data:
        assert data["A"].shape == (9, 9)
        assert data["objective_xi"].shape == (31,)
        assert float(data["stability_radius"]) == pytest.approx(1.0 / float(data["final_xi"]))


def test_published_comparison_figure_preserves_reference_and_error_metric(tmp_path: Path) -> None:
    figure = tmp_path / "fig4.png"
    data_file = tmp_path / "fig4.npz"
    make_figure_4(str(figure), str(data_file))
    assert figure.stat().st_size > 0
    with np.load(data_file, allow_pickle=False) as data:
        assert data["sizes"].tolist() == [10, 50, 100]
        assert int(data["reference_grid_points"]) == 10_000
        assert str(data["error_metric"]) == "absolute_error_in_xi"
        assert str(data["source"]) == "published_converted_assets"


def test_comparison_collection_uses_absolute_xi_error(monkeypatch: pytest.MonkeyPatch) -> None:
    grid_points_used: list[int] = []

    monkeypatch.setattr(
        comparison_experiments,
        "generate_stable_matrix",
        lambda size, rng: np.eye(size),
    )

    def fake_grid(matrix: np.ndarray, channel_index: int, grid_points: int) -> tuple[float, float]:
        grid_points_used.append(grid_points)
        return (10.0 if grid_points == 10_000 else 7.0), 0.25

    monkeypatch.setattr(comparison_experiments, "grid_search_xi", fake_grid)
    monkeypatch.setattr(
        comparison_experiments,
        "branch_filter_xi",
        lambda matrix, channel_index, epsilon, gamma=0.01, max_iter=20: (13.0, 0.5),
    )
    data = comparison_experiments.collect_comparison(
        size=2,
        trials=1,
        grid_resolutions=(100,),
        epsilon_values=(1e-6,),
        seed=0,
    )

    assert grid_points_used == [10_000, 100]
    np.testing.assert_array_equal(data["avg_grid_errors"], [3.0])
    np.testing.assert_array_equal(data["avg_branch_errors"], [3.0])
    assert str(data["error_metric"]) == "absolute_error_in_xi"


def test_pseudospectrum_is_operator_two_norm() -> None:
    data = compute_pseudospectrum(points=13, epsilon=0.05)
    row, column = 4, 7
    z = data["X"][row, column] + 1j * data["Y"][row, column]
    singular_values = np.linalg.svd(z * np.eye(2) - MATRIX, compute_uv=False)
    expected = 1.0 / singular_values[-1]

    assert int(data["norm_order"]) == 2
    assert data["resolvent_norm_2"][row, column] == pytest.approx(expected, rel=1e-14)
    assert data["resolvent_norm_2"][row, column] != pytest.approx(
        np.sqrt(np.sum(1.0 / singular_values**2)), rel=1e-7
    )


def test_structured_perturbations_target_second_column() -> None:
    data = sample_eigenvalues(samples=50, epsilon=0.73, seed=7)
    assert COLUMN_INDEX_ZERO_BASED == 1
    assert int(data["column_index_zero_based"]) == 1
    assert int(data["column_index_one_based"]) == 2
    assert float(data["stability_radius_grid_10000"]) == pytest.approx(
        0.7413819018,
        rel=1e-8,
    )
    assert data["perturbed_eigenvalues"].shape == (50, 2)
    assert np.all(np.linalg.norm(data["perturbations"], axis=1) < 0.73)


def test_real_ieeg_figure_defaults_are_method_specific() -> None:
    grid = build_parser(8, "grid search").parse_args([])
    branch = build_parser(9, "branch filtering method").parse_args([])

    assert grid.grid_points == 100
    assert branch.epsilon == pytest.approx(1e-6)
    assert (grid.seconds_before, grid.seconds_after) == (30.0, 30.0)
    assert (branch.window_ms, branch.step_ms, branch.ridge) == (500.0, 125.0, 1e-3)
    assert grid.output != branch.output
    assert grid.data_output != branch.data_output


@pytest.mark.parametrize(
    "script",
    [
        "fig3_algorithm2_hard_case.py",
        "fig4_time_error_comparison.py",
        "collect_fig4_comparison.py",
        "fig5_runtime_scatter.py",
        "fig6_grid_resolution_sweep.py",
        "fig7_branch_epsilon_sweep.py",
        "fig8_real_ieeg_grid.py",
        "fig9_real_ieeg_branch.py",
        "fig10_pseudospectrum.py",
        "fig11_column_structured_perturbation.py",
    ],
)
def test_figure_script_is_directly_runnable(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, str(PAPER_DIR / script), "--help"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout
