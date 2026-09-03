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

from paper_figures import (
    check_real_ieeg_stability,
    comparison_experiments,
    diagnose_real_ieeg_channels_car,
    diagnose_real_ieeg_stability,
)
from paper_figures.fig3_algorithm2_hard_case import make_figure as make_figure_3
from paper_figures.fig4_time_error_comparison import make_figure as make_figure_4
from paper_figures.fig10_pseudospectrum import MATRIX, compute_pseudospectrum
from paper_figures.fig11_column_structured_perturbation import (
    COLUMN_INDEX_ZERO_BASED,
    sample_eigenvalues,
)
from paper_figures.check_real_ieeg_stability import (
    build_parser as build_stability_parser,
    compute_spectral_radii,
    summarize_spectral_radii,
)
from paper_figures.record_timing_environment import collect_timing_environment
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
    assert str(data["rng"]) == "PCG64"


def test_real_ieeg_stability_summary_and_exact_defaults() -> None:
    matrices = np.asarray(
        [
            [[0.5, 0.0], [0.0, 0.25]],
            [[1.0, 0.0], [0.0, 0.2]],
            [[0.0, -2.0], [0.5, 0.0]],
        ]
    )
    radii = compute_spectral_radii(matrices)
    np.testing.assert_allclose(radii, [0.5, 1.0, 1.0], atol=1e-14)
    summary = summarize_spectral_radii(radii)
    assert summary["n_windows"] == 3
    assert summary["unstable_count"] == 2
    assert summary["unstable_fraction"] == pytest.approx(2 / 3)

    args = build_stability_parser().parse_args([])
    assert args.data_dir == "data/MNE-epilepsy-ecog-data"
    assert args.subject_prefix == "auto"
    assert args.max_windows == 0


def test_real_ieeg_stability_report_is_pickle_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRaw:
        info = {"sfreq": 1000.0}
        ch_names = ["A", "B"]

    monkeypatch.setattr(
        check_real_ieeg_stability,
        "resolve_openneuro_files",
        lambda data_dir, prefix: (
            Path("sub-pt1_ses-presurgery_task-ictal_ieeg.vhdr"),
            Path("events.tsv"),
            Path("channels.tsv"),
            "sub-pt1_ses-presurgery_task-ictal",
        ),
    )
    monkeypatch.setattr(
        check_real_ieeg_stability,
        "load_and_preprocess_raw",
        lambda args: (FakeRaw(), 75.95, 45.95),
    )
    monkeypatch.setattr(
        check_real_ieeg_stability,
        "create_sliding_windows",
        lambda raw, window_size_ms, step_size_ms: (
            np.zeros((2, 2, 500)),
            np.asarray([0.25, 0.375]),
        ),
    )
    monkeypatch.setattr(
        check_real_ieeg_stability,
        "estimate_transition_matrices",
        lambda windows, l2_lambda: np.asarray(
            [[[0.9, 0.0], [0.0, 0.5]], [[1.1, 0.0], [0.0, 0.5]]]
        ),
    )
    output = tmp_path / "stability.npz"
    args = build_stability_parser().parse_args(["--output", str(output)])
    check_real_ieeg_stability.run(args)

    with np.load(output, allow_pickle=False) as report:
        np.testing.assert_allclose(report["spectral_radii"], [0.9, 1.1])
        np.testing.assert_array_equal(report["unstable_indices"], [1])
        assert int(report["unstable_count"]) == 1
        assert str(report["canonical_subject"]) == "sub-pt01"
        assert str(report["canonical_run"]) == "run-01"
        assert float(report["ridge"]) == pytest.approx(1e-3)


def test_timing_environment_contains_reproducibility_fields() -> None:
    environment = collect_timing_environment()
    assert environment["python_version"]
    assert environment["numpy_version"] == np.__version__
    assert environment["scipy_version"]
    assert environment["architecture"]
    assert set(environment["thread_environment"]) == {
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    }


def test_diagnostic_conditions_and_g11_g12_removal_precede_car() -> None:
    definitions = {
        condition.label: (
            condition.remove_target_channels,
            condition.window_ms,
            condition.ridge,
        )
        for condition in diagnose_real_ieeg_stability.CONDITIONS
    }
    assert definitions == {
        "A": (False, 500.0, 1e-3),
        "B": (True, 500.0, 1e-3),
        "C": (False, 250.0, 1e-4),
        "D": (True, 250.0, 1e-4),
    }

    class FakeRaw:
        def __init__(self, events: list[object] | None = None) -> None:
            self.ch_names = ["G11", "G12", "$G11", "E1"]
            self.events = [] if events is None else events

        def copy(self) -> "FakeRaw":
            copied = FakeRaw()
            copied.ch_names = self.ch_names.copy()
            return copied

        def drop_channels(self, names: list[str]) -> None:
            self.events.append(("drop", tuple(names)))
            self.ch_names = [name for name in self.ch_names if name not in names]

        def set_eeg_reference(self, ref_channels: str, projection: bool) -> None:
            self.events.append(("car", tuple(self.ch_names)))

    filtered = FakeRaw()
    reduced, removed = diagnose_real_ieeg_stability.apply_channel_selection_and_car(
        filtered,
        True,
    )
    assert removed == ["G11", "G12"]
    assert reduced.events == [
        ("drop", ("G11", "G12")),
        ("car", ("$G11", "E1")),
    ]
    assert filtered.ch_names == ["G11", "G12", "$G11", "E1"]


def test_diagnostic_npz_is_pickle_free_and_has_all_conditions(tmp_path: Path) -> None:
    results = {
        label: {
            "spectral_radii": np.asarray([0.9, 1.01]),
            "window_times_relative_to_onset": np.asarray([-1.0, -0.875]),
            "channel_count": 3,
            "n_windows": 2,
            "unstable_indices": np.asarray([1]),
        }
        for label in "ABCD"
    }
    output = diagnose_real_ieeg_stability.save_comparison_npz(
        tmp_path / "comparison.npz",
        results,
        {"G11_signal": np.asarray([1.0, 2.0])},
        {"sampling_frequency_hz": 1000.0},
    )
    with np.load(output, allow_pickle=False) as data:
        for label in "ABCD":
            np.testing.assert_allclose(data[f"{label}_spectral_radii"], [0.9, 1.01])
        np.testing.assert_allclose(data["signal_G11_signal"], [1.0, 2.0])
        assert float(data["metadata_sampling_frequency_hz"]) == 1000.0

    assert not hasattr(diagnose_real_ieeg_stability, "compute_stability_radius")
    assert not hasattr(diagnose_real_ieeg_stability, "calculate_neural_fragility")


def test_diagnostic_identifies_five_second_principal_peak_spacing() -> None:
    radii = np.full(100, 0.95)
    radii[[5, 45, 85]] = 1.001
    times = np.arange(100) * 0.125
    summary = diagnose_real_ieeg_stability.summarize_condition(
        radii,
        times,
        0.125,
    )
    np.testing.assert_array_equal(
        summary["principal_unstable_peak_indices"],
        [5, 45, 85],
    )
    np.testing.assert_allclose(
        summary["principal_unstable_peak_spacings_seconds"],
        [5.0, 5.0],
    )
    assert summary["repeating_principal_peak_spacing"] is True


def test_channel_car_diagnostic_preserves_literal_na_and_selects_ecog(
    tmp_path: Path,
) -> None:
    table = tmp_path / "channels.tsv"
    table.write_text(
        "name\ttype\tstatus\tstatus_description\n"
        "E1\tECOG\tgood\tn/a\n"
        "$G11\tMISC\tgood\tn/a\n"
        "N/A\tECOG\tbad\tn/a\n",
        encoding="utf-8",
    )
    rows = diagnose_real_ieeg_channels_car.read_channel_table_literal(table)
    assert rows[-1]["name"] == "N/A"

    raw_names = ["E1", "$G11", "N/A"]
    production_bad = [float("nan")]
    assert diagnose_real_ieeg_channels_car.select_channel_names(
        raw_names,
        rows,
        "current",
        production_bad,
    ) == raw_names
    assert diagnose_real_ieeg_channels_car.select_channel_names(
        raw_names,
        rows,
        "robust",
        production_bad,
    ) == ["E1", "$G11"]
    assert diagnose_real_ieeg_channels_car.select_channel_names(
        raw_names,
        rows,
        "good_ecog",
        production_bad,
    ) == ["E1"]


def test_channel_car_diagnostic_selects_before_optional_car() -> None:
    class FakeRaw:
        def __init__(self, events: list[object] | None = None) -> None:
            self.ch_names = ["E1", "$G11", "N/A"]
            self.events = [] if events is None else events

        def copy(self) -> "FakeRaw":
            copied = FakeRaw()
            copied.ch_names = self.ch_names.copy()
            return copied

        def drop_channels(self, names: list[str]) -> None:
            self.events.append(("drop", tuple(names)))
            self.ch_names = [name for name in self.ch_names if name not in names]

        def set_eeg_reference(self, ref_channels: str, projection: bool) -> None:
            self.events.append(("car", tuple(self.ch_names)))

    source = FakeRaw()
    referenced, removed = diagnose_real_ieeg_channels_car.apply_selection_and_reference(
        source,
        ["E1"],
        True,
    )
    assert removed == ["$G11", "N/A"]
    assert referenced.events == [
        ("drop", ("$G11", "N/A")),
        ("car", ("E1",)),
    ]

    unreferenced, _ = diagnose_real_ieeg_channels_car.apply_selection_and_reference(
        source,
        ["E1"],
        False,
    )
    assert unreferenced.events[-1] == ("drop", ("$G11", "N/A"))
    assert not any(event[0] == "car" for event in unreferenced.events)


def test_channel_car_diagnostic_npz_is_pickle_free(tmp_path: Path) -> None:
    results = {
        label: {
            "spectral_radii": np.asarray([0.99, 1.001]),
            "window_times_relative_to_onset": np.asarray([-1.0, -0.875]),
            "channel_names": np.asarray(["E1"], dtype=np.str_),
        }
        for label in "AEFGH"
    }
    output = diagnose_real_ieeg_channels_car.save_npz(
        tmp_path / "channel_car.npz",
        results,
        {label: ["N/A"] for label in "AEFGH"},
        {"mean_rms": np.asarray([1.0, 2.0])},
        {
            "markers_in_crop": [
                {
                    "marker_type": "Stimulus",
                    "description": "S 1",
                    "time_relative_to_onset": 0.0,
                }
            ],
            "nearest_marker_minus_rho_peak_seconds": np.asarray([0.0]),
        },
        {"sampling_frequency_hz": 1000.0},
    )
    with np.load(output, allow_pickle=False) as data:
        for label in "AEFGH":
            np.testing.assert_allclose(data[f"{label}_spectral_radii"], [0.99, 1.001])
        assert data["E_removed_channel_names"].tolist() == ["N/A"]
        assert data["marker_descriptions"].tolist() == ["S 1"]

    assert not hasattr(diagnose_real_ieeg_channels_car, "compute_stability_radius")
    assert not hasattr(diagnose_real_ieeg_channels_car, "calculate_neural_fragility")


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
        "check_real_ieeg_stability.py",
        "record_timing_environment.py",
        "diagnose_real_ieeg_stability.py",
        "diagnose_real_ieeg_channels_car.py",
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
