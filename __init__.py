"""NeuralFragility package entrypoint."""

from ._version import __version__
from .csv_io import CSVValidationError, TimeSeriesData, load_csv_timeseries
from .config import (
    DEFAULT_EPSILON,
    DEFAULT_FS,
    DEFAULT_METHOD,
    DEFAULT_RIDGE,
    DEFAULT_STEP_MS,
    DEFAULT_WINDOW_MS,
)
from .eeg_fragility import (
    compute_neural_fragility_heatmap,
    compute_stability_radius_from_matrices,
    compute_stability_radius_heatmap,
    create_sliding_windows,
    estimate_linear_dynamics_ols,
    estimate_transition_matrix,
    estimate_transition_matrices,
    load_fragility_npz,
    calculate_neural_fragility,
    save_fragility_npz,
)
from .fragility_algorithm import (
    FragilityMethod,
    compute_level_value,
    compute_stability_radius,
    compute_stability_radius_grid_search,
    compute_regularized_level_value,
    extract_unit_circle_angles,
    filter_level_crossings,
    find_best_interval_midpoint,
    maximize_level_value,
    solve_level_set_eigenproblem,
)
from .heatmap_plotting import save_fragility_heatmap
from .results import SavedFragilityResult, save_fragility_result
from .workflow import (
    AnalysisParameters,
    FragilityResult,
    analyze_csv,
    analyze_timeseries,
)

__all__ = [
    "AnalysisParameters",
    "CSVValidationError",
    "DEFAULT_EPSILON",
    "DEFAULT_FS",
    "DEFAULT_METHOD",
    "DEFAULT_RIDGE",
    "DEFAULT_STEP_MS",
    "DEFAULT_WINDOW_MS",
    "FragilityResult",
    "SavedFragilityResult",
    "TimeSeriesData",
    "__version__",
    "analyze_csv",
    "analyze_timeseries",
    "compute_neural_fragility_heatmap",
    "compute_stability_radius_from_matrices",
    "compute_stability_radius_grid_search",
    "compute_stability_radius_heatmap",
    "FragilityMethod",
    "compute_level_value",
    "compute_stability_radius",
    "compute_regularized_level_value",
    "create_sliding_windows",
    "estimate_linear_dynamics_ols",
    "estimate_transition_matrices",
    "estimate_transition_matrix",
    "extract_unit_circle_angles",
    "filter_level_crossings",
    "find_best_interval_midpoint",
    "load_fragility_npz",
    "load_csv_timeseries",
    "maximize_level_value",
    "calculate_neural_fragility",
    "save_fragility_npz",
    "save_fragility_heatmap",
    "save_fragility_result",
    "solve_level_set_eigenproblem",
]
