"""Canonical defaults for ordinary Neural Fragility analyses."""

from __future__ import annotations

from typing import Final, Literal


DEFAULT_FS: Final = 1000.0
DEFAULT_WINDOW_MS: Final = 500.0
DEFAULT_STEP_MS: Final = 125.0
DEFAULT_RIDGE: Final = 1e-3
# Relative ridge used in the paper: lambda = 0.3 * trace(X0 X0^T) / n_channels.
PAPER_RELATIVE_RIDGE: Final = 0.3
DEFAULT_EPSILON: Final = 1e-6
DEFAULT_METHOD: Final[Literal["branch filtering method"]] = (
    "branch filtering method"
)

# Existing shared algorithm defaults. These are centralized, not changed.
DEFAULT_GAMMA: Final = 0.01
DEFAULT_MAX_ITER: Final = 20
DEFAULT_GRID_POINTS: Final = 1000
