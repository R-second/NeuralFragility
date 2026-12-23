"""Canonical defaults for ordinary Neural Fragility analyses."""

from __future__ import annotations

from typing import Final, Literal


DEFAULT_FS: Final = 1000.0
DEFAULT_WINDOW_MS: Final = 500.0
DEFAULT_STEP_MS: Final = 125.0
DEFAULT_RIDGE: Final = 1e-3
# Relative ridge used in the paper: lambda = 0.3 * trace(X0 X0^T) / n_channels.
PAPER_RELATIVE_RIDGE: Final = 0.3
# Method 2 stops when no midpoint improves the level. A positive epsilon adds
# an early stop when the improvement is smaller than epsilon, which can stop
# far below the maximum, so the default is 0.
DEFAULT_EPSILON: Final = 0.0
DEFAULT_METHOD: Final[Literal["branch filtering method"]] = (
    "branch filtering method"
)

# Existing shared algorithm defaults. These are centralized, not changed.
# gamma = 1e-2 leaves an error floor of up to ~1e-5 (relative) when the
# maximizer is close to theta = 0 or pi; 1e-3 keeps it near 1e-12.
DEFAULT_GAMMA: Final = 1e-3
DEFAULT_MAX_ITER: Final = 20
DEFAULT_GRID_POINTS: Final = 1000
