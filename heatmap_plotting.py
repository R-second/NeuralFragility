"""Domain-neutral plotting for ordinary Neural Fragility results."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    try:
        from .workflow import FragilityResult
    except ImportError:
        from workflow import FragilityResult


def save_fragility_heatmap(
    result: FragilityResult,
    path: str | PathLike[str],
) -> Path:
    """Save a domain-neutral Neural Fragility heatmap as a PNG."""

    neural_fragility = np.asarray(result.neural_fragility, dtype=float)
    window_times = np.asarray(result.window_times, dtype=float)
    expected_shape = (result.n_channels, result.n_windows)
    if neural_fragility.shape != expected_shape:
        raise ValueError(
            "Neural Fragility shape does not match the channel and window counts."
        )
    if result.n_windows < 1:
        raise ValueError("At least one analysis window is required for a heatmap.")

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure_height = min(18.0, max(4.0, 2.0 + 0.3 * result.n_channels))
    figure = Figure(figsize=(10.0, figure_height), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots()

    time_edges = _center_edges(
        window_times,
        single_window_width=result.parameters.window_ms / 1000.0,
    )
    channel_edges = np.arange(result.n_channels + 1, dtype=float)
    image = axes.pcolormesh(
        time_edges,
        channel_edges,
        neural_fragility,
        shading="flat",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    axes.set_yticks(np.arange(result.n_channels, dtype=float) + 0.5)
    axes.set_yticklabels(result.channel_names)
    axes.invert_yaxis()
    axes.set_xlabel("Time (s)")
    axes.set_ylabel("Channel")
    axes.set_title("Neural Fragility")
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label("Neural Fragility")
    figure.savefig(output_path, dpi=150, format="png")
    figure.clear()
    return output_path


def _center_edges(centers: np.ndarray, *, single_window_width: float) -> np.ndarray:
    if centers.size == 1:
        half_width = max(float(single_window_width) / 2.0, np.finfo(float).eps)
        return np.asarray([centers[0] - half_width, centers[0] + half_width])

    midpoints = (centers[:-1] + centers[1:]) / 2.0
    first = centers[0] - (midpoints[0] - centers[0])
    last = centers[-1] + (centers[-1] - midpoints[-1])
    return np.concatenate(([first], midpoints, [last]))

