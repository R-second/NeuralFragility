"""Small shared helpers for paper-figure scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 12,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.framealpha": 1.0,
            "legend.edgecolor": "black",
        }
    )
    return plt


def prepare_output(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output = prepare_output(path)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output

