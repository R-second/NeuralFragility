"""Repository paths and headless plotting setup for paper figure scripts."""

from __future__ import annotations

import os
from pathlib import Path
import sys


PAPER_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PAPER_DIR.parent
DATA_DIR = PAPER_DIR / "data"
GENERATED_DIR = PAPER_DIR / "generated"
CACHE_DIR = REPOSITORY_ROOT / ".cache"

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))


def generated_path(filename: str) -> Path:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    return GENERATED_DIR / filename

