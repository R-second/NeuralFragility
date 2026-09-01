"""Package version lookup with a source-checkout fallback."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _source_version() -> str:
    """Read the project version when package metadata is not installed."""

    pyproject = Path(__file__).with_name("pyproject.toml")
    try:
        lines = pyproject.read_text(encoding="utf-8").splitlines()
    except OSError:
        return "0+unknown"

    in_project_section = False
    for line in lines:
        stripped = line.strip()
        if stripped == "[project]":
            in_project_section = True
            continue
        if in_project_section and stripped.startswith("["):
            break
        if in_project_section and stripped.startswith("version"):
            _, value = stripped.split("=", maxsplit=1)
            return value.strip().strip("\"'")
    return "0+unknown"


try:
    __version__ = version("NeuralFragility")
except PackageNotFoundError:
    __version__ = _source_version()

