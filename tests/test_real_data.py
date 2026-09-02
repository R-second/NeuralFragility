"""Targeted tests for the optional real-data workflow."""

from __future__ import annotations

import builtins
import re
from pathlib import Path
from typing import Any

import pytest

from NeuralFragility.examples import openneuro_real_data_pipeline


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_missing_dependency_instruction_references_existing_requirements_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def import_without_real_data_dependencies(
        name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if name in {"mne", "pandas"}:
            raise ImportError(f"simulated missing dependency: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_real_data_dependencies)

    with pytest.raises(SystemExit) as error:
        openneuro_real_data_pipeline.require_optional_dependencies()

    instruction = str(error.value)
    match = re.search(r"-r\s+(\S+)", instruction)
    assert match is not None, instruction
    requirements_path = REPOSITORY_ROOT / match.group(1)
    assert requirements_path.name == "requirements-realdata.txt"
    assert requirements_path.is_file()
