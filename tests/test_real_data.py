"""Targeted tests for the optional real-data workflow."""

from __future__ import annotations

import builtins
import inspect
import re
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from NeuralFragility.examples import openneuro_real_data_pipeline
from paper_figures import check_real_ieeg_stability, real_ieeg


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


def test_channel_metadata_preserves_literal_names_and_selects_only_good_ecog(
    tmp_path: Path,
) -> None:
    channels_file = tmp_path / "channels.tsv"
    channels_file.write_text(
        "name\ttype\tstatus\n"
        "N/A\tECOG\tbad\n"
        "$G11\tMISC\tgood\n"
        "$G12\tmisc\tGOOD\n"
        "G11\tECOG\tgood\n"
        "G12\t ecog \t Good \n"
        "G13\tECOG\tbad\n",
        encoding="utf-8",
    )

    metadata = openneuro_real_data_pipeline.load_channel_metadata(channels_file)
    assert metadata["name"].tolist()[0] == "N/A"
    assert isinstance(metadata.iloc[0]["name"], str)

    selected = openneuro_real_data_pipeline.select_good_ecog_channels(
        metadata,
        metadata["name"].tolist(),
    )
    assert selected == ["G11", "G12"]
    assert "N/A" not in selected
    assert "$G11" not in selected
    assert "$G12" not in selected


def test_preprocessing_selects_channels_before_common_average_reference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[tuple[str, list[str]]] = []

    class FakeRaw:
        def __init__(self) -> None:
            self.ch_names = ["G11", "$G11", "N/A", "G12"]
            self.times = np.asarray([0.0, 20.0])

        def crop(self, *, tmin: float, tmax: float) -> FakeRaw:
            events.append(("crop", list(self.ch_names)))
            return self

        def load_data(self) -> FakeRaw:
            events.append(("load", list(self.ch_names)))
            return self

        def drop_channels(self, channels: list[str]) -> FakeRaw:
            self.ch_names = [name for name in self.ch_names if name not in channels]
            events.append(("select", list(self.ch_names)))
            return self

        def notch_filter(self, **kwargs: Any) -> FakeRaw:
            events.append(("notch", list(self.ch_names)))
            return self

        def filter(self, **kwargs: Any) -> FakeRaw:
            events.append(("highpass", list(self.ch_names)))
            return self

        def set_eeg_reference(self, **kwargs: Any) -> FakeRaw:
            events.append(("car", list(self.ch_names)))
            return self

        def get_data(self) -> np.ndarray:
            return np.zeros((len(self.ch_names), 2))

    fake_raw = FakeRaw()

    class FakeMNE:
        class io:
            @staticmethod
            def read_raw_brainvision(*args: Any, **kwargs: Any) -> FakeRaw:
                return fake_raw

    monkeypatch.setattr(
        openneuro_real_data_pipeline,
        "require_optional_dependencies",
        lambda: (FakeMNE, object()),
    )
    monkeypatch.setattr(
        openneuro_real_data_pipeline,
        "resolve_openneuro_files",
        lambda data_dir, prefix: (
            tmp_path / "recording.vhdr",
            tmp_path / "events.tsv",
            tmp_path / "channels.tsv",
            "subject",
        ),
    )
    monkeypatch.setattr(
        openneuro_real_data_pipeline,
        "detect_seizure_onset",
        lambda path: 10.0,
    )
    monkeypatch.setattr(
        openneuro_real_data_pipeline,
        "load_good_ecog_channels",
        lambda path, raw_names: ["G11", "G12"],
    )

    args = Namespace(
        data_dir=tmp_path,
        subject_prefix="auto",
        seconds_before=5.0,
        seconds_after=5.0,
        notch_freq=60.0,
        notch_width=2.0,
        highpass_freq=0.5,
        no_car=False,
    )
    raw, _, _ = openneuro_real_data_pipeline.load_and_preprocess_raw(args)

    assert raw.ch_names == ["G11", "G12"]
    assert [event for event, _ in events] == [
        "crop",
        "load",
        "select",
        "notch",
        "highpass",
        "car",
    ]
    assert events[-1][1] == ["G11", "G12"]


def test_local_mne_metadata_selects_84_good_ecog_channels() -> None:
    data_dir = REPOSITORY_ROOT / "data" / "MNE-epilepsy-ecog-data"
    if not data_dir.exists():
        pytest.skip("Local MNE epilepsy ECoG data are not installed.")

    vhdr_file, _, channels_file, _ = (
        openneuro_real_data_pipeline.resolve_openneuro_files(data_dir, "auto")
    )
    mne, _ = openneuro_real_data_pipeline.require_optional_dependencies()
    raw = mne.io.read_raw_brainvision(vhdr_file, preload=False, verbose=False)
    metadata = openneuro_real_data_pipeline.load_channel_metadata(channels_file)
    selected = openneuro_real_data_pipeline.select_good_ecog_channels(
        metadata,
        list(raw.ch_names),
    )
    assert len(raw.ch_names) == 98
    assert len(selected) == 84
    assert "N/A" not in selected
    assert "$G11" not in selected
    assert "$G12" not in selected


def test_real_ieeg_figures_and_stability_check_share_production_preprocessing() -> None:
    production_path = Path(
        inspect.getsourcefile(openneuro_real_data_pipeline.load_and_preprocess_raw)
    ).resolve()
    assert (
        Path(inspect.getsourcefile(real_ieeg.load_and_preprocess_raw)).resolve()
        == production_path
    )
    assert Path(
        inspect.getsourcefile(check_real_ieeg_stability.load_and_preprocess_raw)
    ).resolve() == production_path
