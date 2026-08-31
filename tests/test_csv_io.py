"""Tests for strict, researcher-facing CSV loading."""

from __future__ import annotations

import numpy as np
import pytest

from NeuralFragility.config import DEFAULT_FS
from NeuralFragility.csv_io import CSVValidationError, load_csv_timeseries


def _write_csv(tmp_path, text: str, name: str = "data.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_channels_only_csv_uses_default_fs_and_transposes(tmp_path) -> None:
    path = _write_csv(tmp_path, "ch1,ch2\n1,10\n2,20\n3,30\n")

    loaded = load_csv_timeseries(path)

    assert loaded.channel_names == ("ch1", "ch2")
    assert loaded.data.shape == (2, 3)
    np.testing.assert_array_equal(loaded.data, [[1, 2, 3], [10, 20, 30]])
    np.testing.assert_allclose(loaded.sample_times, [0, 0.001, 0.002])
    assert loaded.sampling_frequency == DEFAULT_FS
    assert loaded.sampling_frequency_source == "default"
    assert loaded.time_column is None


def test_channels_only_csv_uses_explicit_fs(tmp_path) -> None:
    path = _write_csv(tmp_path, "ch1,ch2\n1,10\n2,20\n")

    loaded = load_csv_timeseries(path, fs=500)

    assert loaded.sampling_frequency == 500.0
    assert loaded.sampling_frequency_source == "explicit"
    np.testing.assert_allclose(loaded.sample_times, [0.0, 0.002])


def test_time_seconds_is_removed_and_fs_is_inferred(tmp_path) -> None:
    path = _write_csv(
        tmp_path,
        " Time ,Fp1,Fp2\n1.000,1,4\n1.001,2,5\n1.002,3,6\n",
    )

    loaded = load_csv_timeseries(path)

    assert loaded.time_column == "time"
    assert loaded.channel_names == ("Fp1", "Fp2")
    assert loaded.sampling_frequency == pytest.approx(1000.0)
    assert loaded.sampling_frequency_source == "time"
    np.testing.assert_allclose(loaded.sample_times, [1.0, 1.001, 1.002])
    np.testing.assert_array_equal(loaded.data, [[1, 2, 3], [4, 5, 6]])


def test_time_milliseconds_is_removed_and_fs_is_inferred(tmp_path) -> None:
    path = _write_csv(
        tmp_path,
        "TIME_MS,ch1,ch2\n10,1,4\n12,2,5\n14,3,6\n",
    )

    loaded = load_csv_timeseries(path)

    assert loaded.time_column == "time_ms"
    assert loaded.sampling_frequency == pytest.approx(500.0)
    np.testing.assert_allclose(loaded.sample_times, [0.010, 0.012, 0.014])


def test_matching_explicit_and_time_derived_fs_is_accepted(tmp_path) -> None:
    path = _write_csv(tmp_path, "time,ch1\n0,1\n0.001,2\n0.002,3\n")

    loaded = load_csv_timeseries(path, fs=1000.5)

    assert loaded.sampling_frequency == pytest.approx(1000.0)
    assert loaded.sampling_frequency_source == "time"


def test_conflicting_explicit_and_time_derived_fs_is_rejected(tmp_path) -> None:
    path = _write_csv(tmp_path, "time,ch1\n0,1\n0.001,2\n0.002,3\n")

    with pytest.raises(CSVValidationError, match=r"--fs=500 Hz, inferred=1000 Hz"):
        load_csv_timeseries(path, fs=500)


def test_missing_file_is_rejected(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_csv_timeseries(tmp_path / "missing.csv")


def test_non_csv_extension_is_rejected(tmp_path) -> None:
    path = _write_csv(tmp_path, "ch1\n1\n2\n", name="data.txt")

    with pytest.raises(CSVValidationError, match=r"\.csv extension"):
        load_csv_timeseries(path)


def test_headerless_numeric_csv_is_rejected(tmp_path) -> None:
    path = _write_csv(tmp_path, "0.1,0.2\n0.2,0.3\n0.3,0.4\n")

    with pytest.raises(CSVValidationError, match="header row is required"):
        load_csv_timeseries(path)


@pytest.mark.parametrize(
    "header",
    [
        "ch1,,ch3",
        "ch1,ch1,ch3",
    ],
)
def test_empty_or_duplicate_channel_names_are_rejected(tmp_path, header) -> None:
    path = _write_csv(tmp_path, f"{header}\n1,2,3\n4,5,6\n")

    with pytest.raises(CSVValidationError, match="empty|unique"):
        load_csv_timeseries(path)


def test_both_reserved_time_columns_are_rejected(tmp_path) -> None:
    path = _write_csv(
        tmp_path,
        "time,time_ms,ch1\n0,0,1\n0.001,1,2\n",
    )

    with pytest.raises(CSVValidationError, match="multiple reserved time columns"):
        load_csv_timeseries(path)


def test_time_only_csv_is_rejected(tmp_path) -> None:
    path = _write_csv(tmp_path, "time\n0\n0.001\n")

    with pytest.raises(CSVValidationError, match="at least one channel"):
        load_csv_timeseries(path)


def test_at_least_two_samples_are_required(tmp_path) -> None:
    path = _write_csv(tmp_path, "ch1,ch2\n1,2\n")

    with pytest.raises(CSVValidationError, match="at least two time-sample rows"):
        load_csv_timeseries(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("ch1,ch2\n1,\n2,3\n", "Missing value.*row 2.*ch2"),
        ("ch1,ch2\n1,bad\n2,3\n", "Non-numeric.*row 2.*ch2"),
        ("ch1,ch2\n1,NaN\n2,3\n", "NaN.*row 2.*ch2"),
        ("ch1,ch2\n1,inf\n2,3\n", "Infinity.*row 2.*ch2"),
        ("ch1,ch2\n1,-inf\n2,3\n", "Infinity.*row 2.*ch2"),
    ],
)
def test_invalid_channel_cells_include_row_and_column(tmp_path, text, message) -> None:
    path = _write_csv(tmp_path, text)

    with pytest.raises(CSVValidationError, match=message):
        load_csv_timeseries(path)


def test_non_increasing_time_is_rejected(tmp_path) -> None:
    path = _write_csv(tmp_path, "time,ch1\n0,1\n0.001,2\n0.001,3\n")

    with pytest.raises(CSVValidationError, match="strictly increasing"):
        load_csv_timeseries(path)


def test_irregular_time_is_rejected(tmp_path) -> None:
    path = _write_csv(tmp_path, "time,ch1\n0,1\n0.001,2\n0.003,3\n")

    with pytest.raises(CSVValidationError, match="regularly sampled data"):
        load_csv_timeseries(path)


def test_small_csv_rounding_error_is_accepted(tmp_path) -> None:
    path = _write_csv(
        tmp_path,
        "time,ch1\n0,1\n0.001,2\n0.002001,3\n0.003001,4\n",
    )

    loaded = load_csv_timeseries(path)

    assert loaded.sampling_frequency == pytest.approx(1000.0, rel=1e-3)


@pytest.mark.parametrize("fs", [0, -10, np.nan, np.inf, -np.inf])
def test_invalid_sampling_frequency_is_rejected(tmp_path, fs) -> None:
    path = _write_csv(tmp_path, "ch1\n1\n2\n")

    with pytest.raises(CSVValidationError, match="positive and finite"):
        load_csv_timeseries(path, fs=fs)


def test_unrecognized_time_like_name_remains_a_channel(tmp_path) -> None:
    path = _write_csv(tmp_path, "timestamp,ch1\n0,1\n1,2\n")

    loaded = load_csv_timeseries(path)

    assert loaded.channel_names == ("timestamp", "ch1")
    assert loaded.time_column is None
    assert loaded.sampling_frequency == DEFAULT_FS
