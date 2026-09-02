"""CSV loading and validation for ordinary multichannel time series."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

try:
    from .config import DEFAULT_FS
except ImportError:
    from config import DEFAULT_FS


FloatArray: TypeAlias = NDArray[np.floating]
PathLikeStr: TypeAlias = str | PathLike[str]
SamplingFrequencySource: TypeAlias = Literal["time", "explicit", "default"]

TIME_COLUMNS = {"time", "time_ms"}
TIME_UNIFORM_RELATIVE_TOLERANCE = 0.01
FS_MATCH_RELATIVE_TOLERANCE = 1e-3


class CSVValidationError(ValueError):
    """Raised when a CSV cannot be interpreted as a valid time series."""


@dataclass(frozen=True)
class TimeSeriesData:
    """Validated multichannel time series in internal channels-by-time form."""

    data: FloatArray
    sampling_frequency: float
    channel_names: tuple[str, ...]
    sample_times: FloatArray
    source_path: Path | None
    time_column: Literal["time", "time_ms"] | None
    sampling_frequency_source: SamplingFrequencySource
    source_sha256: str | None = None

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1])


def load_csv_timeseries(
    path: PathLikeStr,
    *,
    fs: float | None = None,
) -> TimeSeriesData:
    """Load a header-based CSV with rows as samples and columns as channels.

    The reserved columns ``time`` and ``time_ms`` are recognized
    case-insensitively. Channel data are transposed to the package's internal
    ``(n_channels, n_times)`` orientation.
    """

    source_path = Path(path)
    _validate_path(source_path)
    source_sha256 = _sha256_file(source_path)
    rows = _read_csv_rows(source_path)
    header = _validate_header(rows[0])

    if len(rows) - 1 < 2:
        raise CSVValidationError(
            "CSV must contain at least two time-sample rows after the header."
        )

    time_column, time_index = _find_time_column(header)
    channel_indices = [
        index for index in range(len(header)) if index != time_index
    ]
    if not channel_indices:
        raise CSVValidationError(
            "CSV must contain at least one channel column in addition to the time column."
        )

    values = _parse_data_rows(rows[1:], header)
    channel_names = tuple(header[index] for index in channel_indices)
    channel_data = np.asarray(values[:, channel_indices].T, dtype=float)

    explicit_fs = _validate_sampling_frequency(fs) if fs is not None else None

    if time_index is not None:
        assert time_column is not None
        raw_times = np.asarray(values[:, time_index], dtype=float)
        inferred_fs, sample_times = _infer_sampling_frequency(
            raw_times,
            time_column=time_column,
        )
        if explicit_fs is not None and not np.isclose(
            explicit_fs,
            inferred_fs,
            rtol=FS_MATCH_RELATIVE_TOLERANCE,
            atol=1e-9,
        ):
            raise CSVValidationError(
                "The supplied sampling frequency conflicts with the time column: "
                f"--fs={explicit_fs:g} Hz, inferred={inferred_fs:g} Hz from "
                f"'{time_column}'."
            )
        sampling_frequency = inferred_fs
        frequency_source: SamplingFrequencySource = "time"
    else:
        sampling_frequency = explicit_fs if explicit_fs is not None else DEFAULT_FS
        frequency_source = "explicit" if explicit_fs is not None else "default"
        sample_times = np.arange(channel_data.shape[1], dtype=float) / sampling_frequency

    return TimeSeriesData(
        data=channel_data,
        sampling_frequency=float(sampling_frequency),
        channel_names=channel_names,
        sample_times=np.asarray(sample_times, dtype=float),
        source_path=source_path,
        time_column=time_column,
        sampling_frequency_source=frequency_source,
        source_sha256=source_sha256,
    )


def _validate_path(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {path}")
    if not path.is_file():
        raise CSVValidationError(f"Expected a CSV file, but got a directory: {path}")
    if path.suffix.lower() != ".csv":
        raise CSVValidationError(
            f"Input file must have a .csv extension: {path.name}"
        )


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest captured when the CSV is loaded."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv_rows(path: Path) -> list[list[str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle, strict=True))
    except UnicodeDecodeError as exc:
        raise CSVValidationError(
            f"Could not read {path} as UTF-8 CSV. Save the file as UTF-8."
        ) from exc
    except csv.Error as exc:
        raise CSVValidationError(f"Malformed CSV content in {path}: {exc}") from exc
    except OSError as exc:
        raise OSError(f"Could not read CSV file {path}: {exc}") from exc

    if not rows:
        raise CSVValidationError("CSV file is empty; a header row is required.")
    return rows


def _validate_header(raw_header: list[str]) -> list[str]:
    if not raw_header:
        raise CSVValidationError("CSV header row is empty.")

    header = [name.strip() for name in raw_header]
    for index, name in enumerate(header, start=1):
        if not name:
            raise CSVValidationError(
                f"CSV header column {index} is empty. Channel names must be non-empty."
            )

    if all(_is_numeric(name) for name in header):
        raise CSVValidationError(
            "A header row is required. The first CSV row appears to contain data; "
            "add channel names such as ch1,ch2,ch3."
        )

    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise CSVValidationError(
            "CSV column names must be unique. Duplicate name(s): "
            + ", ".join(repr(name) for name in duplicates)
        )
    return header


def _find_time_column(
    header: list[str],
) -> tuple[Literal["time", "time_ms"] | None, int | None]:
    matches = [
        (name.lower(), index)
        for index, name in enumerate(header)
        if name.lower() in TIME_COLUMNS
    ]
    if len(matches) > 1:
        raise CSVValidationError(
            "CSV contains multiple reserved time columns ('time' or 'time_ms'). "
            "Keep exactly one time column."
        )
    if not matches:
        return None, None
    name, index = matches[0]
    if name == "time":
        return "time", index
    return "time_ms", index


def _parse_data_rows(rows: list[list[str]], header: list[str]) -> FloatArray:
    values = np.empty((len(rows), len(header)), dtype=float)
    for data_index, row in enumerate(rows):
        csv_row = data_index + 2
        if len(row) < len(header):
            missing_name = header[len(row)]
            raise CSVValidationError(
                f"Missing value at CSV row {csv_row}, column '{missing_name}'."
            )
        if len(row) > len(header):
            raise CSVValidationError(
                f"CSV row {csv_row} has {len(row)} columns; the header has "
                f"{len(header)}."
            )
        for column_index, text in enumerate(row):
            values[data_index, column_index] = _parse_numeric_cell(
                text,
                csv_row=csv_row,
                column_name=header[column_index],
            )
    return values


def _parse_numeric_cell(text: str, *, csv_row: int, column_name: str) -> float:
    stripped = text.strip()
    if not stripped:
        raise CSVValidationError(
            f"Missing value at CSV row {csv_row}, column '{column_name}'."
        )
    try:
        value = float(stripped)
    except ValueError as exc:
        raise CSVValidationError(
            f"Non-numeric value at CSV row {csv_row}, column "
            f"'{column_name}': {text!r}."
        ) from exc
    if np.isnan(value):
        raise CSVValidationError(
            f"NaN is not allowed at CSV row {csv_row}, column '{column_name}'."
        )
    if np.isinf(value):
        raise CSVValidationError(
            f"Infinity is not allowed at CSV row {csv_row}, column '{column_name}'."
        )
    return value


def _validate_sampling_frequency(fs: float) -> float:
    try:
        value = float(fs)
    except (TypeError, ValueError) as exc:
        raise CSVValidationError(
            "Sampling frequency must be a positive number in Hz."
        ) from exc
    if not np.isfinite(value) or value <= 0:
        raise CSVValidationError("Sampling frequency must be positive and finite.")
    return value


def _infer_sampling_frequency(
    raw_times: FloatArray,
    *,
    time_column: Literal["time", "time_ms"],
) -> tuple[float, FloatArray]:
    scale_to_seconds = 1.0 if time_column == "time" else 1e-3
    sample_times = np.asarray(raw_times, dtype=float) * scale_to_seconds
    differences = np.diff(sample_times)

    non_increasing = np.flatnonzero(differences <= 0)
    if non_increasing.size:
        first = int(non_increasing[0])
        raise CSVValidationError(
            "Time values must be strictly increasing. Invalid interval between "
            f"CSV rows {first + 2} and {first + 3}."
        )

    median_interval = float(np.median(differences))
    allowed_deviation = max(
        abs(median_interval) * TIME_UNIFORM_RELATIVE_TOLERANCE,
        1e-12,
    )
    irregular = np.flatnonzero(
        np.abs(differences - median_interval) > allowed_deviation
    )
    if irregular.size:
        first = int(irregular[0])
        raise CSVValidationError(
            "Irregular time sampling detected between CSV rows "
            f"{first + 2} and {first + 3}. The current workflow expects "
            "regularly sampled data."
        )

    return 1.0 / median_interval, sample_times


def _is_numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
