"""Simple command-line interface for in-memory Neural Fragility analysis."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

try:
    from .config import DEFAULT_RIDGE, DEFAULT_STEP_MS, DEFAULT_WINDOW_MS
    from .csv_io import TimeSeriesData, load_csv_timeseries
    from .workflow import FragilityResult, analyze_timeseries
except ImportError:
    from config import DEFAULT_RIDGE, DEFAULT_STEP_MS, DEFAULT_WINDOW_MS
    from csv_io import TimeSeriesData, load_csv_timeseries
    from workflow import FragilityResult, analyze_timeseries


def build_parser() -> argparse.ArgumentParser:
    """Create the public Phase 2 command-line parser."""

    parser = argparse.ArgumentParser(
        prog="neural-fragility",
        description="Compute Neural Fragility from a multichannel CSV file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_csv", metavar="DATA.csv", help="Input time-series CSV.")
    parser.add_argument(
        "--fs",
        type=float,
        help="Sampling frequency in Hz when the CSV has no time column.",
    )
    parser.add_argument(
        "--window-ms",
        type=float,
        default=DEFAULT_WINDOW_MS,
        help="Sliding-window length in milliseconds.",
    )
    parser.add_argument(
        "--step-ms",
        type=float,
        default=DEFAULT_STEP_MS,
        help="Step between window starts in milliseconds.",
    )
    parser.add_argument(
        "--ridge",
        type=float,
        default=DEFAULT_RIDGE,
        help="Ridge regularization for transition-matrix estimation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the shared repository-script and installed-command implementation."""

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        timeseries = load_csv_timeseries(args.input_csv, fs=args.fs)
        _print_input_summary(timeseries)
        print(f"Window: {args.window_ms:g} ms")
        print(f"Step: {args.step_ms:g} ms")
        print(f"Ridge: {args.ridge:g}")
        print("Computing Neural Fragility...")

        result = analyze_timeseries(
            timeseries,
            window_ms=args.window_ms,
            step_ms=args.step_ms,
            ridge=args.ridge,
        )
        _print_result_summary(result)
        return 0
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _print_input_summary(timeseries: TimeSeriesData) -> None:
    print(
        f"Loaded {timeseries.n_channels} channels × "
        f"{timeseries.n_samples} samples"
    )
    if timeseries.sampling_frequency_source == "time":
        print(
            f"Detected sampling frequency: {timeseries.sampling_frequency:g} Hz "
            f"from column '{timeseries.time_column}'."
        )
    elif timeseries.sampling_frequency_source == "default":
        print(
            "WARNING: No time column or sampling frequency was provided.",
            file=sys.stderr,
        )
        print(
            "Using the default sampling frequency: "
            f"{timeseries.sampling_frequency:g} Hz.",
            file=sys.stderr,
        )
        print(
            "Use --fs <Hz> to override this value.",
            file=sys.stderr,
        )
    print(f"Sampling frequency: {timeseries.sampling_frequency:g} Hz")


def _print_result_summary(result: FragilityResult) -> None:
    print(f"Computed {result.n_windows} windows.")
    print(f"Raw Stability Radius shape: {result.raw_stability_radius.shape}")
    print(f"Neural Fragility shape: {result.neural_fragility.shape}")


if __name__ == "__main__":
    raise SystemExit(main())
