"""Record the software and machine environment for Figures 4--7 timing runs."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import scipy

try:
    from paper_figures._bootstrap import generated_path
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import generated_path
from paper_figures.common import save_json


THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _command_value(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    value = completed.stdout.strip()
    return value or None if completed.returncode == 0 else None


def _linux_cpu_model() -> str | None:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists():
        return None
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lower().startswith("model name"):
            return line.partition(":")[2].strip() or None
    return None


def _linux_physical_cores() -> int | None:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists():
        return None
    packages: set[tuple[str, str]] = set()
    record: dict[str, str] = {}
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines() + [""]:
        if line.strip():
            key, _, value = line.partition(":")
            record[key.strip()] = value.strip()
        else:
            if "physical id" in record and "core id" in record:
                packages.add((record["physical id"], record["core id"]))
            record = {}
    return len(packages) or None


def _integer_or_none(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _mac_hardware() -> tuple[str | None, str | None, int | None]:
    """Read non-sensitive hardware fields without retaining serial identifiers."""
    payload = _command_value(["system_profiler", "SPHardwareDataType", "-json"])
    if payload is None:
        return None, None, None
    try:
        record = json.loads(payload)["SPHardwareDataType"][0]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        return None, None, None
    machine_name = record.get("machine_name")
    machine_identifier = record.get("machine_model")
    machine_model = " ".join(
        value for value in (machine_name, machine_identifier) if value
    ) or None
    cpu_model = record.get("chip_type")
    processor_counts = str(record.get("number_processors", "")).split()
    physical_cores = (
        _integer_or_none(processor_counts[1].split(":", maxsplit=1)[0])
        if len(processor_counts) >= 2 and processor_counts[0] == "proc"
        else None
    )
    return machine_model, cpu_model, physical_cores


def collect_timing_environment() -> dict[str, Any]:
    system = platform.system()
    if system == "Darwin":
        machine_model, cpu_model, physical_cores = _mac_hardware()
    elif system == "Linux":
        model_path = Path("/sys/devices/virtual/dmi/id/product_name")
        machine_model = (
            model_path.read_text(encoding="utf-8").strip()
            if model_path.exists()
            else None
        )
        cpu_model = _linux_cpu_model()
        physical_cores = _linux_physical_cores()
    else:
        machine_model = None
        cpu_model = platform.processor() or None
        physical_cores = None

    numpy_config = np.__config__.show(mode="dicts")
    scipy_config = scipy.__config__.show(mode="dicts")
    return {
        "created_at": datetime.now().astimezone().isoformat(),
        "machine_model": machine_model,
        "cpu_model": cpu_model,
        "os": {
            "system": system,
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
        },
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "blas_lapack": {
            "numpy": numpy_config.get("Build Dependencies", {}),
            "scipy": scipy_config.get("Build Dependencies", {}),
        },
        "logical_core_count": os.cpu_count(),
        "physical_core_count": physical_cores,
        "thread_environment": {
            name: os.environ.get(name) for name in THREAD_ENVIRONMENT_VARIABLES
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(generated_path("timing_environment.json")),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output = save_json(args.output, collect_timing_environment())
    print(f"Saved timing environment to {output}")


if __name__ == "__main__":
    main()
