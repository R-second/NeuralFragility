"""Figure 9: real-iEEG Neural Fragility computed with branch filtering."""

from __future__ import annotations

try:
    from paper_figures._bootstrap import REPOSITORY_ROOT as _REPOSITORY_ROOT
except ModuleNotFoundError:  # Direct execution: python paper_figures/<script>.py
    from _bootstrap import REPOSITORY_ROOT as _REPOSITORY_ROOT
from paper_figures.real_ieeg import build_parser, run


def main(argv: list[str] | None = None) -> None:
    args = build_parser(9, "branch filtering method").parse_args(argv)
    run(args, "branch filtering method")


if __name__ == "__main__":
    main()
