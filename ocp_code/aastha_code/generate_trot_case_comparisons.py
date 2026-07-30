#!/usr/bin/env python3
"""Generate one case's aggregate metrics and plots without solving an OCP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from trot_study_support import (
    DEFAULT_DPI,
    DEFAULT_FORMULATION,
    FORMULATION_ALIASES,
    aggregate_case_outputs,
    case_directory_name,
    normalize_formulation,
)


def _read_study_status(case_directory: Path) -> dict[str, Any]:
    """Read the small aggregate status written by the comparison routine."""
    status_path = case_directory / "study_status.json"
    with status_path.open("r", encoding="utf-8") as file:
        status = json.load(file)

    if not isinstance(status, dict):
        raise ValueError(f"Invalid study status in {status_path}.")
    return status


def _print_status_values(label: str, values: list[int]) -> None:
    """Print one explicit N_step status category."""
    value_text = ", ".join(str(value) for value in values)
    print(f"{label}: {value_text if value_text else 'none'}")


def generate_case_comparisons(
    case_name: str,
    output_root: Path,
    *,
    dpi: int,
    formulation: str = DEFAULT_FORMULATION,
) -> int:
    """Aggregate the expected N_step range using only existing outputs."""
    normalized_formulation = normalize_formulation(formulation)
    return_code = aggregate_case_outputs(
        case_name,
        10,
        20,
        output_root,
        dpi=dpi,
        formulation=normalized_formulation,
    )
    directory_name = case_directory_name(
        case_name,
        normalized_formulation,
    )
    case_directory = output_root / directory_name
    study_status = _read_study_status(case_directory)

    _print_status_values(
        "Complete",
        study_status["complete_n_steps"],
    )
    _print_status_values(
        "Solver failed",
        study_status["solver_failed_n_steps"],
    )
    _print_status_values(
        "Post-processing failed",
        study_status["postprocessing_failed_n_steps"],
    )
    _print_status_values(
        "Incomplete",
        study_status["incomplete_n_steps"],
    )
    _print_status_values(
        "Missing",
        study_status["missing_n_steps"],
    )
    print(
        "Aggregate records: "
        f"{study_status['aggregate_record_count']}; "
        "comparison plots: "
        f"{study_status['comparison_plot_count']}."
    )
    return return_code


def _parse_args() -> argparse.Namespace:
    """Parse comparison-only command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate aggregate metrics and comparison plots from completed "
            "experiment folders; no optimization is run."
        )
    )
    parser.add_argument(
        "--case",
        required=True,
        type=str.upper,
        choices=("A", "B"),
        help="The existing Case A or Case B result directory to inspect.",
    )
    parser.add_argument(
        "--formulation",
        choices=tuple(FORMULATION_ALIASES),
        default="fatrop",
        help=(
            "Read results for the 'fatrop' (default) or 'ipopt' formulation. "
            "Full internal names are also accepted."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results"),
        help="Parent directory containing the case result directory.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Resolution of regenerated comparison plots.",
    )
    return parser.parse_args()


def main() -> int:
    """Run comparison generation without importing or calling the solver."""
    args = _parse_args()
    if args.dpi <= 0:
        raise SystemExit("--dpi must be positive.")
    return generate_case_comparisons(
        args.case,
        args.output_root,
        dpi=args.dpi,
        formulation=args.formulation,
    )


if __name__ == "__main__":
    raise SystemExit(main())
