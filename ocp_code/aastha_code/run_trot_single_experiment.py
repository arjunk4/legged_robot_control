#!/usr/bin/env python3
"""Run exactly one Case A or Case B quadruped trot experiment."""

from __future__ import annotations

import argparse
import gc
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "legged_robot_control_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from trot_study_support import (
    COMPLETION_STATUS_FILENAME,
    DEFAULT_DPI,
    DEFAULT_FORMULATION,
    EXPECTED_TRAJECTORY_PLOT_FILENAMES,
    FORMULATION_ALIASES,
    STATUS_COMPLETE,
    case_directory_name,
    normalize_formulation,
    run_single_experiment_worker,
    validate_existing_experiment,
)


def _experiment_directory(
    output_root: Path,
    case_name: str,
    n_step: int,
    formulation: str,
) -> Path:
    """Return the selected experiment directory without touching other values."""
    directory_name = case_directory_name(case_name, formulation)
    return (
        output_root
        / directory_name
        / f"nstep_{n_step}"
    )


def _clear_selected_outputs(experiment_directory: Path) -> None:
    """Remove only known generated outputs for the selected experiment."""
    generated_files = [
        experiment_directory / "trajectory.json",
        experiment_directory / COMPLETION_STATUS_FILENAME,
    ]
    plot_directory = experiment_directory / "plots"

    for filename in EXPECTED_TRAJECTORY_PLOT_FILENAMES:
        generated_files.append(plot_directory / filename)

    for generated_file in generated_files:
        try:
            generated_file.unlink()
        except FileNotFoundError:
            continue


def run_selected_experiment(
    case_name: str,
    n_step: int,
    output_root: Path,
    *,
    dpi: int,
    force: bool,
    formulation: str = DEFAULT_FORMULATION,
) -> int:
    """Skip a complete result or directly run exactly one experiment."""
    case_name = case_name.upper()
    normalized_formulation = normalize_formulation(formulation)
    experiment_directory = _experiment_directory(
        output_root,
        case_name,
        n_step,
        normalized_formulation,
    )

    if force:
        _clear_selected_outputs(experiment_directory)
        print(
            f"Force enabled: replacing outputs only for Case {case_name}, "
            f"N_step={n_step}."
        )
    else:
        status, _ = validate_existing_experiment(
            case_name,
            n_step,
            output_root,
            normalized_formulation,
        )
        if status == STATUS_COMPLETE:
            print(
                f"Case {case_name}, N_step={n_step} is already complete; "
                "nothing was recomputed."
            )
            return 0

    return_code = run_single_experiment_worker(
        case_name,
        n_step,
        output_root,
        dpi=dpi,
        formulation=normalized_formulation,
    )
    final_status, final_message = validate_existing_experiment(
        case_name,
        n_step,
        output_root,
        normalized_formulation,
    )
    print(
        f"Case {case_name}, N_step={n_step}: status={final_status}, "
        f"exit_code={return_code}."
    )
    if return_code != 0:
        print(final_message)
    return return_code


def _parse_args() -> argparse.Namespace:
    """Parse the direct single-experiment command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Solve exactly one quadruped trot experiment in this Python "
            "process; no sweep or subprocess is launched."
        )
    )
    parser.add_argument(
        "--case",
        required=True,
        type=str.upper,
        choices=("A", "B"),
        help="Case A fixes dt=0.01; Case B fixes phase duration at 0.15 s.",
    )
    parser.add_argument(
        "--n-step",
        required=True,
        type=int,
        help="Stages per phase for this one experiment.",
    )
    parser.add_argument(
        "--formulation",
        choices=tuple(FORMULATION_ALIASES),
        default="fatrop",
        help=(
            "OCP/solver formulation: 'fatrop' (default) or 'ipopt'. "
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
        help="Resolution of the eight saved trajectory plots.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace generated outputs for only this selected experiment.",
    )
    return parser.parse_args()


def main() -> int:
    """Run one selected experiment and release plotting resources on exit."""
    args = _parse_args()
    if args.n_step <= 0:
        raise SystemExit("--n-step must be positive.")
    if args.dpi <= 0:
        raise SystemExit("--dpi must be positive.")

    try:
        return run_selected_experiment(
            args.case,
            args.n_step,
            args.output_root,
            dpi=args.dpi,
            force=args.force,
            formulation=args.formulation,
        )
    finally:
        plt.close("all")
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
