#!/usr/bin/env python3
"""Deprecated entry point retained to prevent accidental automatic sweeps."""


def main() -> int:
    """Print the explicit manual commands and exit without solving."""
    print("Automatic N_step sweeps are disabled.")
    print(
        "Run one experiment with: "
        "python run_trot_single_experiment.py --case A --n-step 20"
    )
    print(
        "Generate comparisons with: "
        "python generate_trot_case_comparisons.py --case A"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
