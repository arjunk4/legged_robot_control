#!/usr/bin/env python3
"""Shared validation, metrics, plotting, and one-experiment support functions."""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "legged_robot_control_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
import numpy as np

from plot_quadruped_trot_trajectories import (
    EXPECTED_TRAJECTORY_PLOT_FILENAMES,
    compute_orientation_errors,
    compute_world_base_linear_velocity,
    plot_trot_results,
)


DEFAULT_JOINT_NAMES = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]
DEFAULT_JOINT_NOMINAL = np.array(
    [
        0.068,
        0.785,
        -1.44,
        -0.068,
        0.785,
        -1.44,
        0.068,
        0.785,
        -1.44,
        -0.068,
        0.785,
        -1.44,
    ]
)
DEFAULT_Q_LB = np.array(
    [
        -1.04,
        -0.66,
        -2.72,
        -1.04,
        -0.66,
        -2.72,
        -1.04,
        -0.66,
        -2.72,
        -1.04,
        -0.66,
        -2.72,
    ]
)
DEFAULT_Q_UB = np.array(
    [
        1.04,
        2.96,
        -0.84,
        1.04,
        2.96,
        -0.84,
        1.04,
        2.96,
        -0.84,
        1.04,
        2.96,
        -0.84,
    ]
)
DEFAULT_BASE_HEIGHT = 0.335
CASE_A_DT = 0.01
CASE_B_PHASE_DURATION = 0.15
DEFAULT_NUM_CYCLES = 3
DEFAULT_DPI = 200
DEFAULT_FORMULATION = "fatrop_finite_cycle"
FORMULATION_ALIASES = {
    "fatrop": DEFAULT_FORMULATION,
    DEFAULT_FORMULATION: DEFAULT_FORMULATION,
    "ipopt": "ipopt_periodic",
    "ipopt_periodic": "ipopt_periodic",
}
REQUIRED_METRIC_FAMILIES = (
    "joint_angle_metrics",
    "floating_base_position_metrics",
    "floating_base_orientation_metrics",
    "floating_base_velocity_metrics",
)
COMPLETION_STATUS_FILENAME = "completion_status.json"
STATUS_COMPLETE = "complete"
STATUS_SOLVER_FAILED = "solver_failed"
STATUS_POSTPROCESSING_FAILED = "postprocessing_failed"
STATUS_WORKER_CRASHED = "worker_crashed"
STATUS_INCOMPLETE = "incomplete"
STATUS_MISSING = "missing"
WORKER_SUCCESS = 0
WORKER_SOLVER_FAILED = 2
WORKER_INCOMPLETE = 3
WORKER_CRASHED = 4


def normalize_formulation(formulation: str) -> str:
    """Return the internal OCP formulation name for a CLI alias."""
    normalized_name = str(formulation).strip().lower()

    try:
        return FORMULATION_ALIASES[normalized_name]
    except KeyError as error:
        supported_names = ", ".join(sorted(FORMULATION_ALIASES))
        raise ValueError(
            f"Unknown formulation {formulation!r}; choose {supported_names}."
        ) from error


def case_directory_name(case_name: str, formulation: str) -> str:
    """Return an isolated result-directory name for one formulation and case."""
    case_name = case_name.upper()
    normalized_formulation = normalize_formulation(formulation)

    # Existing Fatrop studies keep their original paths for compatibility.
    if normalized_formulation == DEFAULT_FORMULATION:
        return f"nstep_case_{case_name}"

    return f"nstep_case_{case_name}_{normalized_formulation}"


def timing_for_case(case_name: str, n_step: int) -> dict[str, float]:
    """Return and validate the physical timing prescribed for one study case."""
    if n_step <= 0:
        raise ValueError("N_step must be positive.")

    case_name = case_name.upper()
    if case_name == "A":
        dt_fixed = CASE_A_DT
    elif case_name == "B":
        dt_fixed = CASE_B_PHASE_DURATION / n_step
    else:
        raise ValueError(f"Unknown study case {case_name!r}; expected 'A' or 'B'.")

    phase_duration = n_step * dt_fixed
    cycle_duration = 2.0 * phase_duration
    if case_name == "A" and dt_fixed != CASE_A_DT:
        raise RuntimeError("Case A timing integrity check failed.")
    if case_name == "B" and not math.isclose(
        phase_duration,
        CASE_B_PHASE_DURATION,
        rel_tol=0.0,
        abs_tol=1e-14,
    ):
        raise RuntimeError("Case B timing integrity check failed.")

    return {
        "dt_fixed": dt_fixed,
        "phase_duration": phase_duration,
        "cycle_duration": cycle_duration,
        "gait_frequency": 1.0 / cycle_duration,
    }


def _case_directory_for_resume(
    output_root: Path,
    case_name: str,
    formulation: str = DEFAULT_FORMULATION,
) -> Path:
    """Return the stable case directory so interrupted studies can resume."""
    output_root.mkdir(parents=True, exist_ok=True)
    directory_name = case_directory_name(case_name, formulation)
    case_directory = output_root / directory_name
    case_directory.mkdir(exist_ok=True)
    return case_directory


def _write_json(path: Path, payload: Any) -> None:
    """Write a JSON document, creating its parent directory when necessary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically replace a small bookkeeping JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, allow_nan=False)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _read_json(path: Path) -> dict[str, Any]:
    """Read one experiment JSON document."""
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _status_path(experiment_directory: Path) -> Path:
    """Return the explicit completion-status path for one experiment."""
    return experiment_directory / COMPLETION_STATUS_FILENAME


def _write_experiment_status(
    experiment_directory: Path,
    case_name: str,
    n_step: int,
    status: str,
    message: str,
    *,
    worker_return_code: int | None,
    formulation: str = DEFAULT_FORMULATION,
) -> dict[str, Any]:
    """Persist one small status record independently of trajectory data."""
    normalized_formulation = normalize_formulation(formulation)
    payload = {
        "case": case_name,
        "N_step": n_step,
        "formulation": normalized_formulation,
        "status": status,
        "message": message,
        "worker_return_code": worker_return_code,
        "trajectory_json": "trajectory.json",
        "expected_plot_files": list(EXPECTED_TRAJECTORY_PLOT_FILENAMES),
    }
    _write_json_atomic(_status_path(experiment_directory), payload)
    return payload


def _read_experiment_status(
    experiment_directory: Path,
) -> dict[str, Any] | None:
    """Read an experiment status record when it is present and valid."""
    try:
        status = _read_json(_status_path(experiment_directory))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None

    if status.get("status") not in {
        STATUS_COMPLETE,
        STATUS_SOLVER_FAILED,
        STATUS_POSTPROCESSING_FAILED,
        STATUS_WORKER_CRASHED,
        STATUS_INCOMPLETE,
    }:
        return None
    return status


def _missing_trajectory_plots(plot_directory: Path) -> list[str]:
    """Return expected plot filenames that are absent or empty."""
    missing_filenames = []

    for filename in EXPECTED_TRAJECTORY_PLOT_FILENAMES:
        plot_path = plot_directory / filename
        try:
            plot_is_complete = (
                plot_path.is_file()
                and plot_path.stat().st_size > 0
            )
        except OSError:
            plot_is_complete = False

        if not plot_is_complete:
            missing_filenames.append(filename)

    return missing_filenames


def _validate_saved_trajectory_plots(
    saved_paths: Sequence[str],
    plot_directory: Path,
) -> None:
    """Require the plotting call to return and write the full plot manifest."""
    saved_filenames = set()

    for saved_path in saved_paths:
        saved_filenames.add(Path(saved_path).name)

    expected_filenames = set(EXPECTED_TRAJECTORY_PLOT_FILENAMES)
    if saved_filenames != expected_filenames:
        raise RuntimeError(
            "Plotting returned an incomplete trajectory plot manifest."
        )

    missing_filenames = _missing_trajectory_plots(plot_directory)
    if missing_filenames:
        missing_text = ", ".join(missing_filenames)
        raise RuntimeError(f"Trajectory plot files are missing: {missing_text}")


def _load_complete_outputs(
    experiment_directory: Path,
    case_name: str,
    n_step: int,
    timing: Mapping[str, float],
    formulation: str = DEFAULT_FORMULATION,
) -> dict[str, Any] | None:
    """Load an experiment when its trajectory, metrics, and plots are complete."""
    trajectory_path = experiment_directory / "trajectory.json"
    plot_directory = experiment_directory / "plots"

    if not trajectory_path.is_file() or trajectory_path.stat().st_size == 0:
        return None

    try:
        results = _read_json(trajectory_path)
        _validate_result_timing(results, case_name, n_step, timing)
        _validate_result_formulation(results, formulation)
    except (KeyError, OSError, ValueError, TypeError, json.JSONDecodeError):
        return None

    if not bool(results.get("solver_success", False)):
        return None
    if results.get("experiment_success") is False:
        return None

    metrics = results.get("metrics")
    if not isinstance(metrics, Mapping):
        return None

    for family_name in REQUIRED_METRIC_FAMILIES:
        family_metrics = metrics.get(family_name)
        if not isinstance(family_metrics, Mapping) or not family_metrics:
            return None

    if _missing_trajectory_plots(plot_directory):
        return None

    return results


def _load_complete_experiment(
    experiment_directory: Path,
    case_name: str,
    n_step: int,
    timing: Mapping[str, float],
    formulation: str = DEFAULT_FORMULATION,
) -> dict[str, Any] | None:
    """Load an experiment only when outputs and explicit status are complete."""
    status = _read_experiment_status(experiment_directory)
    if status is None or status.get("status") != STATUS_COMPLETE:
        return None
    try:
        status_n_step = int(status.get("N_step", -1))
    except (TypeError, ValueError):
        return None
    if status.get("case") != case_name or status_n_step != n_step:
        return None
    status_formulation = status.get("formulation")
    if status_formulation is None:
        if normalize_formulation(formulation) != DEFAULT_FORMULATION:
            return None
    else:
        try:
            normalized_status_formulation = normalize_formulation(
                str(status_formulation)
            )
        except ValueError:
            return None
        if normalized_status_formulation != normalize_formulation(formulation):
            return None

    return _load_complete_outputs(
        experiment_directory,
        case_name,
        n_step,
        timing,
        formulation,
    )


def _parameter_vector(
    parameters: Mapping[str, Any],
    candidate_names: Sequence[str],
    fallback: Sequence[float],
) -> np.ndarray:
    """Read one parameter vector while accepting compatible result schemas."""
    for candidate_name in candidate_names:
        value = parameters.get(candidate_name)
        if value is not None:
            return np.asarray(value, dtype=float)
    return np.asarray(fallback, dtype=float)


def _values_by_name(
    names: Sequence[str],
    values: Sequence[float],
) -> dict[str, float]:
    """Associate a scalar vector with explicit coordinate names."""
    numeric_values = np.asarray(values, dtype=float)
    named_values = {}

    for name, value in zip(names, numeric_values):
        named_values[str(name)] = float(value)

    return named_values


def _terminal_configuration(results: Mapping[str, Any]) -> np.ndarray | None:
    """Read the one-step propagated terminal configuration when it is available."""
    terminal_state = results.get("terminal_state")
    has_terminal_configuration = (
        isinstance(terminal_state, Mapping)
        and terminal_state.get("q") is not None
    )
    if has_terminal_configuration:
        return np.asarray(terminal_state["q"], dtype=float)
    if results.get("q_terminal") is not None:
        return np.asarray(results["q_terminal"], dtype=float)
    return None


def _cycle_displacements(
    results: Mapping[str, Any],
    q_all: np.ndarray,
    first_cycle: int,
) -> list[dict[str, float | int]]:
    """Measure forward displacement at exact two-phase cycle boundaries."""
    n_step = int(results["N_step"])
    dt_fixed = float(
        results["dt_fixed"] if "dt_fixed" in results else results["dt"]
    )
    cycle_samples = 2 * n_step
    declared_cycles = int(
        results.get("num_cycles", q_all.shape[0] // cycle_samples)
    )
    terminal_q = _terminal_configuration(results)
    displacements: list[dict[str, float | int]] = []

    for cycle_index in range(first_cycle, declared_cycles):
        start_index = cycle_index * cycle_samples
        end_index = (cycle_index + 1) * cycle_samples
        if start_index >= q_all.shape[0]:
            break
        if end_index < q_all.shape[0]:
            end_q = q_all[end_index]
        elif end_index == q_all.shape[0] and terminal_q is not None:
            end_q = terminal_q
        else:
            continue

        displacements.append(
            {
                "cycle_index": cycle_index,
                "start_index": start_index,
                "end_index": end_index,
                "start_time_s": start_index * dt_fixed,
                "end_time_s": end_index * dt_fixed,
                "delta_x_m": float(end_q[0] - q_all[start_index, 0]),
            }
        )

    return displacements


def compute_trajectory_metrics(
    results: Mapping[str, Any],
    *,
    startup_cycles_to_exclude: int = 0,
) -> dict[str, Any]:
    """Compute all requested metrics over a selectable full-cycle time window."""
    q_all = np.asarray(results["q"], dtype=float)
    v_all = np.asarray(results["v"], dtype=float)
    if q_all.ndim != 2 or q_all.shape[1] != 19:
        raise ValueError(f"q must have shape (samples, 19); got {q_all.shape}.")
    if v_all.shape != (q_all.shape[0], 18):
        raise ValueError(
            f"v must have shape ({q_all.shape[0]}, 18); got {v_all.shape}."
        )

    n_step = int(results["N_step"])
    dt_fixed = float(
        results["dt_fixed"] if "dt_fixed" in results else results["dt"]
    )
    if dt_fixed <= 0.0:
        raise ValueError("dt_fixed must be positive.")
    if startup_cycles_to_exclude < 0:
        raise ValueError("startup_cycles_to_exclude cannot be negative.")

    start_index = startup_cycles_to_exclude * 2 * n_step
    if start_index >= q_all.shape[0]:
        raise ValueError("The selected metric window contains no trajectory samples.")
    q = q_all[start_index:]
    v = v_all[start_index:]
    parameters = results.get("parameters", {})

    joint_names = list(parameters.get("joint_names", DEFAULT_JOINT_NAMES))
    if len(joint_names) != 12:
        raise ValueError("Exactly 12 joint names are required.")
    nominal_joint_angles = _parameter_vector(
        parameters,
        ("joint_nominal", "nominal_joint_angles"),
        DEFAULT_JOINT_NOMINAL,
    )
    lower_limits = _parameter_vector(
        parameters,
        ("q_lb", "joint_position_lower_bounds", "joint_lower_limits"),
        DEFAULT_Q_LB,
    )
    upper_limits = _parameter_vector(
        parameters,
        ("q_ub", "joint_position_upper_bounds", "joint_upper_limits"),
        DEFAULT_Q_UB,
    )
    if any(vector.shape != (12,) for vector in (
        nominal_joint_angles,
        lower_limits,
        upper_limits,
    )):
        raise ValueError("Nominal posture and joint limits must each contain 12 values.")

    joint_angles = q[:, 7:]
    joint_velocity = v[:, 6:]
    joint_mean = np.mean(joint_angles, axis=0)
    joint_variance = np.var(joint_angles, axis=0, ddof=0)
    joint_range = np.ptp(joint_angles, axis=0)
    nominal_error = joint_angles - nominal_joint_angles
    joint_rms_nominal = np.sqrt(np.mean(nominal_error**2, axis=0))

    joint_midpoint = 0.5 * (lower_limits + upper_limits)
    joint_half_range = 0.5 * (upper_limits - lower_limits)
    if np.any(joint_half_range <= 0.0):
        raise ValueError("Every joint position limit must have positive width.")
    utilization = np.abs(
        (joint_angles - joint_midpoint) / joint_half_range
    )
    maximum_utilization = np.max(utilization, axis=0)

    if joint_velocity.shape[0] >= 2:
        joint_acceleration = np.diff(joint_velocity, axis=0) / dt_fixed
        smoothness_per_joint = (
            np.sum(joint_acceleration**2, axis=0) * dt_fixed
        )
    else:
        smoothness_per_joint = np.zeros(12)

    base_position = q[:, :3]
    nominal_base_height = float(
        parameters.get("nominal_base_height", DEFAULT_BASE_HEIGHT)
    )
    world_linear_velocity = compute_world_base_linear_velocity(q, v)
    desired_forward_velocity = float(results.get("v_desired", 0.3))
    forward_speed_error = (
        world_linear_velocity[:, 0] - desired_forward_velocity
    )
    orientation_error, orientation_error_norm = compute_orientation_errors(q)
    angular_velocity = v[:, 3:6]
    angular_velocity_norm = np.linalg.norm(angular_velocity, axis=1)

    cycle_records = _cycle_displacements(
        results,
        q_all,
        startup_cycles_to_exclude,
    )
    cycle_displacements = np.asarray(
        [record["delta_x_m"] for record in cycle_records],
        dtype=float,
    )
    mean_cycle_displacement = (
        float(np.mean(cycle_displacements))
        if cycle_displacements.size
        else None
    )
    std_cycle_displacement = (
        float(np.std(cycle_displacements, ddof=0))
        if cycle_displacements.size
        else None
    )
    rms_forward_speed_error = float(
        np.sqrt(np.mean(forward_speed_error**2))
    )

    return {
        "metric_window": {
            "startup_cycles_excluded": startup_cycles_to_exclude,
            "start_index": start_index,
            "end_index_exclusive": int(q_all.shape[0]),
            "sample_count": int(q.shape[0]),
            "variance_and_standard_deviation_ddof": 0,
        },
        "joint_angle_metrics": {
            "mean_rad": _values_by_name(joint_names, joint_mean),
            "variance_rad2": _values_by_name(joint_names, joint_variance),
            "range_rad": _values_by_name(joint_names, joint_range),
            "rms_deviation_from_nominal_rad": _values_by_name(
                joint_names,
                joint_rms_nominal,
            ),
            "combined_rms_deviation_from_nominal_rad": float(
                np.sqrt(np.mean(nominal_error**2))
            ),
            "maximum_joint_limit_utilization": _values_by_name(
                joint_names,
                maximum_utilization,
            ),
            "maximum_joint_limit_utilization_overall": float(
                np.max(maximum_utilization)
            ),
            "smoothness_integrated_squared_acceleration_rad2_per_s3": (
                _values_by_name(joint_names, smoothness_per_joint)
            ),
            "smoothness_combined_rad2_per_s3": float(
                np.sum(smoothness_per_joint)
            ),
        },
        "floating_base_position_metrics": {
            "mean_position_m": _values_by_name(
                ("x", "y", "z"),
                np.mean(base_position, axis=0),
            ),
            "position_range_m": _values_by_name(
                ("x", "y", "z"),
                np.ptp(base_position, axis=0),
            ),
            "rms_height_error_m": float(
                np.sqrt(
                    np.mean(
                        (base_position[:, 2] - nominal_base_height) ** 2
                    )
                )
            ),
            "maximum_lateral_displacement_m": float(
                np.max(np.abs(base_position[:, 1]))
            ),
            "rms_lateral_displacement_m": float(
                np.sqrt(np.mean(base_position[:, 1] ** 2))
            ),
            "forward_displacement_cycles": cycle_records,
            "forward_displacement_per_cycle_m": [
                float(value) for value in cycle_displacements
            ],
            "mean_forward_displacement_per_cycle_m": mean_cycle_displacement,
            "std_forward_displacement_per_cycle_m": std_cycle_displacement,
            "forward_speed_tracking_metric_reference": (
                "floating_base_velocity_metrics."
                "rms_forward_speed_error_m_per_s"
            ),
        },
        "floating_base_orientation_metrics": {
            "mean_orientation_error_norm_rad": float(
                np.mean(orientation_error_norm)
            ),
            "rms_orientation_error_norm_rad": float(
                np.sqrt(np.mean(orientation_error_norm**2))
            ),
            "maximum_orientation_error_norm_rad": float(
                np.max(orientation_error_norm)
            ),
            "so3_log_component_mean_rad": _values_by_name(
                ("x", "y", "z"),
                np.mean(orientation_error, axis=0),
            ),
        },
        "floating_base_velocity_metrics": {
            "mean_forward_velocity_m_per_s": float(
                np.mean(world_linear_velocity[:, 0])
            ),
            "rms_forward_speed_error_m_per_s": rms_forward_speed_error,
            "std_forward_velocity_m_per_s": float(
                np.std(world_linear_velocity[:, 0], ddof=0)
            ),
            "rms_lateral_velocity_m_per_s": float(
                np.sqrt(np.mean(world_linear_velocity[:, 1] ** 2))
            ),
            "rms_vertical_velocity_m_per_s": float(
                np.sqrt(np.mean(world_linear_velocity[:, 2] ** 2))
            ),
            "maximum_angular_velocity_norm_rad_per_s": float(
                np.max(angular_velocity_norm)
            ),
            "rms_angular_velocity_rad_per_s": float(
                np.sqrt(np.mean(angular_velocity_norm**2))
            ),
            "maximum_absolute_angular_velocity_by_axis_rad_per_s": (
                _values_by_name(
                    ("x", "y", "z"),
                    np.max(np.abs(angular_velocity), axis=0),
                )
            ),
        },
    }


def compute_derived_trajectories(
    results: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute physical-time signals retained for metric inspection and plotting."""
    q = np.asarray(results["q"], dtype=float)
    v = np.asarray(results["v"], dtype=float)
    dt_fixed = float(
        results["dt_fixed"] if "dt_fixed" in results else results["dt"]
    )
    orientation_error, orientation_error_norm = compute_orientation_errors(q)
    world_linear_velocity = compute_world_base_linear_velocity(q, v)
    return {
        "time_s": (np.arange(q.shape[0], dtype=float) * dt_fixed).tolist(),
        "base_world_linear_velocity_m_per_s": world_linear_velocity.tolist(),
        "base_body_angular_velocity_rad_per_s": v[:, 3:6].tolist(),
        "base_orientation_error_so3_rad": orientation_error.tolist(),
        "base_orientation_error_norm_rad": orientation_error_norm.tolist(),
    }


def _aggregate_record(
    results: Mapping[str, Any],
    case_name: str,
    timing: Mapping[str, float],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine experiment metadata and metrics into one aggregate entry."""
    return {
        "case": case_name,
        "N_step": int(results["N_step"]),
        "formulation": str(results["formulation"]),
        "dt_fixed": float(timing["dt_fixed"]),
        "phase_duration_s": float(timing["phase_duration"]),
        "cycle_duration_s": float(timing["cycle_duration"]),
        "gait_frequency_hz": float(timing["gait_frequency"]),
        "num_cycles": int(results.get("num_cycles", DEFAULT_NUM_CYCLES)),
        "solver_iteration_count": results.get("solver_iteration_count"),
        "solve_time_s": results.get("solve_time"),
        "final_objective_value": results.get("final_objective_value"),
        "metrics": dict(metrics),
    }


def _flatten_for_csv(
    value: Any,
    *,
    prefix: str = "",
) -> dict[str, Any]:
    """Flatten nested metric dictionaries into deterministic CSV columns."""
    flattened: dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key, nested_value in value.items():
            nested_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(
                _flatten_for_csv(nested_value, prefix=nested_prefix)
            )
    elif isinstance(value, (list, tuple)):
        flattened[prefix] = json.dumps(value, separators=(",", ":"))
    else:
        flattened[prefix] = value
    return flattened


def _write_aggregate_csv(
    path: Path,
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Write exactly one flattened CSV row for each successful experiment."""
    rows = [_flatten_for_csv(record) for record in records]
    preferred_columns = [
        "case",
        "N_step",
        "dt_fixed",
        "phase_duration_s",
        "cycle_duration_s",
        "gait_frequency_hz",
        "num_cycles",
        "solver_iteration_count",
        "solve_time_s",
        "final_objective_value",
    ]
    all_columns = {column for row in rows for column in row}
    fieldnames = [
        column for column in preferred_columns if column in all_columns
    ]
    fieldnames.extend(sorted(all_columns.difference(fieldnames)))
    if not fieldnames:
        fieldnames = preferred_columns

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _new_comparison_figure(
    title: str,
    ylabel: str,
    n_steps: np.ndarray,
) -> tuple[Any, Any]:
    """Create one consistently styled N_step comparison figure."""
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.set_title(title)
    axis.set_xlabel("N_step [stages per phase]")
    axis.set_ylabel(ylabel)
    axis.set_xticks(n_steps)
    axis.grid(True, alpha=0.3)
    return figure, axis


def _save_line_comparison(
    output_directory: Path,
    filename: str,
    title: str,
    ylabel: str,
    n_steps: np.ndarray,
    series: Mapping[str, Sequence[float]],
    *,
    dpi: int,
    legend_columns: int = 1,
) -> Path:
    """Save a multi-line comparison plot and close its figure."""
    figure, axis = _new_comparison_figure(title, ylabel, n_steps)
    try:
        for label, values in series.items():
            axis.plot(n_steps, values, marker="o", linewidth=1.6, label=label)
        axis.legend(loc="best", ncol=legend_columns, fontsize=8)
        figure.tight_layout()
        output_path = output_directory / filename
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close(figure)


def _nested_values(
    records: Sequence[Mapping[str, Any]],
    family: str,
    metric_name: str,
    coordinate_names: Sequence[str],
) -> dict[str, list[float]]:
    """Collect named vector metrics across successful experiments."""
    return {
        coordinate_name: [
            float(record["metrics"][family][metric_name][coordinate_name])
            for record in records
        ]
        for coordinate_name in coordinate_names
    }


def generate_comparison_plots(
    records: Sequence[Mapping[str, Any]],
    case_name: str,
    output_directory: Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    """Generate all required aggregate comparison plots for one case."""
    if not records:
        return []
    sorted_records = sorted(records, key=lambda record: int(record["N_step"]))
    output_directory.mkdir(parents=True, exist_ok=True)
    n_steps = np.asarray(
        [int(record["N_step"]) for record in sorted_records],
        dtype=int,
    )
    joint_names = list(
        sorted_records[0]["metrics"]["joint_angle_metrics"]["mean_rad"]
    )
    prefix = f"case_{case_name}"
    saved_paths: list[Path] = []

    joint_plot_specs = [
        ("mean_rad", "joint_mean", "Temporal Mean Joint Angle", "Angle [rad]"),
        (
            "variance_rad2",
            "joint_variance",
            "Temporal Joint-Angle Variance (ddof=0)",
            "Variance [rad²]",
        ),
        ("range_rad", "joint_range", "Joint-Angle Range", "Range [rad]"),
        (
            "rms_deviation_from_nominal_rad",
            "joint_rms_nominal",
            "Joint RMS Deviation from Nominal Posture",
            "RMS deviation [rad]",
        ),
        (
            "maximum_joint_limit_utilization",
            "joint_limit_utilization",
            "Maximum Joint-Limit Utilization",
            "Utilization [-]",
        ),
        (
            "smoothness_integrated_squared_acceleration_rad2_per_s3",
            "joint_smoothness",
            "Integrated Squared Joint Acceleration",
            "Smoothness [rad²/s³]",
        ),
    ]
    for metric_name, filename_part, title, ylabel in joint_plot_specs:
        saved_paths.append(
            _save_line_comparison(
                output_directory,
                f"{prefix}_{filename_part}.png",
                f"Case {case_name}: {title}",
                ylabel,
                n_steps,
                _nested_values(
                    sorted_records,
                    "joint_angle_metrics",
                    metric_name,
                    joint_names,
                ),
                dpi=dpi,
                legend_columns=3,
            )
        )

    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_base_position_mean_xyz.png",
            f"Case {case_name}: Mean Floating-Base Position",
            "Mean position [m]",
            n_steps,
            _nested_values(
                sorted_records,
                "floating_base_position_metrics",
                "mean_position_m",
                ("x", "y", "z"),
            ),
            dpi=dpi,
        )
    )
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_base_position_range_xyz.png",
            f"Case {case_name}: Floating-Base Position Range",
            "Position range [m]",
            n_steps,
            _nested_values(
                sorted_records,
                "floating_base_position_metrics",
                "position_range_m",
                ("x", "y", "z"),
            ),
            dpi=dpi,
        )
    )

    position_metrics = {
        "RMS height error": [
            record["metrics"]["floating_base_position_metrics"][
                "rms_height_error_m"
            ]
            for record in sorted_records
        ],
        "Maximum lateral displacement": [
            record["metrics"]["floating_base_position_metrics"][
                "maximum_lateral_displacement_m"
            ]
            for record in sorted_records
        ],
        "RMS lateral displacement": [
            record["metrics"]["floating_base_position_metrics"][
                "rms_lateral_displacement_m"
            ]
            for record in sorted_records
        ],
    }
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_base_position_errors.png",
            f"Case {case_name}: Base Height and Lateral Motion",
            "Displacement [m]",
            n_steps,
            position_metrics,
            dpi=dpi,
        )
    )
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_forward_displacement_per_cycle.png",
            f"Case {case_name}: Mean Forward Displacement per Cycle",
            "Mean cycle displacement [m]",
            n_steps,
            {
                "Mean cycle displacement": [
                    record["metrics"]["floating_base_position_metrics"][
                        "mean_forward_displacement_per_cycle_m"
                    ]
                    for record in sorted_records
                ]
            },
            dpi=dpi,
        )
    )
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_forward_speed_tracking_error.png",
            f"Case {case_name}: Forward-Speed Tracking RMS Error",
            "RMS speed error [m/s]",
            n_steps,
            {
                "Forward-speed RMS error": [
                    record["metrics"]["floating_base_velocity_metrics"][
                        "rms_forward_speed_error_m_per_s"
                    ]
                    for record in sorted_records
                ]
            },
            dpi=dpi,
        )
    )

    orientation_specs = {
        "Mean norm": [
            record["metrics"]["floating_base_orientation_metrics"][
                "mean_orientation_error_norm_rad"
            ]
            for record in sorted_records
        ],
        "RMS norm": [
            record["metrics"]["floating_base_orientation_metrics"][
                "rms_orientation_error_norm_rad"
            ]
            for record in sorted_records
        ],
        "Maximum norm": [
            record["metrics"]["floating_base_orientation_metrics"][
                "maximum_orientation_error_norm_rad"
            ]
            for record in sorted_records
        ],
    }
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_orientation_error_norms.png",
            f"Case {case_name}: Upright Orientation-Error Norms",
            "Orientation error [rad]",
            n_steps,
            orientation_specs,
            dpi=dpi,
        )
    )

    velocity_specs = {
        "Mean forward velocity": [
            record["metrics"]["floating_base_velocity_metrics"][
                "mean_forward_velocity_m_per_s"
            ]
            for record in sorted_records
        ],
        "Forward-speed RMS error": [
            record["metrics"]["floating_base_velocity_metrics"][
                "rms_forward_speed_error_m_per_s"
            ]
            for record in sorted_records
        ],
        "Forward-velocity std": [
            record["metrics"]["floating_base_velocity_metrics"][
                "std_forward_velocity_m_per_s"
            ]
            for record in sorted_records
        ],
        "RMS lateral velocity": [
            record["metrics"]["floating_base_velocity_metrics"][
                "rms_lateral_velocity_m_per_s"
            ]
            for record in sorted_records
        ],
        "RMS vertical velocity": [
            record["metrics"]["floating_base_velocity_metrics"][
                "rms_vertical_velocity_m_per_s"
            ]
            for record in sorted_records
        ],
    }
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_base_linear_velocity_metrics.png",
            f"Case {case_name}: World-Frame Base Linear Velocity",
            "Linear velocity [m/s]",
            n_steps,
            velocity_specs,
            dpi=dpi,
        )
    )
    angular_velocity_specs = {
        "Maximum angular-velocity norm": [
            record["metrics"]["floating_base_velocity_metrics"][
                "maximum_angular_velocity_norm_rad_per_s"
            ]
            for record in sorted_records
        ],
        "RMS angular velocity": [
            record["metrics"]["floating_base_velocity_metrics"][
                "rms_angular_velocity_rad_per_s"
            ]
            for record in sorted_records
        ],
    }
    saved_paths.append(
        _save_line_comparison(
            output_directory,
            f"{prefix}_base_angular_velocity_metrics.png",
            f"Case {case_name}: Base Angular-Velocity Norm",
            "Angular velocity [rad/s]",
            n_steps,
            angular_velocity_specs,
            dpi=dpi,
        )
    )
    return saved_paths


def _failure_result(
    case_name: str,
    n_step: int,
    timing: Mapping[str, float],
    formulation: str,
    error: Exception,
) -> dict[str, Any]:
    """Build a serializable fallback record for an unexpected experiment error."""
    normalized_formulation = normalize_formulation(formulation)
    effective_num_cycles = (
        DEFAULT_NUM_CYCLES
        if normalized_formulation == DEFAULT_FORMULATION
        else 1
    )
    return {
        "case": case_name,
        "case_name": case_name,
        "N_step": n_step,
        "N": effective_num_cycles * 2 * n_step,
        "dt": float(timing["dt_fixed"]),
        "dt_fixed": float(timing["dt_fixed"]),
        "phase_duration": float(timing["phase_duration"]),
        "cycle_duration": float(timing["cycle_duration"]),
        "gait_frequency": float(timing["gait_frequency"]),
        "num_cycles": effective_num_cycles,
        "formulation": normalized_formulation,
        "q": [],
        "v": [],
        "tau": [],
        "torque": [],
        "f1": [],
        "f2": [],
        "contact_force_trajectories": {
            "FL_foot": [],
            "FR_foot": [],
            "RL_foot": [],
            "RR_foot": [],
        },
        "solver_success": False,
        "solver_iteration_count": None,
        "solve_time": None,
        "final_objective_value": None,
        "solver_status": "unexpected_exception",
        "error_message": f"{type(error).__name__}: {error}",
        "terminal_state": None,
    }


def _validate_result_timing(
    results: Mapping[str, Any],
    case_name: str,
    n_step: int,
    expected_timing: Mapping[str, float],
) -> None:
    """Reject a result that violates the selected case's timing definition."""
    actual_n_step = int(results["N_step"])
    actual_dt = float(
        results["dt_fixed"] if "dt_fixed" in results else results["dt"]
    )
    if actual_n_step != n_step:
        raise ValueError(
            f"Solver returned N_step={actual_n_step}; expected {n_step}."
        )
    if case_name == "A" and actual_dt != CASE_A_DT:
        raise ValueError(f"Case A requires dt_fixed={CASE_A_DT} exactly.")
    if case_name == "B" and not math.isclose(
        actual_dt,
        float(expected_timing["dt_fixed"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("Case B solver result contains an incorrect dt_fixed.")
    if case_name == "B" and not math.isclose(
        actual_n_step * actual_dt,
        CASE_B_PHASE_DURATION,
        rel_tol=0.0,
        abs_tol=1e-14,
    ):
        raise ValueError("Case B physical phase duration is not 0.15 seconds.")


def _validate_result_formulation(
    results: Mapping[str, Any],
    expected_formulation: str,
) -> None:
    """Reject saved outputs produced by a different OCP formulation."""
    expected_name = normalize_formulation(expected_formulation)
    actual_name = normalize_formulation(str(results["formulation"]))

    if actual_name != expected_name:
        raise ValueError(
            f"Solver returned formulation={actual_name!r}; "
            f"expected {expected_name!r}."
        )


def _save_incomplete_result(
    results: dict[str, Any],
    trajectory_path: Path,
    message: str,
) -> None:
    """Best-effort bookkeeping for a run that cannot enter aggregate results."""
    results["experiment_success"] = False
    results.setdefault("postprocessing_errors", []).append(message)

    try:
        _write_json(trajectory_path, results)
    except (OSError, TypeError, ValueError) as write_error:
        print(
            "Could not save the incomplete experiment record to "
            f"{trajectory_path}: {write_error}"
        )


def _run_single_experiment(
    case_name: str,
    n_step: int,
    timing: Mapping[str, float],
    experiment_directory: Path,
    *,
    dpi: int,
    formulation: str = DEFAULT_FORMULATION,
) -> dict[str, Any] | None:
    """Run and fully post-process one experiment, returning only complete data."""
    # Only the one-experiment command should initialize Pinocchio and CasADi.
    from quadruped_trot_ocp import solve_trot_ocp

    plot_directory = experiment_directory / "plots"
    trajectory_path = experiment_directory / "trajectory.json"
    normalized_formulation = normalize_formulation(formulation)

    results = None
    metrics = None
    derived_trajectories = None
    saved_plots = None

    try:
        try:
            results = solve_trot_ocp(
                n_step,
                timing["dt_fixed"],
                formulation=normalized_formulation,
                num_cycles=DEFAULT_NUM_CYCLES,
                output_path=trajectory_path,
                case_name=case_name,
                raise_on_failure=False,
                save_failure_result=True,
            )
            _validate_result_timing(results, case_name, n_step, timing)
            _validate_result_formulation(results, normalized_formulation)
        except Exception as error:
            failure_results = _failure_result(
                case_name,
                n_step,
                timing,
                normalized_formulation,
                error,
            )
            failure_message = (
                "Experiment failed before returning a valid solver result: "
                f"{type(error).__name__}: {error}"
            )
            _save_incomplete_result(
                failure_results,
                trajectory_path,
                failure_message,
            )
            print(failure_message)
            return None

        if not bool(results.get("solver_success", False)):
            failure_detail = results.get(
                "error_message",
                results.get("solver_status"),
            )
            failure_message = (
                "Optimization failed; continuing to the next N_step: "
                f"{failure_detail}"
            )
            _save_incomplete_result(
                results,
                trajectory_path,
                failure_message,
            )
            print(failure_message)
            return None

        try:
            metrics = compute_trajectory_metrics(results)
            derived_trajectories = compute_derived_trajectories(results)
            results["metrics"] = metrics
            results["derived_trajectories"] = derived_trajectories
        except Exception as error:
            failure_message = (
                "Metric computation failed; run marked incomplete: "
                f"{type(error).__name__}: {error}"
            )
            _save_incomplete_result(
                results,
                trajectory_path,
                failure_message,
            )
            print(failure_message)
            return None

        try:
            saved_plots = plot_trot_results(
                results,
                save_dir=plot_directory,
                show=False,
                dpi=dpi,
            )
            _validate_saved_trajectory_plots(
                saved_plots,
                plot_directory,
            )
        except Exception as error:
            failure_message = (
                "Trajectory plotting failed; run marked incomplete: "
                f"{type(error).__name__}: {error}"
            )
            _save_incomplete_result(
                results,
                trajectory_path,
                failure_message,
            )
            print(failure_message)
            return None

        relative_plot_paths = []
        for plot_path in saved_plots:
            relative_path = Path(plot_path).relative_to(
                experiment_directory
            )
            relative_plot_paths.append(str(relative_path))

        results["saved_plot_files"] = relative_plot_paths
        results["experiment_success"] = True

        try:
            _write_json(trajectory_path, results)
        except (OSError, TypeError, ValueError) as write_error:
            print(
                "Final trajectory JSON could not be saved; "
                f"run marked incomplete: {write_error}"
            )
            return None

        return _aggregate_record(
            results,
            case_name,
            timing,
            metrics,
        )

    finally:
        # Each solve builds a fresh CasADi graph. Drop all experiment-sized
        # results before the next graph is constructed.
        del results
        del metrics
        del derived_trajectories
        del saved_plots
        plt.close("all")
        gc.collect()


def validate_existing_experiment(
    case_name: str,
    n_step: int,
    output_root: Path,
    formulation: str = DEFAULT_FORMULATION,
) -> tuple[str, str]:
    """Classify existing outputs without solving or regenerating an experiment."""
    case_name = case_name.upper()
    if case_name not in ("A", "B"):
        raise ValueError("case_name must be 'A' or 'B'.")
    normalized_formulation = normalize_formulation(formulation)

    case_directory = _case_directory_for_resume(
        Path(output_root),
        case_name,
        normalized_formulation,
    )
    experiment_directory = case_directory / f"nstep_{n_step}"
    experiment_directory.mkdir(
        parents=True,
        exist_ok=True,
    )
    timing = timing_for_case(case_name, n_step)
    trajectory_path = experiment_directory / "trajectory.json"

    complete_results = _load_complete_outputs(
        experiment_directory,
        case_name,
        n_step,
        timing,
        normalized_formulation,
    )
    if complete_results is not None:
        message = "Trajectory JSON, metrics, and all plots are complete."
        _write_experiment_status(
            experiment_directory,
            case_name,
            n_step,
            STATUS_COMPLETE,
            message,
            worker_return_code=WORKER_SUCCESS,
            formulation=normalized_formulation,
        )
        return STATUS_COMPLETE, message

    if trajectory_path.is_file():
        try:
            results = _read_json(trajectory_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            results = None

        if isinstance(results, Mapping) and not bool(
            results.get("solver_success", False)
        ):
            solver_message = str(
                results.get(
                    "error_message",
                    results.get("solver_status", "Solver did not succeed."),
                )
            )
            _write_experiment_status(
                experiment_directory,
                case_name,
                n_step,
                STATUS_SOLVER_FAILED,
                solver_message,
                worker_return_code=WORKER_SOLVER_FAILED,
                formulation=normalized_formulation,
            )
            return STATUS_SOLVER_FAILED, solver_message

        if isinstance(results, Mapping) and results.get(
            "postprocessing_errors"
        ):
            postprocessing_errors = results["postprocessing_errors"]
            postprocessing_message = "; ".join(
                str(error)
                for error in postprocessing_errors
            )
            _write_experiment_status(
                experiment_directory,
                case_name,
                n_step,
                STATUS_POSTPROCESSING_FAILED,
                postprocessing_message,
                worker_return_code=WORKER_INCOMPLETE,
                formulation=normalized_formulation,
            )
            return STATUS_POSTPROCESSING_FAILED, postprocessing_message

    existing_status = _read_experiment_status(experiment_directory)
    if (
        existing_status is not None
        and existing_status.get("status") == STATUS_WORKER_CRASHED
    ):
        crash_message = str(
            existing_status.get(
                "message",
                "The previous worker process terminated unexpectedly.",
            )
        )
        return STATUS_WORKER_CRASHED, crash_message

    incomplete_message = (
        "Required successful trajectory, metrics, or trajectory plots are missing."
    )
    _write_experiment_status(
        experiment_directory,
        case_name,
        n_step,
        STATUS_INCOMPLETE,
        incomplete_message,
        worker_return_code=WORKER_INCOMPLETE,
        formulation=normalized_formulation,
    )
    return STATUS_INCOMPLETE, incomplete_message


def run_single_experiment_worker(
    case_name: str,
    n_step: int,
    output_root: Path,
    *,
    dpi: int = DEFAULT_DPI,
    formulation: str = DEFAULT_FORMULATION,
) -> int:
    """Solve and fully post-process exactly one experiment in this process."""
    case_name = case_name.upper()
    if case_name not in ("A", "B"):
        raise ValueError("case_name must be 'A' or 'B'.")
    if dpi <= 0:
        raise ValueError("dpi must be positive.")
    normalized_formulation = normalize_formulation(formulation)

    case_directory = _case_directory_for_resume(
        Path(output_root),
        case_name,
        normalized_formulation,
    )
    experiment_directory = case_directory / f"nstep_{n_step}"
    experiment_directory.mkdir(
        parents=True,
        exist_ok=True,
    )
    timing = timing_for_case(case_name, n_step)
    start_message = (
        "Single-experiment worker started; outputs are not complete yet."
    )
    _write_experiment_status(
        experiment_directory,
        case_name,
        n_step,
        STATUS_INCOMPLETE,
        start_message,
        worker_return_code=None,
        formulation=normalized_formulation,
    )

    try:
        aggregate_record = _run_single_experiment(
            case_name,
            n_step,
            timing,
            experiment_directory,
            dpi=dpi,
            formulation=normalized_formulation,
        )
    except Exception as error:
        incomplete_message = (
            "Single-experiment process raised an unexpected exception: "
            f"{type(error).__name__}: {error}"
        )
        _write_experiment_status(
            experiment_directory,
            case_name,
            n_step,
            STATUS_INCOMPLETE,
            incomplete_message,
            worker_return_code=WORKER_INCOMPLETE,
            formulation=normalized_formulation,
        )
        print(incomplete_message)
        return WORKER_INCOMPLETE

    if aggregate_record is None:
        status, message = validate_existing_experiment(
            case_name,
            n_step,
            output_root,
            normalized_formulation,
        )
        print(f"Worker finished with status {status}: {message}")
        if status == STATUS_SOLVER_FAILED:
            return WORKER_SOLVER_FAILED
        if status == STATUS_POSTPROCESSING_FAILED:
            return WORKER_INCOMPLETE
        return WORKER_INCOMPLETE

    complete_message = (
        "Solver, trajectory JSON, metrics, and all expected plots completed."
    )
    _write_experiment_status(
        experiment_directory,
        case_name,
        n_step,
        STATUS_COMPLETE,
        complete_message,
        worker_return_code=WORKER_SUCCESS,
        formulation=normalized_formulation,
    )
    verified_results = _load_complete_experiment(
        experiment_directory,
        case_name,
        n_step,
        timing,
        normalized_formulation,
    )
    if verified_results is None:
        incomplete_message = (
            "Worker output failed final completeness validation."
        )
        _write_experiment_status(
            experiment_directory,
            case_name,
            n_step,
            STATUS_INCOMPLETE,
            incomplete_message,
            worker_return_code=WORKER_INCOMPLETE,
            formulation=normalized_formulation,
        )
        print(incomplete_message)
        return WORKER_INCOMPLETE

    print(
        f"Case {case_name}, N_step={n_step} worker completed successfully."
    )
    return WORKER_SUCCESS


def aggregate_case_outputs(
    case_name: str,
    n_step_min: int,
    n_step_max: int,
    output_root: Path,
    *,
    dpi: int = DEFAULT_DPI,
    formulation: str = DEFAULT_FORMULATION,
) -> int:
    """Aggregate complete outputs and explicitly document all other statuses."""
    case_name = case_name.upper()
    normalized_formulation = normalize_formulation(formulation)
    case_directory = _case_directory_for_resume(
        Path(output_root),
        case_name,
        normalized_formulation,
    )
    aggregate_records: list[dict[str, Any]] = []
    experiment_statuses: list[dict[str, Any]] = []

    for n_step in range(n_step_min, n_step_max + 1):
        timing = timing_for_case(case_name, n_step)
        experiment_directory = case_directory / f"nstep_{n_step}"
        experiment_directory_exists = experiment_directory.is_dir()
        status = _read_experiment_status(experiment_directory)
        complete_results = _load_complete_experiment(
            experiment_directory,
            case_name,
            n_step,
            timing,
            normalized_formulation,
        )

        if complete_results is not None:
            metrics = complete_results["metrics"]
            aggregate_records.append(
                _aggregate_record(
                    complete_results,
                    case_name,
                    timing,
                    metrics,
                )
            )
            status_name = STATUS_COMPLETE
            status_message = "Complete outputs passed aggregate validation."
        else:
            recorded_status_name = (
                str(status.get("status"))
                if status is not None
                else None
            )
            if not experiment_directory_exists:
                status_name = STATUS_MISSING
                status_message = "Experiment directory is missing."
            elif recorded_status_name == STATUS_COMPLETE:
                status_name = STATUS_INCOMPLETE
                status_message = (
                    "The completion status is stale because required outputs "
                    "did not pass aggregate validation."
                )
            else:
                status_name = recorded_status_name or STATUS_INCOMPLETE
                status_message = (
                    str(status.get("message", "No valid status record."))
                    if status is not None
                    else "No valid status record."
                )

        experiment_statuses.append(
            {
                "case": case_name,
                "N_step": n_step,
                "formulation": normalized_formulation,
                "status": status_name,
                "message": status_message,
                "worker_return_code": (
                    status.get("worker_return_code")
                    if status is not None
                    else None
                ),
            }
        )

    aggregate_records.sort(key=lambda record: int(record["N_step"]))
    experiment_statuses.sort(key=lambda record: int(record["N_step"]))
    _write_json(
        case_directory / "aggregate_metrics.json",
        aggregate_records,
    )
    _write_aggregate_csv(
        case_directory / "aggregate_metrics.csv",
        aggregate_records,
    )
    _write_json(
        case_directory / "experiment_statuses.json",
        experiment_statuses,
    )
    comparison_paths = generate_comparison_plots(
        aggregate_records,
        case_name,
        case_directory / "comparison_plots",
        dpi=dpi,
    )

    complete_n_steps = [
        int(record["N_step"])
        for record in experiment_statuses
        if record["status"] == STATUS_COMPLETE
    ]
    solver_failed_n_steps = [
        int(record["N_step"])
        for record in experiment_statuses
        if record["status"] == STATUS_SOLVER_FAILED
    ]
    postprocessing_failed_n_steps = [
        int(record["N_step"])
        for record in experiment_statuses
        if record["status"] == STATUS_POSTPROCESSING_FAILED
    ]
    worker_crashed_n_steps = [
        int(record["N_step"])
        for record in experiment_statuses
        if record["status"] == STATUS_WORKER_CRASHED
    ]
    incomplete_n_steps = [
        int(record["N_step"])
        for record in experiment_statuses
        if record["status"] == STATUS_INCOMPLETE
    ]
    missing_n_steps = [
        int(record["N_step"])
        for record in experiment_statuses
        if record["status"] == STATUS_MISSING
    ]
    expected_n_steps = list(range(n_step_min, n_step_max + 1))
    case_complete = complete_n_steps == expected_n_steps
    complete_except_solver_failures = (
        not worker_crashed_n_steps
        and not postprocessing_failed_n_steps
        and not incomplete_n_steps
        and not missing_n_steps
        and sorted(complete_n_steps + solver_failed_n_steps)
        == expected_n_steps
    )
    comparison_files = [
        str(path.relative_to(case_directory))
        for path in comparison_paths
    ]
    study_status = {
        "case": case_name,
        "formulation": normalized_formulation,
        "expected_n_steps": expected_n_steps,
        "complete_n_steps": complete_n_steps,
        "solver_failed_n_steps": solver_failed_n_steps,
        "postprocessing_failed_n_steps": postprocessing_failed_n_steps,
        "worker_crashed_n_steps": worker_crashed_n_steps,
        "incomplete_n_steps": incomplete_n_steps,
        "missing_n_steps": missing_n_steps,
        "aggregate_record_count": len(aggregate_records),
        "aggregate_metrics_json": "aggregate_metrics.json",
        "aggregate_metrics_csv": "aggregate_metrics.csv",
        "comparison_plot_files": comparison_files,
        "comparison_plot_count": len(comparison_files),
        "case_complete": case_complete,
        "case_complete_except_documented_solver_failures": (
            complete_except_solver_failures
        ),
    }
    _write_json_atomic(
        case_directory / "study_status.json",
        study_status,
    )
    print(
        f"Aggregated {len(aggregate_records)} complete Case {case_name} "
        f"experiment(s); saved {len(comparison_paths)} comparison plots."
    )
    return WORKER_SUCCESS
