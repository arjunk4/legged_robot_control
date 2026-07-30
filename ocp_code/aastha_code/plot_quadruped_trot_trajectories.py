#!/usr/bin/env python3
"""
Plot the quadruped trotting OCP trajectories saved by quadruped_trot_ocp.py.

Usage:
    python plot_quadruped_trot_trajectories.py [--json-path PATH]
        [--save-dir DIRECTORY] [--no-show] [--dpi DPI]

Examples:
    python plot_quadruped_trot_trajectories.py \
        --json-path logs/quadruped_trot_fatrop_finite_cycle.json
    python plot_quadruped_trot_trajectories.py \
        --json-path logs/quadruped_trot_fatrop_finite_cycle.json \
        --save-dir plots --no-show --dpi 200
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
import numpy as np


EXPECTED_TRAJECTORY_PLOT_FILENAMES = (
    "joint_angles.png",
    "floating_base_trajectory.png",
    "base_and_joint_velocities.png",
    "joint_torques.png",
    "stance_contact_forces.png",
    "base_orientation_error.png",
    "base_world_linear_velocity.png",
    "base_angular_velocity.png",
)


def _load_results(json_path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Load one trajectory JSON file."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Results file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)


def quaternion_xyzw_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Convert an xyzw quaternion to a 3-by-3 rotation matrix."""
    quat = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm(quat))
    if norm <= np.finfo(float).eps:
        raise ValueError("Cannot convert a zero-norm quaternion to a rotation matrix.")

    x, y, z, w = quat / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotation_matrix_log3(rotation: np.ndarray) -> np.ndarray:
    """Return the SO(3) logarithm vector whose norm is the rotation angle."""
    rotation = np.asarray(rotation, dtype=float)
    cos_angle = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    vee = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=float,
    )

    if angle < 1e-8:
        return 0.5 * vee

    if np.pi - angle < 1e-6:
        eigenvalues, eigenvectors = np.linalg.eig(rotation)
        axis_index = int(np.argmin(np.abs(eigenvalues - 1.0)))
        axis = np.real(eigenvectors[:, axis_index])
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= np.finfo(float).eps:
            return np.zeros(3)
        return angle * axis / axis_norm

    return angle * vee / (2.0 * np.sin(angle))


def compute_orientation_errors(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute upright-reference SO(3) log errors and their norms."""
    q = np.asarray(q, dtype=float)
    errors = np.empty((q.shape[0], 3), dtype=float)
    for index, quaternion in enumerate(q[:, 3:7]):
        rotation = quaternion_xyzw_to_rotation_matrix(quaternion)
        errors[index] = rotation_matrix_log3(rotation)
    return errors, np.linalg.norm(errors, axis=1)


def compute_world_base_linear_velocity(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate Pinocchio free-flyer local linear velocity into the world frame."""
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    if q.shape[0] != v.shape[0]:
        raise ValueError("q and v must contain the same number of samples.")

    world_velocity = np.empty((q.shape[0], 3), dtype=float)
    for index in range(q.shape[0]):
        rotation = quaternion_xyzw_to_rotation_matrix(q[index, 3:7])
        world_velocity[index] = rotation @ v[index, :3]
    return world_velocity


def _experiment_context(results: Mapping[str, Any]) -> str:
    """Build a short case and mesh label for figure titles."""
    case_name = results.get("case_name", results.get("case"))
    n_step = results.get("N_step")
    parts = []
    if case_name:
        parts.append(str(case_name).replace("_", " "))
    if n_step is not None:
        parts.append(f"N_step={n_step}")
    return ", ".join(parts)


def _add_phase_breaks(axes: Sequence[Any], phase_breaks: Sequence[float]) -> None:
    """Add the same phase-boundary markers to a sequence of axes."""
    for axis in axes:
        for time_break in phase_breaks:
            axis.axvline(time_break, color="0.75", linestyle="--", linewidth=1.0)


def _plot_grid(
    time_values: np.ndarray,
    data: np.ndarray,
    labels: Sequence[str],
    title: str,
    ylabel: str,
    phase_breaks: Sequence[float],
    ncols: int = 4,
) -> Any:
    """Plot one signal component per subplot in a compact grid."""
    n_signals = data.shape[1]
    nrows = int(np.ceil(n_signals / ncols))

    figure, axes = plt.subplots(
        nrows,
        ncols,
        sharex=True,
        figsize=(4.2 * ncols, 2.6 * nrows),
    )
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    for index in range(nrows * ncols):
        row, column = divmod(index, ncols)
        axis = axes[row, column]
        if index >= n_signals:
            axis.axis("off")
            continue

        axis.plot(time_values, data[:, index], linewidth=1.8)
        for time_break in phase_breaks:
            axis.axvline(time_break, color="0.75", linestyle="--", linewidth=1.0)
        axis.set_title(labels[index])
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)

    for axis in axes[-1, :]:
        if axis.get_visible():
            axis.set_xlabel("Time [s]")

    figure.suptitle(title, fontsize=14)
    figure.tight_layout(rect=[0, 0.02, 1, 0.96])
    return figure


def _plot_floating_base(
    time_values: np.ndarray,
    q: np.ndarray,
    phase_breaks: Sequence[float],
    title: str,
) -> Any:
    """Plot floating-base position and quaternion components."""
    position_labels = ["x", "y", "z"]
    quaternion_labels = ["qx", "qy", "qz", "qw"]

    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7))

    for index, label in enumerate(position_labels):
        axes[0].plot(time_values, q[:, index], label=label, linewidth=1.8)
    axes[0].set_title("Floating-Base Position")
    axes[0].set_ylabel("Position [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for index, label in enumerate(quaternion_labels):
        axes[1].plot(time_values, q[:, 3 + index], label=label, linewidth=1.8)
    axes[1].set_title("Floating-Base Orientation")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Quaternion component [-]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    _add_phase_breaks(axes, phase_breaks)
    figure.suptitle(title, fontsize=14)
    figure.tight_layout(rect=[0, 0.02, 1, 0.96])
    return figure


def _plot_base_and_joint_velocities(
    time_values: np.ndarray,
    v: np.ndarray,
    phase_breaks: Sequence[float],
    title: str,
    joint_names: Sequence[str],
) -> Any:
    """Plot floating-base and joint velocity components."""
    base_velocity_labels = ["vx local", "vy local", "vz local", "wx", "wy", "wz"]

    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 8))

    for index, label in enumerate(base_velocity_labels):
        axes[0].plot(time_values, v[:, index], label=label, linewidth=1.8)
    axes[0].set_title(
        "Floating-Base Velocities "
        "(Pinocchio linear component is body-local, not world)"
    )
    axes[0].set_ylabel("Velocity [m/s or rad/s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", ncol=3)

    for index, label in enumerate(joint_names):
        axes[1].plot(time_values, v[:, 6 + index], label=label, linewidth=1.4)
    axes[1].set_title("Joint Velocities")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Joint velocity [rad/s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=4, fontsize=9)

    _add_phase_breaks(axes, phase_breaks)
    figure.suptitle(title, fontsize=14)
    figure.tight_layout(rect=[0, 0.02, 1, 0.96])
    return figure


def _plot_stance_forces(
    time_values: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    phase_breaks: Sequence[float],
    title: str,
) -> Any:
    """Plot the two stance-foot ground-reaction force decision variables."""
    labels = ["Fx", "Fy", "Fz"]
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 4))

    for index, label in enumerate(labels):
        axes[0].plot(time_values, f1[:, index], label=label, linewidth=1.6)
        axes[1].plot(time_values, f2[:, index], label=label, linewidth=1.6)

    axes[0].set_title("Stance slot 1 ground-reaction force")
    axes[1].set_title("Stance slot 2 ground-reaction force")
    for axis in axes:
        axis.set_xlabel("Time [s]")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
    _add_phase_breaks(axes, phase_breaks)
    axes[0].set_ylabel("Force [N]")

    figure.suptitle(title, fontsize=13)
    figure.tight_layout(rect=[0, 0.02, 1, 0.94])
    return figure


def _plot_orientation_error(
    time_values: np.ndarray,
    orientation_error: np.ndarray,
    orientation_error_norm: np.ndarray,
    phase_breaks: Sequence[float],
    title: str,
) -> Any:
    """Plot SO(3) logarithm orientation-error components and their norm."""
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7))
    labels = ["eRx", "eRy", "eRz"]
    for index, label in enumerate(labels):
        axes[0].plot(
            time_values,
            orientation_error[:, index],
            label=label,
            linewidth=1.8,
        )
    axes[0].set_title("SO(3) Logarithm Orientation Error")
    axes[0].set_ylabel("Error [rad]")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        time_values,
        orientation_error_norm,
        label="||eR||",
        linewidth=1.8,
    )
    axes[1].set_title("Orientation-Error Norm")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Error norm [rad]")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    _add_phase_breaks(axes, phase_breaks)
    figure.suptitle(title, fontsize=14)
    figure.tight_layout(rect=[0, 0.02, 1, 0.96])
    return figure


def _plot_vector_signal(
    time_values: np.ndarray,
    data: np.ndarray,
    labels: Sequence[str],
    phase_breaks: Sequence[float],
    title: str,
    ylabel: str,
) -> Any:
    """Plot the three axes of a physical vector signal."""
    figure, axis = plt.subplots(figsize=(12, 5))
    for index, label in enumerate(labels):
        axis.plot(time_values, data[:, index], label=label, linewidth=1.8)
    for time_break in phase_breaks:
        axis.axvline(time_break, color="0.75", linestyle="--", linewidth=1.0)
    axis.set_title(title)
    axis.set_xlabel("Time [s]")
    axis.set_ylabel(ylabel)
    axis.legend(loc="best")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    return figure


def plot_trot_results(
    results: Mapping[str, Any],
    *,
    save_dir: str | os.PathLike[str] | None = None,
    show: bool = True,
    dpi: int = 200,
) -> list[str]:
    """Plot one in-memory trot result and optionally save every figure."""
    if dpi <= 0:
        raise ValueError("dpi must be positive.")
    if results.get("solver_success") is False:
        raise ValueError("Cannot plot a failed optimization result.")

    q = np.asarray(results["q"], dtype=float)
    v = np.asarray(results["v"], dtype=float)
    tau = np.asarray(results.get("tau", results.get("torque")), dtype=float)
    contact_forces = results.get("contact_force_trajectories", {})
    f1 = np.asarray(results.get("f1", contact_forces.get("stance_slot_1")), dtype=float)
    f2 = np.asarray(results.get("f2", contact_forces.get("stance_slot_2")), dtype=float)
    dt = float(results["dt_fixed"] if "dt_fixed" in results else results["dt"])
    n_step = int(results["N_step"])

    n_samples = q.shape[0]
    expected_shapes = {
        "q": (n_samples, 19),
        "v": (n_samples, 18),
        "tau": (n_samples, 12),
        "f1": (n_samples, 3),
        "f2": (n_samples, 3),
    }
    arrays = {"q": q, "v": v, "tau": tau, "f1": f1, "f2": f2}
    for name, expected_shape in expected_shapes.items():
        if arrays[name].shape != expected_shape:
            raise ValueError(
                f"{name} has shape {arrays[name].shape}; expected {expected_shape}."
            )

    time_values = np.arange(n_samples, dtype=float) * dt
    phase_breaks = [
        index * n_step * dt
        for index in range(1, int(np.ceil(n_samples / n_step)))
        if index * n_step < n_samples
    ]
    parameters = results.get("parameters", {})
    joint_names = parameters.get(
        "joint_names",
        [f"joint_{index + 1}" for index in range(12)],
    )
    context = _experiment_context(results)
    title_suffix = f" ({context})" if context else ""

    orientation_error, orientation_error_norm = compute_orientation_errors(q)
    world_linear_velocity = compute_world_base_linear_velocity(q, v)

    figures: list[tuple[str, Any]] = []
    saved_paths: list[str] = []
    try:
        joint_angle_figure = _plot_grid(
            time_values,
            q[:, 7:],
            joint_names,
            title=f"Joint-Angle Trajectories{title_suffix}",
            ylabel="Angle [rad]",
            phase_breaks=phase_breaks,
            ncols=4,
        )
        figures.append(("joint_angles.png", joint_angle_figure))

        floating_base_figure = _plot_floating_base(
            time_values,
            q[:, :7],
            phase_breaks,
            f"Floating-Base Trajectory{title_suffix}",
        )
        figures.append(("floating_base_trajectory.png", floating_base_figure))

        velocity_figure = _plot_base_and_joint_velocities(
            time_values,
            v,
            phase_breaks,
            f"Velocity Trajectories{title_suffix}",
            joint_names,
        )
        figures.append(("base_and_joint_velocities.png", velocity_figure))

        joint_torque_figure = _plot_grid(
            time_values,
            tau,
            joint_names,
            title=f"Joint-Torque Trajectories{title_suffix}",
            ylabel="Torque [N m]",
            phase_breaks=phase_breaks,
            ncols=4,
        )
        figures.append(("joint_torques.png", joint_torque_figure))

        stance_force_figure = _plot_stance_forces(
            time_values,
            f1,
            f2,
            phase_breaks,
            "Explicit Stance-Force Decision Variables"
            f"{title_suffix} (physical feet alternate by phase)",
        )
        figures.append(("stance_contact_forces.png", stance_force_figure))

        orientation_figure = _plot_orientation_error(
            time_values,
            orientation_error,
            orientation_error_norm,
            phase_breaks,
            f"Floating-Base Upright Orientation Error{title_suffix}",
        )
        figures.append(("base_orientation_error.png", orientation_figure))

        world_velocity_figure = _plot_vector_signal(
            time_values,
            world_linear_velocity,
            ["vx world", "vy world", "vz world"],
            phase_breaks,
            f"Floating-Base World-Frame Linear Velocity{title_suffix}",
            "Linear velocity [m/s]",
        )
        figures.append(
            ("base_world_linear_velocity.png", world_velocity_figure)
        )

        angular_velocity_figure = _plot_vector_signal(
            time_values,
            v[:, 3:6],
            ["wx local", "wy local", "wz local"],
            phase_breaks,
            f"Floating-Base Body-Local Angular Velocity{title_suffix}",
            "Angular velocity [rad/s]",
        )
        figures.append(("base_angular_velocity.png", angular_velocity_figure))

        generated_filenames = tuple(filename for filename, _ in figures)
        if generated_filenames != EXPECTED_TRAJECTORY_PLOT_FILENAMES:
            raise RuntimeError("The trajectory plot manifest is incomplete.")

        if save_dir is not None:
            output_directory = Path(save_dir)
            output_directory.mkdir(parents=True, exist_ok=True)
            for filename, figure in figures:
                output_path = output_directory / filename
                figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
                saved_paths.append(str(output_path))

        if show:
            plt.show()
    finally:
        for _, figure in figures:
            plt.close(figure)
        plt.close("all")

    return saved_paths


def plot_quadruped_trot_trajectories(
    json_path: str | os.PathLike[str] = "logs/quadruped_trot_fatrop_finite_cycle.json",
    *,
    save_dir: str | os.PathLike[str] | None = None,
    show: bool = True,
    dpi: int = 200,
) -> list[str]:
    """Load one OCP result and plot all existing and study-specific signals."""
    results = _load_results(json_path)
    return plot_trot_results(results, save_dir=save_dir, show=show, dpi=dpi)


def _parse_args() -> argparse.Namespace:
    """Parse plotting command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot quadruped trotting OCP trajectories"
    )
    parser.add_argument(
        "--json-path",
        type=str,
        default="logs/quadruped_trot_fatrop_finite_cycle.json",
        help="Path to the JSON results file.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory in which every figure is saved.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Suppress interactive display for batch runs.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Saved figure resolution in dots per inch.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    plot_quadruped_trot_trajectories(
        args.json_path,
        save_dir=args.save_dir,
        show=not args.no_show,
        dpi=args.dpi,
    )
