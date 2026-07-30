#!/usr/bin/env python3
"""
Plot the quadruped jumping OCP trajectories saved by quadruped_jumping_ocp.py.

The script reads the JSON results file and produces four figures:
- joint positions
- floating base trajectory
- base and joint velocities
- joint torques

Usage:
    python plot_quadruped_jumping_trajectories.py [--json-path PATH]

Example:
    python plot_quadruped_jumping_trajectories.py --json-path logs/quadruped_jumping_pinocchio.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
import numpy as np


PHASES = ("phase1", "phase2", "phase3")


def _load_results(json_path: str) -> Dict:
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Results file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _collect_phase_series(results: Dict, key: str) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Concatenate phase-wise trajectories into a single time series."""
    series: List[np.ndarray] = []
    times: List[float] = []
    phase_breaks: List[float] = []

    t = 0.0
    for phase_name in PHASES:
        phase = results[phase_name]
        phase_data = np.asarray(phase[key], dtype=float)
        dt = float(phase["dt"])

        for row in phase_data:
            series.append(row)
            times.append(t)
            t += dt

        phase_breaks.append(t)

    return np.asarray(times), np.asarray(series), phase_breaks[:-1]


def _plot_grid(
    time: np.ndarray,
    data: np.ndarray,
    labels: Sequence[str],
    title: str,
    ylabel: str,
    phase_breaks: Sequence[float],
    ncols: int = 4,
) -> None:
    """Plot one signal component per subplot in a compact grid."""
    n_signals = data.shape[1]
    nrows = int(np.ceil(n_signals / ncols))

    fig, axes = plt.subplots(nrows, ncols, sharex=True, figsize=(4.2 * ncols, 2.6 * nrows))
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    for idx in range(nrows * ncols):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        if idx >= n_signals:
            ax.axis("off")
            continue

        ax.plot(time, data[:, idx], linewidth=1.8)
        for t_break in phase_breaks:
            ax.axvline(t_break, color="0.75", linestyle="--", linewidth=1.0)
        ax.set_title(labels[idx])
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Time [s]")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])


def _plot_floating_base(time: np.ndarray, q: np.ndarray, phase_breaks: Sequence[float]) -> None:
    """Plot floating base position and quaternion components."""
    position_labels = ["x [m]", "y [m]", "z [m]"]
    quaternion_labels = ["qx", "qy", "qz", "qw"]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7))

    for i in range(3):
        axes[0].plot(time, q[:, i], label=position_labels[i], linewidth=1.8)
    axes[0].set_title("Floating Base Position")
    axes[0].set_ylabel("Position [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for i in range(4):
        axes[1].plot(time, q[:, 3 + i], label=quaternion_labels[i], linewidth=1.8)
    axes[1].set_title("Floating Base Orientation")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Quaternion")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    for ax in axes:
        for t_break in phase_breaks:
            ax.axvline(t_break, color="0.75", linestyle="--", linewidth=1.0)

    fig.suptitle("Floating Base Trajectory", fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])


def _plot_base_and_joint_velocities(time: np.ndarray, v: np.ndarray, phase_breaks: Sequence[float]) -> None:
    """Plot floating base and joint velocity components."""
    base_vel_labels = ["wx", "wy", "wz", "vx", "vy", "vz"]
    joint_vel_labels = [f"qd{i + 1}" for i in range(v.shape[1] - 6)]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 8))

    for i, label in enumerate(base_vel_labels):
        axes[0].plot(time, v[:, i], label=label, linewidth=1.8)
    axes[0].set_title("Floating Base Velocities")
    axes[0].set_ylabel("Velocity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", ncol=3)

    for i, label in enumerate(joint_vel_labels):
        axes[1].plot(time, v[:, 6 + i], label=label, linewidth=1.4)
    axes[1].set_title("Joint Velocities")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Joint velocity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=4, fontsize=9)

    for ax in axes:
        for t_break in phase_breaks:
            ax.axvline(t_break, color="0.75", linestyle="--", linewidth=1.0)

    fig.suptitle("Velocity Trajectories", fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])


def plot_quadruped_jumping_trajectories(json_path: str = "logs/quadruped_jumping_pinocchio.json") -> None:
    """Load the OCP results and plot the requested trajectories."""
    results = _load_results(json_path)

    q_time, q_traj, phase_breaks = _collect_phase_series(results, "q")
    v_time, v_traj, _ = _collect_phase_series(results, "v")
    u_time, u_traj, _ = _collect_phase_series(results, "u")

    if not (np.allclose(q_time, v_time) and np.allclose(q_time, u_time)):
        raise ValueError("Time grids from q, v, and u do not match.")

    joint_position_labels = [f"q{i + 1}" for i in range(12)]
    joint_torque_labels = [f"tau{i + 1}" for i in range(12)]

    _plot_grid(
        q_time,
        q_traj[:, 7:],
        joint_position_labels,
        title="Joint Position Trajectories",
        ylabel="Position [rad]",
        phase_breaks=phase_breaks,
        ncols=4,
    )

    _plot_floating_base(q_time, q_traj[:, :7], phase_breaks)

    _plot_base_and_joint_velocities(v_time, v_traj, phase_breaks)

    _plot_grid(
        u_time,
        u_traj,
        joint_torque_labels,
        title="Joint Torque Trajectories",
        ylabel="Torque [Nm]",
        phase_breaks=phase_breaks,
        ncols=4,
    )

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot quadruped jumping OCP trajectories")
    parser.add_argument(
        "--json-path",
        type=str,
        default="logs/quadruped_jumping_pinocchio.json",
        help="Path to the JSON results file",
    )
    args = parser.parse_args()

    plot_quadruped_jumping_trajectories(args.json_path)
