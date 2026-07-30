#!/usr/bin/env python3
"""
Standalone visualization script for quadruped trotting OCP results.

Usage:
    python visualize_quadruped_trot.py [--json-path PATH] [--speed FACTOR]

Example:
    python visualize_quadruped_trot.py --speed 0.5
"""

import json
import numpy as np
import example_robot_data as erd
import os
import argparse
import time


def visualize_quadruped_trot(json_path="logs/quadruped_trot_fatrop_finite_cycle.json",
                               speed_factor=1.0):
    """
    Visualize the quadruped trotting trajectory using MeshcatVisualizer.

    Parameters:
    -----------
    json_path : str
        Path to the JSON file containing the optimized trajectory.
    speed_factor : float
        Playback speed factor (e.g., 10.0 plays 10x faster than real-time).
    """
    try:
        from pinocchio.visualize import MeshcatVisualizer
    except ImportError:
        print("✗ MeshcatVisualizer not available.")
        print("  Install with: pip install meshcat")
        return

    if not os.path.exists(json_path):
        print(f"✗ Results file not found: {json_path}")
        print(f"  Please run: python quadruped_trot_ocp.py")
        return

    with open(json_path) as f:
        results = json.load(f)

    print("\n" + "=" * 80)
    print("VISUALIZING QUADRUPED TROTTING TRAJECTORY")
    print(f"Formulation: {results.get('formulation', 'unknown')}")
    print("=" * 80)

    print("✓ Loading Go2 robot model...")
    robot = erd.load('go2')

    print("✓ Initializing MeshcatVisualizer...")
    robot.setVisualizer(MeshcatVisualizer())
    robot.initViewer(open=True)
    robot.loadViewerModel()

    print("✓ Viewer initialized. Access it at: http://127.0.0.1:7000")

    q_home = np.array(robot.q0)
    print("✓ Displaying initial (nominal standing) configuration")
    robot.display(q_home)
    print("  Waiting 2 seconds before starting playback...")

    q_trajectory = [np.array(q) for q in results["q"]]
    dt = results["dt"]
    all_times = [i * dt for i in range(len(q_trajectory))]

    print(f"\n{'='*80}")
    print(f"  Total steps: {len(q_trajectory)}")
    print(f"  Total duration: {all_times[-1]:.3f} seconds (real-time)")
    print(f"  Playback speed: {speed_factor}x")
    print(f"  Display duration: {all_times[-1]/speed_factor:.3f} seconds")
    print(f"{'='*80}\n")

    print("► PLAYBACK STARTED")
    print("  (Press Ctrl+C to stop)\n")
    time.sleep(2)

    try:
        for i in range(1, len(q_trajectory)):
            robot.display(q_trajectory[i])

            dt_playback = (all_times[i] - all_times[i - 1]) / speed_factor
            time.sleep(dt_playback)

            progress = i / len(q_trajectory)
            steps_done = int(20 * progress)
            print(f"\r  Progress: [{'='*steps_done}{' '*(20-steps_done)}] {progress*100:.1f}%", end='')

        print("\n\n✓ Playback complete!")

    except KeyboardInterrupt:
        print("\n\n✓ Playback stopped by user")
    except Exception as e:
        print(f"\n✗ Playback error: {e}")

    print(f"  Viewer available at: http://127.0.0.1:7000\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize quadruped trotting trajectory from OCP results"
    )
    parser.add_argument(
        "--json-path",
        type=str,
        default="logs/quadruped_trot_fatrop_finite_cycle.json",
        help="Path to the JSON results file (default: logs/quadruped_trot_fatrop_finite_cycle.json)"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1,
        help="Playback speed factor (default: 1x real-time)"
    )

    args = parser.parse_args()

    visualize_quadruped_trot(json_path=args.json_path, speed_factor=args.speed)
