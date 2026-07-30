#!/usr/bin/env python3
"""
Standalone visualization script for quadruped jumping OCP results.

This script loads the optimized trajectory from the JSON file and plays it back
using Pinocchio's MeshcatVisualizer, similar to the Upkie visualization example.

Usage:
    python visualize_quadruped_jumping.py [--json-path PATH] [--speed FACTOR]
    
Example:
    python visualize_quadruped_jumping.py --speed 5.0
"""

import json
import numpy as np
import example_robot_data as erd
import os
import argparse
import time


def visualize_quadruped_jumping(json_path="logs/quadruped_jumping_pinocchio.json", 
                                  speed_factor=1.0):
    """
    Visualize the quadruped jumping trajectory using MeshcatVisualizer.
    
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
    
    # Load results from JSON
    if not os.path.exists(json_path):
        print(f"✗ Results file not found: {json_path}")
        print(f"  Please run: python quadruped_jumping_ocp.py")
        return
    
    with open(json_path) as f:
        results = json.load(f)
    
    print("\n" + "="*80)
    print("VISUALIZING QUADRUPED JUMPING TRAJECTORY")
    print("="*80)
    
    # Load robot
    print("✓ Loading Go2 robot model...")
    robot = erd.load('go2')
    model = robot.model
    
    # Setup visualizer using robot wrapper (matches Upkie pattern)
    print("✓ Initializing MeshcatVisualizer...")
    robot.setVisualizer(MeshcatVisualizer())
    robot.initViewer(open=True)
    robot.loadViewerModel()
    viz = robot.viz
    
    print("✓ Viewer initialized. Access it at: http://127.0.0.1:7000")
    
    # Load the home configuration
    joint_states_home = np.array(results["initial_conditions"]["joint_states_home"])
    base_state_home = np.array(results["initial_conditions"]["init_base_state"])
    
    # Build home configuration (base + joints)
    # Stored as: [qw, qx, qy, qz, x, y, z]  (see init_base_state in OCP)
    # Pinocchio expects: [x, y, z, qx, qy, qz, qw, joint1, ...]
    base_pos = base_state_home[4:7]          # [x, y, z]
    base_quat_xyzw = np.array([              # [qx, qy, qz, qw]
        base_state_home[1],
        base_state_home[2],
        base_state_home[3],
        base_state_home[0],
    ])
    
    q_home = np.concatenate([base_pos, base_quat_xyzw, joint_states_home])
    
    # Display initial configuration
    print("✓ Displaying initial home configuration")
    robot.display(q_home)
    print("  Waiting 2 seconds before starting playback...")
    
    # Compile all trajectories from phases
    all_q_trajectory = []
    all_times = []
    current_time = 0
    
    phase_names = ["phase1", "phase2", "phase3"]
    phase_descriptions = ["Push-off (constrained)", "Flight (free)", "Landing (free)"]
    
    for phase_name, description in zip(phase_names, phase_descriptions):
        phase_data = results[phase_name]
        q_phase = phase_data["q"]
        dt = phase_data["dt"]
        
        print(f"✓ Loaded {description}: {len(q_phase)} steps, {len(q_phase)*dt:.3f}s")
        
        for i, q_joint in enumerate(q_phase):
            # q_joint from JSON is already the full 19D config (base + joints)
            all_q_trajectory.append(np.array(q_joint))
            all_times.append(current_time)
            current_time += dt
    
    print(f"\n{'='*80}")
    print(f"  Total steps: {len(all_q_trajectory)}")
    print(f"  Total duration: {current_time:.3f} seconds (real-time)")
    print(f"  Playback speed: {speed_factor}x")
    print(f"  Display duration: {current_time/speed_factor:.3f} seconds")
    print(f"{'='*80}\n")
    
    # Playback trajectory
    print("► PLAYBACK STARTED")
    print("  (Press Ctrl+C to stop)\n")
    time.sleep(2)  # Give user time to see home config
    
    try:
        for i in range(1, len(all_q_trajectory)):
            robot.display(all_q_trajectory[i])
            
            # Sleep for the appropriate time step scaled by speed_factor
            dt_playback = (all_times[i] - all_times[i-1]) / speed_factor
            time.sleep(dt_playback)
            
            # Progress indicator
            progress = i / len(all_q_trajectory)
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
        description="Visualize quadruped jumping trajectory from OCP results"
    )
    parser.add_argument(
        "--json-path",
        type=str,
        default="logs/quadruped_jumping_pinocchio.json",
        help="Path to the JSON results file (default: logs/quadruped_jumping_pinocchio.json)"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1,
        help="Playback speed factor (default: 1x real-time)"
    )
    
    args = parser.parse_args()
    
    visualize_quadruped_jumping(json_path=args.json_path, speed_factor=args.speed)
