"""
run_a1_flat_walk_commented.py

Fully commented version of the A1 flat-walking script.

This script:
1. Loads the A1 quadruped model.
2. Builds a fixed trot contact schedule.
3. Solves a simplified centroidal/CasADi walking OCP.
4. Reconstructs an approximate full-body trajectory using foot-tip IK.
5. Plays the planned trajectory in MuJoCo.
"""

from __future__ import annotations  # Enables forward-compatible type hints.

import time  # Imports time utilities for pacing/viewer timing.
import numpy as np  # Imports NumPy for arrays, vectors, and numerical operations.

from robots.quadruped.config import (  # Imports quadruped model and configuration constants.
    MODEL_PATH,  # Imports this configuration value from robots.quadruped.config.
    MUJOCO_SCENE_PATH,
    MESH_DIRS,
    FOOT_FRAME_NAMES,
    BASE_VELOCITY_DOFS,
)

from traj_opt.pinocchio_kin_dyn import RobotModelPinocchio  # Imports the Pinocchio/MuJoCo robot model wrapper.
from traj_opt.contact_schedule import ContactSchedule  # Imports the fixed gait contact schedule class.
from traj_opt.lipm_reference import LIPMReferenceGenerator  # Imports COM, footstep, and swing-foot reference generator.
from traj_opt.casadi_walk_ocp import QuadrupedCasadiModel, WalkingOCP  # Imports CasADi walking OCP classes.

def build_robot() -> RobotModelPinocchio:  # Defines the build_robot function.
    robot = RobotModelPinocchio(  # Creates or stores the robot model object.
        model_path=MODEL_PATH,
        mesh_dirs=MESH_DIRS,
        base_velocity_dofs=BASE_VELOCITY_DOFS,
        torque_limit=33.5,  # Sets the actuator torque saturation limit.
    )

    robot.register_contact_frames(
        FOOT_FRAME_NAMES
    )

    return robot


def solve_centroidal_walk(  # Defines the solve_centroidal_walk function.
    robot: RobotModelPinocchio,
):
    N = 80  # Sets the number of trajectory nodes.

    dt = 0.02  # Sets the trajectory timestep.

    schedule = ContactSchedule(  # Creates the fixed trot contact schedule.
        foot_names=FOOT_FRAME_NAMES,
        nodes_per_phase=20,
    )

    q0 = get_pinocchio_home_q()  # Gets the initial robot configuration in Pinocchio convention.

    initial_com = robot.center_of_mass_position(  # Computes the initial center of mass.
        q0
    )

    initial_feet = {  # Builds the initial foot-tip position dictionary.
    foot: foot_tip_position(robot, q0, foot).copy()
    for foot in FOOT_FRAME_NAMES
    }

    for foot in FOOT_FRAME_NAMES:
        initial_feet[foot][2] = 0.0

    generator = LIPMReferenceGenerator(  # Creates the LIPM/reference trajectory generator.
        contact_schedule=schedule,
        foot_names=FOOT_FRAME_NAMES,
        dt=dt,  # Sets the trajectory timestep.
        horizon_nodes=N,
    )

    com_reference = generator.generate_com_reference(  # Sets the COM reference trajectory.
        initial_com_position=np.array(
            [
                initial_com[0],
                initial_com[1],
                0.30,
            ]
        ),
        desired_forward_velocity=0.15,
        com_height=0.30,
    )

    footstep_reference = generator.generate_footstep_reference(  # Generates the desired footstep reference trajectory.
        initial_foot_positions=initial_feet,
        step_length=0.08,
    )

    swing_reference = generator.generate_swing_foot_reference(  # Generates or stores the swing-foot reference trajectory.
        footstep_reference=footstep_reference,  # Generates the desired footstep reference trajectory.
        swing_height=0.05,
    )

    model = QuadrupedCasadiModel(  # Creates or stores the robot/centroidal model.
        foot_names=FOOT_FRAME_NAMES,
        mass=12.0,
        com_height=0.30,
        friction_coefficient=0.6,
    )

    ocp = WalkingOCP(  # Creates the walking optimal-control problem.
        model=model,  # Creates or stores the robot/centroidal model.
        contact_schedule=schedule,
        com_reference=com_reference,  # Generates or stores the COM reference trajectory.
        swing_reference=swing_reference,  # Generates or stores the swing-foot reference trajectory.
        dt=dt,  # Sets the trajectory timestep.
        horizon_nodes=N,
    )

    x0 = np.array(  # Builds the initial centroidal OCP state.
        [
            com_reference.position[0, 0],
            com_reference.position[0, 1],
            com_reference.velocity[0, 0],
            com_reference.velocity[0, 1],
            com_reference.position[0, 0],
            com_reference.position[0, 1],
        ]
    )

    ocp.build(
        x0=x0  # Builds the initial centroidal OCP state.
    )

    result = ocp.solve(  # Stores the solved OCP result.
        ipopt_print_level=0,
        max_iter=500,
    )

    print("CasADi success:", result.success)
    print("CasADi message:", result.message)
    print("CasADi cost:", result.cost)
    print("X shape:", result.X.shape)
    print("U shape:", result.U.shape)
    print("Lambda shape:", result.Lambda.shape)

    return result, schedule, com_reference, swing_reference, dt


def make_full_body_reference(  # Defines the full-body reference reconstruction function.
    robot: RobotModelPinocchio,  # Receives the robot model.
    centroidal_result,  # Receives the solved centroidal OCP result.
    swing_reference,  # Receives swing-foot reference trajectories.
    dt: float,  # Receives trajectory timestep.
):
    q0 = robot.get_pinocchio_home_q()  # Retrieves the nominal/home Pinocchio configuration.

    q_ref_pin = robot.reconstruct_pinocchio_full_body_reference(  # Reconstructs a full-body Pinocchio trajectory from COM and foot references.
        centroidal_state_trajectory=centroidal_result.X,  # Passes optimized centroidal trajectory.
        swing_reference=swing_reference,  # Passes swing-foot references.
        q_initial=q0,  # Uses home configuration as initial IK guess.
        com_height=0.30,  # Prescribes constant base height during reconstruction.
    )

    N = q_ref_pin.shape[0]  # Extracts number of trajectory nodes.

    q_ref_mj = np.zeros_like(q_ref_pin)  # Allocates MuJoCo-format configuration trajectory.

    for k in range(N):  # Iterates through all trajectory nodes.

        q_ref_mj[k] = robot.pinocchio_q_to_mujoco_qpos(  # Converts Pinocchio configuration ordering into MuJoCo qpos ordering.
            q_ref_pin[k]  # Passes Pinocchio configuration at node k.
        )

    v_ref = np.zeros((N, robot.nv))  # Allocates MuJoCo-format velocity trajectory.

    for k in range(N - 1):  # Computes velocities using finite differences.

        v_ref[k, 0:3] = (  # Computes floating-base translational velocity.
            q_ref_mj[k + 1, 0:3]  # Next base position.
            - q_ref_mj[k, 0:3]  # Current base position.
        ) / dt  # Divides by timestep.

        v_ref[k, 6:] = (  # Computes actuated joint velocities.
            q_ref_mj[k + 1, 7:]  # Next joint positions.
            - q_ref_mj[k, 7:]  # Current joint positions.
        ) / dt  # Divides by timestep.

        # MuJoCo qpos:
        # [x y z qw qx qy qz joint1 ... joint12]
        #
        # MuJoCo qvel:
        # [vx vy vz wx wy wz joint_velocities]
        #
        # Therefore:
        # qpos[3:7] (quaternion)
        # does not directly finite-difference into qvel[3:6]
        #
        # For now we only finite-difference:
        # - base translation
        # - actuated joints
        #
        # Base angular velocity is left at zero.

    v_ref[-1] = v_ref[-2]  # Copies previous velocity into final node since no forward difference exists there.

    return (  # Returns reconstructed trajectories.
        q_ref_mj,  # Returns MuJoCo-format configuration trajectory.
        v_ref,  # Returns MuJoCo-format velocity trajectory.
    )



def main() -> None:
    robot = build_robot()

    robot.print_summary()

    result, schedule, com_reference, swing_reference, dt = solve_centroidal_walk(
        robot
    )

    if not result.success:
        raise RuntimeError(
            "CasADi walking OCP failed."
        )

    q_ref, v_ref = make_full_body_reference(
        robot=robot,
        centroidal_result=result,
        swing_reference=swing_reference,
        dt=dt,
    )

    print("q_ref shape:", q_ref.shape)
    print("v_ref shape:", v_ref.shape)

    robot.init_mujoco(
        model_path=MUJOCO_SCENE_PATH,
        render_mode="viewer",
    )

    robot.assert_mujoco_pinocchio_dimensions()

    robot.mujoco_play_trajectory(
        q_traj=q_ref,
        v_traj=v_ref,
        dt=dt,
        realtime=True,
    )

    input("Playback complete. Press Enter to close viewer...")

    try:
        robot.close_mujoco_viewer()
    except Exception:
        pass


if __name__ == "__main__":
    main()