"""
run_a1_flat_walk_commented.py

Fully commented version of the A1 flat-walking script.

This script:
1. Loads the A1 quadruped model.
2. Builds a fixed trot contact schedule.
3. Solves a simplified centroidal/CasADi walking OCP.
4. Reconstructs an approximate full-body trajectory using foot-tip IK.
5. Plays the planned trajectory in MuJoCo.
6. Runs a MuJoCo tracking validation using joint PD feedback.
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

from traj_opt.robot_model_pinocchio import RobotModelPinocchio  # Imports the Pinocchio/MuJoCo robot model wrapper.
from traj_opt.contact_schedule import ContactSchedule  # Imports the fixed gait contact schedule class.
from traj_opt.lipm_reference import LIPMReferenceGenerator  # Imports COM, footstep, and swing-foot reference generator.
from traj_opt.casadi_walk_ocp import QuadrupedCasadiModel, WalkingOCP  # Imports CasADi walking OCP classes.

import mujoco  # Imports MuJoCo Python bindings for simulation/model loading.
A1_CALF_TO_FOOT_LOCAL = {  # Defines local offsets from calf frames to approximate foot tips.
    "FR_calf": np.array([0.0, 0.0, -0.20]),
    "FL_calf": np.array([0.0, 0.0, -0.20]),
    "RR_calf": np.array([0.0, 0.0, -0.20]),
    "RL_calf": np.array([0.0, 0.0, -0.20]),
}

def mujoco_qpos_to_pinocchio_q(q_mj: np.ndarray) -> np.ndarray:  # Defines the mujoco_qpos_to_pinocchio_q function.
    q_pin = q_mj.copy()  # Creates a copy for quaternion convention conversion.

    q_pin[3] = q_mj[4]  # Maps quaternion entries between MuJoCo and Pinocchio conventions.
    q_pin[4] = q_mj[5]
    q_pin[5] = q_mj[6]
    q_pin[6] = q_mj[3]

    return q_pin

def pinocchio_q_to_mujoco_qpos(q_pin: np.ndarray) -> np.ndarray:  # Defines the pinocchio_q_to_mujoco_qpos function.
    q_mj = q_pin.copy()  # Creates a copy for quaternion convention conversion.

    q_mj[3] = q_pin[6]  # Maps quaternion entries between MuJoCo and Pinocchio conventions.
    q_mj[4] = q_pin[3]
    q_mj[5] = q_pin[4]
    q_mj[6] = q_pin[5]

    return q_mj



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


def make_full_body_reference(  # Defines the make_full_body_reference function.
    robot: RobotModelPinocchio,
    centroidal_result,
    swing_reference,
    dt: float,
):
    X_com = centroidal_result.X  # Extracts the optimized centroidal trajectory.

    N = X_com.shape[0]  # Sets the number of trajectory nodes.

    q_ref_pin = np.zeros((N, robot.nq))  # Stores a reference configuration trajectory.

    v_ref = np.zeros((N, robot.nv))  # Stores a reference velocity trajectory.

    q_prev = get_pinocchio_home_q()  # Stores the previous IK solution as the next initial guess.

    for k in range(N):
        q = q_prev.copy()  # Copies/creates the current configuration being optimized.

        q[0] = X_com[k, 0]  # Sets an entry of the robot configuration.
        q[1] = X_com[k, 1]
        q[2] = 0.30

        q[3] = 0.0  # Sets an entry of the robot configuration.
        q[4] = 0.0
        q[5] = 0.0
        q[6] = 1.0

        for _ in range(30):
            J_list = []  # Initializes the stacked Jacobian list.
            e_list = []  # Initializes the stacked foot-error list.

            for foot in FOOT_FRAME_NAMES:
                p_current = foot_tip_position(  # Computes the current foot-tip position.
                    robot,
                    q,
                    foot,
                )

                p_desired = swing_reference.foot_positions[foot][k]  # Gets the desired foot-tip position.

                error = p_desired - p_current  # Computes the foot-position tracking error.

                J = numerical_foot_tip_jacobian(  # Computes the 3×nv translational Jacobian of the current foot tip.
                                 # The Jacobian maps generalized velocities to foot-tip linear velocity:
                                 #     ṗ = J(q) · v
                                 # It tells us how moving each robot DOF changes the foot position.
                    robot,       # Robot model used to compute kinematics and Jacobians.
                    q,           # Current robot configuration at this IK iteration.
                    foot,        # Foot whose Jacobian is being computed.
                )

                J_list.append(J[:, 6:]) # Keeps only the actuated-joint columns of the Jacobian.
                                        # Columns 0:6 correspond to floating-base motion.
                                        # Columns 6:nv correspond to the 12 leg joints.
                                        # Since the body pose is already prescribed from the COM reference, only joint motions are used to solve the foot-placement IK.

                e_list.append(error)

            J_all = np.vstack(J_list)   # Stacks all individual foot Jacobians into one large Jacobian.
                                        # Example:
                                        #     FR Jacobian : 3×12
                                        #     FL Jacobian : 3×12
                                        #     RR Jacobian : 3×12
                                        #     RL Jacobian : 3×12
                                        # becomes:
                                        #     12×12
                                        # allowing all feet to be solved simultaneously.

            e_all = np.concatenate(e_list)  # Stacks all foot-position errors into one vector.

            dq_joint = np.linalg.lstsq(  # Computes a least-squares IK joint update: J_all · dq ≈ e_all
                J_all,
                0.5 * e_all, # Desired correction. Multiplying by 0.5 reduces the step size.
                rcond=None, # Uses NumPy default singular-value threshold.
            )[0] # Extracts the optimal solution dq from the lstsq output tuple

            dq_joint = np.clip(  # Limits every joint update. Prevents unrealistically large IK steps
                dq_joint,
                -0.03, # Minimum allowed update per joint.
                0.03, # Maximum allowed update per joint.
            )

            q[7:] += dq_joint  # Applies the joint update so that only leg joints are modified. q[7:] -> actuated joint positions

            q = robot.clip_configuration(q)  # Enforces configuration limits. Keeps all joints inside their allowable ranges.

            q[3:7] = q[3:7] / np.linalg.norm(q[3:7])  # Renormalizes the base quaternion. A valid quaternion must always have unit length.  ||qquat|| = 1

            if np.linalg.norm(e_all) < 1e-3:  # Checks whether the overall foot-placement error is sufficiently small.
                break #  Stops the iterative IK solve early

        q_ref_pin[k] = q  # Stores the converged Pinocchio configuration for OCP node k.

        q_prev = q.copy()  # Uses the current IK solution as the initial guess  for the next time step.

    q_ref_mj = np.zeros_like(q_ref_pin)  # Allocates a MuJoCo-format configuration trajectory.

    for k in range(N):
        q_ref_mj[k] = pinocchio_q_to_mujoco_qpos(   # Converts Pinocchio configuration ordering into MuJoCo qpos ordering
            q_ref_pin[k] # Pinocchio configuration at node k.
        )

    for k in range(N - 1): # Computes reference velocities using finite differences.
        v_ref[k, 0:3] = (  
            q_ref_mj[k + 1, 0:3] - q_ref_mj[k, 0:3] # Next base position - Current base position
        ) / dt

        v_ref[k, 6:] = (  
            q_ref_mj[k + 1, 7:] - q_ref_mj[k, 7:] # Next joint positions - Current joint positions
        ) / dt # Index 6 is skipped because MuJoCo's generalized velocity representation differs from qpos.

    v_ref[-1] = v_ref[-2]  # Copies the previous velocity into the final node. A finite difference cannot be computed at the last node because there is no subsequent sample.

    return q_ref_mj, v_ref  # Returns full body configuration and velocity trajectories in MuJoCo format.


def playback_in_mujoco(
    robot: RobotModelPinocchio,
    q_ref: np.ndarray,
    v_ref: np.ndarray,
    dt: float,
) -> None:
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

    input("Playback complete. Press Enter to continue to rollout...")  # Pauses execution so the user can inspect the viewer.

'''
def rollout_with_pd_tracking(
    robot: RobotModelPinocchio,
    q_ref: np.ndarray,
    v_ref: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:

    if robot.mujoco_initialized:
        try:
            robot.close_mujoco_viewer()
        except Exception:
            pass

    robot.init_mujoco(
        model_path=MUJOCO_SCENE_PATH,
        render_mode="viewer",
    )

    robot.assert_mujoco_pinocchio_dimensions()

    robot.mujoco_set_state(
        q_ref[0],
        v_ref[0],
    )

    robot.mujoco_forward()

    mj_dt = float(robot.mujoco_model.opt.timestep)

    n_substeps = max(
        1,
        int(round(dt / mj_dt)),
    )

    kp = 90.0

    kd = 4.0

    torque_limit = 33.5

    N = q_ref.shape[0]

    q_sim = []

    v_sim = []

    for k in range(N - 1):

        q_now, v_now = robot.mujoco_get_state()

        q_joint_now = q_now[7:]

        v_joint_now = v_now[6:]

        q_joint_ref = q_ref[k + 1, 7:]

        v_joint_ref = v_ref[k + 1, 6:]

        tau = (
            kp * (q_joint_ref - q_joint_now)
            + kd * (v_joint_ref - v_joint_now)
        )

        tau = np.clip(
            tau,
            -torque_limit,
            torque_limit,
        )

        for _ in range(n_substeps):

            robot.mujoco_step(
                u=tau,
                n_steps=1,
            )

            if robot.mujoco_viewer is not None:
                robot.mujoco_viewer.sync()

        q_next, v_next = robot.mujoco_get_state()

        q_sim.append(q_next)

        v_sim.append(v_next)

    q_sim = np.asarray(q_sim)

    v_sim = np.asarray(v_sim)

    print("Rollout q_sim shape:", q_sim.shape)

    print("Rollout v_sim shape:", v_sim.shape)

    return q_sim, v_sim


def mujoco_validate_with_tracking(
    robot,
    q_ref,
    v_ref,
    dt,
):
    ...
    return {
        "q_sim": q_sim,
        "v_sim": v_sim,
        "base_position_error_rms": ...,
        "joint_position_error_rms": ...,
        "final_base_error": ...,
        "fell": ...,
    }
'''

def get_mujoco_home_qpos() -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(  # Loads the MuJoCo model from the MJCF scene file. 
        str(MUJOCO_SCENE_PATH) # This provides access to nq, nv, actuators, keyframes, bodies, joints, contacts, etc.
    )

    if model.nkey > 0:  # Checks whether the MJCF contains at least one keyframe. Keyframes are predefined robot poses stored in the model.
        return model.key_qpos[0].copy() # Many locomotion MJCFs define a "home" or "standing" pose as the first keyframe.
                                        # qpos contains the full MuJoCo generalized configuration vector for the robot.

    q = np.zeros(model.nq)  # Allocates a default configuration vector.
    q[2] = 0.30  # Sets base height above the ground. This prevents the robot from starting inside the floor.
    q[3] = 1.0 # Creates an identity quaternion.
    return q # Returns the MuJoCo home configuration.

def get_pinocchio_home_q() -> np.ndarray:   # Generates a home configuration expressed in Pinocchio coordinates.
    q_mj = get_mujoco_home_qpos()  # Obtains the MuJoCo-format home configuration.

    return mujoco_qpos_to_pinocchio_q(q_mj) # Converts MuJoCo ordering into Pinocchio ordering.
    # MuJoCo and Pinocchio store floating-base quaternions differently.

def foot_tip_position(  # Defines the foot_tip_position function.
    robot: RobotModelPinocchio,
    q: np.ndarray,
    foot_name: str,
) -> np.ndarray:
    pose = robot.frame_pose(  # Computes the world pose of the specified frame. represented as an SE(3) transform.
        q,
        foot_name,
    )

    offset = A1_CALF_TO_FOOT_LOCAL[foot_name]  # Retrieves the fixed geometric offset

    return pose.translation + pose.rotation @ offset # Transforms the local foot-tip offset into world coordinates.


def numerical_foot_tip_jacobian(  # Defines the numerical_foot_tip_jacobian function.
    robot: RobotModelPinocchio,
    q: np.ndarray,
    foot_name: str,
    eps: float = 1e-6,
) -> np.ndarray:
    J = np.zeros((3, robot.nv))  # Allocates the foot-tip translational Jacobian.
                                 # Dimensions: 3 × nv

    p0 = foot_tip_position(  # Computes the nominal foot-tip position.
        robot,
        q,
        foot_name,
    )

    for j in range(6, robot.nv):# Iterates over actuated coordinates only.
                                # The base pose is already prescribed by the centroidal planner, so only joint effects are considered here.
        q_perturbed = q.copy()  # Copies the configuration for finite-difference perturbation.
                                # We perturb one joint at a time while keeping all others fixed.
        q_perturbed[7 + (j - 6)] += eps # Perturbs a single joint coordinate.

        p1 = foot_tip_position(  # Computes the perturbed foot-tip position.
            robot,
            q_perturbed,
            foot_name,
        )

        J[:, j] = (p1 - p0) / eps  # Stores one finite-difference Jacobian column. This becomes column j of the Jacobian.
                                   # "How much does the foot move if this joint moves slightly?"
    return J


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