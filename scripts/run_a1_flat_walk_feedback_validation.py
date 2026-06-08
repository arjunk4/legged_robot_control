from __future__ import annotations

import time
import numpy as np
import mujoco

from robots.quadruped.config import (
    MODEL_PATH,
    MUJOCO_SCENE_PATH,
    MESH_DIRS,
    FOOT_FRAME_NAMES,
    BASE_VELOCITY_DOFS,
)

from traj_opt.robot_model_pinocchio import RobotModelPinocchio
from traj_opt.contact_schedule import ContactSchedule
from traj_opt.lipm_reference import LIPMReferenceGenerator
from traj_opt.casadi_walk_ocp import QuadrupedCasadiModel, WalkingOCP


A1_CALF_TO_FOOT_LOCAL = {
    "FR_calf": np.array([0.0, 0.0, -0.20]),
    "FL_calf": np.array([0.0, 0.0, -0.20]),
    "RR_calf": np.array([0.0, 0.0, -0.20]),
    "RL_calf": np.array([0.0, 0.0, -0.20]),
}


def mujoco_qpos_to_pinocchio_q(q_mj: np.ndarray) -> np.ndarray:
    q_pin = q_mj.copy()

    q_pin[3] = q_mj[4]
    q_pin[4] = q_mj[5]
    q_pin[5] = q_mj[6]
    q_pin[6] = q_mj[3]

    return q_pin


def pinocchio_q_to_mujoco_qpos(q_pin: np.ndarray) -> np.ndarray:
    q_mj = q_pin.copy()

    q_mj[3] = q_pin[6]
    q_mj[4] = q_pin[3]
    q_mj[5] = q_pin[4]
    q_mj[6] = q_pin[5]

    return q_mj


def get_mujoco_home_qpos() -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(
        str(MUJOCO_SCENE_PATH)
    )

    if model.nkey > 0:
        return model.key_qpos[0].copy()

    q = np.zeros(model.nq)
    q[2] = 0.30
    q[3] = 1.0

    return q


def get_pinocchio_home_q() -> np.ndarray:
    return mujoco_qpos_to_pinocchio_q(
        get_mujoco_home_qpos()
    )


def build_robot() -> RobotModelPinocchio:
    robot = RobotModelPinocchio(
        model_path=MODEL_PATH,
        mesh_dirs=MESH_DIRS,
        base_velocity_dofs=BASE_VELOCITY_DOFS,
        torque_limit=33.5,
    )

    robot.register_contact_frames(
        FOOT_FRAME_NAMES
    )

    return robot


def foot_tip_position(
    robot: RobotModelPinocchio,
    q_pin: np.ndarray,
    foot_name: str,
) -> np.ndarray:
    pose = robot.frame_pose(
        q_pin,
        foot_name,
    )

    offset = A1_CALF_TO_FOOT_LOCAL[foot_name]

    return pose.translation + pose.rotation @ offset


def numerical_foot_tip_jacobian(
    robot: RobotModelPinocchio,
    q_pin: np.ndarray,
    foot_name: str,
    eps: float = 1e-6,
) -> np.ndarray:
    J = np.zeros((3, robot.nv))

    p0 = foot_tip_position(
        robot,
        q_pin,
        foot_name,
    )

    for j in range(6, robot.nv):
        q_perturbed = q_pin.copy()

        q_perturbed[7 + (j - 6)] += eps

        p1 = foot_tip_position(
            robot,
            q_perturbed,
            foot_name,
        )

        J[:, j] = (p1 - p0) / eps

    return J


def solve_centroidal_walk(
    robot: RobotModelPinocchio,
):
    N = 100
    dt = 0.02

    schedule = ContactSchedule(
        foot_names=FOOT_FRAME_NAMES,
        nodes_per_phase=25,
    )

    q0_pin = get_pinocchio_home_q()

    initial_com = robot.center_of_mass_position(
        q0_pin
    )

    initial_feet = {
        foot: foot_tip_position(robot, q0_pin, foot).copy()
        for foot in FOOT_FRAME_NAMES
    }

    for foot in FOOT_FRAME_NAMES:
        initial_feet[foot][2] = 0.0

    generator = LIPMReferenceGenerator(
        contact_schedule=schedule,
        foot_names=FOOT_FRAME_NAMES,
        dt=dt,
        horizon_nodes=N,
    )

    com_reference = generator.generate_com_reference(
        initial_com_position=np.array(
            [
                initial_com[0],
                initial_com[1],
                0.30,
            ]
        ),
        desired_forward_velocity=0.12,
        com_height=0.30,
    )

    footstep_reference = generator.generate_footstep_reference(
        initial_foot_positions=initial_feet,
        step_length=0.06,
    )

    swing_reference = generator.generate_swing_foot_reference(
        footstep_reference=footstep_reference,
        swing_height=0.06,
    )

    model = QuadrupedCasadiModel(
        foot_names=FOOT_FRAME_NAMES,
        mass=12.0,
        com_height=0.30,
        friction_coefficient=0.8,
    )

    ocp = WalkingOCP(
        model=model,
        contact_schedule=schedule,
        com_reference=com_reference,
        swing_reference=swing_reference,
        dt=dt,
        horizon_nodes=N,
    )

    x0 = np.array(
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
        x0=x0
    )

    result = ocp.solve(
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


def make_full_body_reference(
    robot: RobotModelPinocchio,
    centroidal_result,
    swing_reference,
    dt: float,
):
    X_com = centroidal_result.X
    N = X_com.shape[0]

    q_ref_pin = np.zeros((N, robot.nq))
    q_ref_mj = np.zeros((N, robot.nq))
    v_ref = np.zeros((N, robot.nv))

    q_prev = get_pinocchio_home_q()

    for k in range(N):
        q = q_prev.copy()

        q[0] = X_com[k, 0]
        q[1] = X_com[k, 1]
        q[2] = 0.30

        q[3] = 0.0
        q[4] = 0.0
        q[5] = 0.0
        q[6] = 1.0

        for _ in range(40):
            J_list = []
            e_list = []

            for foot in FOOT_FRAME_NAMES:
                p_current = foot_tip_position(
                    robot,
                    q,
                    foot,
                )

                p_desired = swing_reference.foot_positions[foot][k]

                error = p_desired - p_current

                J = numerical_foot_tip_jacobian(
                    robot,
                    q,
                    foot,
                )

                J_list.append(J[:, 6:])
                e_list.append(error)

            J_all = np.vstack(J_list)
            e_all = np.concatenate(e_list)

            dq_joint = np.linalg.lstsq(
                J_all,
                0.45 * e_all,
                rcond=None,
            )[0]

            dq_joint = np.clip(
                dq_joint,
                -0.025,
                0.025,
            )

            q[7:] += dq_joint
            q = robot.clip_configuration(q)
            q[3:7] = q[3:7] / np.linalg.norm(q[3:7])

            if np.linalg.norm(e_all) < 1e-3:
                break

        q_ref_pin[k] = q
        q_ref_mj[k] = pinocchio_q_to_mujoco_qpos(q)

        q_prev = q.copy()

    for k in range(N - 1):
        v_ref[k, 0:3] = (
            q_ref_mj[k + 1, 0:3] - q_ref_mj[k, 0:3]
        ) / dt

        v_ref[k, 6:] = (
            q_ref_mj[k + 1, 7:] - q_ref_mj[k, 7:]
        ) / dt

    v_ref[-1] = v_ref[-2]

    return q_ref_mj, q_ref_pin, v_ref


def compute_feedback_torque(
    robot: RobotModelPinocchio,      # Pinocchio robot model used for kinematics and Jacobians.
    q_mj: np.ndarray,                # Current MuJoCo configuration (qpos).
    v_mj: np.ndarray,                # Current MuJoCo generalized velocity (qvel).
    q_ref_mj: np.ndarray,            # Desired MuJoCo configuration at current reference timestep.
    q_ref_pin: np.ndarray,           # Desired Pinocchio configuration at current reference timestep.
    v_ref: np.ndarray,               # Desired generalized velocity at current reference timestep.
    schedule: ContactSchedule,       # Contact schedule defining stance/swing feet.
    k: int,                          # Current trajectory node index.
) -> np.ndarray:                     # Returns actuator torques.

    q_pin = mujoco_qpos_to_pinocchio_q(q_mj)
                                    # Converts MuJoCo configuration ordering into Pinocchio ordering.

    tau = np.zeros(robot.nu)
                                    # Initializes actuator torque vector.
                                    # One torque value for each actuated joint.

    q_joint = q_mj[7:]
                                    # Extracts current joint positions.
                                    # Ignores floating-base position and quaternion.

    v_joint = v_mj[6:]
                                    # Extracts current joint velocities.
                                    # Ignores floating-base velocities.

    q_joint_ref = q_ref_mj[7:]
                                    # Extracts desired joint positions.

    v_joint_ref = v_ref[6:]
                                    # Extracts desired joint velocities.

    kp_joint = 45.0                 # Joint-space proportional gain.
    kd_joint = 2.5                  # Joint-space derivative gain.

    tau += (
        kp_joint * (q_joint_ref - q_joint)
                                    # Position tracking term.
                                    # Generates torque proportional to joint error.

        + kd_joint * (v_joint_ref - v_joint)
                                    # Velocity tracking term.
                                    # Dampens oscillations and tracks desired velocity.
    )

    mass = 12.0                     # Robot mass estimate.
    g = 9.81                        # Gravitational acceleration.

    kp_base_xy = 120.0              # Base position proportional gain in x-y.
    kd_base_xy = 35.0               # Base velocity derivative gain in x-y.

    kp_base_z = 250.0               # Base height proportional gain.
    kd_base_z = 45.0                # Base vertical velocity gain.

    base_pos_error = q_ref_mj[0:3] - q_mj[0:3]
                                    # Computes base position error:
                                    # [x,y,z].

    base_vel_error = v_ref[0:3] - v_mj[0:3]
                                    # Computes base velocity error:
                                    # [vx,vy,vz].

    desired_force = np.array(
        [
            mass * (
                kp_base_xy * base_pos_error[0]
                + kd_base_xy * base_vel_error[0]
            ),
                                    # Desired COM force in x-direction.

            mass * (
                kp_base_xy * base_pos_error[1]
                + kd_base_xy * base_vel_error[1]
            ),
                                    # Desired COM force in y-direction.

            mass * (
                g
                + kp_base_z * base_pos_error[2]
                + kd_base_z * base_vel_error[2]
            ),
                                    # Desired COM force in z-direction.
                                    # Includes gravity compensation.
        ]
    )

    stance_feet = schedule.get_stance_feet(k)
                                    # Retrieves feet currently supporting the robot.

    swing_feet = schedule.get_swing_feet(k)
                                    # Retrieves feet currently swinging.

    force_per_stance_foot = (
        desired_force
        / max(len(stance_feet), 1)
    )
                                    # Divides desired COM force equally among stance feet.

    for foot in stance_feet:
                                    # Processes each supporting foot.

        J = numerical_foot_tip_jacobian(
            robot,
            q_pin,
            foot,
        )
                                    # Computes foot-tip Jacobian.

        tau += (
            J[:, 6:].T
            @ force_per_stance_foot
        )
                                    # Converts foot force into joint torques:
                                    #
                                    # τ = JᵀF
                                    #
                                    # Uses only actuated columns.

    kp_swing = 80.0                 # Swing-foot position gain.
    kd_swing = 3.0                  # Swing-foot damping gain.
                                    # (Currently unused.)

    for foot in swing_feet:
                                    # Processes each swing foot.

        p_current = foot_tip_position(
            robot,
            q_pin,
            foot,
        )
                                    # Current swing-foot position.

        p_desired = foot_tip_position(
            robot,
            q_ref_pin,
            foot,
        )
                                    # Desired swing-foot position.

        error = p_desired - p_current
                                    # Swing-foot position error.

        swing_force = kp_swing * error
                                    # Desired swing-foot tracking force.

        J = numerical_foot_tip_jacobian(
            robot,
            q_pin,
            foot,
        )
                                    # Foot Jacobian at current configuration.

        tau += (
            J[:, 6:].T
            @ swing_force
        )
                                    # Converts swing-foot force into joint torques:
                                    #
                                    # τ = JᵀF

    tau = np.clip(
        tau,
        -33.5,
        33.5,
    )
                                    # Applies actuator torque limits.

    return tau
                                    # Returns final torque command.


def mujoco_feedback_validation(
    robot: RobotModelPinocchio,      # Robot wrapper containing MuJoCo and Pinocchio models.
    q_ref_mj: np.ndarray,            # Reference MuJoCo position trajectory.
    q_ref_pin: np.ndarray,           # Reference Pinocchio position trajectory.
    v_ref: np.ndarray,               # Reference velocity trajectory.
    schedule: ContactSchedule,       # Contact schedule.
    dt: float,                       # Control timestep.
):

    robot.init_mujoco(
        model_path=MUJOCO_SCENE_PATH,
        render_mode="viewer",
    )
                                    # Loads MuJoCo simulator and opens viewer.

    robot.assert_mujoco_pinocchio_dimensions()
                                    # Verifies nq, nv, nu agree between both models.

    robot.mujoco_set_state(
        q_ref_mj[0],
        v_ref[0],
    )
                                    # Initializes simulator at first reference state.

    robot.mujoco_forward()
                                    # Performs forward kinematics/dynamics update.

    mj_dt = float(
        robot.mujoco_model.opt.timestep
    )
                                    # Retrieves MuJoCo internal integration timestep.

    n_substeps = max(
        1,
        int(round(dt / mj_dt)),
    )
                                    # Computes number of MuJoCo steps per control update.

    q_sim = []
                                    # Stores simulated configurations.

    v_sim = []
                                    # Stores simulated velocities.

    N = q_ref_mj.shape[0]
                                    # Number of trajectory nodes.

    for k in range(N - 1):
                                    # Iterates through reference trajectory.

        for _ in range(n_substeps):
                                    # Runs physics substeps within each control interval.

            q_now, v_now = robot.mujoco_get_state()
                                    # Reads current simulator state.

            tau = compute_feedback_torque(
                robot=robot,
                q_mj=q_now,
                v_mj=v_now,
                q_ref_mj=q_ref_mj[k + 1],
                q_ref_pin=q_ref_pin[k + 1],
                v_ref=v_ref[k + 1],
                schedule=schedule,
                k=k,
            )
                                    # Computes feedback control torques.

            robot.mujoco_step(
                u=tau,
                n_steps=1,
            )
                                    # Advances MuJoCo by one integration step.

            if robot.mujoco_viewer is not None:
                                    # Checks whether viewer exists.

                robot.mujoco_viewer.sync()
                                    # Updates viewer display.

        q_now, v_now = robot.mujoco_get_state()
                                    # Reads state after completing control interval.

        q_sim.append(q_now)
                                    # Stores simulated configuration.

        v_sim.append(v_now)
                                    # Stores simulated velocity.

    q_sim = np.asarray(q_sim)
                                    # Converts list to array.

    v_sim = np.asarray(v_sim)
                                    # Converts list to array.

    q_ref_eval = q_ref_mj[1:]
                                    # Aligns reference trajectory with simulated samples.

    v_ref_eval = v_ref[1:]
                                    # Aligns velocity trajectory with simulated samples.

    base_error = (
        q_sim[:, 0:3]
        - q_ref_eval[:, 0:3]
    )
                                    # Base position tracking error.

    joint_error = (
        q_sim[:, 7:]
        - q_ref_eval[:, 7:]
    )
                                    # Joint position tracking error.

    metrics = {
        "base_position_error_rms":
            float(
                np.sqrt(
                    np.mean(base_error**2)
                )
            ),
                                    # RMS base position error.

        "joint_position_error_rms":
            float(
                np.sqrt(
                    np.mean(joint_error**2)
                )
            ),
                                    # RMS joint position error.

        "final_base_error":
            float(
                np.linalg.norm(
                    base_error[-1]
                )
            ),
                                    # Final base-position tracking error.

        "fell":
            bool(
                np.min(q_sim[:, 2]) < 0.15
            ),
                                    # Robot considered fallen if body height
                                    # drops below 15 cm.
    }

    return (
        q_sim,                      # Simulated position trajectory.
        v_sim,                      # Simulated velocity trajectory.
        metrics,                    # Tracking-quality metrics.
    )


def main() -> None:
    robot = build_robot()

    robot.print_summary()

    result, schedule, com_reference, swing_reference, dt = solve_centroidal_walk(
        robot
    )

    if not result.success:
        raise RuntimeError("CasADi walking OCP failed.")

    q_ref_mj, q_ref_pin, v_ref = make_full_body_reference(
        robot=robot,
        centroidal_result=result,
        swing_reference=swing_reference,
        dt=dt,
    )

    print("q_ref_mj shape:", q_ref_mj.shape)
    print("q_ref_pin shape:", q_ref_pin.shape)
    print("v_ref shape:", v_ref.shape)

    q_sim, v_sim, metrics = mujoco_feedback_validation(
        robot=robot,
        q_ref_mj=q_ref_mj,
        q_ref_pin=q_ref_pin,
        v_ref=v_ref,
        schedule=schedule,
        dt=dt,
    )

    print("MuJoCo feedback validation metrics:")
    for key, value in metrics.items():
        print(key, "=", value)

    input("Simulation complete. Press Enter to close viewer...")

    try:
        robot.close_mujoco_viewer()
    except Exception:
        pass


if __name__ == "__main__":
    main()