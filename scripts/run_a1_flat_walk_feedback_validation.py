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
    robot: RobotModelPinocchio,
    q_mj: np.ndarray,
    v_mj: np.ndarray,
    q_ref_mj: np.ndarray,
    q_ref_pin: np.ndarray,
    v_ref: np.ndarray,
    schedule: ContactSchedule,
    k: int,
) -> np.ndarray:
    q_pin = mujoco_qpos_to_pinocchio_q(q_mj)

    tau = np.zeros(robot.nu)

    q_joint = q_mj[7:]
    v_joint = v_mj[6:]

    q_joint_ref = q_ref_mj[7:]
    v_joint_ref = v_ref[6:]

    kp_joint = 45.0
    kd_joint = 2.5

    tau += (
        kp_joint * (q_joint_ref - q_joint)
        + kd_joint * (v_joint_ref - v_joint)
    )

    mass = 12.0
    g = 9.81

    kp_base_xy = 120.0
    kd_base_xy = 35.0
    kp_base_z = 250.0
    kd_base_z = 45.0

    base_pos_error = q_ref_mj[0:3] - q_mj[0:3]
    base_vel_error = v_ref[0:3] - v_mj[0:3]

    desired_force = np.array(
        [
            mass * (kp_base_xy * base_pos_error[0] + kd_base_xy * base_vel_error[0]),
            mass * (kp_base_xy * base_pos_error[1] + kd_base_xy * base_vel_error[1]),
            mass * (g + kp_base_z * base_pos_error[2] + kd_base_z * base_vel_error[2]),
        ]
    )

    stance_feet = schedule.get_stance_feet(k)
    swing_feet = schedule.get_swing_feet(k)

    force_per_stance_foot = desired_force / max(len(stance_feet), 1)

    for foot in stance_feet:
        J = numerical_foot_tip_jacobian(
            robot,
            q_pin,
            foot,
        )

        tau += J[:, 6:].T @ force_per_stance_foot

    kp_swing = 80.0
    kd_swing = 3.0

    for foot in swing_feet:
        p_current = foot_tip_position(
            robot,
            q_pin,
            foot,
        )

        p_desired = foot_tip_position(
            robot,
            q_ref_pin,
            foot,
        )

        error = p_desired - p_current

        swing_force = kp_swing * error

        J = numerical_foot_tip_jacobian(
            robot,
            q_pin,
            foot,
        )

        tau += J[:, 6:].T @ swing_force

    tau = np.clip(
        tau,
        -33.5,
        33.5,
    )

    return tau


def mujoco_feedback_validation(
    robot: RobotModelPinocchio,
    q_ref_mj: np.ndarray,
    q_ref_pin: np.ndarray,
    v_ref: np.ndarray,
    schedule: ContactSchedule,
    dt: float,
):
    robot.init_mujoco(
        model_path=MUJOCO_SCENE_PATH,
        render_mode="viewer",
    )

    robot.assert_mujoco_pinocchio_dimensions()

    robot.mujoco_set_state(
        q_ref_mj[0],
        v_ref[0],
    )

    robot.mujoco_forward()

    mj_dt = float(robot.mujoco_model.opt.timestep)

    n_substeps = max(
        1,
        int(round(dt / mj_dt)),
    )

    q_sim = []
    v_sim = []

    N = q_ref_mj.shape[0]

    for k in range(N - 1):
        for _ in range(n_substeps):
            q_now, v_now = robot.mujoco_get_state()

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

            robot.mujoco_step(
                u=tau,
                n_steps=1,
            )

            if robot.mujoco_viewer is not None:
                robot.mujoco_viewer.sync()

        q_now, v_now = robot.mujoco_get_state()

        q_sim.append(q_now)
        v_sim.append(v_now)

    q_sim = np.asarray(q_sim)
    v_sim = np.asarray(v_sim)

    q_ref_eval = q_ref_mj[1:]
    v_ref_eval = v_ref[1:]

    base_error = q_sim[:, 0:3] - q_ref_eval[:, 0:3]
    joint_error = q_sim[:, 7:] - q_ref_eval[:, 7:]

    metrics = {
        "base_position_error_rms": float(np.sqrt(np.mean(base_error**2))),
        "joint_position_error_rms": float(np.sqrt(np.mean(joint_error**2))),
        "final_base_error": float(np.linalg.norm(base_error[-1])),
        "fell": bool(np.min(q_sim[:, 2]) < 0.15),
    }

    return q_sim, v_sim, metrics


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