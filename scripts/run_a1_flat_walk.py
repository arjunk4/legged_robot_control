from __future__ import annotations

import time
import numpy as np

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

import mujoco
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


def solve_centroidal_walk(
    robot: RobotModelPinocchio,
):
    N = 80

    dt = 0.02

    schedule = ContactSchedule(
        foot_names=FOOT_FRAME_NAMES,
        nodes_per_phase=20,
    )

    q0 = get_pinocchio_home_q()

    initial_com = robot.center_of_mass_position(
        q0
    )

    initial_feet = {
    foot: foot_tip_position(robot, q0, foot).copy()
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
        desired_forward_velocity=0.15,
        com_height=0.30,
    )

    footstep_reference = generator.generate_footstep_reference(
        initial_foot_positions=initial_feet,
        step_length=0.08,
    )

    swing_reference = generator.generate_swing_foot_reference(
        footstep_reference=footstep_reference,
        swing_height=0.05,
    )

    model = QuadrupedCasadiModel(
        foot_names=FOOT_FRAME_NAMES,
        mass=12.0,
        com_height=0.30,
        friction_coefficient=0.6,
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

        for _ in range(30):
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
                0.5 * e_all,
                rcond=None,
            )[0]

            dq_joint = np.clip(
                dq_joint,
                -0.03,
                0.03,
            )

            q[7:] += dq_joint

            q = robot.clip_configuration(q)

            q[3:7] = q[3:7] / np.linalg.norm(q[3:7])

            if np.linalg.norm(e_all) < 1e-3:
                break

        q_ref_pin[k] = q

        q_prev = q.copy()

    q_ref_mj = np.zeros_like(q_ref_pin)

    for k in range(N):
        q_ref_mj[k] = pinocchio_q_to_mujoco_qpos(
            q_ref_pin[k]
        )

    for k in range(N - 1):
        v_ref[k, 0:3] = (
            q_ref_mj[k + 1, 0:3] - q_ref_mj[k, 0:3]
        ) / dt

        v_ref[k, 6:] = (
            q_ref_mj[k + 1, 7:] - q_ref_mj[k, 7:]
        ) / dt

    v_ref[-1] = v_ref[-2]

    return q_ref_mj, v_ref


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

    input("Playback complete. Press Enter to continue to rollout...")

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
'''

def mujoco_validate_with_tracking(
    robot,
    q_ref,
    v_ref,
    dt,
):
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

    q_sim = []
    v_sim = []

    for k in range(q_ref.shape[0] - 1):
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

    q_ref_eval = q_ref[1:]
    v_ref_eval = v_ref[1:]

    base_error = q_sim[:, 0:3] - q_ref_eval[:, 0:3]
    joint_error = q_sim[:, 7:] - q_ref_eval[:, 7:]
    velocity_error = v_sim - v_ref_eval

    base_position_error_rms = float(
        np.sqrt(np.mean(base_error**2))
    )

    joint_position_error_rms = float(
        np.sqrt(np.mean(joint_error**2))
    )

    velocity_error_rms = float(
        np.sqrt(np.mean(velocity_error**2))
    )

    final_base_error = float(
        np.linalg.norm(base_error[-1])
    )

    fell = bool(
        np.min(q_sim[:, 2]) < 0.15
    )

    return {
        "q_sim": q_sim,
        "v_sim": v_sim,
        "base_position_error_rms": base_position_error_rms,
        "joint_position_error_rms": joint_position_error_rms,
        "velocity_error_rms": velocity_error_rms,
        "final_base_error": final_base_error,
        "fell": fell,
    }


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
    q_mj = get_mujoco_home_qpos()

    return mujoco_qpos_to_pinocchio_q(q_mj)


def foot_tip_position(
    robot: RobotModelPinocchio,
    q: np.ndarray,
    foot_name: str,
) -> np.ndarray:
    pose = robot.frame_pose(
        q,
        foot_name,
    )

    offset = A1_CALF_TO_FOOT_LOCAL[foot_name]

    return pose.translation + pose.rotation @ offset


def numerical_foot_tip_jacobian(
    robot: RobotModelPinocchio,
    q: np.ndarray,
    foot_name: str,
    eps: float = 1e-6,
) -> np.ndarray:
    J = np.zeros((3, robot.nv))

    p0 = foot_tip_position(
        robot,
        q,
        foot_name,
    )

    for j in range(6, robot.nv):
        q_perturbed = q.copy()

        q_perturbed[7 + (j - 6)] += eps

        p1 = foot_tip_position(
            robot,
            q_perturbed,
            foot_name,
        )

        J[:, j] = (p1 - p0) / eps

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
    dt=dt,)

    print("q_ref shape:", q_ref.shape)
    print("v_ref shape:", v_ref.shape)

    playback_in_mujoco(
        robot=robot,
        q_ref=q_ref,
        v_ref=v_ref,
        dt=dt,
    )

    validation_result = mujoco_validate_with_tracking(
    robot=robot,
    q_ref=q_ref,
    v_ref=v_ref,
    dt=dt,
)

    print("MuJoCo validation:")
    print("base_position_error_rms =", validation_result["base_position_error_rms"])
    print("joint_position_error_rms =", validation_result["joint_position_error_rms"])
    print("velocity_error_rms =", validation_result["velocity_error_rms"])
    print("final_base_error =", validation_result["final_base_error"])
    print("fell =", validation_result["fell"])

    input("Rollout complete. Press Enter to close viewer...")

    try:
        robot.close_mujoco_viewer()
    except Exception:
        pass


if __name__ == "__main__":
    main()