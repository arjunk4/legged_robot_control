"""
Compute stationary torques for Go2 using configurable dynamics.

The optimization solves a small torque problem at a fixed state:
    minimize ||a_joint(q, v, tau)||^2 + w_tau ||tau_j||^2
    subject to tau_min <= tau_j <= tau_max
               tau_base = 0

where `a_joint` are the joint acceleration components only (floating-base
accelerations are excluded from the stationarity objective).
It basically finds the torques from the motors that keep the joints steady. This is called as the initial guess for each phase of the jumping problem.

Since this uses ipopt, it has the same structure as quadruped_jumping_ocp.py, which uses fatrop.
"""

import casadi as ca
import example_robot_data as erd
import pinocchio
import pinocchio.casadi as cpin
import numpy as np


def _build_all_foot_contact_models(model, data):
    foot_frames = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    foot_frame_ids = [model.getFrameId(frame_name) for frame_name in foot_frames]
    foot_joint_ids = [
        model.frames[model.getFrameId(frame_name)].parentJoint for frame_name in foot_frames
    ]

    q_neutral = pinocchio.neutral(model)
    pinocchio.forwardKinematics(model, data, q_neutral)
    pinocchio.framesForwardKinematics(model, data, q_neutral)

    constraint_models = []
    for j, frame_id in enumerate(foot_frame_ids):
        cm = pinocchio.RigidConstraintModel(
            pinocchio.ContactType.CONTACT_3D,
            model,
            foot_joint_ids[j],
            model.frames[frame_id].placement,
            0,
            data.oMf[frame_id],
            pinocchio.ReferenceFrame.LOCAL,
        )
        constraint_models.append(cm)
    return constraint_models


def build_constrained_acceleration_function(model, constraint_models, function_name="acc_constrained"):
    """Build CasADi acceleration function `a(q, v, tau)` for constrained dynamics."""
    q_sym = ca.SX.sym("q", model.nq)
    v_sym = ca.SX.sym("v", model.nv)
    tau_sym = ca.SX.sym("tau", model.nv)

    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    c_constraints = [cpin.RigidConstraintModel(cm) for cm in constraint_models]
    c_constraint_datas = [cpin.RigidConstraintData(cm) for cm in c_constraints]
    cpin.initConstraintDynamics(cmodel, cdata, c_constraints)

    prox_settings = cpin.ProximalSettings(1e-8, 1e-10, 10)
    a = cpin.constraintDynamics(
        cmodel,
        cdata,
        q_sym,
        v_sym,
        tau_sym,
        c_constraints,
        c_constraint_datas,
        prox_settings,
    )
    return ca.Function(function_name, [q_sym, v_sym, tau_sym], [a])


def build_unconstrained_acceleration_function(model, function_name="acc_unconstrained"):
    """Build CasADi acceleration function `a(q, v, tau)` for unconstrained ABA."""
    q_sym = ca.SX.sym("q", model.nq)
    v_sym = ca.SX.sym("v", model.nv)
    tau_sym = ca.SX.sym("tau", model.nv)

    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    a = cpin.aba(cmodel, cdata, q_sym, v_sym, tau_sym)
    return ca.Function(function_name, [q_sym, v_sym, tau_sym], [a])


def solve_stationary_torques(
    model,
    acceleration_function,
    joint_configuration,
    tau_lb_joint,
    tau_ub_joint,
    base_state,
    base_velocity=None,
    joint_velocity=None,
    tau_regularization=1e-5,
):
    """Solve for stationary torques (full nv, with zero base actuation).

    Args:
        acceleration_function: CasADi function a(q, v, tau_full).
        joint_configuration: 12-dim Go2 joint vector used to build q.
    """
    nv = model.nv
    n_base_vel = 6
    n_joint = nv - n_base_vel

    if base_velocity is None:
        base_velocity = np.zeros(n_base_vel)
    if joint_velocity is None:
        joint_velocity = np.zeros(n_joint)

    q = np.concatenate([np.asarray(base_state), np.asarray(joint_configuration)])
    v = np.concatenate([np.asarray(base_velocity), np.asarray(joint_velocity)])

    tau_j = ca.SX.sym("tau_j", n_joint)
    tau_full = ca.vertcat(ca.SX.zeros(n_base_vel), tau_j)

    a_full = acceleration_function(ca.DM(q), ca.DM(v), tau_full)
    a_joint = a_full[n_base_vel:]
    acc_fun = ca.Function("acc_fun", [tau_j], [a_joint])

    opti = ca.Opti()
    tau_var = opti.variable(n_joint)
    opti.minimize(ca.sumsqr(acc_fun(tau_var)) + tau_regularization * ca.sumsqr(tau_var))
    opti.subject_to(tau_var >= ca.DM(tau_lb_joint))
    opti.subject_to(tau_var <= ca.DM(tau_ub_joint))
    opti.set_initial(tau_var, 0)

    opti.solver(
        "ipopt",
        {"print_time": False},
        {
            "print_level": 0,
            "sb": "yes",
            "max_iter": 200,
            "tol": 1e-8,
        },
    )

    sol = opti.solve()
    tau_joint_sol = np.array(sol.value(tau_var)).reshape(-1)
    tau_full_sol = np.concatenate([np.zeros(n_base_vel), tau_joint_sol])

    a_sol = np.array(acc_fun(ca.DM(tau_joint_sol))).reshape(-1)

    return tau_full_sol, a_sol


def compute_go2_stationary_torque_init(
    init_base_state,
    joint_configuration,
    tau_lb_joint,
    tau_ub_joint,
    acceleration_function,
    init_base_velocity=None,
    joint_velocity=None,
    tau_regularization=1e-5,
):
    """Convenience wrapper for Go2: returns full nv torque vector."""
    robot = erd.load("go2")
    model = robot.model

    tau_full, a_sol = solve_stationary_torques(
        model=model,
        acceleration_function=acceleration_function,
        joint_configuration=joint_configuration,
        tau_lb_joint=tau_lb_joint,
        tau_ub_joint=tau_ub_joint,
        base_state=init_base_state,
        base_velocity=init_base_velocity,
        joint_velocity=joint_velocity,
        tau_regularization=tau_regularization,
    )
    return tau_full, a_sol


if __name__ == "__main__":
    init_base_state = np.array([1, 0, 0, 0, 0, 0, 0.155])
    joint_configuration = np.array(
        [0.0, +1.2, -2.5, 0.0, +1.2, -2.5, -0.0, +1.2, -2.5, 0.0, +1.2, -2.5]
    )
    tau_lb = np.array([-23, -23, -35, -23, -23, -35, -23, -23, -35, -23, -23, -35])
    tau_ub = np.array([23, 23, 35, 23, 23, 35, 23, 23, 35, 23, 23, 35])

    robot = erd.load("go2")
    model = robot.model
    data = model.createData()
    constraint_models = _build_all_foot_contact_models(model, data)
    acc_fun = build_constrained_acceleration_function(model, constraint_models)

    tau, a = compute_go2_stationary_torque_init(
        init_base_state=init_base_state,
        joint_configuration=joint_configuration,
        tau_lb_joint=tau_lb,
        tau_ub_joint=tau_ub,
        acceleration_function=acc_fun,
        init_base_velocity=np.zeros(6),
    )

    print("Stationary full torque (base + joints):")
    print(tau)
    print("Resulting acceleration norm:", np.linalg.norm(a))
