"""
Quadruped jumping OCP using Fatrop solver with Pinocchio dynamics.

This OCP is formulated as a 3-stage problem:
- Stage 1 (push-off): All feet in contact - accelerate upward
- Stage 2 (flight): No contact - parabolic trajectory
- Stage 3 (landing): No contact until terminal - prepare for landing

NOTE: This implementation uses CasADi's Opti without Fatrop's stage-wise detection.
A simpler formulation suitable for Fatrop would involve unrolling the trajectory
over a single horizon with mode switching or separate OCP instances per stage.
"""

import casadi as ca
import example_robot_data as erd
import pinocchio
import pinocchio.casadi as cpin
import numpy as np
import json
import os
from stationary_torque_qp import (
    build_constrained_acceleration_function,
    build_unconstrained_acceleration_function,
    compute_go2_stationary_torque_init,
)

'''
The structure of using fatrop:
1. Problem set up:
Create limits, symbolic variables, dynamics function(s), parameters and the integrator
Define path constraints, control and state constraints, and the objective function
Define the # of state and control vars in each time step
2. For all k nodes, set up the discrete dynamics, the path constraints and the cost
3. For all k nodes, find the initial guess on control and state
4. Solve the problem with either/ both ipopt or/ and fatrop

1. The General Procedure for Solving NLPs (e.g., IPOPT). Most modern continuous NLP solvers use a framework called Primal-Dual Interior Point Methods (often paired with a filter line-search).

[Initial Guess] 
      │
      ▼
┌──────────────┐
│ 1. Evaluate  │ ◄── Compute Objective, Constraints,
└──────┬───────┘     and exact derivatives (Jacobian/Hessian)
       │
       ▼
┌──────────────┐
│ 2. Build KKT │ ◄── Form a massive, sparse linear system
└──────┬───────┘     representing optimality conditions
       │
       ▼
┌──────────────┐
│ 3. Factorize │ ◄── Solve the system using sparse matrix 
└──────┬───────┘     factorization (e.g., MUMPS, MA27, MA57)
       │
       ▼
┌──────────────┐
│ 4. Step/Line │ ◄── Check if the step improves the objective 
│    Search    │     without violating constraints too much
└──────┬───────┘
       │
       ▼
[Converged?] ──(No)──► [Loop back to Step 1]
       │
     (Yes)
       ▼
  [Optimal Sol]

The Step-by-Step General Loop:
    Evaluate: The solver takes the current guess (x) and evaluates the objective function, constraint violations, and their exact derivatives (Jacobians and Hessians) using CasADi’s algorithmic differentiation.
    Form the KKT System: The solver builds a massive, monolithic linear system called the Karush-Kuhn-Tucker (KKT) matrix. This matrix packs all primal variables, dual variables (multipliers), gradients, and constraint curvatures into one giant grid.
    Factorize and Solve (The Bottleneck): The solver hands this giant sparse matrix over to a linear solver (like MUMPS, MA27, or MA57). The linear solver performs a numerical factorization (like LDL^T) to figure out the step direction (Δ x). This step typically consumes 80% to 90% of the total computation time.
    Line Search: The solver takes a step in that direction, using a "filter" mechanism to balance reducing the objective function versus satisfying the constraints.
    Repeat: The loop iterates until the step size shrinks near zero and constraint violations fall below a tolerance threshold (e.g., 10⁻⁸).

Basically at every iteration:
    evaluate dynamics, costs, constraints
    linearize them
    solve a structured search-direction problem
    update states, controls and dual variables
    
How Fatrop’s Procedure Relates (and Differs) to above:
    Fatrop is fundamentally a Primal-Dual Interior Point solver just like IPOPT. It tracks the exact same mathematical convergence conditions. However, it completely revolutionizes Step 2 and Step 3 by exploiting the structure of Optimal Control Problems (OCPs).
    A. It Replaces Sparse Linear Solvers with Riccati Recursion
        Where IPOPT treats the KKT matrix as one giant, generic, irregular sparse grid, fatrop recognizes that a trajectory loop has a strict, sequential time structure.
        Instead of general-purpose matrix factorization, fatrop solves the KKT system using Riccati Recursion (a form of dynamic programming).
        It sweeps backward in time (from stage N to stage 0) to compute optimal cost-to-go sensitivities.It then sweeps forward in time (from stage 0 to stage N) to compute the exact step directions for states and controls.
        The Math Benefit: The computational complexity drops from scaling poorly with the horizon length to scaling perfectly linearly (O(N)).
    B. It Targets Hardware-Level Linear Algebra
        General sparse solvers spend significant CPU time managing pointer arrays, indexing non-zero elements, and moving memory unpredictably.
        Because fatrop demands a fixed structure up front (nx, nu, ng), its C++ source code uses BLASFEO (Basic Linear Algebra Subprograms for Embedded Optimization). BLASFEO uses hardcoded assembly routines tailored to specific CPU architectures (like Intel AVX or ARM Neon). 
        It packs dense, small sub-blocks of matrices directly into the CPU's fastest cache registers, executing matrix math at nearly the theoretical limit of the silicon.
    C. It trades Flexibility for Raw Speed
        IPOPT's Philosophy: "Give me any valid mathematical equation in any order, and I will safely navigate the terrain to find you a minimum.
        "Fatrop's Philosophy: "If you strictly format your problem as sequential stages (x_k, u_k), I will completely bypass generic matrix overhead and solve it at hundreds of hertz."


'''


# ============================================================================
# PROBLEM PARAMETERS
# ============================================================================

# Horizon lengths for each phase
N1 = 20   # Push-off phase
N2 = 34   # Flight phase
N3 = 34   # Landing phase. Although Phase 3 is called “landing preparation,” it does not use landing contact dynamics

# Joint and torque bounds
tau_lb = np.array([-23, -23, -35, -23, -23, -35, -23, -23, -35, -23, -23, -35])
tau_ub = np.array([23, 23, 35, 23, 23, 35, 23, 23, 35, 23, 23, 35])

q_lb = np.array([-1.04, -0.66, -2.72, -1.04, -0.66, -2.72, -1.04, -0.66, -2.72, -1.04, -0.66, -2.72])
q_ub = np.array([1.04, 2.96, -0.84, 1.04, 2.96, -0.84, 1.04, 2.96, -0.84, 1.04, 2.96, -0.84])

qd_lb = np.array([-30, -30, -20, -30, -30, -20, -30, -30, -20, -30, -30, -20])
qd_ub = np.array([30, 30, 20, 30, 30, 20, 30, 30, 20, 30, 30, 20])

# Regularization and reference configurations
joint_angle_regularization = np.array(
    [0.0, +0.87, -1.9, 0.0, +0.87, -1.9, -0.0, +0.87, -1.9, 0.0, +0.87, -1.9]
)

joint_landing_config = np.array(
    [0.09, +1.2, -2.5, -0.09, +1.2, -2.5, 0.09, +1.2, -2.5, -0.09, +1.2, -2.5]
)

joint_states_home = np.array(
    [0.0, +1.2, -2.5, 0.0, +1.2, -2.5, -0.0, +1.2, -2.5, 0.0, +1.2, -2.5]
)

init_base_state = np.array([0, 0, 0.155, 0, 0, 0, 1])  # [x, y, z, qx, qy, qz, qw]
jump_desired_state = np.array([0, 0, 1.0, 0, 0, 0, 1])  # [x, y, z, qx, qy, qz, qw]
init_base_velocity = np.array([0, 0, 0, 0, 0, 0])  # [omega, v]

# Stabilization and friction
Kp = 100
Kd = np.sqrt(Kp) * 2
mu_s = 0.6

# Fixed time step for simplicity
dt_fixed = 0.01


# ============================================================================
# ROBOT SETUP
# ============================================================================

# Load Go2 robot
robot = erd.load('go2')
model = robot.model
data = robot.model.createData()

# Foot frames
foot_frames = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
foot_frame_ids = [model.getFrameId(frame_name) for frame_name in foot_frames]
foot_joint_ids = [
    model.frames[model.getFrameId(frame_name)].parentJoint
    for frame_name in foot_frames
]

# Compute forward kinematics
pinocchio.forwardKinematics(model, data, robot.q0)
pinocchio.framesForwardKinematics(model, data, robot.q0)

# Create constraint models for 3D contact on each foot
constraint_models_all = []
for j, frame_id in enumerate(foot_frame_ids):
    contact_model = pinocchio.RigidConstraintModel(
        pinocchio.ContactType.CONTACT_3D,
        model,
        foot_joint_ids[j],
        model.frames[frame_id].placement,
        0,
        data.oMf[frame_id],
        pinocchio.ReferenceFrame.LOCAL,
    )
    constraint_models_all.append(contact_model)

    ''' 
    This model just builds all required parameters of the contact constraint in one object.
    General syntax:
    constraint_model = pinocchio.RigidConstraintModel(contact_type, model, joint_id, joint_placement, frame_id, frame_placement, reference_frame)
    contact_type: The type of physical contact.Use pinocchio.
        ContactType.CONTACT_3D for point contact (forces along X, Y, Z).
        ContactType.CONTACT_6D for full rigid contact (forces and torques).
    joint_id: The integer index of the robot joint supporting the specific contact.
    joint_placement: A pinocchio.SE3 object representing the relative spatial placement of the contact point inside the joint frame.
    frame_id: The integer index of the specific operational frame where the contact occurs.
    frame_placement: A pinocchio.SE3 object representing the absolute spatial placement of the frame in the world coordinate system (often passed as data.oMf[frame_id]).
    reference_frame: The coordinate system used to express forces and kinematics.pinocchio.
        ReferenceFrame.LOCALpinocchio.
        ReferenceFrame.WORLDpinocchio.
        ReferenceFrame.LOCAL_WORLD_ALIGNED

    Why 3D contact here? Why not consider full contact wrench?
    This remains unchanged if you still want a point contact that constrains only foot translation.
    You would use CONTACT_6D only if the foot orientation must also be fixed.
    '''


# State dimensions
nq = model.nq  # 19 (7 base + 12 joints)
nv = model.nv  # 18 (6 base + 12 joints)
'''Hence,
q_k=x_k[0:19]
v_k=x_k[19:37]
u_k=u[k]
for every node k.
'''
n_base = 7   # quaternion + position
n_base_vel = 6  # angular + linear velocity
n_joint = 12
base_z_index = 2 # The third element of the base position vector corresponds to the z-coordinate.


# ============================================================================
# CREATE DYNAMICS FUNCTIONS
# ============================================================================

'''
Both functions receive:
    model
    data
    q
    v
    tau

Their broad information flow is:
Robot model + current state + applied forces
                    │
                    ▼
       Build rigid-body dynamic quantities
                    │
                    ▼
       Solve equations of motion (update data)
                    │
                    ▼
        Generalized acceleration ddq



'''


def create_constrained_dynamics_func(constraint_models, dt):
    """Create Casadi function for constrained dynamics."""
    q_sym = ca.SX.sym("q", nq)
    v_sym = ca.SX.sym("v", nv)
    tau_sym = ca.SX.sym("tau", n_joint)  # Joint torques only
    tau_full_sym = ca.vertcat(ca.SX.zeros(n_base_vel), tau_sym)
    
    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    c_constraints = [cpin.RigidConstraintModel(cm) for cm in constraint_models]
    c_constraint_datas = [cpin.RigidConstraintData(cm) for cm in c_constraints]
    cpin.initConstraintDynamics(cmodel, cdata, c_constraints)
    
    prox_settings = cpin.ProximalSettings(1e-8, 1e-10, 10)
    a = cpin.constraintDynamics(cmodel, cdata, q_sym, v_sym, tau_full_sym,
                                c_constraints, c_constraint_datas, prox_settings)
    
    v_next = v_sym + a * dt
    q_next = cpin.integrate(cmodel, q_sym, v_next * dt)
    
    return ca.Function("dyn_constrained",
                       [q_sym, v_sym, tau_sym],
                       [q_next, v_next])

def create_unconstrained_dynamics_func(dt):
    """Create Casadi function for unconstrained (ABA) dynamics."""
    q_sym = ca.SX.sym("q", nq)
    v_sym = ca.SX.sym("v", nv)
    tau_sym = ca.SX.sym("tau", n_joint)  # Joint torques only
    tau_full_sym = ca.vertcat(ca.SX.zeros(n_base_vel), tau_sym)
    
    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    
    a = cpin.aba(cmodel, cdata, q_sym, v_sym, tau_full_sym)
    v_next = v_sym + a * dt
    q_next = cpin.integrate(cmodel, q_sym, v_next * dt)
    
    return ca.Function("dyn_unconstrained",
                       [q_sym, v_sym, tau_sym],
                       [q_next, v_next])

def create_base_se3_error_func():
    """Return se(3) error (6D twist coords) between desired and current base pose."""
    q_sym = ca.SX.sym("q", nq)                 # full robot config
    q_ref_sym = ca.SX.sym("q_ref", n_base)     # base config [x,y,z,qx,qy,qz,qw]

    M_cur = cpin.XYZQUATToSE3(q_sym[:n_base])
    M_ref = cpin.XYZQUATToSE3(q_ref_sym)

    # Relative transform: desired -> current
    M_rel = M_ref.inverse() * M_cur

    # Log map in se(3): 6x1
    xi = cpin.log6(M_rel).vector
    return ca.Function("base_se3_error", [q_sym, q_ref_sym], [xi])

# Pre-create dynamics functions
dyn_constrained = create_constrained_dynamics_func(constraint_models_all, dt_fixed)
dyn_unconstrained = create_unconstrained_dynamics_func(dt_fixed)
base_se3_error = create_base_se3_error_func()

# Warm-start torque functions (stationary torques per phase)
acc_constrained_ws = build_constrained_acceleration_function(
    model, constraint_models_all, function_name="acc_constrained_ws"
)
acc_unconstrained_ws = build_unconstrained_acceleration_function(
    model, function_name="acc_unconstrained_ws"
)


'''
The below three function calls basically tell the fatrop solver how much torque is needed to just start moving the robot in each phase (which are basically the torques required to generate mimimal joint accelerations at the start of these phases)
This is required because the robot is in different states in each phase, and experiences different dynamics.
Hence, the solver will have at least a starting point in choosing the optimal motor torques, and doesn't go in a direction that does nothing to the robot.
'''

print("Computing phase-wise stationary torque warm-start...")
try:
    tau_ws_phase1, a_ws_phase1 = compute_go2_stationary_torque_init(
        init_base_state=init_base_state,
        joint_configuration=joint_states_home,
        tau_lb_joint=tau_lb,
        tau_ub_joint=tau_ub,
        acceleration_function=acc_constrained_ws,
        init_base_velocity=init_base_velocity,
    )
    tau_ws_phase2, a_ws_phase2 = compute_go2_stationary_torque_init(
        init_base_state=init_base_state,
        joint_configuration=joint_states_home,
        tau_lb_joint=tau_lb,
        tau_ub_joint=tau_ub,
        acceleration_function=acc_unconstrained_ws,
        init_base_velocity=np.zeros(6),
    )
    tau_ws_phase3, a_ws_phase3 = compute_go2_stationary_torque_init(
        init_base_state=init_base_state,
        joint_configuration=joint_states_home,
        tau_lb_joint=tau_lb,
        tau_ub_joint=tau_ub,
        acceleration_function=acc_unconstrained_ws,
        init_base_velocity=np.zeros(6),
    )
    print("  ✓ Warm-start torques computed")
    print(
        "    joint-acc residual norms: "
        f"P1={np.linalg.norm(a_ws_phase1):.3e}, "
        f"P2={np.linalg.norm(a_ws_phase2):.3e}, "
        f"P3={np.linalg.norm(a_ws_phase3):.3e}"
    )

    # The stationary torque helper returns full nv torques; keep joint entries only.
    tau_ws_phase1 = tau_ws_phase1[n_base_vel:]
    tau_ws_phase2 = tau_ws_phase2[n_base_vel:]
    tau_ws_phase3 = tau_ws_phase3[n_base_vel:]
except Exception as e:
    print(f"  ✗ Warm-start torque computation failed, fallback to zeros: {e}")
    tau_ws_phase1 = np.zeros(n_joint)
    tau_ws_phase2 = np.zeros(n_joint)
    tau_ws_phase3 = np.zeros(n_joint)

print("Created dynamics functions:")
print(f"  - Constrained (all feet in contact)")
print(f"  - Unconstrained (free flight)")
print(f"  - Feet kinematics (height and vertical speed)")


# ============================================================================
# OCP FORMULATION WITH CASADI OPTI (FATROP STAGE-WISE STRUCTURE)
#
# Fatrop requires variables and constraints to be declared in strict stage
# order: for each stage k, declare x[k] and u[k], then add the dynamics
# x[k+1] = f(x[k], u[k]) followed by all path constraints for stage k.
# ng[k] is the number of scalar path constraints at stage k (dynamics excluded).
# ============================================================================

N = N1 + N2 + N3  # Total number of stages (N-1 shooting intervals)
nx_per_stage = nq + nv  # State dimension: [q, v]
nu_per_stage = n_joint  # Control dimension: joint torques only (floating base unactuated)

opti = ca.Opti()

# ---- Declare variables in stage-wise order (critical for Fatrop) -----------
x = []  # x[k] = ca.vertcat(q[k], v[k])
u = []  # u[k] = tau_joint[k]  (size n_joint)
for k in range(N):
    x.append(opti.variable(nx_per_stage))
    u.append(opti.variable(nu_per_stage))

# Helpers to unpack state
def get_q(xk):
    return xk[:nq]


def get_v(xk):
    return xk[nq:]

# Dynamics selector: constrained in Phase 1, unconstrained otherwise
def stage_dynamics(k):
    return dyn_constrained if k < N1 else dyn_unconstrained    # Push-off phase is the only constrained one

# ---- Build problem stage by stage ------------------------------------------
# ng[k] counts ALL scalar path constraints at stage k (excluding dynamics).
#
# Per-stage breakdown in this formulation:
#   k = 0          : 37 (init eq) + 48 (state bounds) + 24 (control bounds) = 109
#   regular stage  : 48 (state bounds) + 24 (control bounds) = 72
#   phase-2 terminal stage adds +1 (base z-velocity <= 0)

ng = []
J = 0

for k in range(N):
    qk = get_q(x[k])
    vk = get_v(x[k])
    uk = u[k]

    is_phase2_terminal = (k == N1 + N2 - 1)

    path_constr = []

    # -- Initial conditions (stage 0 only) ------------------------------------
    if k == 0:
        path_constr.append(qk[:n_base] - ca.DM(init_base_state))       # 7 eq
        path_constr.append(qk[n_base:] - ca.DM(joint_states_home))      # 12 eq
        path_constr.append(vk)                                           # 18 eq

    # -- State bounds ---------------------------------------------------------
    path_constr.append(qk[n_base:] - ca.DM(q_lb))    # 12 ineq (>= 0)
    path_constr.append(ca.DM(q_ub) - qk[n_base:])    # 12 ineq (>= 0)
    path_constr.append(vk[n_base_vel:] - ca.DM(qd_lb))  # 12 ineq (>= 0)
    path_constr.append(ca.DM(qd_ub) - vk[n_base_vel:])  # 12 ineq (>= 0)

    # -- Control constraints --------------------------------------------------
    path_constr.append(uk - ca.DM(tau_lb))  # 12 ineq (>= 0)
    path_constr.append(ca.DM(tau_ub) - uk)  # 12 ineq (>= 0)

    if is_phase2_terminal:
        path_constr.append(-vk[2])                                                 # 1 ineq (v_z <= 0)

    # -- Dynamics first (Fatrop expects: dynamics → path constraints) ----------
    if k < N - 1:
        q_next, v_next = stage_dynamics(k)(qk, vk, uk)
        opti.subject_to(x[k + 1] == ca.vertcat(q_next, v_next))

    # -- Register path constraints with Opti ----------------------------------
    # Initial conditions - equality
    if k == 0:
        opti.subject_to(qk[:n_base] == ca.DM(init_base_state))
        opti.subject_to(qk[n_base:] == ca.DM(joint_states_home))
        opti.subject_to(vk == 0)
    # State bounds - inequality
    opti.subject_to(qk[n_base:] >= ca.DM(q_lb))
    opti.subject_to(qk[n_base:] <= ca.DM(q_ub))
    opti.subject_to(vk[n_base_vel:] >= ca.DM(qd_lb))
    opti.subject_to(vk[n_base_vel:] <= ca.DM(qd_ub))
    # Control constraints
    opti.subject_to(uk >= ca.DM(tau_lb))
    opti.subject_to(uk <= ca.DM(tau_ub))

    if is_phase2_terminal:
        opti.subject_to(vk[2] <= 0)

    # -- Count ng for this stage ----------------------------------------------
    ng_k = ca.vvcat(path_constr).shape[0]
    ng.append(ng_k)

    # -- Stage cost -----------------------------------------------------------
    if k < N1:          # Phase 1: push-off
        J += ca.sumsqr(uk - ca.DM(tau_ws_phase1)) * 1e-3
        J += ca.sumsqr(qk[n_base:] - ca.DM(joint_angle_regularization)) * 1e0
        J += ca.sumsqr(vk[n_base_vel:]) * 1e-1
        J += ca.sumsqr(vk[:n_base_vel]) * 1e-2
    elif k < N1 + N2:   # Phase 2: flight
        J += ca.sumsqr(uk - ca.DM(tau_ws_phase2)) * 1e-3
        J += ca.sumsqr(qk[n_base:] - ca.DM(joint_angle_regularization)) * 1e0
        J += ca.sumsqr(vk[n_base_vel:]) * 1e-1
        J += ca.sumsqr(vk[:n_base_vel]) * 1e-2
    else:               # Phase 3: landing preparation
        J += ca.sumsqr(uk - ca.DM(tau_ws_phase3)) * 1e-3
        J += ca.sumsqr(qk[n_base:] - ca.DM(joint_angle_regularization)) * 1e0
        J += ca.sumsqr(vk[n_base_vel:]) * 1e-1
        J += ca.sumsqr(vk[:n_base_vel]) * 1e-2

    if is_phase2_terminal:
        se3_err_k = base_se3_error(qk, ca.DM(jump_desired_state))
        J += ca.sumsqr(se3_err_k) * 1e4


opti.minimize(J)

# ---- Initial guesses -------------------------------------------------------
for k in range(N):
    if k < N1:
        opti.set_initial(get_q(x[k])[:n_base], ca.DM(init_base_state))
        opti.set_initial(get_q(x[k])[n_base:], ca.DM(joint_angle_regularization))
        opti.set_initial(u[k], ca.DM(tau_ws_phase1))
    elif k < N1 + N2:
        opti.set_initial(get_q(x[k])[:n_base], ca.DM(init_base_state))
        opti.set_initial(get_q(x[k])[n_base:], ca.DM(joint_angle_regularization))
        opti.set_initial(u[k], ca.DM(tau_ws_phase2))
    else:
        opti.set_initial(get_q(x[k])[:n_base], ca.DM(init_base_state))
        opti.set_initial(get_q(x[k])[n_base:], ca.DM(joint_angle_regularization))
        opti.set_initial(u[k], ca.DM(tau_ws_phase3))
    opti.set_initial(get_v(x[k]), 0)

# ---- Solver configuration --------------------------------------------------
nx_list = [nx_per_stage] * N
nu_list = [nu_per_stage] * N

# opti.solver('ipopt', {"expand":True})
opti.solver(
    "fatrop",
    {
        "structure_detection": "manual",
        "nx": nx_list,
        "nu": nu_list,
        "ng": ng,
        "N": N - 1,
        "expand": True,
        "fatrop.mu_init": 1e-1,
    },
)

print("=" * 70)
print("Quadruped Jumping OCP with Pinocchio Dynamics")
print("=" * 70)
print(f"Phase 1 (push-off): {N1} steps")
print(f"Phase 2 (flight): {N2} steps")
print(f"Phase 3 (landing): {N3} steps")
print(f"State dimension: nx={nx_per_stage}  (nq={nq} + nv={nv})")
print(f"Control dimension: nu={nu_per_stage}")
print(f"Total horizon: {(N1 + N2 + N3) * dt_fixed:.4f} s")
print(f"ng per stage: {ng}")
print("=" * 70)

# Solve
try:
    sol = opti.solve()
    print("\n✓ Optimization successful!")
    
    # Extract solutions from unified stage arrays, split by phase
    def extract_phase(start, length):
        qs = [np.array(sol.value(get_q(x[k]))) for k in range(start, start + length)]
        vs = [np.array(sol.value(get_v(x[k]))) for k in range(start, start + length)]
        us = [np.array(sol.value(u[k]))         for k in range(start, start + length)]
        return qs, vs, us

    q1_sol, v1_sol, u1_sol = extract_phase(0,        N1)
    q2_sol, v2_sol, u2_sol = extract_phase(N1,       N2)
    q3_sol, v3_sol, u3_sol = extract_phase(N1 + N2,  N3)
    
    print(f"\nInitial configuration (joint angles): {q1_sol[0][n_base:]}")
    print(f"Final configuration (joint angles): {q3_sol[-1][n_base:]}")
    print(f"Target landing configuration: {joint_landing_config}")
    
    print(f"\nInitial base height: {q1_sol[0][base_z_index]:.4f} m")
    print(f"Max base height: {max([q[base_z_index] for q in q1_sol + q2_sol + q3_sol]):.4f} m")
    print(f"Final base height: {q3_sol[-1][base_z_index]:.4f} m")
    
    print(f"\nFinal base velocity: {v3_sol[-1][:n_base_vel]}")
    print(f"Final joint velocity: {v3_sol[-1][n_base_vel:]}")
    
    # Save results
    results = {
        "phase1": {
            "q": [q.tolist() for q in q1_sol],
            "v": [v.tolist() for v in v1_sol],
            "u": [u.tolist() for u in u1_sol],
            "horizon": N1,
            "dt": dt_fixed,
            "time": N1 * dt_fixed,
        },
        "phase2": {
            "q": [q.tolist() for q in q2_sol],
            "v": [v.tolist() for v in v2_sol],
            "u": [u.tolist() for u in u2_sol],
            "horizon": N2,
            "dt": dt_fixed,
            "time": N2 * dt_fixed,
        },
        "phase3": {
            "q": [q.tolist() for q in q3_sol],
            "v": [v.tolist() for v in v3_sol],
            "u": [u.tolist() for u in u3_sol],
            "horizon": N3,
            "dt": dt_fixed,
            "time": N3 * dt_fixed,
        },
        "parameters": {
            "N1": N1,
            "N2": N2,
            "N3": N3,
            "dt": dt_fixed,
            "Kp": Kp,
            "Kd": Kd,
            "mu_s": mu_s,
            "nq": nq,
            "nv": nv,
        },
        "initial_conditions": {
            "joint_states_home": joint_states_home.tolist(),
            "init_base_state": init_base_state.tolist(),
            "init_base_velocity": init_base_velocity.tolist(),
        },
        "references": {
            "joint_angle_regularization": joint_angle_regularization.tolist(),
            "joint_landing_config": joint_landing_config.tolist(),
        }
    }
    
    if not os.path.exists("logs/"):
        os.makedirs("logs/")
    
    filename = "quadruped_jumping_pinocchio.json"
    with open(f"logs/{filename}", "w") as f:
        json.dump(results, f, indent=4)
    
    print(f"\n✓ Results saved to logs/{filename}")
    
except Exception as e:
    print(f"\n✗ Optimization failed: {e}")
    import traceback
    traceback.print_exc()

