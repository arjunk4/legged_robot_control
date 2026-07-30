"""
Quadruped TROTTING OCP using Fatrop (or IPOPT) with Pinocchio dynamics.

Two selectable formulations (set FORMULATION below):

  "fatrop_finite_cycle" (default, recommended): chains several stride cycles
      (NUM_CYCLES, each = 2 phases) in a strict forward sequence starting
      from a known rest pose - exactly like quadruped_forward_jump_ocp.py's
      chain structure. Fully compatible with Fatrop's manual structure
      detection. No hard periodicity; a running velocity-tracking cost
      throughout should settle the middle/later cycles into an approximately
      steady trot, and the early cycles show the startup transient.

  "ipopt_periodic": optimizes ONE gait cycle with a hard periodicity
      constraint (end state = start state, shifted forward by one stride
      length derived from the target speed). Cleaner/smaller problem, but
      MUST use IPOPT - see "Why not Fatrop for the periodic version" below.

Both share the same dynamics, contact formulation, cost, and ground-clearance
logic; only the boundary conditions (k=0), the closing constraint at the
last stage, the total stage count, and the solver differ.

--------------------------------------------------------------------------
Why this does NOT reuse quadruped_jumping_ocp.py's / quadruped_forward_jump_
ocp.py's contact approach (Pinocchio's RigidConstraintModel + constraintDynamics,
with a numeric contact anchor baked in at construction time):

Verified empirically (see conversation) that RigidConstraintModel's target
placement does NOT track a symbolic/decision-variable-dependent anchor, even
though construction doesn't raise an error: d(acceleration)/d(anchor) was
exactly zero, and moving the anchor to match a moved foot did not remove the
constraint correction. That's fine for the jump code (single stance phase
from a KNOWN starting pose, so a fixed numeric anchor is correct), but wrong
for trotting, where each stance phase's foot placement is only known once the
trajectory is optimized, not ahead of time.

Instead, ground-reaction forces are explicit decision variables, injected
into ONE shared dynamics function via J_foot^T @ f (verified this reproduces
the jump code's constraintDynamics-based acceleration to ~1e-13 for the same
forces, using cpin.getFrameJacobian with LOCAL_WORLD_ALIGNED). The "foot
doesn't move / doesn't slide" condition during stance is enforced as an
explicit kinematic equality tied to that phase's OWN starting state (position
matches wherever the foot was at the first stage of its stance phase,
velocity == 0) - no RigidConstraintModel involved, so there's no anchor
problem in the first place.

Why not Fatrop for the periodic version: tested a minimal toy problem with
the same nx/nu/ng "manual structure detection" pattern used throughout this
repo, plus a periodicity constraint linking the last stage back to the
first. Fatrop/HPIPM rejected it outright ("specified structure of A does not
correspond to what the interface can handle") - its factorization is built
around a strictly banded, non-cyclic multiple-shooting chain, and a
loop-closure edge breaks that assumption at the solver level, regardless of
how the constraint is written. IPOPT solved the identical toy problem with
no issue, since it doesn't rely on that chain structure.
--------------------------------------------------------------------------
"""

import argparse
import gc
import json
import time
import traceback
from functools import lru_cache
from pathlib import Path

import casadi as ca
import example_robot_data as erd
import numpy as np
import pinocchio
import pinocchio.casadi as cpin

from stationary_torque_qp import build_constrained_acceleration_function, compute_go2_stationary_torque_init
from walking_initial_guess import build_contact_models


# ============================================================================
# FORMULATION SWITCH
# ============================================================================

FORMULATION = "fatrop_finite_cycle"   # or "ipopt_periodic"

# ============================================================================
# PROBLEM PARAMETERS
# ============================================================================

N_step = 15          # stages per phase (one stance/swing half-cycle), ~0.15s
dt_fixed = 0.01
NUM_CYCLES = 3
v_desired = 0.3        # m/s, target average forward speed

tau_lb = np.array([-23, -23, -35, -23, -23, -35, -23, -23, -35, -23, -23, -35])
tau_ub = np.array([23, 23, 35, 23, 23, 35, 23, 23, 35, 23, 23, 35])

q_lb = np.array([-1.04, -0.66, -2.72, -1.04, -0.66, -2.72, -1.04, -0.66, -2.72, -1.04, -0.66, -2.72])
q_ub = np.array([1.04, 2.96, -0.84, 1.04, 2.96, -0.84, 1.04, 2.96, -0.84, 1.04, 2.96, -0.84])

qd_lb = np.array([-30, -30, -20, -30, -30, -20, -30, -30, -20, -30, -30, -20])
qd_ub = np.array([30, 30, 20, 30, 30, 20, 30, 30, 20, 30, 30, 20])

mu_s = 0.6

# Cost weights (starting points, tunable).
# w_vel_track is the trot's actual objective (track v_desired); these apply every stage.
w_vel_track = 1e2      # forward (world-x) speed tracking - the primary objective
w_lat_vert_vel = 1e-2  # discourage lateral/vertical base velocity (world frame)
w_ang_vel = 1e-2       # discourage base angular velocity
w_joint_vel = 1e-1     # discourage unnecessarily fast joint motion
w_base_height = 1e2    # keep base height near nominal_base_height
w_lateral_pos = 1e1    # discourage lateral (y) drift over the horizon
w_orientation = 1e2    # keep the base upright (log3 rotation error toward identity)
w_joint_pos = 1e0      # keep joints near the nominal standing configuration
w_tau = 1e-3           # small torque regularization toward the quasi-static warm start
w_force = 1e-3         # small stance-force regularization toward the quasi-static warm start -
                       # required for the LAST stage's forces, else an arbitrary, unphysical value
                      

swing_height_target = 0.05   # m, target foot clearance above ground at mid-swing (soft target). Without this, the ground-clearance inequality
                            # alone gives the solver no incentive to lift the foot beyond the bare minimum
                            
w_swing_height = 1e4         


# ============================================================================
# ROBOT SETUP
# ============================================================================

robot = erd.load("go2")
model = robot.model
data = model.createData()

foot_frames = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
foot_frame_ids = {name: model.getFrameId(name) for name in foot_frames}

# ground-clearance frame set - checking the foot alone was not sufficient 
leg_ground_clearance_suffixes = ["_calf_joint", "_calflower_joint", "_calflower1_joint", "_foot"]
leg_names = ["FL", "FR", "RL", "RR"]


def leg_clearance_frame_ids(leg_name):
    """Return the structural frame IDs checked for ground clearance on a given leg."""
    frame_ids = []
    
    for suffix in leg_ground_clearance_suffixes:
        # Construct the full part name (e.g., "FL" + "_foot" -> "FL_foot")
        full_frame_name = leg_name + suffix
        
        # Look up the unique numeric ID from the Pinocchio URDF model
        frame_id = model.getFrameId(full_frame_name)
        frame_ids.append(frame_id)
        
    return frame_ids


nq = model.nq
nv = model.nv
n_base = 7
n_base_vel = 6
n_joint = 12
base_z_index = 2

joint_nominal = np.array(robot.q0[7:])          # natural standing pose 
nominal_base_height = float(robot.q0[2])         # 0.335 m for Go2

# The foot FRAME origin is not exactly at the ground contact point, the foot frames sit at z ~= 0.0226

_data_offset_check = model.createData()
pinocchio.forwardKinematics(model, _data_offset_check, robot.q0)
pinocchio.framesForwardKinematics(model, _data_offset_check, robot.q0)
foot_contact_height = float(_data_offset_check.oMf[model.getFrameId("FL_foot")].translation[2])

PAIR_A = ("FL_foot", "RR_foot")   # stance during phase type A
PAIR_B = ("FR_foot", "RL_foot")   # stance during phase type B


# ============================================================================
# DYNAMICS: single formulation, ground-reaction forces injected via J^T @ f
# ============================================================================

def create_stance_dynamics_func(stance_foot_names, dt):
    """q,v,tau,f1,f2 -> q_next,v_next; f1,f2 applied at stance_foot_names[0]/[1] via J^T@f.
    """
    q_sym = ca.SX.sym("q", nq)
    v_sym = ca.SX.sym("v", nv)
    tau_sym = ca.SX.sym("tau", n_joint)
    f1_sym = ca.SX.sym("f1", 3) #only contact force, not wrench
    f2_sym = ca.SX.sym("f2", 3)

    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    cpin.forwardKinematics(cmodel, cdata, q_sym, v_sym)
    cpin.computeJointJacobians(cmodel, cdata, q_sym) #NOTE: computeJointJacobians is required to fill cdata.J, which is used by getFrameJacobian
    cpin.framesForwardKinematics(cmodel, cdata, q_sym)

    tau_full = ca.vertcat(ca.SX.zeros(n_base_vel), tau_sym)
    for fname, fsym in zip(stance_foot_names, [f1_sym, f2_sym]):
        fid = foot_frame_ids[fname]
        J6 = cpin.getFrameJacobian(cmodel, cdata, fid, pinocchio.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        tau_full = tau_full + J6[:3, :].T @ fsym #This is n

    a = cpin.aba(cmodel, cdata, q_sym, v_sym, tau_full)
    v_next = v_sym + a * dt
    q_next = cpin.integrate(cmodel, q_sym, v_next * dt) #as q is quaternion, we need to use integrate to update q_next

    fn_name = "dyn_stance_" + "_".join(stance_foot_names)
    return ca.Function(fn_name, [q_sym, v_sym, tau_sym, f1_sym, f2_sym], [q_next, v_next])


def create_frame_pos_vel_func(frame_id):
    """Return (world xyz position, world/LWA linear velocity) of a frame, given q,v."""
    q_sym = ca.SX.sym("q", nq)
    v_sym = ca.SX.sym("v", nv)

    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    cpin.forwardKinematics(cmodel, cdata, q_sym, v_sym)
    cpin.framesForwardKinematics(cmodel, cdata, q_sym)
    pos = cdata.oMf[frame_id].translation
    vel = cpin.getFrameVelocity(cmodel, cdata, frame_id, pinocchio.ReferenceFrame.LOCAL_WORLD_ALIGNED).linear

    return ca.Function(f"frame_pos_vel_{frame_id}", [q_sym, v_sym], [pos, vel])


def create_heights_func(frame_ids, ground_offsets=None):
    """Return (world-frame z-height - ground_offset) of each frame in frame_ids, given q.

    ground_offsets lets the foot frame (whose origin sits ~0.0226m above the
    true ground contact point, see foot_contact_height) be checked against
    its OWN true-ground reference, while knee/shank frames (which should
    never touch the ground at all) are checked against true z=0.
    """
    if ground_offsets is None:
        ground_offsets = [0.0] * len(frame_ids)
    q_sym = ca.SX.sym("q", nq)
    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    cpin.framesForwardKinematics(cmodel, cdata, q_sym)
    heights = ca.vertcat(*[cdata.oMf[fid].translation[2] - off for fid, off in zip(frame_ids, ground_offsets)])
    return ca.Function("heights", [q_sym], [heights])


def create_base_rotation_error_func():
    """log3 rotation error (3D so(3) coords) between base orientation and identity/upright."""
    q_sym = ca.SX.sym("q", nq)
    M_cur = cpin.XYZQUATToSE3(q_sym[:n_base])
    rot_err = cpin.log3(M_cur.rotation)
    return ca.Function("base_rotation_error", [q_sym], [rot_err])


def create_world_frame_base_lin_vel_func():
    """Rotate the free-flyer's LOCAL linear velocity into world-frame linear velocity.

    Same fix as in quadruped_forward_jump_ocp.py: verified numerically that
    Pinocchio's free-flyer tangent linear-velocity component is body-local,
    not world - a local +x command moves the base along world +y once
    rotated 90 degrees about z.
    """
    q_sym = ca.SX.sym("q", nq)
    v_lin_local_sym = ca.SX.sym("v_lin_local", 3)
    M_cur = cpin.XYZQUATToSE3(q_sym[:n_base])
    v_world = M_cur.rotation @ v_lin_local_sym
    return ca.Function("world_frame_base_lin_vel", [q_sym, v_lin_local_sym], [v_world])


# 1. Generate position and velocity functions for each foot
frame_pos_vel_funcs = {}

for foot_name, frame_id in foot_frame_ids.items():
    # Create the specialized forward kinematics calculation function for this frame
    kinematics_func = create_frame_pos_vel_func(frame_id)
    frame_pos_vel_funcs[foot_name] = kinematics_func


# 2. Configure ground safety offsets for the lower leg segments
# Order matches leg_ground_clearance_suffixes: [calf_joint, calflower_joint, calflower1_joint, foot]
_clearance_offsets = [0.0, 0.0, 0.0, foot_contact_height]


# 3. Generate ground clearance height functions for all four legs
heights_funcs = {}

for leg_name in leg_names:
    # Gather the 4 structural frame IDs associated with this specific leg
    leg_frame_ids = leg_clearance_frame_ids(leg_name)
    
    # Compile the combined symbolic height function for these 4 frames
    clearance_func = create_heights_func(leg_frame_ids, _clearance_offsets)
    heights_funcs[leg_name] = clearance_func


base_rotation_error = create_base_rotation_error_func()
world_frame_base_lin_vel = create_world_frame_base_lin_vel_func()


# ============================================================================
# WARM-START TORQUES (quasi-static, 2-foot stance) 
# ============================================================================

robot_mass = pinocchio.computeTotalMass(model)
f_z_ws = robot_mass * 9.81 / 2.0   # each of the 2 stance feet carries ~half the weight


@lru_cache(maxsize=1) # The @lru_cache(maxsize=1) syntax is a decorator from Python’s built-in functools module. 
                      # It adds a smart caching layer to a function, storing the function's output so it does not have to re-run expensive calculations if called with the exact same arguments again.
                      # maxsize=1: This limits the cache to store only one single result at a time. 
                      # If you call the function with a new, different argument, the old saved result is erased and replaced by the new one.
def _compute_phase_warm_start():
    """Compute and cache the two phase-wise quasi-static torque guesses."""
    print("Computing phase-wise (2-foot-stance) stationary torque warm-start...")
    try:
        data_ws = model.createData()
        pinocchio.forwardKinematics(model, data_ws, robot.q0)
        pinocchio.framesForwardKinematics(model, data_ws, robot.q0)

        cm_pairA = build_contact_models(model, data_ws, list(PAIR_A))
        cm_pairB = build_contact_models(model, data_ws, list(PAIR_B))
        acc_pairA_ws = build_constrained_acceleration_function(model, cm_pairA, function_name="acc_pairA_ws")
        acc_pairB_ws = build_constrained_acceleration_function(model, cm_pairB, function_name="acc_pairB_ws")

        tau_ws_pairA, a_ws_pairA = compute_go2_stationary_torque_init(
            init_base_state=robot.q0[:7],
            joint_configuration=joint_nominal,
            tau_lb_joint=tau_lb,
            tau_ub_joint=tau_ub,
            acceleration_function=acc_pairA_ws,
            init_base_velocity=np.zeros(6),
        )
        tau_ws_pairB, a_ws_pairB = compute_go2_stationary_torque_init(
            init_base_state=robot.q0[:7],
            joint_configuration=joint_nominal,
            tau_lb_joint=tau_lb,
            tau_ub_joint=tau_ub,
            acceleration_function=acc_pairB_ws,
            init_base_velocity=np.zeros(6),
        )
        print("  ✓ Warm-start torques computed "
              f"(residual norms: A={np.linalg.norm(a_ws_pairA):.3e}, B={np.linalg.norm(a_ws_pairB):.3e})")
        tau_ws_pairA = tau_ws_pairA[n_base_vel:]
        tau_ws_pairB = tau_ws_pairB[n_base_vel:]
    except Exception as e:
        print(f"  ✗ Warm-start torque computation failed, fallback to zeros: {e}")
        tau_ws_pairA = np.zeros(n_joint)
        tau_ws_pairB = np.zeros(n_joint)

    return tau_ws_pairA, tau_ws_pairB


def _json_safe(value):
    """Convert solver statistics and NumPy values into JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _solver_iteration_count(solver_stats):
    """Read an iteration count without assuming one solver-specific key."""
    for key in ("iter_count", "iteration_count", "iterations", "n_iter"):
        value = solver_stats.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return None


def _write_results(results, output_path):
    """Write a trajectory or failure record to its requested JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=4)


def solve_trot_ocp(
    N_step,
    dt_fixed,
    formulation="fatrop_finite_cycle",
    num_cycles=3,
    output_path=None,
    case_name=None,
    raise_on_failure=False,
    save_failure_result=False,
):
    """Build, solve, return, and save one configurable quadruped trot OCP."""
    N_step = int(N_step)
    dt_fixed = float(dt_fixed)
    num_cycles = int(num_cycles)

    if N_step <= 0:
        raise ValueError("N_step must be a positive integer")
    if not np.isfinite(dt_fixed) or dt_fixed <= 0:
        raise ValueError("dt_fixed must be a positive finite number")
    if num_cycles <= 0:
        raise ValueError("num_cycles must be a positive integer")

    if formulation == "fatrop_finite_cycle":
        effective_num_cycles = num_cycles
        N = effective_num_cycles * 2 * N_step
        use_periodicity = False
    elif formulation == "ipopt_periodic":
        effective_num_cycles = 1
        N = 2 * N_step
        use_periodicity = True
    else:
        raise ValueError(f"Unknown FORMULATION: {formulation}")

    phase_duration = N_step * dt_fixed
    cycle_duration = 2 * phase_duration
    gait_frequency = 1.0 / cycle_duration
    stride_length = v_desired * cycle_duration  # only used by the periodicity closure
    total_time = N * dt_fixed
    result_path = (
        Path(output_path)
        if output_path is not None
        else Path("logs") / f"quadruped_trot_{formulation}.json"
    )

    joint_names = [
        str(model.names[index])
        for index in range(model.njoints - n_joint, model.njoints)
    ]
    parameters = {
        "mu_s": mu_s,
        "nq": nq,
        "nv": nv,
        "nominal_base_height": nominal_base_height,
        "joint_nominal": joint_nominal.tolist(),
        "joint_names": joint_names,
        "q_lb": q_lb.tolist(),
        "q_ub": q_ub.tolist(),
        "qd_lb": qd_lb.tolist(),
        "qd_ub": qd_ub.tolist(),
        "tau_lb": tau_lb.tolist(),
        "tau_ub": tau_ub.tolist(),
    }
    result_metadata = {
        "dt": dt_fixed,
        "dt_fixed": dt_fixed,
        "N_step": N_step,
        "N": N,
        "formulation": formulation,
        "use_periodicity": use_periodicity,
        "v_desired": v_desired,
        "case": case_name,
        "case_name": case_name,
        "phase_duration": phase_duration,
        "cycle_duration": cycle_duration,
        "gait_frequency": gait_frequency,
        "num_cycles": effective_num_cycles,
        "requested_num_cycles": num_cycles,
        "stride_length": stride_length,
        "total_horizon": total_time,
        "parameters": parameters,
    }

    opti = None
    sol = None
    x = None
    u = None
    J = None
    dyn_pairA = None
    dyn_pairB = None
    q_terminal_expr = None
    v_terminal_expr = None
    q_sol = None
    v_sol = None
    tau_sol = None
    f1_sol = None
    f2_sol = None
    q_terminal_sol = None
    v_terminal_sol = None
    contact_forces = None
    contact_active = None
    solve_start = None
    solver_stats = {}

    try:
        dyn_pairA = create_stance_dynamics_func(PAIR_A, dt_fixed)
        dyn_pairB = create_stance_dynamics_func(PAIR_B, dt_fixed)

        print("Created dynamics/kinematics functions:")
        print("  - Stance dynamics for pair A (FL+RR) and pair B (FR+RL), forces via J^T@f")
        print("  - Per-foot position/velocity, per-leg ground-clearance heights")
        print("  - Base rotation error, world-frame base velocity")

        cached_tau_ws_pairA, cached_tau_ws_pairB = _compute_phase_warm_start()
        tau_ws_pairA = cached_tau_ws_pairA.copy()
        tau_ws_pairB = cached_tau_ws_pairB.copy()

        # ============================================================================
        # OCP FORMULATION WITH CASADI OPTI (FATROP STAGE-WISE STRUCTURE )
        # ============================================================================
        #optimization variables: x[k] = [q;v], u[k] = [tau_joint(12); f_stance1(3); f_stance2(3)]
        nx_per_stage = nq + nv
        nu_per_stage = n_joint + 3 + 3   # joint torques + 2 stance-foot forces (3D each)

        opti = ca.Opti()

        x = []
        u = []
        for k in range(N):
            x.append(opti.variable(nx_per_stage))
            u.append(opti.variable(nu_per_stage))

        # Each x[k] is one stacked [q; v] state block; each u[k] is one stacked
        # [tau_joint(12); f_stance1(3); f_stance2(3)] control block - the two force
        # slots always refer to whichever diagonal pair is in stance during stage k

        def get_q(xk):
            """Extract generalized position from a stage state."""
            return xk[:nq]

        def get_v(xk):
            """Extract generalized velocity from a stage state."""
            return xk[nq:]

        def get_tau(uk):
            """Extract joint torque from a stage control."""
            return uk[:n_joint]

        def get_f1(uk):
            """Extract the first phase-relative stance force."""
            return uk[n_joint:n_joint + 3]

        def get_f2(uk):
            """Extract the second phase-relative stance force."""
            return uk[n_joint + 3:n_joint + 6]

        # Trot phase bookkeeping: phases alternate A (FL+RR stance) / B (FR+RL stance)
        # every N_step stages, purely as a function of the stage index k - no state
        # lookup, so these are safe to call anywhere (cost, constraints, warm start).
        def phase_index_of(k):
            """Return the zero-based half-cycle index for stage k."""
            return k // N_step

        def is_phase_A(k):
            """Return whether stage k uses the FL+RR stance pair."""
            return phase_index_of(k) % 2 == 0

        def stance_pair_of(k):
            """Return the active stance-foot pair for stage k."""
            return PAIR_A if is_phase_A(k) else PAIR_B

        def swing_pair_of(k):
            """Return the active swing-foot pair for stage k."""
            return PAIR_B if is_phase_A(k) else PAIR_A

        def stance_dynamics_of(k):
            """Which of the two pre-built dynamics functions applies forces to which pair at stage k."""
            return dyn_pairA if is_phase_A(k) else dyn_pairB

        ng = []
        J = 0
        q_terminal_expr = None
        v_terminal_expr = None

        # Main stage loop - for every k this builds, in order:
        #   1. boundary conditions (k==0 only: fixed rest state)
        #   2. state/control bounds (same pattern as the jump OCPs)
        #   3. stance-foot no-slip + friction cone, for whichever pair is in stance
        #   4. swing-foot ground clearance, for whichever pair is swinging
        #   5. the dynamics transition x[k] -> x[k+1] (or the periodicity closure at
        #      the last stage, ipopt_periodic only)
        #   6. running cost: torque/joint/velocity regularization + forward-velocity
        #      tracking (the trot's actual objective)
        for k in range(N):
            qk = get_q(x[k])
            vk = get_v(x[k])
            uk = u[k]
            tauk = get_tau(uk)
            f1k = get_f1(uk)
            f2k = get_f2(uk)

            stance_pair = stance_pair_of(k)
            swing_pair = swing_pair_of(k)

            v_world_lin_k = world_frame_base_lin_vel(qk, vk[:3])

            path_constr = []

            # -- Initial / boundary conditions at k == 0 -------------------------------
            if k == 0:
                if not use_periodicity:
                    init_base_state = np.array([0.0, 0.0, nominal_base_height, 0.0, 0.0, 0.0, 1.0])
                    path_constr.append(qk[:n_base] - ca.DM(init_base_state))   # 7 eq
                    path_constr.append(qk[n_base:] - ca.DM(joint_nominal))      # 12 eq
                    path_constr.append(vk)                                       # 18 eq
                else:
                    path_constr.append(qk[0:1])   # 1 eq: fix base-x origin (breaks translation symmetry)

            # -- State bounds -----------------------------------------------------------
            path_constr.append(qk[n_base:] - ca.DM(q_lb))
            path_constr.append(ca.DM(q_ub) - qk[n_base:])
            path_constr.append(vk[n_base_vel:] - ca.DM(qd_lb))
            path_constr.append(ca.DM(qd_ub) - vk[n_base_vel:])

            # -- Control (torque) bounds --------------------------------------------------
            path_constr.append(tauk - ca.DM(tau_lb))
            path_constr.append(ca.DM(tau_ub) - tauk)

            # -- Stance-foot no-slip + friction cone --------------------------------------
            # Enforced purely LOCALLY (function of x[k] alone): z == 0 (on the ground) and
            # Cartesian velocity == 0 (not sliding). Zero velocity at every stance stage is the
            # standard way to express "sticking contact" in direct-transcription gait
            # optimization without needing a cross-stage reference.
            for foot_name, fk in zip(stance_pair, [f1k, f2k]):
                pos_k, vel_k = frame_pos_vel_funcs[foot_name](qk, vk)
                path_constr.append(pos_k[2] - foot_contact_height)   # 1 eq (on the ground)
                path_constr.append(vel_k[:2])                 # 2 eq (no horizontal slip)

                Fx, Fy, Fz = fk[0], fk[1], fk[2]
                path_constr.append(Fz)                    # 1 ineq (>= 0)
                path_constr.append(mu_s * Fz - Fx)         # 1 ineq
                path_constr.append(mu_s * Fz + Fx)         # 1 ineq
                path_constr.append(mu_s * Fz - Fy)         # 1 ineq
                path_constr.append(mu_s * Fz + Fy)         # 1 ineq

            # -- Swing-foot ground clearance (knee + shank + foot, per leg) ---------------
            for foot_name in swing_pair:
                leg_name = foot_name.split("_")[0]
                heights_k = heights_funcs[leg_name](qk)
                path_constr.append(heights_k)   # 4 ineq (>= 0)

            # -- Dynamics first (Fatrop expects: dynamics -> path constraints) ------------
            dynf = stance_dynamics_of(k)
            q_next, v_next = dynf(qk, vk, tauk, f1k, f2k)
            if k < N - 1:
                opti.subject_to(x[k + 1] == ca.vertcat(q_next, v_next))
            else:
                q_terminal_expr = q_next
                v_terminal_expr = v_next
                if use_periodicity:
                    # One more step past the horizon, tied back to x[0] (shifted by one stride).
                    opti.subject_to(q_next[1:] == get_q(x[0])[1:])
                    opti.subject_to(q_next[0] == get_q(x[0])[0] + stride_length)
                    opti.subject_to(v_next == get_v(x[0]))

            # -- Register path constraints with Opti --------------------------------------
            if k == 0:
                if not use_periodicity:
                    opti.subject_to(qk[:n_base] == ca.DM(init_base_state))
                    opti.subject_to(qk[n_base:] == ca.DM(joint_nominal))
                    opti.subject_to(vk == 0)
                else:
                    opti.subject_to(qk[0] == 0)

            opti.subject_to(qk[n_base:] >= ca.DM(q_lb))
            opti.subject_to(qk[n_base:] <= ca.DM(q_ub))
            opti.subject_to(vk[n_base_vel:] >= ca.DM(qd_lb))
            opti.subject_to(vk[n_base_vel:] <= ca.DM(qd_ub))
            opti.subject_to(tauk >= ca.DM(tau_lb))
            opti.subject_to(tauk <= ca.DM(tau_ub))

            for foot_name, fk in zip(stance_pair, [f1k, f2k]):
                pos_k, vel_k = frame_pos_vel_funcs[foot_name](qk, vk)
                opti.subject_to(pos_k[2] == foot_contact_height)
                opti.subject_to(vel_k[:2] == 0)

                Fx, Fy, Fz = fk[0], fk[1], fk[2]
                opti.subject_to(Fz >= 0)
                opti.subject_to(Fx <= mu_s * Fz)
                opti.subject_to(Fx >= -mu_s * Fz)
                opti.subject_to(Fy <= mu_s * Fz)
                opti.subject_to(Fy >= -mu_s * Fz)

            for foot_name in swing_pair:
                leg_name = foot_name.split("_")[0]
                heights_k = heights_funcs[leg_name](qk)
                opti.subject_to(heights_k >= 0)

            # -- Count ng for this stage ---------------------------------------------
            ng_k = ca.vvcat(path_constr).shape[0]
            ng.append(ng_k)

            # -- Stage cost -------------------------------------------------------------
            tau_ref = tau_ws_pairA if is_phase_A(k) else tau_ws_pairB
            J += ca.sumsqr(tauk - ca.DM(tau_ref)) * w_tau
            J += ca.sumsqr(qk[n_base:] - ca.DM(joint_nominal)) * w_joint_pos
            J += ca.sumsqr(vk[n_base_vel:]) * w_joint_vel
            J += ca.sumsqr(v_world_lin_k[0] - v_desired) * w_vel_track
            J += ca.sumsqr(v_world_lin_k[1:]) * w_lat_vert_vel
            J += ca.sumsqr(vk[3:n_base_vel]) * w_ang_vel
            J += ca.sumsqr(qk[2] - nominal_base_height) * w_base_height
            J += ca.sumsqr(qk[1]) * w_lateral_pos
            J += ca.sumsqr(base_rotation_error(qk)) * w_orientation

            # Stance-force regularization toward the quasi-static warm start. 
            f_ref = ca.DM([0.0, 0.0, f_z_ws])
            J += ca.sumsqr(f1k - f_ref) * w_force
            J += ca.sumsqr(f2k - f_ref) * w_force

            # Soft swing-foot target-height cost: a sinusoidal profile (0 at liftoff/touchdown,
            # swing_height_target at mid-swing) 
            phase_progress_k = (k - phase_index_of(k) * N_step) / max(N_step - 1, 1)
            swing_target_shape_k = np.sin(np.pi * phase_progress_k)
            for foot_name in swing_pair:
                pos_swing_k, _ = frame_pos_vel_funcs[foot_name](qk, vk)
                target_height_k = foot_contact_height + swing_height_target * swing_target_shape_k
                J += ca.sumsqr(pos_swing_k[2] - target_height_k) * w_swing_height

        opti.minimize(J)

        # ---- Initial guesses -------------------------------------------------------
        # A fully flat/symmetric guess (all 4 legs identical) was found to produce a
        # degenerate/rank-deficient constraint Jacobian right at the start of the
        # solve (hard zero-velocity equality on exactly 2 of 4 otherwise-identical
        # legs).

        swing_lift_thigh = 0.3
        swing_lift_calf = -0.3

        def joint_guess_for_stage(k):
            """Build the existing sinusoidal swing-leg posture guess for stage k."""
            phase_progress_k = (k - phase_index_of(k) * N_step) / max(N_step - 1, 1)
            lift_shape = np.sin(np.pi * phase_progress_k)   # 0 at liftoff/touchdown, 1 at mid-swing
            joints = joint_nominal.copy()
            for foot_name in swing_pair_of(k):
                leg_idx = leg_names.index(foot_name.split("_")[0])
                joints[3 * leg_idx + 1] += swing_lift_thigh * lift_shape
                joints[3 * leg_idx + 2] += swing_lift_calf * lift_shape
            return joints

        for k in range(N):
            t_k = k * dt_fixed
            opti.set_initial(get_q(x[k])[0], v_desired * t_k)   # ramp base x at the target speed
            opti.set_initial(get_q(x[k])[1], 0.0)
            opti.set_initial(get_q(x[k])[2], nominal_base_height)
            opti.set_initial(get_q(x[k])[3:7], ca.DM([0.0, 0.0, 0.0, 1.0]))
            opti.set_initial(get_q(x[k])[n_base:], ca.DM(joint_guess_for_stage(k)))
            opti.set_initial(get_v(x[k])[:6], ca.DM([0, 0, 0, v_desired, 0, 0]))
            opti.set_initial(get_v(x[k])[6:], 0)

            tau_ref = tau_ws_pairA if is_phase_A(k) else tau_ws_pairB
            opti.set_initial(get_tau(u[k]), ca.DM(tau_ref))
            opti.set_initial(get_f1(u[k]), ca.DM([0.0, 0.0, f_z_ws]))
            opti.set_initial(get_f2(u[k]), ca.DM([0.0, 0.0, f_z_ws]))

        # ---- Solver configuration --------------------------------------------------
        if formulation == "fatrop_finite_cycle":
            nx_list = [nx_per_stage] * N
            nu_list = [nu_per_stage] * N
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
        else:
            opti.solver(
                "ipopt",
                {"expand": True, "print_time": False},
                {"print_level": 0, "sb": "yes", "max_iter": 1000, "tol": 1e-6},
            )

        print("=" * 70)
        print("Quadruped Trotting OCP with Pinocchio Dynamics")
        print(f"Formulation: {formulation}")
        print("=" * 70)
        print(f"N_step (stages per phase): {N_step}, dt: {dt_fixed}")
        print(f"Total stages: {N}, total horizon: {total_time:.4f} s")
        print(f"Target forward speed: {v_desired} m/s")
        if use_periodicity:
            print(f"Stride length (derived from target speed): {stride_length:.4f} m")
        else:
            print(f"Number of stride cycles: {effective_num_cycles}")
        print(f"ng per stage (first few): {ng[:6]} ...")
        print("=" * 70)

        # Solve
        solve_start = time.perf_counter()
        sol = opti.solve()
        solve_time = time.perf_counter() - solve_start
        solver_stats_raw = sol.stats()
        solver_stats = _json_safe(solver_stats_raw)
        solver_success = bool(solver_stats_raw.get("success", True))
        solver_status = _json_safe(solver_stats_raw.get("return_status"))
        solver_iteration_count = _solver_iteration_count(solver_stats_raw)
        final_objective_value = float(sol.value(J))
        print("\n✓ Optimization successful!")

        q_sol = [np.asarray(sol.value(get_q(x[k])), dtype=float).reshape(-1) for k in range(N)]
        v_sol = [np.asarray(sol.value(get_v(x[k])), dtype=float).reshape(-1) for k in range(N)]
        tau_sol = [np.asarray(sol.value(get_tau(u[k])), dtype=float).reshape(-1) for k in range(N)]
        f1_sol = [np.asarray(sol.value(get_f1(u[k])), dtype=float).reshape(-1) for k in range(N)]
        f2_sol = [np.asarray(sol.value(get_f2(u[k])), dtype=float).reshape(-1) for k in range(N)]
        q_terminal_sol = np.asarray(sol.value(q_terminal_expr), dtype=float).reshape(-1)
        v_terminal_sol = np.asarray(sol.value(v_terminal_expr), dtype=float).reshape(-1)

        contact_forces = {
            foot_name: np.zeros((N, 3), dtype=float)
            for foot_name in foot_frames
        }
        contact_active = {
            foot_name: np.zeros(N, dtype=bool)
            for foot_name in foot_frames
        }
        for k in range(N):
            stance_pair = stance_pair_of(k)
            contact_forces[stance_pair[0]][k] = f1_sol[k]
            contact_forces[stance_pair[1]][k] = f2_sol[k]
            contact_active[stance_pair[0]][k] = True
            contact_active[stance_pair[1]][k] = True

        print(f"\nInitial base x: {q_sol[0][0]:.4f} m, final base x: {q_sol[-1][0]:.4f} m")
        avg_speed = (q_sol[-1][0] - q_sol[0][0]) / total_time
        print(f"Average forward speed over horizon: {avg_speed:.4f} m/s (target: {v_desired} m/s)")
        print(f"Base height range: [{min(q[2] for q in q_sol):.4f}, {max(q[2] for q in q_sol):.4f}] m "
              f"(nominal: {nominal_base_height:.4f} m)")

        results = {
            "q": [q.tolist() for q in q_sol],
            "v": [v.tolist() for v in v_sol],
            "tau": [t.tolist() for t in tau_sol],
            "torque": [t.tolist() for t in tau_sol],
            "f1": [f.tolist() for f in f1_sol],
            "f2": [f.tolist() for f in f2_sol],
            "contact_forces": {
                foot_name: force_values.tolist()
                for foot_name, force_values in contact_forces.items()
            },
            "contact_force_trajectories": {
                foot_name: force_values.tolist()
                for foot_name, force_values in contact_forces.items()
            },
            "contact_active": {
                foot_name: active_values.tolist()
                for foot_name, active_values in contact_active.items()
            },
            "q_terminal": q_terminal_sol.tolist(),
            "v_terminal": v_terminal_sol.tolist(),
            "terminal_state": {
                "q": q_terminal_sol.tolist(),
                "v": v_terminal_sol.tolist(),
                "time": total_time,
            },
            "solver_success": solver_success,
            "solver_iteration_count": solver_iteration_count,
            "solve_time": solve_time,
            "final_objective_value": final_objective_value,
            "solver_status": solver_status,
            "solver_stats": solver_stats,
            "error_message": None,
            **result_metadata,
        }
        _write_results(results, result_path)
        print(f"\n✓ Results saved to {result_path}")
        return results

    except Exception as e:
        solve_time = (
            time.perf_counter() - solve_start
            if solve_start is not None
            else None
        )
        if opti is not None:
            try:
                solver_stats = _json_safe(opti.stats())
            except Exception:
                solver_stats = {}

        failure_status = (
            solver_stats.get("return_status")
            if isinstance(solver_stats, dict)
            else None
        )
        results = {
            "q": [],
            "v": [],
            "tau": [],
            "torque": [],
            "f1": [],
            "f2": [],
            "contact_forces": {foot_name: [] for foot_name in foot_frames},
            "contact_force_trajectories": {
                foot_name: []
                for foot_name in foot_frames
            },
            "contact_active": {foot_name: [] for foot_name in foot_frames},
            "q_terminal": None,
            "v_terminal": None,
            "terminal_state": None,
            "solver_success": False,
            "solver_iteration_count": (
                _solver_iteration_count(solver_stats)
                if isinstance(solver_stats, dict)
                else None
            ),
            "solve_time": solve_time,
            "final_objective_value": None,
            "solver_status": failure_status,
            "solver_stats": solver_stats,
            "error_message": str(e),
            **result_metadata,
        }
        if save_failure_result:
            try:
                _write_results(results, result_path)
                print(
                    "\n✗ Optimization failed; "
                    f"failure record saved to {result_path}: {e}"
                )
            except Exception as write_error:
                print(f"\n✗ Optimization failed: {e}")
                print(
                    "✗ Failure record could not be saved to "
                    f"{result_path}: {write_error}"
                )
        traceback.print_exc()
        if raise_on_failure:
            raise
        return results

    finally:
        # CasADi graphs can retain substantial native memory unless all Python
        # references from the just-finished solve are removed promptly.
        del sol
        del opti
        del x
        del u
        del J
        del dyn_pairA
        del dyn_pairB
        del q_terminal_expr
        del v_terminal_expr
        del q_sol
        del v_sol
        del tau_sol
        del f1_sol
        del f2_sol
        del q_terminal_sol
        del v_terminal_sol
        del contact_forces
        del contact_active
        gc.collect()


def _parse_args():
    """Parse optional command-line overrides while retaining the legacy defaults."""
    parser = argparse.ArgumentParser(description="Solve the quadruped trotting OCP.")
    parser.add_argument("--n-step", type=int, default=N_step, help="Stages per half-cycle.")
    parser.add_argument("--dt-fixed", type=float, default=dt_fixed, help="Integration timestep in seconds.")
    parser.add_argument(
        "--formulation",
        choices=("fatrop_finite_cycle", "ipopt_periodic"),
        default=FORMULATION,
    )
    parser.add_argument("--num-cycles", type=int, default=NUM_CYCLES)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--case-name", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    solve_trot_ocp(
        N_step=args.n_step,
        dt_fixed=args.dt_fixed,
        formulation=args.formulation,
        num_cycles=args.num_cycles,
        output_path=args.output_path,
        case_name=args.case_name,
    )
