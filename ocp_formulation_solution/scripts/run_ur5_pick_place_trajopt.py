import time  # Imports time so we can pause during visualization.

import numpy as np  # Imports NumPy for arrays, vectors, and numerical operations.

from scipy.optimize import minimize  # Imports SciPy's constrained optimizer.

from robots.ur.config import (  # Imports UR robot-specific paths and constants.
    DEFAULT_URDF_PATH,  # UR5 URDF path from robots/ur/config.py.
    MESH_DIRS,  # Mesh search directory used by Pinocchio.
    DEFAULT_EE_NAME,  # End-effector joint/frame name.
    DEFAULT_TORQUE_LIMIT,  # Default torque bound.
    DEFAULT_IGNORE_GRAVITY,  # Whether gravity is ignored.
)

from traj_opt.robot_model_pinocchio import RobotModelPinocchio  # Imports Pinocchio robot wrapper.
from traj_opt.cost_function import CostFunction, CostTargets  # Imports OCP cost classes.
from traj_opt.constraint_set import ConstraintSet, BoundaryCondition  # Imports constraint classes.
from traj_opt.transcription_strategy import TranscriptionStrategy, TranscriptionConfig  # Imports multiple shooting.
from traj_opt.solver import Solver, SolverOptions  # Imports SciPy SLSQP solver.


# ---------------------------------------------------------------------
# 1. Define the OCP task
# ---------------------------------------------------------------------

target_position = np.array([0.50, 0.10, 0.20])  # Desired final end-effector position.

total_time = 1.0  # Total trajectory duration in seconds.

number_of_segments = 10  # Number of multiple-shooting intervals.

integrator = "rk4"  # Integration method used for dynamics continuity.

torque_limit = DEFAULT_TORQUE_LIMIT  # Motor torque limit used as input constraint.

ignore_gravity = DEFAULT_IGNORE_GRAVITY  # Ignore gravity to simplify first test.


# ---------------------------------------------------------------------
# 2. Load the UR5 robot model using Pinocchio
# ---------------------------------------------------------------------

robot_model = RobotModelPinocchio(  # Creates the robot model object.
    urdf_path=DEFAULT_URDF_PATH,  # Gives the URDF path.
    mesh_dirs=MESH_DIRS,  # Gives mesh search paths.
    end_effector_name=DEFAULT_EE_NAME,  # Selects wrist_3_joint as end-effector.
    torque_limit=torque_limit,  # Sets torque limits.
    ignore_gravity=ignore_gravity,  # Removes gravity from dynamics if True.
)

robot_model.print_summary()  # Prints robot dimensions, joint names, and end-effector info.


# ---------------------------------------------------------------------
# 3. Define initial state
# ---------------------------------------------------------------------

q_start = robot_model.zero_configuration()  # Initial joint position.

v_start = robot_model.zero_velocity()  # Initial joint velocity.

x_start = robot_model.make_state(q_start, v_start)  # Initial state x = [q, v].


# ---------------------------------------------------------------------
# 4. Define cost targets
# ---------------------------------------------------------------------

cost_targets = CostTargets(  # Creates the desired references for the cost function.
    q_ref=q_start,  # Running cost tries to stay near initial posture.
    v_ref=np.zeros(robot_model.nv),  # Running cost tries to keep velocity small.
    q_terminal_ref=None,  # We do not force a specific final joint posture.
    v_terminal_ref=np.zeros(robot_model.nv),  # We want the robot to stop at final time.
    target_position=target_position,  # Terminal cost tries to reach this EE position.
    target_orientation=None,  # Orientation target is not enforced in this first test.
)

cost_function = CostFunction(  # Creates the full cost function object.
    robot_model=robot_model,  # Gives access to FK for terminal position cost.
    targets=cost_targets,  # Provides desired state and target position.
)


# ---------------------------------------------------------------------
# 5. Define constraints
# ---------------------------------------------------------------------

boundary_conditions = BoundaryCondition(  # Creates task boundary constraints.
    x_initial=x_start,  # Fixes initial state.
    x_final=None,  # Does not force full final joint state.
    final_position=target_position,  # Enforces final end-effector position.
    final_orientation=None,  # Does not enforce final orientation.
)

constraint_set = ConstraintSet(  # Creates full OCP constraint object.
    robot_model=robot_model,  # Gives dynamics, FK, and limits.
    cost_function=cost_function,  # Gives cost function if needed later.
    boundary_conditions=boundary_conditions,  # Gives initial/final constraints.
)


# ---------------------------------------------------------------------
# 6. Transcribe continuous OCP using direct multiple shooting
# ---------------------------------------------------------------------

transcription_config = TranscriptionConfig(  # Creates transcription settings.
    N=number_of_segments,  # Number of shooting intervals.
    T=total_time,  # Total trajectory duration.
    integrator=integrator,  # Uses RK4 or Euler for integration.
)

transcription = TranscriptionStrategy(  # Creates multiple-shooting transcription.
    robot_model=robot_model,  # Gives robot dynamics.
    cost_function=cost_function,  # Gives running and terminal costs.
    constraint_set=constraint_set,  # Gives dynamics/path/boundary constraints.
    config=transcription_config,  # Gives N, T, dt, and integrator.
)


# ---------------------------------------------------------------------
# 7. Create a better initial guess using simple IK
# ---------------------------------------------------------------------

def simple_ik_cost(q):  # Defines a simple IK objective for the target.
    return robot_model.ik_position_cost(  # Uses FK-based position error.
        q=q,  # Candidate joint configuration.
        target_position=target_position,  # Desired end-effector position.
        q_regularization_reference=q_start,  # Keeps solution near q_start.
        regularization_weight=1e-4,  # Small regularization weight.
    )


ik_result = minimize(  # Solves simple IK before trajectory optimization.
    fun=simple_ik_cost,  # Objective is final EE position error.
    x0=q_start,  # Starts from zero configuration.
    method="BFGS",  # Uses unconstrained BFGS for simple IK initialization.
    options={"maxiter": 500, "disp": True},  # Sets solver options.
)

q_goal_guess = ik_result.x  # Extracts IK joint solution.

v_goal_guess = np.zeros(robot_model.nv)  # Desired final velocity guess is zero.

x_goal_guess = robot_model.make_state(q_goal_guess, v_goal_guess)  # Creates final state guess.

initial_guess = transcription.create_initial_guess(  # Creates multiple-shooting guess.
    x_initial=x_start,  # Starts from fixed initial state.
    x_final=x_goal_guess,  # Linearly interpolates toward IK result.
    u_initial=np.zeros(robot_model.nu),  # Starts with zero torque guess.
)


# ---------------------------------------------------------------------
# 8. Solve the finite-dimensional NLP
# ---------------------------------------------------------------------

nlp = transcription.transcribe(initial_guess=initial_guess)  # Builds solver-ready NLP.

solver_options = SolverOptions(  # Creates solver settings.
    max_iter=300,  # Maximum SLSQP iterations.
    tolerance=1e-5,  # Numerical convergence tolerance.
    display=True,  # Prints solver progress.
)

solver = Solver(  # Creates SciPy SLSQP solver.
    transcription=transcription,  # Gives multiple-shooting problem.
    options=solver_options,  # Gives solver options.
)

result = solver.solve()  # Solves the trajectory optimization problem.


# ---------------------------------------------------------------------
# 9. Check numerical result
# ---------------------------------------------------------------------

print("Solver success:", result.success)  # Prints whether SLSQP succeeded.

print("Solver message:", result.message)  # Prints solver termination message.

print("Final cost:", result.cost)  # Prints final objective value.

X_opt = result.X_opt  # Extracts optimized state trajectory.

U_opt = result.U_opt  # Extracts optimized torque trajectory.

q_final = X_opt[-1, : robot_model.nq]  # Extracts final joint position.

v_final = X_opt[-1, robot_model.nq :]  # Extracts final joint velocity.

ee_final = robot_model.end_effector_position(q_final)  # Computes final EE position.

position_error = ee_final - target_position  # Computes final target error.

print("Target position:", target_position)  # Prints desired target.

print("Final EE position:", ee_final)  # Prints achieved target.

print("Final position error:", position_error)  # Prints vector error.

print("Final position error norm:", np.linalg.norm(position_error))  # Prints scalar error.

print("Final velocity norm:", np.linalg.norm(v_final))  # Prints final stopping error.

print("Max torque used:", np.max(np.abs(U_opt)))  # Prints largest torque magnitude.

'''
# ---------------------------------------------------------------------
# 10. Visualize with Gepetto Viewer if available
# ---------------------------------------------------------------------

use_viewer = True  # Set False if running headless or without Gepetto.

if use_viewer:  # Runs visualization block only if enabled.
    try:  # Tries to initialize Gepetto.
        robot_model.init_viewer(load_model=True)  # Connects Python to Gepetto Viewer.

        for k in range(X_opt.shape[0]):  # Loops through optimized state nodes.
            q = X_opt[k, : robot_model.nq]  # Extracts joint configuration.
            robot_model.display(q)  # Displays the robot.
            time.sleep(0.08)  # Pauses for animation.

    except Exception as exc:  # Catches viewer errors.
        print("Visualization skipped because Gepetto failed:", exc)  # Prints reason.
'''
# ---------------------------------------------------------------------
# 10. Visualize with MuJoCo Viewer if available
# ---------------------------------------------------------------------

use_mujoco_viewer = True  # Set False if running headless or without GUI forwarding.

if use_mujoco_viewer:  # Runs MuJoCo visualization only if enabled.
    try:  # Tries to initialize and run MuJoCo visualization.

        mjcf_path = robot_model.convert_urdf_to_mjcf("ur5_mujoco_generated.xml")   # Creates a MuJoCo-safe URDF and converts it automatically.

        robot_model.init_mujoco(  # Initializes MuJoCo using the generated MJCF file.
            model_path=mjcf_path,  # Gives MuJoCo the converted MJCF model.
            render_mode="viewer",  # Opens the MuJoCo passive viewer window.
        )

        q_traj = X_opt[:, : robot_model.nq]  # Extracts optimized joint-position trajectory.

        v_traj = X_opt[:, robot_model.nq :]  # Extracts optimized joint-velocity trajectory.

        robot_model.mujoco_play_trajectory(  # Plays the optimized trajectory in MuJoCo.
            q_traj=q_traj,  # Sends joint-position trajectory to MuJoCo.
            v_traj=v_traj,  # Sends joint-velocity trajectory to MuJoCo.
            dt=0.08,  # Uses the same playback pause as the old Gepetto viewer block.
            realtime=True,  # Sleeps between frames so the viewer animation is visible.
        )

        input("Press Enter to close MuJoCo viewer...")  # Keeps viewer open until you press Enter.

        robot_model.close_mujoco_viewer()  # Closes the MuJoCo viewer cleanly.

    except Exception as exc:  # Catches MuJoCo viewer errors.
        print("MuJoCo visualization skipped because it failed:", exc)  # Prints reason.