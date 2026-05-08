import time  # Imports Python's time module so we can slow down animation using time.sleep().

import numpy as np  # Imports NumPy for vectors, arrays, norms, and trajectory calculations.

import pinocchio as pin  # Imports Pinocchio, the robotics library used for kinematics and geometry.

from pinocchio.robot_wrapper import RobotWrapper  # Imports RobotWrapper so we can load the UR5 directly from its URDF.

from pinocchio.utils import zero  # Imports zero(), which creates zero vectors of the required size.

from scipy.optimize import minimize  # Imports SciPy's optimizer, used here to solve the inverse-kinematics problem.


urdf_path = "/opt/openrobots/share/example-robot-data/robots/ur_description/urdf/ur5_robot.urdf"  # Stores the correct UR5 URDF path found on your system.

mesh_dir = "/opt/openrobots/share"  # Stores the correct mesh search root for package://example-robot-data/... paths.

robot = RobotWrapper.BuildFromURDF(  # Loads the UR5 model, visual model, and collision model from the URDF.
    urdf_path,  # Passes the URDF file path to Pinocchio.
    [mesh_dir]  # Passes the mesh search directory as a list.
)

model = robot.model  # Stores the robot's fixed kinematic/dynamic structure.

data = robot.data  # Stores temporary computation results used by Pinocchio algorithms.

visual_model = robot.visual_model  # Stores the visual geometry model used for display.

collision_model = robot.collision_model  # Stores the collision geometry model used for collision checking.


print("nq =", robot.nq)  # Prints the size of the robot configuration vector.

print("nv =", robot.nv)  # Prints the size of the robot velocity vector.

print("Joint names:")  # Prints a heading before listing joint names.

for name in model.names:  # Loops through every joint name in the robot model.
    print(name)  # Prints the current joint name.


desired_ee_name = "wrist_3_joint"  # Stores the preferred end-effector joint name for the UR5.

if desired_ee_name in model.names:  # Checks whether the preferred end-effector joint exists in the loaded model.
    ee_name = desired_ee_name  # Uses wrist_3_joint if it exists.
else:  # Runs this branch if wrist_3_joint is not found.
    ee_name = model.names[-1]  # Uses the last joint in the model as a fallback end-effector.

print("Using end-effector joint:", ee_name)  # Prints which joint is being used as the end-effector.

end_effector_joint_id = robot.index(ee_name)  # Converts the end-effector joint name into its internal Pinocchio joint ID.


robot.initViewer(loadModel=True)  # Connects Python to Gepetto Viewer and loads the robot meshes.


target = np.array([0.5, 0.1, 0.2])  # Defines the 3D target position of the sphere in the world frame.

sphere_radius = 0.04  # Defines the radius of the target sphere.

sphere_color = [1.0, 0.2, 0.2, 1.0]  # Defines the sphere color as RGBA: red, green, blue, alpha.

robot.viewer.gui.addSphere("world/sphere", sphere_radius, sphere_color)  # Adds a small sphere object to Gepetto Viewer.

robot.viewer.gui.applyConfiguration(  # Places the sphere at the target position.
    "world/sphere",  # Selects the sphere object in the Gepetto scene tree.
    (target[0], target[1], target[2], 1.0, 0.0, 0.0, 0.0)  # Sets x,y,z and identity quaternion qw,qx,qy,qz.
)

robot.viewer.gui.refresh()  # Refreshes the viewer so the sphere appears.


q0 = zero(robot.nq)  # Creates the initial robot configuration, with all joint angles equal to zero.

robot.display(q0)  # Displays the robot in the initial zero configuration.

time.sleep(1.0)  # Pauses for one second so you can see the initial robot pose and target sphere.


placement_at_q0 = robot.placement(q0, end_effector_joint_id)  # Computes the end-effector SE3 pose at q0.

print("End-effector placement at q=0:")  # Prints a label for the q0 end-effector placement.

print(placement_at_q0)  # Prints the SE3 placement, containing rotation and translation.


def end_effector_position(q):  # Defines a function that returns the end-effector position for a given configuration q.
    placement = robot.placement(q, end_effector_joint_id)  # Computes the SE3 pose of the end-effector joint at configuration q.
    position = placement.translation  # Extracts only the translation part of the SE3 pose.
    return position  # Returns the 3D position of the end-effector.


def ik_cost(q):  # Defines the scalar cost function minimized by the inverse-kinematics optimizer.
    ee_pos = end_effector_position(q)  # Computes the current end-effector position for this candidate q.
    position_error = ee_pos - target  # Computes the vector error between the end-effector and the target sphere.
    position_cost = np.dot(position_error, position_error)  # Computes the squared distance error to the target.
    regularization_cost = 1e-4 * np.dot(q - q0, q - q0)  # Adds a small penalty to avoid unnecessarily large joint motion.
    total_cost = position_cost + regularization_cost  # Combines target-reaching cost and regularization cost.
    return total_cost  # Returns the scalar cost to SciPy's optimizer.


def smooth_step(s):  # Defines a smoothing function for interpolation.
    return 3.0 * s**2 - 2.0 * s**3  # Maps s from 0 to 1 with zero velocity at start and end.


def animate_robot_only(q_start, q_goal, number_of_samples, delay):  # Defines animation for robot motion without moving the object.
    for s in np.linspace(0.0, 1.0, number_of_samples):  # Loops over evenly spaced values from 0 to 1.
        alpha = smooth_step(s)  # Converts linear time s into smooth interpolation parameter alpha.
        q = (1.0 - alpha) * q_start + alpha * q_goal  # Interpolates smoothly between start and goal configurations.
        robot.display(q)  # Displays the robot at the current interpolated configuration.
        robot.viewer.gui.refresh()  # Refreshes Gepetto Viewer.
        time.sleep(delay)  # Pauses briefly so the animation is visible.


def animate_robot_with_sphere(q_start, q_goal, number_of_samples, delay):  # Defines animation where the sphere sticks to the end-effector.
    for s in np.linspace(0.0, 1.0, number_of_samples):  # Loops over evenly spaced values from 0 to 1.
        alpha = smooth_step(s)  # Converts linear time s into smooth interpolation parameter alpha.
        q = (1.0 - alpha) * q_start + alpha * q_goal  # Interpolates smoothly between start and goal configurations.
        robot.display(q)  # Displays the robot at the current interpolated configuration.
        ee_pos = end_effector_position(q)  # Computes the current end-effector position.
        robot.viewer.gui.applyConfiguration(  # Moves the sphere to the end-effector position.
            "world/sphere",  # Selects the sphere object in Gepetto Viewer.
            (ee_pos[0], ee_pos[1], ee_pos[2], 1.0, 0.0, 0.0, 0.0)  # Sets sphere position and identity orientation.
        )
        robot.viewer.gui.refresh()  # Refreshes the viewer so both robot and sphere update.
        time.sleep(delay)  # Pauses briefly so the animation is visible.


result = minimize(  # Calls SciPy's optimizer to solve the inverse-kinematics problem.
    ik_cost,  # Passes the objective function to minimize.
    q0,  # Uses the zero configuration as the initial guess.
    method="BFGS",  # Uses the BFGS optimization method.
    options={"maxiter": 1000, "disp": True}  # Sets maximum iterations and prints optimization progress.
)

q_grasp = result.x  # Extracts the optimized robot configuration from the solver result.

print("IK success:", result.success)  # Prints whether the optimizer believes it converged successfully.

print("Final IK cost:", result.fun)  # Prints the final cost value after optimization.

print("q_grasp:", q_grasp)  # Prints the joint configuration that reaches the sphere.

print("End-effector position:", end_effector_position(q_grasp))  # Prints the final end-effector position.

print("Target position:", target)  # Prints the target sphere position.


animate_robot_only(q0, q_grasp, 120, 0.03)  # Smoothly animates the picking/reaching motion from q0 to q_grasp.

time.sleep(0.5)  # Pauses briefly at the grasping pose.


q_start = q_grasp.copy()  # Uses the grasping configuration as the starting point for the place trajectory.

q_end = q_grasp + np.array([0.4, -0.3, 0.2, -0.4, 0.3, -0.2])  # Defines an arbitrary final configuration for the place motion.

animate_robot_with_sphere(q_start, q_end, 200, 0.03)  # Smoothly animates the placing motion while the sphere sticks to the end-effector.
