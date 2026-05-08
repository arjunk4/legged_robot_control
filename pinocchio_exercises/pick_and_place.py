import time  # Imports Python's time module so we can slow down animation using time.sleep().

import numpy as np  # Imports NumPy for vectors, arrays, norms, and trajectory calculations.

import pinocchio as pin  # Imports Pinocchio, the robotics library used for kinematics and geometry.

from pinocchio.utils import zero  # Imports a helper function that creates zero vectors of required size.

from scipy.optimize import minimize  # Imports an optimization solver used here to solve inverse kinematics.

from robot_descriptions.loaders.pinocchio import load_robot_description  # Imports helper to load UR5 into Pinocchio.


robot = load_robot_description("ur5_description")  # Loads the UR5 robot model, visual model, and collision model.

robot.initViewer(loadModel=True)  # Connects Python to Gepetto Viewer and loads the robot meshes into the viewer.

model = robot.model  # Stores the robot's fixed kinematic/dynamic structure.

data = robot.data  # Stores temporary computation results used by Pinocchio algorithms.

target = np.array([0.5, 0.1, 0.2])  # Defines the 3D target position of the sphere in the world frame.

sphere_radius = 0.04  # Defines the radius of the target sphere.

sphere_color = [1.0, 0.2, 0.2, 1.0]  # Defines the sphere color as RGBA: red, green, blue, transparency.

robot.viewer.gui.addSphere("world/sphere", sphere_radius, sphere_color)  # Adds a small sphere object to Gepetto Viewer.

robot.viewer.gui.applyConfiguration("world/sphere", (target[0], target[1], target[2], 1.0, 0.0, 0.0, 0.0))  # Places the sphere at the target position with identity orientation.

robot.viewer.gui.refresh()  # Refreshes Gepetto Viewer so the sphere appears at the target position.

q0 = zero(robot.nq)  # Creates the initial robot configuration, with all joint angles equal to zero.

robot.display(q0)  # Displays the robot in the initial zero configuration.

time.sleep(1.0)  # Pauses for one second so you can see the initial robot pose and target sphere.

end_effector_joint_id = 6  # Selects the UR5 end-effector joint ID used in the official exercise.

def end_effector_position(q):  # Defines a function that returns the end-effector position for a given configuration q.
    placement = robot.placement(q, end_effector_joint_id)  # Computes the SE3 pose of joint 6 at configuration q.
    position = placement.translation  # Extracts only the translation part of the SE3 pose.
    return position  # Returns the 3D position of the end-effector.


def ik_cost(q):  # Defines the cost function minimized by the inverse-kinematics optimizer.
    ee_pos = end_effector_position(q)  # Computes the current end-effector position for this q.
    position_error = ee_pos - target  # Computes the vector error between end-effector and target sphere.
    position_cost = np.dot(position_error, position_error)  # Computes squared distance error to the target.
    regularization_cost = 1e-4 * np.dot(q - q0, q - q0)  # Adds small penalty to avoid unnecessarily large joint motion.
    total_cost = position_cost + regularization_cost  # Combines target-reaching cost and regularization cost.
    return total_cost  # Returns scalar cost to the optimizer.


result = minimize(ik_cost, q0, method="BFGS", options={"maxiter": 1000, "disp": True})  # Solves IK by minimizing distance from end-effector to target.

q_grasp = result.x  # Extracts the optimized robot configuration from the solver result.

print("IK success:", result.success)  # Prints whether the optimizer believes it converged successfully.

print("Final IK cost:", result.fun)  # Prints the final cost value after optimization.

print("q_grasp:", q_grasp)  # Prints the joint configuration that reaches the sphere.

print("End-effector position:", end_effector_position(q_grasp))  # Prints the final end-effector position.

print("Target position:", target)  # Prints the target sphere position.

robot.display(q_grasp)  # Displays the robot in the grasping configuration.

time.sleep(1.0)  # Pauses so you can see the robot touching the sphere.

q_start = q_grasp.copy()  # Uses the grasping configuration as the starting point for the place trajectory.

q_end = q_grasp + np.array([0.4, -0.3, 0.2, -0.4, 0.3, -0.2])  # Defines an arbitrary final configuration for the robot trajectory.

number_of_samples = 200  # Defines how many animation frames will be shown.

for s in np.linspace(0.0, 1.0, number_of_samples):  # Loops over interpolation parameter s from 0 to 1.

    q = (1.0 - s) * q_start + s * q_end  # Computes a straight-line trajectory in configuration space.

    robot.display(q)  # Displays the robot at the current configuration q.

    ee_pos = end_effector_position(q)  # Recomputes the end-effector position at this instant.

    robot.viewer.gui.applyConfiguration("world/sphere", (ee_pos[0], ee_pos[1], ee_pos[2], 1.0, 0.0, 0.0, 0.0))  # Moves the sphere to the end-effector position so it sticks to the robot.

    robot.viewer.gui.refresh()  # Refreshes the viewer to show updated robot and sphere positions.

    time.sleep(0.03)  # Slows the loop so the motion is visible as an animation.
