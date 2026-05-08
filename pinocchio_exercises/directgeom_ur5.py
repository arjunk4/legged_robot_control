import time  # Imports Python's time module so we can pause the animation.

import numpy as np  # Imports NumPy for arrays, vectors, and interpolation.

import pinocchio as pin  # Imports Pinocchio for robot kinematics and geometry.

from pinocchio.robot_wrapper import RobotWrapper  # Imports RobotWrapper to load the robot from a URDF.

from pinocchio.utils import zero  # Imports zero() to create zero configuration vectors.


urdf_path = "/opt/openrobots/share/ur5_description/urdf/ur5_robot.urdf"  # Stores the URDF file path of the UR5 robot.

mesh_dir = "/opt/openrobots/share/example-robot-data/robots"  # Stores the folder where robot mesh files are searched.

robot = RobotWrapper.BuildFromURDF(  # Loads the robot model from the URDF file.
    urdf_path,  # Gives Pinocchio the URDF path.
    [mesh_dir],  # Gives Pinocchio the mesh search directory as a list.
    pin.JointModelFixed()  # Makes the robot base fixed to the world.
)

model = robot.model  # Gets the robot's kinematic/dynamic model.

data = robot.data  # Gets the robot's data object used to store computed results.

visual_model = robot.visual_model  # Gets the visual geometry model used for display.

collision_model = robot.collision_model  # Gets the collision geometry model used for collision checking.


print("nq =", robot.nq)  # Prints the size of the robot configuration vector.

print("nv =", robot.nv)  # Prints the size of the robot velocity vector.

print("Joint names:")  # Prints a heading before listing joint names.

for name in model.names:  # Loops through every joint name in the robot model.
    print(name)  # Prints the current joint name.


desired_ee_name = "wrist_3_joint"  # Stores the preferred end-effector joint name from the exercise.

if desired_ee_name in model.names:  # Checks whether this joint name exists in the loaded URDF model.
    ee_name = desired_ee_name  # Uses wrist_3_joint if it exists.
else:  # Runs this branch if wrist_3_joint is not found.
    ee_name = model.names[-1]  # Uses the last joint in the model as a fallback end-effector joint.

print("Using end-effector joint:", ee_name)  # Prints which joint will be used as the end effector.

ee_id = robot.index(ee_name)  # Converts the selected joint name into its internal Pinocchio joint ID.


robot.initViewer(loadModel=True)  # Connects to Gepetto Viewer and loads the robot visual model.

q = zero(robot.nq)  # Creates the zero configuration of the robot.

robot.display(q)  # Displays the robot at the zero configuration.

time.sleep(1)  # Waits for one second so the zero pose is visible.


placement = robot.placement(q, ee_id)  # Computes the selected end-effector joint placement at configuration q.

print("End-effector placement at q=0:")  # Prints a label for the placement output.

print(placement)  # Prints the SE3 placement, containing rotation and translation.


target = np.array([0.5, 0.1, 0.2])  # Defines the target position where the sphere should be displayed.

rgbt = [1.0, 0.2, 0.2, 1.0]  # Defines the sphere color as red-ish RGBA values.

robot.viewer.gui.addSphere("world/target", 0.04, rgbt)  # Adds a sphere named world/target to Gepetto Viewer.

robot.viewer.gui.applyConfiguration(  # Applies a position and orientation to the sphere.
    "world/target",  # Selects the sphere object in the viewer.
    (target[0], target[1], target[2], 1.0, 0.0, 0.0, 0.0)  # Sets x,y,z and identity quaternion qw,qx,qy,qz.
)

robot.viewer.gui.refresh()  # Refreshes Gepetto Viewer so the sphere appears.


q_start = zero(robot.nq)  # Sets the animation starting configuration to zero.

q_end = np.array([0.5, -0.8, 0.8, -0.5, 0.3, 0.2])  # Defines the final joint configuration for animation.

for s in np.linspace(0, 1, 100):  # Creates 100 interpolation values between 0 and 1.
    q = (1 - s) * q_start + s * q_end  # Computes a straight-line interpolation in configuration space.
    robot.display(q)  # Displays the robot at the current interpolated configuration.
    time.sleep(0.03)  # Waits briefly so the animation is visible.
