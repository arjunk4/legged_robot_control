import time
import numpy as np
import pinocchio as pin
from pinocchio.utils import zero
from robot_descriptions.loaders.pinocchio import load_robot_description

# 1. Load robot
robot = load_robot_description("ur5_description")

model = robot.model
data = robot.data
visual_model = robot.visual_model
collision_model = robot.collision_model

print("nq =", robot.nq)
print("nv =", robot.nv)
print("Joint names:")
for name in model.names:
    print(name)

# 2. Connect to Gepetto Viewer
robot.initViewer(loadModel=True)

# 3. Display zero configuration
q = zero(robot.nq)
robot.display(q)
time.sleep(1)

# 4. Get end-effector joint placement
ee_name = "wrist_3_joint"
ee_id = robot.index(ee_name)

placement = robot.placement(q, ee_id)
print("End-effector placement at q=0:")
print(placement)

# 5. Add a target sphere
target = np.array([0.5, 0.1, 0.2])
rgbt = [1.0, 0.2, 0.2, 1.0]

robot.viewer.gui.addSphere("world/target", 0.04, rgbt)
robot.viewer.gui.applyConfiguration(
    "world/target",
    (target[0], target[1], target[2], 1.0, 0.0, 0.0, 0.0)
)
robot.viewer.gui.refresh()

# 6. Animate simple joint-space trajectory
q_start = zero(robot.nq)
q_end = np.array([0.5, -0.8, 0.8, -0.5, 0.3, 0.2])

for s in np.linspace(0, 1, 100):
    q = (1 - s) * q_start + s * q_end
    robot.display(q)
    time.sleep(0.03)
