from pathlib import Path
import numpy as np

ROBOT_DIR = Path(__file__).resolve().parent

DESCRIPTION_DIR = (
    ROBOT_DIR
    / "example-robot-data"
    / "robots"
    / "ur_description"
)

MESH_DIRS = [ROBOT_DIR]

UR3_URDF = DESCRIPTION_DIR / "urdf" / "ur3_robot.urdf"
UR5_URDF = DESCRIPTION_DIR / "urdf" / "ur5_robot.urdf"
UR10_URDF = DESCRIPTION_DIR / "urdf" / "ur10_robot.urdf"

DEFAULT_URDF_PATH = UR5_URDF
DEFAULT_EE_NAME = "wrist_3_joint"

DEFAULT_Q_START = np.zeros(6)
DEFAULT_V_START = np.zeros(6)

DEFAULT_TARGET_POSITION = np.array([0.5, 0.1, 0.2])

DEFAULT_TORQUE_LIMIT = 100.0
DEFAULT_VELOCITY_LIMIT = 5.0
DEFAULT_IGNORE_GRAVITY = True