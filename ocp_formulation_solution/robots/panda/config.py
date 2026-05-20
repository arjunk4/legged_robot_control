from pathlib import Path
import numpy as np

ROBOT_DIR = Path(__file__).resolve().parent

DESCRIPTION_DIR = (
    ROBOT_DIR
    / "example-robot-data"
    / "robots"
    / "panda_description"
)

MESH_DIRS = [ROBOT_DIR]

PANDA_URDF = DESCRIPTION_DIR / "urdf" / "panda.urdf"
PANDA_COLLISION_URDF = DESCRIPTION_DIR / "urdf" / "panda_collision.urdf"

DEFAULT_URDF_PATH = PANDA_URDF
DEFAULT_EE_NAME = None

DEFAULT_Q_START = None
DEFAULT_V_START = None

DEFAULT_TORQUE_LIMIT = 80.0
DEFAULT_VELOCITY_LIMIT = 5.0
DEFAULT_IGNORE_GRAVITY = True