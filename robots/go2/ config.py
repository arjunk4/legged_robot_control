from pathlib import Path
import numpy as np

ROBOT_DIR = Path(__file__).resolve().parent

DESCRIPTION_DIR = (
    ROBOT_DIR
    / "example-robot-data"
    / "robots"
    / "go2_description"
)

MESH_DIRS = [ROBOT_DIR]

DEFAULT_URDF_PATH = DESCRIPTION_DIR / "urdf" / "go2.urdf"

DEFAULT_EE_NAME = None

DEFAULT_Q_START = None
DEFAULT_V_START = None

DEFAULT_TORQUE_LIMIT = 50.0
DEFAULT_VELOCITY_LIMIT = 10.0
DEFAULT_IGNORE_GRAVITY = False