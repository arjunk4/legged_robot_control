from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent

MODEL_PATH = _THIS_DIR / "a1_mjcf" / "a1.xml"

MUJOCO_SCENE_PATH = _THIS_DIR / "a1_mjcf" / "scene.xml"

MESH_DIRS = [
    _THIS_DIR / "a1_mjcf",
]

FOOT_FRAME_NAMES = [
    "FR_calf",
    "FL_calf",
    "RR_calf",
    "RL_calf",
]

BASE_FRAME_NAME = "trunk"

DEFAULT_TORQUE_LIMIT = 33.5

DEFAULT_IGNORE_GRAVITY = False

BASE_VELOCITY_DOFS = 6