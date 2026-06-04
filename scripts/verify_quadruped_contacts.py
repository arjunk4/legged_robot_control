from traj_opt.robot_model_pinocchio import RobotModelPinocchio
from robots.quadruped.config import *

robot = RobotModelPinocchio(
    model_path=MODEL_PATH,
    mesh_dirs=MESH_DIRS,
    base_velocity_dofs=BASE_VELOCITY_DOFS,
)

robot.register_contact_frames(
    FOOT_FRAME_NAMES
)

q = robot.zero_configuration()

for foot in FOOT_FRAME_NAMES:
    print(
        foot,
        robot.foot_position(q, foot),
    )