from robots.ur.config import (
    DEFAULT_URDF_PATH,
    MESH_DIRS,
    DEFAULT_EE_NAME,
    DEFAULT_TORQUE_LIMIT,
    DEFAULT_IGNORE_GRAVITY,
)

from traj_opt.robot_model_pinocchio import RobotModelPinocchio


print("URDF_PATH =", DEFAULT_URDF_PATH)
print("MESH_DIRS =", MESH_DIRS)
print("EE_NAME =", DEFAULT_EE_NAME)

robot = RobotModelPinocchio(
    urdf_path=DEFAULT_URDF_PATH,
    mesh_dirs=MESH_DIRS,
    end_effector_name=DEFAULT_EE_NAME,
    torque_limit=DEFAULT_TORQUE_LIMIT,
    ignore_gravity=DEFAULT_IGNORE_GRAVITY,
)

robot.print_summary()

q0 = robot.zero_configuration()

print("EE position at q0 =", robot.end_effector_position(q0))
print("Mass matrix shape =", robot.mass_matrix(q0).shape)