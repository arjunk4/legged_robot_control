import numpy as np

from robots.quadruped.config import FOOT_FRAME_NAMES
from traj_opt.contact_schedule import ContactSchedule
from traj_opt.lipm_reference import LIPMReferenceGenerator
from traj_opt.casadi_walk_ocp import QuadrupedCasadiModel, WalkingOCP


N = 50
dt = 0.02

schedule = ContactSchedule(
    foot_names=FOOT_FRAME_NAMES,
    nodes_per_phase=10,
)

reference_generator = LIPMReferenceGenerator(
    contact_schedule=schedule,
    foot_names=FOOT_FRAME_NAMES,
    dt=dt,
    horizon_nodes=N,
)

com_reference = reference_generator.generate_com_reference(
    initial_com_position=np.array([0.0, 0.0, 0.30]),
    desired_forward_velocity=0.15,
    com_height=0.30,
)

initial_feet = {
    "FR_calf": np.array([0.20, -0.13, 0.0]),
    "FL_calf": np.array([0.20, 0.13, 0.0]),
    "RR_calf": np.array([-0.20, -0.13, 0.0]),
    "RL_calf": np.array([-0.20, 0.13, 0.0]),
}

footstep_reference = reference_generator.generate_footstep_reference(
    initial_foot_positions=initial_feet,
    step_length=0.08,
)

swing_reference = reference_generator.generate_swing_foot_reference(
    footstep_reference=footstep_reference,
    swing_height=0.05,
)

model = QuadrupedCasadiModel(
    foot_names=FOOT_FRAME_NAMES,
    mass=12.0,
    com_height=0.30,
    friction_coefficient=0.6,
)

ocp = WalkingOCP(
    model=model,
    contact_schedule=schedule,
    com_reference=com_reference,
    swing_reference=swing_reference,
    dt=dt,
    horizon_nodes=N,
)

x0 = np.array([
    com_reference.position[0, 0],
    com_reference.position[0, 1],
    com_reference.velocity[0, 0],
    com_reference.velocity[0, 1],
    com_reference.position[0, 0],
    com_reference.position[0, 1],
])

ocp.build(x0=x0)

result = ocp.solve(
    ipopt_print_level=0,
    max_iter=300,
)

print("success =", result.success)
print("message =", result.message)
print("cost =", result.cost)
print("X shape =", result.X.shape)
print("U shape =", result.U.shape)
print("Lambda shape =", result.Lambda.shape)
print("first X =", result.X[0])
print("last X =", result.X[-1])
print("first Lambda =", result.Lambda[0])