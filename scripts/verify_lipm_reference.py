"""
verify_lipm_reference.py
"""

import numpy as np

from robots.quadruped.config import FOOT_FRAME_NAMES

from traj_opt.contact_schedule import ContactSchedule
from traj_opt.lipm_reference import LIPMReferenceGenerator


schedule = ContactSchedule(
    foot_names=FOOT_FRAME_NAMES,
    nodes_per_phase=20,
)

generator = LIPMReferenceGenerator(
    contact_schedule=schedule,
    foot_names=FOOT_FRAME_NAMES,
    dt=0.02,
    horizon_nodes=100,
)

com_reference = (
    generator.generate_com_reference(
        initial_com_position=np.array(
            [0.0, 0.0, 0.30]
        ),
        desired_forward_velocity=0.25,
        com_height=0.30,
    )
)

initial_feet = {
    "FR_calf": np.array(
        [0.20, -0.13, 0.0]
    ),
    "FL_calf": np.array(
        [0.20, 0.13, 0.0]
    ),
    "RR_calf": np.array(
        [-0.20, -0.13, 0.0]
    ),
    "RL_calf": np.array(
        [-0.20, 0.13, 0.0]
    ),
}

footstep_reference = (
    generator.generate_footstep_reference(
        initial_foot_positions=initial_feet,
        step_length=0.10,
    )
)

swing_reference = (
    generator.generate_swing_foot_reference(
        footstep_reference=footstep_reference,
        swing_height=0.05,
    )
)

print(
    "COM trajectory shape:",
    com_reference.position.shape,
)

print(
    "FR trajectory shape:",
    swing_reference.foot_positions[
        "FR_calf"
    ].shape,
)