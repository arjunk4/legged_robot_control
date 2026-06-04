"""
verify_trot_schedule.py
"""

from robots.quadruped.config import FOOT_FRAME_NAMES

from traj_opt.contact_schedule import ContactSchedule


schedule = ContactSchedule(
    foot_names=FOOT_FRAME_NAMES,
    nodes_per_phase=20,
)

schedule.print_schedule(
    start_node=0,
    end_node=60,
)