"""
lipm_reference.py

Reference trajectory generation for quadruped walking.

This module generates:

1. COM reference trajectory
2. Footstep reference trajectory
3. Swing-foot reference trajectory

These references are used as:

LIPM / Centroidal Planner
            ↓
Reference Trajectory
            ↓
CasADi OCP
            ↓
Inverse-Dynamics Post-Processing
            ↓
MuJoCo Validation
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traj_opt.contact_schedule import ContactSchedule


@dataclass
class COMReference:
    """
    Stores COM reference trajectory.
    """

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray


@dataclass
class FootstepReference:
    """
    Stores footstep trajectory.
    """

    foot_positions: dict[str, np.ndarray]


@dataclass
class SwingFootReference:
    """
    Stores swing-foot trajectory.
    """

    foot_positions: dict[str, np.ndarray]


class LIPMReferenceGenerator:
    """
    Generates walking references.

    Assumptions:

    - Flat ground.
    - Fixed trot schedule.
    - Constant COM height.
    - Constant forward velocity.
    """

    def __init__(
        self,
        contact_schedule: ContactSchedule,
        foot_names: list[str],
        dt: float,
        horizon_nodes: int,
    ) -> None:
        """
        Initializes generator.
        """

        self.contact_schedule = contact_schedule

        self.foot_names = list(foot_names)

        self.dt = float(dt)

        self.horizon_nodes = int(horizon_nodes)

        if self.dt <= 0.0:
            raise ValueError(
                "dt must be positive."
            )

        if self.horizon_nodes <= 0:
            raise ValueError(
                "horizon_nodes must be positive."
            )

    def generate_com_reference(
        self,
        initial_com_position: np.ndarray,
        desired_forward_velocity: float,
        com_height: float,
    ) -> COMReference:
        """
        Generates simple COM reference.

        COM moves forward at constant velocity.
        """

        position = np.zeros(
            (
                self.horizon_nodes,
                3,
            )
        )

        velocity = np.zeros(
            (
                self.horizon_nodes,
                3,
            )
        )

        acceleration = np.zeros(
            (
                self.horizon_nodes,
                3,
            )
        )

        for k in range(self.horizon_nodes):

            t = k * self.dt

            position[k, 0] = (
                initial_com_position[0]
                + desired_forward_velocity * t
            )

            position[k, 1] = (
                initial_com_position[1]
            )

            position[k, 2] = (
                com_height
            )

            velocity[k, 0] = (
                desired_forward_velocity
            )

        return COMReference(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
        )

    def generate_footstep_reference(
        self,
        initial_foot_positions: dict[str, np.ndarray],
        step_length: float,
    ) -> FootstepReference:
        """
        Generates desired stance-foot locations.

        Swing feet advance by one step length
        whenever they enter a new stance phase.
        """

        foot_positions = {}

        for foot in self.foot_names:

            foot_positions[foot] = np.zeros(
                (
                    self.horizon_nodes,
                    3,
                )
            )

            current_position = np.asarray(
                initial_foot_positions[foot],
                dtype=float,
            ).copy()

            previous_contact = self.contact_schedule.is_in_contact(
                foot,
                0,
            )

            foot_positions[foot][0] = (
                current_position
            )

            for k in range(
                1,
                self.horizon_nodes,
            ):

                current_contact = (
                    self.contact_schedule.is_in_contact(
                        foot,
                        k,
                    )
                )

                if (
                    current_contact
                    and not previous_contact
                ):

                    current_position = (
                        current_position.copy()
                    )

                    current_position[0] += (
                        step_length
                    )

                foot_positions[foot][k] = (
                    current_position
                )

                previous_contact = (
                    current_contact
                )

        return FootstepReference(
            foot_positions=foot_positions,
        )

    def generate_swing_foot_reference(
        self,
        footstep_reference: FootstepReference,
        swing_height: float,
    ) -> SwingFootReference:
        """
        Generates swing-foot trajectories.

        Uses a simple parabola.
        """

        foot_positions = {}

        for foot in self.foot_names:

            reference = (
                footstep_reference.foot_positions[
                    foot
                ]
            )

            swing_reference = (
                reference.copy()
            )

            for k in range(
                self.horizon_nodes
            ):

                if not self.contact_schedule.is_in_contact(
                    foot,
                    k,
                ):

                    phase = (
                        (
                            k
                            % self.contact_schedule.nodes_per_phase
                        )
                        / self.contact_schedule.nodes_per_phase
                    )

                    swing_reference[k, 2] += (
                        4.0
                        * swing_height
                        * phase
                        * (1.0 - phase)
                    )

            foot_positions[foot] = (
                swing_reference
            )

        return SwingFootReference(
            foot_positions=foot_positions,
        )