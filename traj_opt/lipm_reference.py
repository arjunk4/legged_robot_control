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

from __future__ import annotations  # Enables postponed evaluation of type hints.

from dataclasses import dataclass  # Imports dataclass decorator.

import numpy as np  # Imports NumPy.

from traj_opt.contact_schedule import ContactSchedule  # Imports contact schedule.


@dataclass
class COMReference:
    """
    Stores COM reference trajectory.
    """

    position: np.ndarray  # Stores COM position trajectory.
    velocity: np.ndarray  # Stores COM velocity trajectory.
    acceleration: np.ndarray  # Stores COM acceleration trajectory.


@dataclass
class FootstepReference:
    """
    Stores footstep trajectory.
    """

    foot_positions: dict[str, np.ndarray]  # Stores desired foot locations.


@dataclass
class SwingFootReference:
    """
    Stores swing-foot trajectory.
    """

    foot_positions: dict[str, np.ndarray]  # Stores swing-foot trajectories.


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
        self,  # Refers to current object.
        contact_schedule: ContactSchedule,  # Receives contact schedule.
        foot_names: list[str],  # Receives contact frame names.
        dt: float,  # Receives timestep.
        horizon_nodes: int,  # Receives horizon length.
    ) -> None:  # Returns nothing.
        """
        Initializes generator.
        """

        self.contact_schedule = contact_schedule  # Stores contact schedule.

        self.foot_names = list(foot_names)  # Stores foot names.

        self.dt = float(dt)  # Stores timestep.

        self.horizon_nodes = int(horizon_nodes)  # Stores horizon length.

        if self.dt <= 0.0:  # Checks timestep validity.
            raise ValueError(  # Raises exception if invalid.
                "dt must be positive."
            )

        if self.horizon_nodes <= 0:  # Checks horizon validity.
            raise ValueError(  # Raises exception if invalid.
                "horizon_nodes must be positive."
            )

    def generate_com_reference(
        self,  # Refers to current object.
        initial_com_position: np.ndarray,  # Receives initial COM position.
        desired_forward_velocity: float,  # Receives desired forward velocity.
        com_height: float,  # Receives desired COM height.
    ) -> COMReference:  # Returns COM reference.
        """
        Generates simple COM reference.

        COM moves forward at constant velocity.
        """

        position = np.zeros(  # Allocates COM position trajectory.
            (
                self.horizon_nodes,
                3,
            )
        )

        velocity = np.zeros(  # Allocates COM velocity trajectory.
            (
                self.horizon_nodes,
                3,
            )
        )

        acceleration = np.zeros(  # Allocates COM acceleration trajectory.
            (
                self.horizon_nodes,
                3,
            )
        )

        for k in range(self.horizon_nodes):  # Iterates through horizon.

            t = k * self.dt  # Computes current time.

            position[k, 0] = (  # Updates x-position.
                initial_com_position[0]
                + desired_forward_velocity * t
            )

            position[k, 1] = (  # Keeps y-position constant.
                initial_com_position[1]
            )

            position[k, 2] = (  # Keeps COM height constant.
                com_height
            )

            velocity[k, 0] = (  # Sets constant forward velocity.
                desired_forward_velocity
            )

        return COMReference(  # Returns COM reference.
            position=position,
            velocity=velocity,
            acceleration=acceleration,
        )

    def generate_footstep_reference(
        self,  # Refers to current object.
        initial_foot_positions: dict[str, np.ndarray],  # Receives initial foot locations.
        step_length: float,  # Receives step length.
    ) -> FootstepReference:  # Returns footstep reference.
        """
        Generates desired stance-foot locations.

        Swing feet advance by one step length
        whenever they enter a new stance phase.
        """

        foot_positions = {}  # Allocates footstep dictionary.

        for foot in self.foot_names:  # Iterates through feet.

            foot_positions[foot] = np.zeros(  # Allocates foot trajectory.
                (
                    self.horizon_nodes,
                    3,
                )
            )

            current_position = np.asarray(  # Copies current foot position.
                initial_foot_positions[foot],
                dtype=float,
            ).copy()

            previous_contact = self.contact_schedule.is_in_contact(  # Checks initial contact state.
                foot,
                0,
            )

            foot_positions[foot][0] = (  # Stores first foot position.
                current_position
            )

            for k in range(  # Iterates through horizon.
                1,
                self.horizon_nodes,
            ):

                current_contact = (  # Checks current contact state.
                    self.contact_schedule.is_in_contact(
                        foot,
                        k,
                    )
                )

                if (  # Detects swing-to-stance transition.
                    current_contact
                    and not previous_contact
                ):

                    current_position = (  # Copies current position.
                        current_position.copy()
                    )

                    current_position[0] += (  # Advances foot forward.
                        step_length
                    )

                foot_positions[foot][k] = (  # Stores foot position.
                    current_position
                )

                previous_contact = (  # Updates contact state.
                    current_contact
                )

        return FootstepReference(  # Returns footstep reference.
            foot_positions=foot_positions,
        )

    def generate_swing_foot_reference(
        self,  # Refers to current object.
        footstep_reference: FootstepReference,  # Receives footstep reference.
        swing_height: float,  # Receives desired swing height.
    ) -> SwingFootReference:  # Returns swing-foot reference.
        """
        Generates swing-foot trajectories.

        Uses a simple parabola.
        """

        foot_positions = {}  # Allocates swing trajectory dictionary.

        for foot in self.foot_names:  # Iterates through feet.

            reference = (  # Retrieves footstep reference.
                footstep_reference.foot_positions[
                    foot
                ]
            )

            swing_reference = (  # Copies reference trajectory.
                reference.copy()
            )

            for k in range(  # Iterates through horizon.
                self.horizon_nodes
            ):

                if not self.contact_schedule.is_in_contact(  # Checks swing phase.
                    foot,
                    k,
                ):

                    phase = (  # Computes normalized swing phase.
                        (
                            k
                            % self.contact_schedule.nodes_per_phase
                        )
                        / self.contact_schedule.nodes_per_phase
                    )

                    swing_reference[k, 2] += (  # Adds parabolic foot clearance.
                        4.0
                        * swing_height
                        * phase
                        * (1.0 - phase)
                    )

            foot_positions[foot] = (  # Stores swing trajectory.
                swing_reference
            )

        return SwingFootReference(  # Returns swing-foot reference.
            foot_positions=foot_positions,
        )