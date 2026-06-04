"""
contact_schedule.py

Provides contact schedules for quadruped locomotion.

For the first implementation we use a fixed trot gait:

Phase 0:
    FR + RL stance
    FL + RR swing

Phase 1:
    FL + RR stance
    FR + RL swing
"""

from __future__ import annotations

from typing import Sequence


class ContactSchedule:
    """
    Fixed trot contact schedule.

    The schedule is indexed by OCP node number k.

    Example:

        phase 0:
            FR RL = stance
            FL RR = swing

        phase 1:
            FL RR = stance
            FR RL = swing
    """

    def __init__(
        self,
        foot_names: Sequence[str],
        nodes_per_phase: int,
    ) -> None:
        """
        Initializes the contact schedule.

        Parameters
        ----------
        foot_names
            Registered contact frame names.

        nodes_per_phase
            Number of OCP nodes spent in each trot phase.
        """

        self.foot_names = list(foot_names)

        self.nodes_per_phase = int(nodes_per_phase)

        if self.nodes_per_phase <= 0:
            raise ValueError(
                "nodes_per_phase must be positive."
            )

        required_feet = {
            "FR_calf",
            "FL_calf",
            "RR_calf",
            "RL_calf",
        }

        if set(self.foot_names) != required_feet:
            raise ValueError(
                "Fixed trot schedule expects "
                "FR_calf, FL_calf, RR_calf, RL_calf."
            )

    def phase_id(
        self,
        k: int,
    ) -> int:
        """
        Returns trot phase index.

        Returns
        -------
        0
            FR + RL stance.

        1
            FL + RR stance.
        """

        if k < 0:
            raise ValueError(
                "k must be nonnegative."
            )

        return (
            k // self.nodes_per_phase
        ) % 2

    def get_stance_feet(
        self,
        k: int,
    ) -> list[str]:
        """
        Returns feet in stance at node k.
        """

        phase = self.phase_id(k)

        if phase == 0:

            return [
                "FR_calf",
                "RL_calf",
            ]

        return [
            "FL_calf",
            "RR_calf",
        ]

    def get_swing_feet(
        self,
        k: int,
    ) -> list[str]:
        """
        Returns feet in swing at node k.
        """

        phase = self.phase_id(k)

        if phase == 0:

            return [
                "FL_calf",
                "RR_calf",
            ]

        return [
            "FR_calf",
            "RL_calf",
        ]

    def is_in_contact(
        self,
        foot_name: str,
        k: int,
    ) -> bool:
        """
        Checks whether a foot is in contact at node k.
        """

        return (
            foot_name
            in self.get_stance_feet(k)
        )

    def number_of_stance_feet(
        self,
        k: int,
    ) -> int:
        """
        Returns number of stance feet.
        """

        return len(
            self.get_stance_feet(k)
        )

    def number_of_swing_feet(
        self,
        k: int,
    ) -> int:
        """
        Returns number of swing feet.
        """

        return len(
            self.get_swing_feet(k)
        )

    def print_schedule(
        self,
        start_node: int,
        end_node: int,
    ) -> None:
        """
        Prints schedule information.
        """

        for k in range(
            start_node,
            end_node + 1,
        ):

            print(
                f"k={k} "
                f"phase={self.phase_id(k)} "
                f"stance={self.get_stance_feet(k)} "
                f"swing={self.get_swing_feet(k)}"
            )