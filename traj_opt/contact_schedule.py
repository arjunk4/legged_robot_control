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

from __future__ import annotations  # Enables postponed evaluation of type hints.

from typing import Sequence  # Imports Sequence type for list-like inputs.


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
        self,  # Refers to current object.
        foot_names: Sequence[str],  # Receives quadruped contact frame names.
        nodes_per_phase: int,  # Receives number of nodes per gait phase.
    ) -> None:  # Returns nothing.
        """
        Initializes the contact schedule.

        Parameters
        ----------
        foot_names
            Registered contact frame names.

        nodes_per_phase
            Number of OCP nodes spent in each trot phase.
        """

        self.foot_names = list(foot_names)  # Stores contact frame names as a list.

        self.nodes_per_phase = int(nodes_per_phase)  # Stores nodes per phase.

        if self.nodes_per_phase <= 0:  # Checks for invalid phase duration.
            raise ValueError(  # Raises exception if invalid.
                "nodes_per_phase must be positive."
            )

        required_feet = {  # Defines required contact frame names.
            "FR_calf",
            "FL_calf",
            "RR_calf",
            "RL_calf",
        }

        if set(self.foot_names) != required_feet:  # Verifies expected contact frames.
            raise ValueError(  # Raises exception if frames do not match.
                "Fixed trot schedule expects "
                "FR_calf, FL_calf, RR_calf, RL_calf."
            )

    def phase_id(
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> int:  # Returns phase index.
        """
        Returns trot phase index.

        Returns
        -------
        0
            FR + RL stance.

        1
            FL + RR stance.
        """

        if k < 0:  # Checks for invalid node index.
            raise ValueError(  # Raises exception if invalid.
                "k must be nonnegative."
            )

        return (  # Returns current gait phase.
            k // self.nodes_per_phase  # Computes current phase block.
        ) % 2  # Alternates between phase 0 and phase 1.

    def get_stance_feet(
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> list[str]:  # Returns stance foot names.
        """
        Returns feet in stance at node k.
        """

        phase = self.phase_id(k)  # Computes current gait phase.

        if phase == 0:  # Checks whether phase 0 is active.

            return [  # Returns stance feet for phase 0.
                "FR_calf",
                "RL_calf",
            ]

        return [  # Returns stance feet for phase 1.
            "FL_calf",
            "RR_calf",
        ]

    def get_swing_feet(
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> list[str]:  # Returns swing foot names.
        """
        Returns feet in swing at node k.
        """

        phase = self.phase_id(k)  # Computes current gait phase.

        if phase == 0:  # Checks whether phase 0 is active.

            return [  # Returns swing feet for phase 0.
                "FL_calf",
                "RR_calf",
            ]

        return [  # Returns swing feet for phase 1.
            "FR_calf",
            "RL_calf",
        ]

    def is_in_contact(
        self,  # Refers to current object.
        foot_name: str,  # Receives foot frame name.
        k: int,  # Receives OCP node index.
    ) -> bool:  # Returns contact status.
        """
        Checks whether a foot is in contact at node k.
        """

        return (  # Returns True if foot is in stance.
            foot_name
            in self.get_stance_feet(k)
        )

    def number_of_stance_feet(
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> int:  # Returns stance foot count.
        """
        Returns number of stance feet.
        """

        return len(  # Returns count of stance feet.
            self.get_stance_feet(k)
        )

    def number_of_swing_feet(
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> int:  # Returns swing foot count.
        """
        Returns number of swing feet.
        """

        return len(  # Returns count of swing feet.
            self.get_swing_feet(k)
        )

    def print_schedule(
        self,  # Refers to current object.
        start_node: int,  # Receives starting node.
        end_node: int,  # Receives ending node.
    ) -> None:  # Returns nothing.
        """
        Prints schedule information.
        """

        for k in range(  # Iterates through requested node range.
            start_node,
            end_node + 1,
        ):

            print(  # Prints schedule information.
                f"k={k} "
                f"phase={self.phase_id(k)} "
                f"stance={self.get_stance_feet(k)} "
                f"swing={self.get_swing_feet(k)}"
            )