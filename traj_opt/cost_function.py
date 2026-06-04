from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from traj_opt.robot_model_pinocchio import RobotModelPinocchio, ArrayLike

@dataclass
class CostWeights:
    """
    Stores cost weights.

    These matrices/scalars decide how strongly each cost term is penalized.
    """

    Wq: np.ndarray
    Wv: np.ndarray
    Wu: np.ndarray
    Wenergy: np.ndarray
    Wterminal_q: np.ndarray
    Wterminal_v: np.ndarray
    w_terminal_position: float
    w_terminal_orientation: float


@dataclass
class CostTargets:
    """
    Stores desired targets for the OCP.

    q_ref, v_ref:
        Running reference state.

    q_terminal_ref, v_terminal_ref:
        Desired final joint state.

    target_position:
        Desired final end-effector position.

    target_orientation:
        Desired final end-effector rotation matrix.
    """

    q_ref: np.ndarray
    v_ref: np.ndarray
    q_terminal_ref: Optional[np.ndarray] = None
    v_terminal_ref: Optional[np.ndarray] = None
    target_position: Optional[np.ndarray] = None
    target_orientation: Optional[np.ndarray] = None

@dataclass
class QuadrupedCostWeights:
    w_com_tracking: float = 100.0
    w_com_velocity: float = 10.0
    w_base_orientation: float = 20.0
    w_swing_foot_tracking: float = 50.0
    w_foot_clearance: float = 100.0
    w_torque: float = 1e-2
    w_energy: float = 1e-3
    w_joint_regularization: float = 1e-2
    w_terminal_forward_distance: float = 500.0


@dataclass
class QuadrupedCostTargets:
    com_ref: Optional[np.ndarray] = None
    com_velocity_ref: Optional[np.ndarray] = None
    base_orientation_ref: Optional[np.ndarray] = None
    swing_foot_ref: Optional[dict[str, np.ndarray]] = None
    q_nominal: Optional[np.ndarray] = None
    target_forward_distance: Optional[float] = None
    swing_clearance: float = 0.03


class CostFunctionBase:
    """
    Base superclass for all cost functions.

    This class stores:
    - robot model
    - cost weights
    - desired targets
    - type wrappers
    - common validation methods
    """

    def __init__(
        self,
        robot_model: RobotModelPinocchio,
        weights: Optional[CostWeights] = None,
        targets: Optional[CostTargets] = None,
    ) -> None:

        if not isinstance(robot_model, RobotModelPinocchio):
            raise TypeError(
                "robot_model must be an instance of RobotModelPinocchio."
            )

        self.robot_model = robot_model
        self.nq = robot_model.nq
        self.nv = robot_model.nv
        self.nx = robot_model.nx
        self.nu = robot_model.nu

        self.weights = weights if weights is not None else self.default_weights()
        self.targets = targets if targets is not None else self.default_targets()

        self._validate_weights(self.weights)
        self._validate_targets(self.targets)

    # ------------------------------------------------------------------
    # Default constructors
    # ------------------------------------------------------------------

    def default_weights(self) -> CostWeights:
        """
        Create default cost weights.

        These are safe beginner values.
        Later, you can tune them depending on whether you want smoother,
        faster, or more energy-efficient motion.
        """

        return CostWeights(
            Wq=1.0 * np.eye(self.nq),
            Wv=1.0 * np.eye(self.nv),
            Wu=1e-3 * np.eye(self.nu),
            Wenergy=1e-3 * np.eye(self.nu),
            Wterminal_q=10.0 * np.eye(self.nq),
            Wterminal_v=10.0 * np.eye(self.nv),
            w_terminal_position=100.0,
            w_terminal_orientation=10.0,
        )

    def default_targets(self) -> CostTargets:
        """
        Create default targets.

        By default, the robot is encouraged to stay near zero state.
        """

        return CostTargets(
            q_ref=np.zeros(self.nq),
            v_ref=np.zeros(self.nv),
            q_terminal_ref=np.zeros(self.nq),
            v_terminal_ref=np.zeros(self.nv),
            target_position=None,
            target_orientation=None,
        )

    # ------------------------------------------------------------------
    # Type wrappers
    # ------------------------------------------------------------------

    def as_vector(
        self,
        value: ArrayLike,
        expected_size: int,
        name: str,
    ) -> np.ndarray:
        """
        Convert lists/tuples/arrays into a clean NumPy vector.

        This prevents shape errors later inside matrix products.
        """

        arr = np.asarray(value, dtype=float).reshape(-1)

        if arr.shape[0] != expected_size:
            raise ValueError(
                f"{name} must have size {expected_size}, "
                f"but got size {arr.shape[0]}."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinity.")

        return arr

    def as_matrix(
        self,
        value: ArrayLike,
        expected_shape: Tuple[int, int],
        name: str,
    ) -> np.ndarray:
        """
        Convert input into a clean NumPy matrix.
        """

        mat = np.asarray(value, dtype=float)

        if mat.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, "
                f"but got shape {mat.shape}."
            )

        if not np.all(np.isfinite(mat)):
            raise ValueError(f"{name} contains NaN or infinity.")

        return mat

    def split_state(self, x: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split state x into q and v.

        x = [q, v]
        """

        x = self.as_vector(x, self.nx, "x")
        q = x[: self.nq]
        v = x[self.nq :]
        return q, v

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_weights(self, weights: CostWeights) -> None:
        """
        Check that all cost-weight dimensions are correct.
        """

        weights.Wq = self.as_matrix(weights.Wq, (self.nq, self.nq), "Wq")
        weights.Wv = self.as_matrix(weights.Wv, (self.nv, self.nv), "Wv")
        weights.Wu = self.as_matrix(weights.Wu, (self.nu, self.nu), "Wu")
        weights.Wenergy = self.as_matrix(
            weights.Wenergy,
            (self.nu, self.nu),
            "Wenergy",
        )
        weights.Wterminal_q = self.as_matrix(
            weights.Wterminal_q,
            (self.nq, self.nq),
            "Wterminal_q",
        )
        weights.Wterminal_v = self.as_matrix(
            weights.Wterminal_v,
            (self.nv, self.nv),
            "Wterminal_v",
        )

        if weights.w_terminal_position < 0.0:
            raise ValueError("w_terminal_position must be non-negative.")

        if weights.w_terminal_orientation < 0.0:
            raise ValueError("w_terminal_orientation must be non-negative.")

    def _validate_targets(self, targets: CostTargets) -> None:
        """
        Check that target dimensions are correct.
        """

        targets.q_ref = self.as_vector(targets.q_ref, self.nq, "q_ref")
        targets.v_ref = self.as_vector(targets.v_ref, self.nv, "v_ref")

        if targets.q_terminal_ref is not None:
            targets.q_terminal_ref = self.as_vector(
                targets.q_terminal_ref,
                self.nq,
                "q_terminal_ref",
            )

        if targets.v_terminal_ref is not None:
            targets.v_terminal_ref = self.as_vector(
                targets.v_terminal_ref,
                self.nv,
                "v_terminal_ref",
            )

        if targets.target_position is not None:
            targets.target_position = self.as_vector(
                targets.target_position,
                3,
                "target_position",
            )

        if targets.target_orientation is not None:
            targets.target_orientation = self.as_matrix(
                targets.target_orientation,
                (3, 3),
                "target_orientation",
            )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def quadratic_cost(
        self,
        error: np.ndarray,
        weight: np.ndarray,
    ) -> float:
        """
        Compute eᵀWe.

        This is the standard quadratic penalty used in OCPs.
        """

        return float(error.T @ weight @ error)


class RunningCost(CostFunctionBase):
    """
    Running-cost subclass.

    Running cost is applied at every timestep/segment.
    It shapes the whole trajectory, not only the final point.
    """

    def state_tracking_cost(self, x: ArrayLike) -> float:
        """
        Penalize deviation from desired running state.
        """

        q, v = self.split_state(x)

        q_error = q - self.targets.q_ref
        v_error = v - self.targets.v_ref

        return (
            self.quadratic_cost(q_error, self.weights.Wq)
            + self.quadratic_cost(v_error, self.weights.Wv)
        )

    def torque_cost(self, u: ArrayLike) -> float:
        """
        Penalize excessive motor torque.

        This discourages unnecessarily large control input.
        """

        u = self.as_vector(u, self.nu, "u")
        return self.quadratic_cost(u, self.weights.Wu)

    def energy_cost(self, x: ArrayLike, u: ArrayLike) -> float:
        """
        Approximate energy/power usage.

        Mechanical power is roughly:

            power = torqueᵀ velocity

        Since torqueᵀ velocity can be negative, this implementation uses
        a squared weighted version for numerical stability.
        """

        _, v = self.split_state(x)
        u = self.as_vector(u, self.nu, "u")

        power_like = u * v

        return self.quadratic_cost(power_like, self.weights.Wenergy)

    def running_cost(self, x: ArrayLike, u: ArrayLike) -> float:
        """
        Total running cost.

        This combines:
        - state tracking
        - torque penalty
        - energy-like penalty
        """

        return (
            self.state_tracking_cost(x)
            + self.torque_cost(u)
            + self.energy_cost(x, u)
        )


class TerminalCost(RunningCost):
    """
    Terminal-cost subclass.

    Terminal cost is applied only at the final timestep.
    It enforces final goal-reaching behavior.
    """

    def terminal_joint_state_cost(self, xT: ArrayLike) -> float:
        """
        Penalize final joint position and velocity error.
        """

        qT, vT = self.split_state(xT)

        cost = 0.0

        if self.targets.q_terminal_ref is not None:
            q_error = qT - self.targets.q_terminal_ref
            cost += self.quadratic_cost(q_error, self.weights.Wterminal_q)

        if self.targets.v_terminal_ref is not None:
            v_error = vT - self.targets.v_terminal_ref
            cost += self.quadratic_cost(v_error, self.weights.Wterminal_v)

        return float(cost)

    def terminal_position_cost(self, xT: ArrayLike) -> float:
        """
        Penalize final end-effector position error.

        This uses RobotModelPinocchio.forward_kinematics internally through
        end_effector_position(q).
        """

        if self.targets.target_position is None:
            return 0.0

        qT, _ = self.split_state(xT)

        ee_position = self.robot_model.end_effector_position(qT)
        position_error = ee_position - self.targets.target_position

        return float(
            self.weights.w_terminal_position
            * (position_error @ position_error)
        )

    def terminal_orientation_cost(self, xT: ArrayLike) -> float:
        """
        Penalize final end-effector orientation error.

        Uses rotation matrix error:

            R_error = R_desiredᵀ R_current

        Then maps it to a 3D rotation-vector error using Pinocchio log3.
        """

        if self.targets.target_orientation is None:
            return 0.0

        try:
            import pinocchio as pin
        except ImportError as exc:
            raise ImportError(
                "Pinocchio is needed for terminal orientation cost."
            ) from exc

        qT, _ = self.split_state(xT)

        R_current = self.robot_model.end_effector_rotation(qT)
        R_desired = self.targets.target_orientation

        R_error = R_desired.T @ R_current
        orientation_error = pin.log3(R_error)

        return float(
            self.weights.w_terminal_orientation
            * (orientation_error @ orientation_error)
        )

    def terminal_cost(self, xT: ArrayLike) -> float:
        """
        Total terminal cost.

        This combines:
        - final joint-state error
        - final end-effector position error
        - final end-effector orientation error
        """

        return (
            self.terminal_joint_state_cost(xT)
            + self.terminal_position_cost(xT)
            + self.terminal_orientation_cost(xT)
        )


class CostFunction(TerminalCost):
    """
    Final superclass used by the OCP.

    Since it inherits from TerminalCost, which inherits from RunningCost,
    which inherits from CostFunctionBase, it gets:

    - running_cost(x, u)
    - terminal_cost(xT)
    - state_tracking_cost(x)
    - torque_cost(u)
    - energy_cost(x, u)
    - terminal position/orientation costs
    """

    pass


class QuadrupedRunningCostMixin:
    def com_tracking_cost(self, q: np.ndarray, v: np.ndarray, k: int) -> float:
        if self.quadruped_targets.com_ref is None:
            return 0.0

        com = self.robot_model.center_of_mass_position(q)

        error = com - self.quadruped_targets.com_ref[k]

        return self.quadruped_weights.w_com_tracking * float(error @ error)

    def com_velocity_cost(self, q: np.ndarray, v: np.ndarray, k: int) -> float:
        if self.quadruped_targets.com_velocity_ref is None:
            return 0.0

        com_vel = self.robot_model.center_of_mass_velocity(q, v)

        error = com_vel - self.quadruped_targets.com_velocity_ref[k]

        return self.quadruped_weights.w_com_velocity * float(error @ error)

    def base_orientation_cost(self, q: np.ndarray, k: int) -> float:
        if self.quadruped_targets.base_orientation_ref is None:
            return 0.0

        q_base_quat = q[3:7]

        error = q_base_quat - self.quadruped_targets.base_orientation_ref[k]

        return self.quadruped_weights.w_base_orientation * float(error @ error)

    def swing_foot_tracking_cost(self, q: np.ndarray, k: int, contact_schedule) -> float:
        if self.quadruped_targets.swing_foot_ref is None:
            return 0.0

        cost = 0.0

        for foot_name in self.robot_model.contact_frame_names:
            if not contact_schedule.is_in_contact(foot_name, k):
                foot_pos = self.robot_model.foot_position(q, foot_name)

                ref_pos = self.quadruped_targets.swing_foot_ref[foot_name][k]

                error = foot_pos - ref_pos

                cost += self.quadruped_weights.w_swing_foot_tracking * float(error @ error)

        return cost

    def foot_clearance_cost(
        self,
        q: np.ndarray,
        k: int,
        contact_schedule,
        ground_height: float = 0.0,
    ) -> float:
        cost = 0.0

        clearance = self.quadruped_targets.swing_clearance

        for foot_name in self.robot_model.contact_frame_names:
            if not contact_schedule.is_in_contact(foot_name, k):
                height = self.robot_model.foot_height(
                    q=q,
                    foot_name=foot_name,
                    ground_height=ground_height,
                )

                violation = max(0.0, clearance - height)

                cost += self.quadruped_weights.w_foot_clearance * violation**2

        return float(cost)

    def joint_regularization_cost(self, q: np.ndarray) -> float:
        if self.quadruped_targets.q_nominal is None:
            return 0.0

        error = q - self.quadruped_targets.q_nominal

        return self.quadruped_weights.w_joint_regularization * float(error @ error)

    def quadruped_running_cost(
        self,
        x: np.ndarray,
        u: np.ndarray,
        k: int,
        contact_schedule,
    ) -> float:
        q, v = self.split_state(x)

        cost = 0.0

        cost += self.com_tracking_cost(q, v, k)

        cost += self.com_velocity_cost(q, v, k)

        cost += self.base_orientation_cost(q, k)

        cost += self.swing_foot_tracking_cost(q, k, contact_schedule)

        cost += self.foot_clearance_cost(q, k, contact_schedule)

        cost += self.torque_cost(u)

        cost += self.energy_cost(x, u)

        cost += self.joint_regularization_cost(q)

        return float(cost)
    

class QuadrupedTerminalCostMixin:
    def terminal_forward_distance_cost(self, xT: np.ndarray) -> float:
        if self.quadruped_targets.target_forward_distance is None:
            return 0.0

        qT, _ = self.split_state(xT)

        com_T = self.robot_model.center_of_mass_position(qT)

        forward_error = com_T[0] - self.quadruped_targets.target_forward_distance

        return self.quadruped_weights.w_terminal_forward_distance * float(forward_error**2)

    def quadruped_terminal_cost(self, xT: np.ndarray) -> float:
        cost = 0.0

        cost += self.terminal_joint_state_cost(xT)

        cost += self.terminal_forward_distance_cost(xT)

        return float(cost)
    
class QuadrupedCostFunction(
    QuadrupedRunningCostMixin,
    QuadrupedTerminalCostMixin,
    CostFunction,
):
    def __init__(
        self,
        robot_model,
        weights: Optional[CostWeights] = None,
        targets: Optional[CostTargets] = None,
        quadruped_weights: Optional[QuadrupedCostWeights] = None,
        quadruped_targets: Optional[QuadrupedCostTargets] = None,
    ) -> None:

        super().__init__(
            robot_model=robot_model,
            weights=weights,
            targets=targets,
        )

        self.quadruped_weights = (
            quadruped_weights
            if quadruped_weights is not None
            else QuadrupedCostWeights()
        )

        self.quadruped_targets = (
            quadruped_targets
            if quadruped_targets is not None
            else QuadrupedCostTargets()
        )