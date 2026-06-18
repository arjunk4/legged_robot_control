from __future__ import annotations  # Enables modern type hints inside this file.

from dataclasses import dataclass  # Imports dataclass for structured cost weights and targets.
from typing import Optional, Sequence, Any  # Imports typing utilities for optional inputs and generic values.

import numpy as np  # Imports NumPy for numeric vector and matrix operations.

try:  # Tries to import CasADi for symbolic cost expressions.
    import casadi as ca  # Imports CasADi as ca.
except ImportError:  # Handles systems where CasADi is not installed.
    ca = None  # Keeps numeric cost evaluation usable without CasADi.


ArrayLike = Sequence[float] | np.ndarray  # Defines accepted numeric vector-like inputs.


class CostFunctionBase:  # Defines the base class for all cost functions.
    """
    Purpose:
        Store the robot model and provide shared numeric/symbolic helpers.

    Main role:
        This class should not know the full quadruped cost structure.
        It only provides reusable tools for validating inputs, splitting states,
        and forming quadratic costs with either NumPy or CasADi.
    """

    def __init__(  # Defines the constructor.
        self,  # Refers to the current cost object.
        robot_model: Any,  # Receives a RobotModelPinocchio or QuadrupedLIPMDynamics object.
    ) -> None:  # Indicates that constructor returns nothing.

        self.robot_model = robot_model  # Stores robot model object from pinocchio_kin_dyn.py.

        self.nq = int(robot_model.nq)  # Stores configuration dimension.
        self.nv = int(robot_model.nv)  # Stores velocity dimension.
        self.nx = int(robot_model.nx)  # Stores state dimension.
        self.nu = int(robot_model.nu)  # Stores control dimension.

    def as_vector(  # Converts input to a validated numeric vector.
        self,  # Refers to the current cost object.
        value: ArrayLike,  # Receives vector-like numeric input.
        expected_size: int,  # Receives expected vector length.
        name: str,  # Receives variable name for error messages.
    ) -> np.ndarray:  # Returns validated NumPy vector.

        arr = np.asarray(value, dtype=float).reshape(-1)  # Converts input to flat float vector.

        if arr.shape[0] != expected_size:  # Checks vector size.
            raise ValueError(f"{name} must have size {expected_size}, got {arr.shape[0]}.")  # Raises size error.

        if not np.all(np.isfinite(arr)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric validity error.

        return arr  # Returns validated vector.

    def as_matrix(  # Converts input to a validated numeric matrix.
        self,  # Refers to the current cost object.
        value: Any,  # Receives matrix-like numeric input.
        expected_cols: int,  # Receives expected number of columns.
        name: str,  # Receives variable name for error messages.
    ) -> np.ndarray:  # Returns validated NumPy matrix.

        mat = np.asarray(value, dtype=float)  # Converts input to NumPy matrix.

        if mat.ndim != 2:  # Checks that input is a matrix.
            raise ValueError(f"{name} must be a 2D array.")  # Raises dimensionality error.

        if mat.shape[1] != expected_cols:  # Checks expected column count.
            raise ValueError(f"{name} must have {expected_cols} columns, got {mat.shape[1]}.")  # Raises column error.

        if not np.all(np.isfinite(mat)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric validity error.

        return mat  # Returns validated matrix.

    def is_casadi_type(  # Checks whether value is a CasADi object.
        self,  # Refers to the current cost object.
        value: Any,  # Receives any input.
    ) -> bool:  # Returns True if value is CasADi SX, MX, or DM.

        if ca is None:  # Checks whether CasADi is unavailable.
            return False  # Returns False when CasADi is not installed.

        return isinstance(value, (ca.SX, ca.MX, ca.DM))  # Checks CasADi symbolic/numeric types.

    def split_state(  # Splits full state into configuration and velocity.
        self,  # Refers to the current cost object.
        x: Any,  # Receives numeric or symbolic state.
    ):  # Returns q and v.

        if self.is_casadi_type(x):  # Checks symbolic state case.
            return self.robot_model.split_state_ca(x)  # Uses robot symbolic split helper.

        x = self.as_vector(x, self.nx, "x")  # Validates numeric state.

        q = x[: self.nq]  # Extracts configuration.
        v = x[self.nq :]  # Extracts velocity.

        return q, v  # Returns q and v.

    def quadratic_cost(  # Computes weighted squared error.
        self,  # Refers to the current cost object.
        error: Any,  # Receives numeric or symbolic error vector.
        weight: float | np.ndarray = 1.0,  # Receives scalar or matrix/vector weight.
    ):  # Returns numeric float or CasADi scalar.

        if self.is_casadi_type(error):  # Checks symbolic error case.
            if np.isscalar(weight):  # Checks scalar weight.
                return float(weight) * ca.dot(error, error)  # Returns scalar-weighted symbolic quadratic cost.

            W = ca.DM(weight)  # Converts numeric matrix/vector weight to CasADi DM.

            if W.shape[0] == error.shape[0] and W.shape[1] == error.shape[0]:  # Checks full matrix weight.
                return error.T @ W @ error  # Returns matrix-weighted symbolic quadratic cost.

            return ca.dot(W * error, error)  # Returns elementwise-weighted symbolic quadratic cost.

        error = np.asarray(error, dtype=float).reshape(-1)  # Converts numeric error to flat vector.

        if np.isscalar(weight):  # Checks scalar weight.
            return float(weight) * float(error @ error)  # Returns scalar-weighted numeric quadratic cost.

        W = np.asarray(weight, dtype=float)  # Converts weight to NumPy array.

        if W.ndim == 1:  # Checks diagonal-vector weight.
            return float(error @ (W * error))  # Returns elementwise-weighted numeric cost.

        return float(error.T @ W @ error)  # Returns matrix-weighted numeric quadratic cost.

    def get_reference_at_node(  # Extracts reference at node k.
        self,  # Refers to the current cost object.
        reference: Any,  # Receives array-like reference trajectory.
        k: int,  # Receives time node index.
        name: str,  # Receives reference name for error messages.
    ):  # Returns reference value at node k.

        if reference is None:  # Checks missing reference.
            raise ValueError(f"{name} is required but was None.")  # Raises missing-reference error.

        if isinstance(reference, dict):  # Checks dictionary reference.
            return {key: value[k] for key, value in reference.items()}  # Returns kth value for each dictionary entry.

        arr = np.asarray(reference, dtype=float)  # Converts reference to NumPy array.

        if arr.ndim == 1:  # Checks constant reference vector.
            return arr  # Returns constant reference directly.

        if k < 0 or k >= arr.shape[0]:  # Checks node index bounds.
            raise IndexError(f"k={k} is outside {name} horizon length {arr.shape[0]}.")  # Raises index error.

        return arr[k]  # Returns kth reference row.


@dataclass  # Converts this class into a dataclass.
class QuadrupedCostWeights:  # Stores scalar cost weights for A1 trotting.
    w_com_tracking: float = 100.0  # High-priority COM position tracking weight.
    w_com_velocity: float = 50.0  # High-priority COM velocity tracking weight.
    w_cop_tracking: float = 10.0  # Medium-priority CoP/contact-center tracking weight.
    w_contact_force: float = 1e-3  # Medium-priority contact-force magnitude weight.
    w_force_regularization: float = 1e-3  # Medium-priority contact-force regularization weight.
    w_force_rate: float = 1e-4  # Low-priority force-rate smoothing weight.
    w_control_regularization: float = 1e-4  # Low-priority control regularization weight.
    w_swing_foot_tracking: float = 100.0  # High-priority swing-foot tracking weight.
    w_foot_clearance: float = 100.0  # High-priority swing-foot clearance weight.
    w_base_orientation: float = 10.0  # Medium-priority base orientation tracking weight.
    w_joint_regularization: float = 1.0  # Medium-priority joint regularization weight.
    w_terminal_forward_distance: float = 200.0  # High-priority terminal forward-distance weight.
    w_energy_like: float = 1e-5  # Low-priority energy-like torque/velocity penalty.


@dataclass  # Converts this class into a dataclass.
class QuadrupedCostTargets:  # Stores references and targets for A1 trotting.
    com_ref: Optional[np.ndarray] = None  # Stores COM position reference with shape (N, 3).
    com_velocity_ref: Optional[np.ndarray] = None  # Stores COM velocity reference with shape (N, 3).
    cop_ref: Optional[np.ndarray] = None  # Stores CoP/contact-center reference with shape (N, 2) or (N, 3).
    swing_foot_ref: Optional[dict[str, np.ndarray]] = None  # Stores desired swing-foot positions per foot.
    base_orientation_ref: Optional[np.ndarray] = None  # Stores desired base quaternion or roll-pitch-yaw reference.
    q_nominal: Optional[np.ndarray] = None  # Stores nominal full-body configuration.
    target_forward_distance: Optional[float] = None  # Stores desired final forward displacement.
    swing_clearance: float = 0.03  # Stores minimum swing-foot clearance above ground.


class QuadrupedRunningCost(CostFunctionBase):  # Defines running-cost terms for quadruped walking.
    """
    Purpose:
        Implement per-node running costs for flat-ground A1 trotting.

    Main assumption:
        This file builds costs from robot-model outputs and OCP variables.
        It does not build the NLP itself.
    """

    def com_tracking_cost(  # Computes COM position tracking cost.
        self,  # Refers to the current cost object.
        com_position: Any,  # Receives numeric or symbolic COM position.
        com_ref: Any,  # Receives desired COM position.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        error = com_position - com_ref  # Computes COM position error.

        return self.quadratic_cost(error, weights.w_com_tracking)  # Returns weighted COM tracking cost.

    def com_velocity_cost(  # Computes COM velocity tracking cost.
        self,  # Refers to the current cost object.
        com_velocity: Any,  # Receives numeric or symbolic COM velocity.
        com_velocity_ref: Any,  # Receives desired COM velocity.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        error = com_velocity - com_velocity_ref  # Computes COM velocity error.

        return self.quadratic_cost(error, weights.w_com_velocity)  # Returns weighted COM velocity cost.

    def cop_tracking_cost(  # Computes CoP/contact-center tracking cost.
        self,  # Refers to the current cost object.
        cop_xy: Any,  # Receives numeric or symbolic CoP position.
        cop_ref: Any,  # Receives desired CoP reference.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        error = cop_xy - cop_ref  # Computes CoP tracking error.

        return self.quadratic_cost(error, weights.w_cop_tracking)  # Returns weighted CoP tracking cost.

    def contact_force_regularization_cost(  # Penalizes contact-force magnitude.
        self,  # Refers to the current cost object.
        contact_forces: dict[str, Any],  # Receives foot_name -> contact force vector.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        total_cost = 0.0  # Initializes numeric total cost.

        if ca is not None:  # Checks whether CasADi exists.
            total_cost = ca.DM(0.0)  # Initializes CasADi-compatible scalar.

        for force in contact_forces.values():  # Iterates through contact forces.
            total_cost += self.quadratic_cost(force, weights.w_force_regularization)  # Adds force regularization.

        return total_cost  # Returns total force regularization cost.

    def contact_force_rate_cost(  # Penalizes change in contact forces between nodes.
        self,  # Refers to the current cost object.
        contact_forces: dict[str, Any],  # Receives current foot_name -> force.
        previous_contact_forces: Optional[dict[str, Any]],  # Receives previous foot_name -> force.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        if previous_contact_forces is None:  # Checks first-node case.
            return 0.0  # Returns zero force-rate cost at first node.

        total_cost = 0.0  # Initializes numeric total cost.

        if ca is not None:  # Checks whether CasADi exists.
            total_cost = ca.DM(0.0)  # Initializes CasADi-compatible scalar.

        for foot_name, force in contact_forces.items():  # Iterates through current forces.
            if foot_name in previous_contact_forces:  # Checks matching previous force.
                error = force - previous_contact_forces[foot_name]  # Computes force-rate difference.
                total_cost += self.quadratic_cost(error, weights.w_force_rate)  # Adds force-rate cost.

        return total_cost  # Returns force-rate smoothing cost.

    def control_regularization_cost(  # Penalizes actuator torque/control magnitude.
        self,  # Refers to the current cost object.
        u: Any,  # Receives actuator control vector.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        return self.quadratic_cost(u, weights.w_control_regularization)  # Returns weighted control regularization.

    def energy_like_cost(  # Penalizes approximate power-like effort.
        self,  # Refers to the current cost object.
        u: Any,  # Receives actuator torque/control vector.
        v: Any,  # Receives full generalized velocity.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        v_actuated = v[self.robot_model.base_velocity_dofs :]  # Extracts actuated joint velocities.

        power_like = u * v_actuated  # Computes elementwise torque-times-velocity proxy.

        return self.quadratic_cost(power_like, weights.w_energy_like)  # Returns energy-like penalty.

    def swing_foot_tracking_cost(  # Tracks swing-foot position references.
        self,  # Refers to the current cost object.
        foot_positions: dict[str, Any],  # Receives current foot_name -> position.
        swing_foot_ref: dict[str, Any],  # Receives desired foot_name -> position.
        contact_schedule: Any,  # Receives ContactSchedule object.
        k: int,  # Receives current node index.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        total_cost = 0.0  # Initializes numeric cost.

        if ca is not None:  # Checks whether CasADi exists.
            total_cost = ca.DM(0.0)  # Initializes CasADi-compatible scalar.

        for foot_name, position in foot_positions.items():  # Iterates through current foot positions.
            if not contact_schedule.is_in_contact(foot_name, k):  # Applies only during swing.
                ref = swing_foot_ref[foot_name]  # Reads swing-foot reference.
                total_cost += self.quadratic_cost(position - ref, weights.w_swing_foot_tracking)  # Adds tracking cost.

        return total_cost  # Returns swing-foot tracking cost.

    def foot_clearance_cost(  # Penalizes swing feet below desired clearance.
        self,  # Refers to the current cost object.
        foot_positions: dict[str, Any],  # Receives current foot_name -> position.
        contact_schedule: Any,  # Receives ContactSchedule object.
        k: int,  # Receives current node index.
        targets: QuadrupedCostTargets,  # Receives cost targets.
        weights: QuadrupedCostWeights,  # Receives cost weights.
        ground_height: float = 0.0,  # Receives flat-ground height.
    ):  # Returns scalar cost.

        total_cost = 0.0  # Initializes numeric total cost.

        if ca is not None:  # Checks whether CasADi exists.
            total_cost = ca.DM(0.0)  # Initializes CasADi-compatible scalar.

        min_height = ground_height + targets.swing_clearance  # Computes desired minimum swing height.

        for foot_name, position in foot_positions.items():  # Iterates through foot positions.
            if not contact_schedule.is_in_contact(foot_name, k):  # Applies only during swing.
                height_error = min_height - position[2]  # Computes clearance violation before clipping.

                if self.is_casadi_type(height_error):  # Checks symbolic case.
                    violation = ca.fmax(0.0, height_error)  # Uses symbolic max for hinge penalty.
                else:  # Handles numeric case.
                    violation = max(0.0, float(height_error))  # Uses numeric max for hinge penalty.

                total_cost += weights.w_foot_clearance * violation * violation  # Adds squared clearance violation.

        return total_cost  # Returns foot-clearance cost.

    def base_orientation_cost(  # Tracks base orientation.
        self,  # Refers to the current cost object.
        q: Any,  # Receives full configuration.
        base_orientation_ref: Any,  # Receives desired base orientation.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        base_orientation = q[3:7]  # Extracts floating-base quaternion assuming Pinocchio free-flyer q.

        error = base_orientation - base_orientation_ref  # Computes simple quaternion-coordinate error.

        return self.quadratic_cost(error, weights.w_base_orientation)  # Returns weighted orientation tracking cost.

    def joint_regularization_cost(  # Penalizes deviation from nominal joint configuration.
        self,  # Refers to the current cost object.
        q: Any,  # Receives full configuration.
        q_nominal: Any,  # Receives nominal full configuration.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        base_q_dim = self.nq - self.nu  # Estimates non-actuated/base configuration dimension.

        q_joint = q[base_q_dim:]  # Extracts actuated joint configuration.

        q_nominal_joint = q_nominal[base_q_dim:]  # Extracts nominal actuated joint configuration.

        error = q_joint - q_nominal_joint  # Computes joint deviation.

        return self.quadratic_cost(error, weights.w_joint_regularization)  # Returns joint regularization cost.

    def quadruped_running_cost(  # Computes total running cost at one OCP node.
        self,  # Refers to the current cost object.
        k: int,  # Receives node index.
        x: Any,  # Receives state x = [q, v].
        u: Any,  # Receives control vector.
        contact_forces: dict[str, Any],  # Receives current contact forces.
        previous_contact_forces: Optional[dict[str, Any]],  # Receives previous contact forces.
        contact_schedule: Any,  # Receives ContactSchedule object.
        targets: QuadrupedCostTargets,  # Receives cost targets.
        weights: QuadrupedCostWeights,  # Receives cost weights.
        cop_xy: Optional[Any] = None,  # Receives optional CoP/contact-center variable.
        foot_positions: Optional[dict[str, Any]] = None,  # Receives optional precomputed foot positions.
        com_position: Optional[Any] = None,  # Receives optional precomputed COM position.
        com_velocity: Optional[Any] = None,  # Receives optional precomputed COM velocity.
    ):  # Returns total running cost.

        q, v = self.split_state(x)  # Splits state into q and v.

        total_cost = 0.0  # Initializes numeric total cost.

        if ca is not None:  # Checks whether CasADi exists.
            total_cost = ca.DM(0.0)  # Initializes CasADi-compatible scalar.

        if com_position is None and not self.is_casadi_type(q):  # Checks whether numeric COM must be computed.
            com_position = self.robot_model.center_of_mass_position(q)  # Computes COM position using Pinocchio.

        if com_velocity is None and not self.is_casadi_type(q):  # Checks whether numeric COM velocity must be computed.
            com_velocity = self.robot_model.center_of_mass_velocity(q, v)  # Computes COM velocity using Pinocchio.

        if foot_positions is None and not self.is_casadi_type(q):  # Checks whether numeric foot positions must be computed.
            foot_positions = self.robot_model.all_foot_positions(q)  # Computes foot positions using Pinocchio.

        if targets.com_ref is not None and com_position is not None:  # Checks COM reference availability.
            com_ref_k = self.get_reference_at_node(targets.com_ref, k, "com_ref")  # Gets kth COM reference.
            total_cost += self.com_tracking_cost(com_position, com_ref_k, weights)  # Adds COM tracking cost.

        if targets.com_velocity_ref is not None and com_velocity is not None:  # Checks COM velocity reference availability.
            com_vel_ref_k = self.get_reference_at_node(targets.com_velocity_ref, k, "com_velocity_ref")  # Gets kth velocity reference.
            total_cost += self.com_velocity_cost(com_velocity, com_vel_ref_k, weights)  # Adds COM velocity cost.

        if targets.cop_ref is not None and cop_xy is not None:  # Checks CoP reference availability.
            cop_ref_k = self.get_reference_at_node(targets.cop_ref, k, "cop_ref")  # Gets kth CoP reference.
            total_cost += self.cop_tracking_cost(cop_xy, cop_ref_k, weights)  # Adds CoP tracking cost.

        if contact_forces is not None:  # Checks contact force availability.
            total_cost += self.contact_force_regularization_cost(contact_forces, weights)  # Adds contact-force regularization.

        if contact_forces is not None:  # Checks contact force availability.
            total_cost += self.contact_force_rate_cost(contact_forces, previous_contact_forces, weights)  # Adds force-rate smoothing.

        if u is not None:  # Checks control availability.
            total_cost += self.control_regularization_cost(u, weights)  # Adds control regularization.

        if u is not None and v is not None:  # Checks effort inputs.
            total_cost += self.energy_like_cost(u, v, weights)  # Adds energy-like penalty.

        if targets.swing_foot_ref is not None and foot_positions is not None:  # Checks swing-foot tracking availability.
            swing_ref_k = self.get_reference_at_node(targets.swing_foot_ref, k, "swing_foot_ref")  # Gets kth swing references.
            total_cost += self.swing_foot_tracking_cost(foot_positions, swing_ref_k, contact_schedule, k, weights)  # Adds swing tracking.

        if foot_positions is not None:  # Checks foot position availability.
            total_cost += self.foot_clearance_cost(foot_positions, contact_schedule, k, targets, weights)  # Adds clearance cost.

        if targets.base_orientation_ref is not None:  # Checks base orientation reference.
            total_cost += self.base_orientation_cost(q, targets.base_orientation_ref, weights)  # Adds base orientation cost.

        if targets.q_nominal is not None:  # Checks nominal configuration reference.
            total_cost += self.joint_regularization_cost(q, targets.q_nominal, weights)  # Adds joint regularization.

        return total_cost  # Returns total running cost.


class QuadrupedTerminalCost(CostFunctionBase):  # Defines terminal-cost terms for quadruped walking.
    """
    Purpose:
        Implement final-node costs for flat-ground A1 trotting.
    """

    def terminal_com_position_cost(  # Computes terminal COM position tracking cost.
        self,  # Refers to the current cost object.
        terminal_com_position: Any,  # Receives final COM position.
        terminal_com_ref: Any,  # Receives desired final COM position.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        error = terminal_com_position - terminal_com_ref  # Computes terminal COM error.

        return self.quadratic_cost(error, weights.w_com_tracking)  # Returns terminal COM cost.

    def terminal_forward_distance_cost(  # Penalizes final forward-distance error.
        self,  # Refers to the current cost object.
        terminal_com_position: Any,  # Receives final COM position.
        initial_com_position: Any,  # Receives initial COM position.
        target_forward_distance: float,  # Receives desired forward displacement.
        weights: QuadrupedCostWeights,  # Receives cost weights.
    ):  # Returns scalar cost.

        forward_distance = terminal_com_position[0] - initial_com_position[0]  # Computes achieved x displacement.

        error = forward_distance - target_forward_distance  # Computes forward-distance error.

        return weights.w_terminal_forward_distance * error * error  # Returns weighted scalar terminal cost.

    def quadruped_terminal_cost(  # Computes total terminal cost.
        self,  # Refers to the current cost object.
        x_terminal: Any,  # Receives terminal state.
        targets: QuadrupedCostTargets,  # Receives cost targets.
        weights: QuadrupedCostWeights,  # Receives cost weights.
        initial_com_position: Optional[Any] = None,  # Receives initial COM position.
        terminal_com_position: Optional[Any] = None,  # Receives optional precomputed terminal COM.
    ):  # Returns terminal cost.

        q_terminal, _ = self.split_state(x_terminal)  # Splits terminal state.

        total_cost = 0.0  # Initializes numeric total cost.

        if ca is not None:  # Checks whether CasADi exists.
            total_cost = ca.DM(0.0)  # Initializes CasADi-compatible scalar.

        if terminal_com_position is None and not self.is_casadi_type(q_terminal):  # Checks numeric COM computation case.
            terminal_com_position = self.robot_model.center_of_mass_position(q_terminal)  # Computes terminal COM using Pinocchio.

        if targets.com_ref is not None and terminal_com_position is not None:  # Checks COM reference availability.
            terminal_com_ref = targets.com_ref[-1] if np.asarray(targets.com_ref).ndim == 2 else targets.com_ref  # Gets final COM reference.
            total_cost += self.terminal_com_position_cost(terminal_com_position, terminal_com_ref, weights)  # Adds terminal COM cost.

        if targets.target_forward_distance is not None:  # Checks forward target availability.
            if initial_com_position is None:  # Checks missing initial COM.
                raise ValueError("initial_com_position is required for terminal_forward_distance_cost.")  # Raises missing input error.

            total_cost += self.terminal_forward_distance_cost(  # Adds terminal forward-distance cost.
                terminal_com_position=terminal_com_position,  # Passes terminal COM.
                initial_com_position=initial_com_position,  # Passes initial COM.
                target_forward_distance=targets.target_forward_distance,  # Passes target distance.
                weights=weights,  # Passes weights.
            )

        return total_cost  # Returns total terminal cost.


class QuadrupedCostFunction(QuadrupedRunningCost, QuadrupedTerminalCost):  # Combines running and terminal quadruped costs.
    """
    Purpose:
        Final user-facing cost-function class for A1 flat-ground trotting.

    Usage:
        Instantiate this with a QuadrupedLIPMDynamics or RobotModelPinocchio object.
        Use quadruped_running_cost() inside each OCP node.
        Use quadruped_terminal_cost() at the final node.
    """

    pass  # Keeps behavior inherited from running and terminal cost classes.