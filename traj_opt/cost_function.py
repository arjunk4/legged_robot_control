from __future__ import annotations  # Enables modern type hints inside this file.

from dataclasses import dataclass  # Imports dataclass for structured cost weights and targets.
from typing import Optional, Sequence, Any  # Imports typing utilities for optional inputs and generic values.

import numpy as np  # Imports NumPy for numeric vector and matrix operations.
from traj_opt.pinocchio_kin_dyn import RobotModelPinocchio  # Imports robot model type.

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

    def __init__(self, robot_model: Any) -> None:  # Defines the constructor.
        self.robot_model = robot_model  # Stores robot model object from pinocchio_kin_dyn.py.
        self.nq = int(robot_model.nq)  # Stores configuration dimension.
        self.nv = int(robot_model.nv)  # Stores velocity dimension.
        self.nx = int(robot_model.nx)  # Stores full-body state dimension.
        self.nu = int(robot_model.nu)  # Stores full-body control dimension.
        self.nx_srbd = 13  # Stores SRB centroidal state dimension [c, cdot, quat, omega].

    def as_vector(self, value: ArrayLike, expected_size: int, name: str) -> np.ndarray:  # Converts input to a validated vector.
        arr = np.asarray(value, dtype=float).reshape(-1)  # Converts input to flat float vector.
        if arr.shape[0] != expected_size:  # Checks vector size.
            raise ValueError(f"{name} must have size {expected_size}, got {arr.shape[0]}.")  # Raises size error.
        if not np.all(np.isfinite(arr)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric validity error.
        return arr  # Returns validated vector.

    def as_matrix(self, value: Any, expected_cols: int, name: str) -> np.ndarray:  # Converts input to a validated matrix.
        mat = np.asarray(value, dtype=float)  # Converts input to NumPy matrix.
        if mat.ndim != 2:  # Checks that input is a matrix.
            raise ValueError(f"{name} must be a 2D array.")  # Raises dimensionality error.
        if mat.shape[1] != expected_cols:  # Checks expected column count.
            raise ValueError(f"{name} must have {expected_cols} columns, got {mat.shape[1]}.")  # Raises column error.
        if not np.all(np.isfinite(mat)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric validity error.
        return mat  # Returns validated matrix.

    def is_casadi_type(self, value: Any) -> bool:  # Checks whether value is a CasADi object.
        if ca is None:  # Checks whether CasADi is unavailable.
            return False  # Returns False when CasADi is not installed.
        return isinstance(value, (ca.SX, ca.MX, ca.DM))  # Checks CasADi symbolic/numeric types.

    def split_state(self, x: Any):  # Splits full-body state into q and v.
        if self.is_casadi_type(x):  # Checks symbolic state case.
            return self.robot_model.split_state_ca(x)  # Uses robot symbolic split helper.
        x = self.as_vector(x, self.nx, "x")  # Validates numeric full-body state.
        q = x[: self.nq]  # Extracts configuration.
        v = x[self.nq :]  # Extracts velocity.
        return q, v  # Returns q and v.

    def split_srbd_state(self, x: Any):  # Splits centroidal SRB state.
        """
        Purpose:
            Split SRB state into COM position, COM velocity,
            base quaternion, and angular velocity.

        SRB state:
            x = [cx, cy, cz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz]
        """

        if self.is_casadi_type(x):  # Checks symbolic state case.
            com_position = x[0:3]  # Extracts symbolic COM position.
            com_velocity = x[3:6]  # Extracts symbolic COM velocity.
            base_quaternion = x[6:10]  # Extracts symbolic base quaternion.
            angular_velocity = x[10:13]  # Extracts symbolic angular velocity.
            return com_position, com_velocity, base_quaternion, angular_velocity  # Returns symbolic state parts.

        x = self.as_vector(x, self.nx_srbd, "x_srbd")  # Validates numeric SRB state.
        com_position = x[0:3]  # Extracts COM position.
        com_velocity = x[3:6]  # Extracts COM velocity.
        base_quaternion = x[6:10]  # Extracts base quaternion.
        angular_velocity = x[10:13]  # Extracts angular velocity.
        return com_position, com_velocity, base_quaternion, angular_velocity  # Returns numeric state parts.

    def quadratic_cost(self, error: Any, weight: float | np.ndarray = 1.0):  # Computes weighted squared error.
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
        return float(error.T @ W @ error)  # Returns matrix-weighted numeric cost.

    def get_reference_at_node(self, reference: Any, k: int, name: str):  # Extracts reference at node k.
        if reference is None:  # Checks missing reference.
            raise ValueError(f"{name} is required but was None.")  # Raises missing-reference error.
        arr = np.asarray(reference, dtype=float)  # Converts reference to NumPy array.
        if arr.ndim == 0:  # Checks scalar reference.
            return float(arr)  # Returns scalar reference.
        if arr.ndim == 1:  # Checks constant reference vector.
            return arr  # Returns constant reference directly.
        if k < 0 or k >= arr.shape[0]:  # Checks node index bounds.
            raise IndexError(f"k={k} is outside {name} horizon length {arr.shape[0]}.")  # Raises index error.
        return arr[k]  # Returns kth reference row.


@dataclass  # Converts this class into a dataclass.
class QuadrupedSRBTrotCostWeights:  # Stores scalar cost weights for centroidal SRB quadruped trotting.
    w_com_tracking: float = 100.0  # Weights COM position tracking.
    w_com_velocity: float = 50.0  # Weights COM velocity tracking.
    w_com_height: float = 100.0  # Weights COM height tracking.
    w_base_orientation: float = 25.0  # Weights base quaternion tracking.
    w_angular_velocity: float = 10.0  # Weights base angular velocity tracking.
    w_contact_force_regularization: float = 1e-3  # Weights contact-force magnitude regularization.
    w_force_rate: float = 1e-4  # Weights contact-force rate smoothing.
    w_terminal_forward_distance: float = 500.0  # Weights final forward displacement.
    w_terminal_orientation: float = 100.0  # Weights terminal base orientation.


@dataclass  # Converts this class into a dataclass.
class QuadrupedSRBTrotCostTargets:  # Stores references and targets for centroidal SRB quadruped trotting.
    com_ref: Optional[np.ndarray] = None  # Stores COM position reference with shape (N, 3) or (3,).
    com_velocity_ref: Optional[np.ndarray] = None  # Stores COM velocity reference with shape (N, 3) or (3,).
    com_height_ref: Optional[float | np.ndarray] = None  # Stores desired COM height as scalar or trajectory.
    base_orientation_ref: Optional[np.ndarray] = None  # Stores desired base quaternion reference with shape (N, 4) or (4,).
    angular_velocity_ref: Optional[np.ndarray] = None  # Stores desired angular velocity reference with shape (N, 3) or (3,).
    target_forward_distance: Optional[float] = None  # Stores desired final forward displacement.
    terminal_base_orientation_ref: Optional[np.ndarray] = None  # Stores desired terminal base quaternion.


class QuadrupedSRBTrotRunningCost(CostFunctionBase):  # Defines running-cost terms for centroidal SRB quadruped trotting.
    """
    Purpose:
        Implement per-node running costs for centroidal SRB flat-ground trotting.

    State convention:
        x = [c, cdot, q_base, omega]

    Control convention:
        u = lambda = contact forces.
    """

    def com_tracking_cost(self, com_position: Any, com_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes COM position tracking cost.
        error = com_position - com_ref  # Computes COM position error.
        return self.quadratic_cost(error, weights.w_com_tracking)  # Returns weighted COM tracking cost.

    def com_velocity_cost(self, com_velocity: Any, com_velocity_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes COM velocity tracking cost.
        error = com_velocity - com_velocity_ref  # Computes COM velocity error.
        return self.quadratic_cost(error, weights.w_com_velocity)  # Returns weighted COM velocity cost.

    def com_height_cost(self, com_position: Any, com_height_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes COM height tracking cost.
        height_error = com_position[2] - com_height_ref  # Computes COM height error.
        return weights.w_com_height * height_error * height_error  # Returns weighted scalar height cost.

    def base_orientation_cost(self, base_quaternion: Any, base_orientation_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes base orientation cost.
        error = base_quaternion - base_orientation_ref  # Computes quaternion-coordinate error.
        return self.quadratic_cost(error, weights.w_base_orientation)  # Returns weighted orientation cost.

    def angular_velocity_cost(self, angular_velocity: Any, angular_velocity_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes angular velocity cost.
        error = angular_velocity - angular_velocity_ref  # Computes angular velocity error.
        return self.quadratic_cost(error, weights.w_angular_velocity)  # Returns weighted angular velocity cost.

    def contact_force_regularization_cost(self, contact_forces: dict[str, Any], weights: QuadrupedSRBTrotCostWeights):  # Penalizes contact-force magnitude.
        total_cost = ca.DM(0.0) if ca is not None else 0.0  # Initializes symbolic or numeric total cost.
        for force in contact_forces.values():  # Iterates through contact forces.
            total_cost += self.quadratic_cost(force, weights.w_contact_force_regularization)  # Adds force magnitude penalty.
        return total_cost  # Returns contact-force regularization cost.

    def contact_force_rate_cost(self, contact_forces: dict[str, Any], previous_contact_forces: Optional[dict[str, Any]], weights: QuadrupedSRBTrotCostWeights):  # Penalizes force changes.
        if previous_contact_forces is None:  # Checks first-node case.
            return ca.DM(0.0) if ca is not None else 0.0  # Returns zero force-rate cost at first node.

        total_cost = ca.DM(0.0) if ca is not None else 0.0  # Initializes symbolic or numeric total cost.

        for foot_name, force in contact_forces.items():  # Iterates through current forces.
            if foot_name in previous_contact_forces:  # Checks matching previous force.
                error = force - previous_contact_forces[foot_name]  # Computes force difference.
                total_cost += self.quadratic_cost(error, weights.w_force_rate)  # Adds force-rate smoothing cost.

        return total_cost  # Returns force-rate cost.

    def quadruped_running_cost(
        self,
        k: int,
        x: Any,
        contact_forces: dict[str, Any],
        previous_contact_forces: Optional[dict[str, Any]],
        targets: QuadrupedSRBTrotCostTargets,
        weights: QuadrupedSRBTrotCostWeights,
    ):  # Computes total running cost at one centroidal OCP node.
        """
        Purpose:
            Build the SRB running cost at node k.

        Inputs:
            x:
                SRB state [c, cdot, q_base, omega].

            contact_forces:
                Dictionary foot_name -> 3D force.

            previous_contact_forces:
                Previous-node force dictionary used for force-rate smoothing.

        Output:
            Scalar numeric or symbolic cost.
        """

        com_position, com_velocity, base_quaternion, angular_velocity = self.split_srbd_state(x)  # Splits SRB state.

        total_cost = ca.DM(0.0) if ca is not None else 0.0  # Initializes symbolic or numeric total cost.

        if targets.com_ref is not None:  # Checks COM reference availability.
            com_ref_k = self.get_reference_at_node(targets.com_ref, k, "com_ref")  # Gets COM reference at node k.
            total_cost += self.com_tracking_cost(com_position, com_ref_k, weights)  # Adds COM tracking cost.

        if targets.com_velocity_ref is not None:  # Checks COM velocity reference availability.
            com_vel_ref_k = self.get_reference_at_node(targets.com_velocity_ref, k, "com_velocity_ref")  # Gets velocity reference at node k.
            total_cost += self.com_velocity_cost(com_velocity, com_vel_ref_k, weights)  # Adds COM velocity tracking cost.

        if targets.com_height_ref is not None:  # Checks COM height reference availability.
            com_height_ref_k = self.get_reference_at_node(targets.com_height_ref, k, "com_height_ref")  # Gets height reference at node k.
            total_cost += self.com_height_cost(com_position, com_height_ref_k, weights)  # Adds COM height cost.

        if targets.base_orientation_ref is not None:  # Checks base orientation reference availability.
            orientation_ref_k = self.get_reference_at_node(targets.base_orientation_ref, k, "base_orientation_ref")  # Gets orientation reference.
            total_cost += self.base_orientation_cost(base_quaternion, orientation_ref_k, weights)  # Adds orientation tracking cost.

        if targets.angular_velocity_ref is not None:  # Checks angular velocity reference availability.
            omega_ref_k = self.get_reference_at_node(targets.angular_velocity_ref, k, "angular_velocity_ref")  # Gets angular velocity reference.
            total_cost += self.angular_velocity_cost(angular_velocity, omega_ref_k, weights)  # Adds angular velocity tracking cost.

        if contact_forces is not None:  # Checks contact force availability.
            total_cost += self.contact_force_regularization_cost(contact_forces, weights)  # Adds contact-force regularization.

        if contact_forces is not None:  # Checks contact force availability.
            total_cost += self.contact_force_rate_cost(contact_forces, previous_contact_forces, weights)  # Adds force-rate smoothing.

        return total_cost  # Returns total running cost.


class QuadrupedSRBTrotTerminalCost(CostFunctionBase):  # Defines terminal-cost terms for centroidal SRB quadruped trotting.
    """
    Purpose:
        Implement final-node costs for centroidal SRB flat-ground trotting.
    """

    def terminal_com_position_cost(self, terminal_com_position: Any, terminal_com_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes terminal COM cost.
        error = terminal_com_position - terminal_com_ref  # Computes terminal COM position error.
        return self.quadratic_cost(error, weights.w_com_tracking)  # Returns terminal COM cost.

    def terminal_forward_distance_cost(self, terminal_com_position: Any, initial_com_position: Any, target_forward_distance: float, weights: QuadrupedSRBTrotCostWeights):  # Computes forward displacement cost.
        forward_distance = terminal_com_position[0] - initial_com_position[0]  # Computes achieved forward displacement.
        error = forward_distance - target_forward_distance  # Computes forward displacement error.
        return weights.w_terminal_forward_distance * error * error  # Returns weighted forward displacement cost.

    def terminal_orientation_cost(self, terminal_base_quaternion: Any, terminal_base_orientation_ref: Any, weights: QuadrupedSRBTrotCostWeights):  # Computes terminal orientation cost.
        error = terminal_base_quaternion - terminal_base_orientation_ref  # Computes terminal quaternion-coordinate error.
        return self.quadratic_cost(error, weights.w_terminal_orientation)  # Returns weighted terminal orientation cost.

    def quadruped_terminal_cost(
        self,
        x_terminal: Any,
        targets: QuadrupedSRBTrotCostTargets,
        weights: QuadrupedSRBTrotCostWeights,
        initial_com_position: Optional[Any] = None,
    ):  # Computes total terminal cost.
        """
        Purpose:
            Build terminal cost for centroidal SRB OCP.

        Inputs:
            x_terminal:
                Final SRB state [c, cdot, q_base, omega].

            initial_com_position:
                Initial COM position, required for forward-distance terminal cost.

        Output:
            Scalar numeric or symbolic terminal cost.
        """

        terminal_com_position, _, terminal_base_quaternion, _ = self.split_srbd_state(x_terminal)  # Splits final SRB state.

        total_cost = ca.DM(0.0) if ca is not None else 0.0  # Initializes symbolic or numeric total cost.

        if targets.com_ref is not None:  # Checks COM reference availability.
            terminal_com_ref = targets.com_ref[-1] if np.asarray(targets.com_ref).ndim == 2 else targets.com_ref  # Gets final COM reference.
            total_cost += self.terminal_com_position_cost(terminal_com_position, terminal_com_ref, weights)  # Adds terminal COM cost.

        if targets.target_forward_distance is not None:  # Checks forward target availability.
            if initial_com_position is None:  # Checks missing initial COM.
                raise ValueError("initial_com_position is required for terminal_forward_distance_cost.")  # Raises missing input error.
            total_cost += self.terminal_forward_distance_cost(  # Adds terminal forward-distance cost.
                terminal_com_position=terminal_com_position,  # Passes terminal COM.
                initial_com_position=initial_com_position,  # Passes initial COM.
                target_forward_distance=targets.target_forward_distance,  # Passes target distance.
                weights=weights,  # Passes cost weights.
            )

        if targets.terminal_base_orientation_ref is not None:  # Checks terminal orientation reference.
            total_cost += self.terminal_orientation_cost(  # Adds terminal orientation cost.
                terminal_base_quaternion=terminal_base_quaternion,  # Passes terminal quaternion.
                terminal_base_orientation_ref=targets.terminal_base_orientation_ref,  # Passes desired terminal quaternion.
                weights=weights,  # Passes cost weights.
            )

        return total_cost  # Returns total terminal cost.


class QuadrupedCostFunction(QuadrupedSRBTrotRunningCost, QuadrupedSRBTrotTerminalCost):  # Combines running and terminal centroidal quadruped costs.
    """
    Purpose:
        Final user-facing cost-function class for centroidal SRB flat-ground trotting.
    """

    def __init__(self, robot_model: RobotModelPinocchio):  # Defines constructor.
        super().__init__(robot_model)  # Initializes CostFunctionBase through inheritance.

    def total_cost(
        self,
        X: Sequence[Any],
        contact_force_traj: Sequence[dict[str, Any]],
        targets: QuadrupedSRBTrotCostTargets,
        weights: QuadrupedSRBTrotCostWeights,
    ):  # Computes total trajectory cost.
        """
        Purpose:
            Sum running costs over all nodes and terminal cost at final node.

        Inputs:
            X:
                SRB state trajectory.

            contact_force_traj:
                Contact-force trajectory.

        Output:
            Scalar numeric or symbolic total trajectory cost.
        """

        if len(X) == 0:  # Checks empty trajectory.
            raise ValueError("X must contain at least one state.")  # Raises empty trajectory error.

        if len(contact_force_traj) != len(X):  # Checks force trajectory length.
            raise ValueError("contact_force_traj must have the same length as X.")  # Raises length mismatch error.

        total = ca.DM(0.0) if ca is not None else 0.0  # Initializes symbolic or numeric total cost.

        previous_forces = None  # Initializes previous force dictionary.

        for k in range(len(X)):  # Iterates through trajectory nodes.
            total += self.quadruped_running_cost(  # Adds running cost at node k.
                k=k,  # Passes node index.
                x=X[k],  # Passes SRB state.
                contact_forces=contact_force_traj[k],  # Passes current contact forces.
                previous_contact_forces=previous_forces,  # Passes previous contact forces.
                targets=targets,  # Passes targets.
                weights=weights,  # Passes weights.
            )
            previous_forces = contact_force_traj[k]  # Updates previous force dictionary.

        initial_com_position, _, _, _ = self.split_srbd_state(X[0])  # Extracts initial COM position.

        total += self.quadruped_terminal_cost(  # Adds terminal cost.
            x_terminal=X[-1],  # Passes final SRB state.
            targets=targets,  # Passes targets.
            weights=weights,  # Passes weights.
            initial_com_position=initial_com_position,  # Passes initial COM.
        )

        return total  # Returns total trajectory cost.