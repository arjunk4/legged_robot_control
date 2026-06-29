from __future__ import annotations  # Enables postponed evaluation of type hints.

from dataclasses import dataclass  # Imports dataclass for lightweight data containers.
from typing import Optional, Sequence, Any, Tuple  # Imports typing helpers.

import numpy as np  # Imports NumPy for numerical arrays.

try:  # Tries to import CasADi.
    import casadi as ca  # Imports CasADi for symbolic residual construction.
except ImportError:  # Handles missing CasADi.
    ca = None  # Keeps numeric constraint evaluation usable without CasADi.

try:  # Tries to import Pinocchio.
    import pinocchio as pin  # Imports Pinocchio for orientation conversions.
except ImportError:  # Handles missing Pinocchio.
    pin = None  # Keeps non-orientation functionality usable.

from traj_opt.pinocchio_kin_dyn import (  # Imports robot-model types and helpers.
    SingleRigidBodyDynamics,  # Imports SRB dynamics superclass.
    ArrayLike,  # Imports accepted array-like type alias.
)


@dataclass  # Converts this class into a dataclass.
class BoundaryCondition:  # Stores SRB boundary constraints.
    """
    Stores boundary constraints for the centroidal SRB trot OCP.

    State convention:
        x = [c, c_dot, q_base_xyzw, omega]

    Boundary quantities:
        initial/final state,
        initial/final COM velocity,
        initial/final COM acceleration,
        initial/final angular velocity,
        initial/final twist,
        initial/final contact force,
        final orientation.
    """

    x_initial: np.ndarray  # Stores fixed initial SRB state.
    x_final: Optional[np.ndarray] = None  # Stores optional fixed final SRB state.

    lambda_initial: Optional[np.ndarray] = None  # Stores optional initial flat contact-force vector.
    lambda_final: Optional[np.ndarray] = None  # Stores optional final flat contact-force vector.

    initial_linear_velocity: Optional[np.ndarray] = None  # Stores optional initial COM linear velocity.
    final_linear_velocity: Optional[np.ndarray] = None  # Stores optional final COM linear velocity.

    initial_linear_acceleration: Optional[np.ndarray] = None  # Stores optional initial COM acceleration.
    final_linear_acceleration: Optional[np.ndarray] = None  # Stores optional final COM acceleration.

    initial_angular_velocity: Optional[np.ndarray] = None  # Stores optional initial base angular velocity.
    final_angular_velocity: Optional[np.ndarray] = None  # Stores optional final base angular velocity.

    initial_twist: Optional[np.ndarray] = None  # Stores optional initial twist [linear velocity, angular velocity].
    final_twist: Optional[np.ndarray] = None  # Stores optional final twist [linear velocity, angular velocity].

    final_orientation: Optional[np.ndarray] = None  # Stores optional final orientation as quaternion, RPY, or rotation matrix.


@dataclass  # Converts this class into a dataclass.
class QuadrupedSRBTrotConstraintSettings:  # Stores task-specific SRB trot constraint settings.
    """
    Stores task-specific settings for SRB trotting constraints.

    This replaces the old ContactConstraintConfig.

    Purpose:
        Keep contact schedule, foothold references, friction coefficient,
        COM height bounds, reachability bounds, and force limits together.
    """

    contact_schedule: Any  # Stores contact schedule object.
    footstep_reference: Any  # Stores fixed foothold reference object.

    friction_coefficient: float = 0.6  # Stores friction coefficient mu.
    ground_height: float = 0.0  # Stores flat-ground z height.

    com_height_min: float = 0.20  # Stores minimum allowed COM height.
    com_height_max: float = 0.45  # Stores maximum allowed COM height.

    max_reach: float = 0.45  # Stores maximum allowed horizontal COM-to-foot reach.
    max_vertical_force: float = 250.0  # Stores maximum vertical GRF per foot.


@dataclass  # Converts this class into a dataclass.
class QuadrupedSRBTrotConstraintTolerances:  # Stores task-specific constraint tolerances.
    """
    Stores tolerances for the SRB trot constraint set.

    These tolerances are not used as optimizer bounds directly unless
    the transcription/solver chooses to soften constraints.
    """

    dynamics_tolerance: float = 1e-6  # Stores tolerance for SRB dynamics residuals.
    continuity_tolerance: float = 1e-6  # Stores tolerance for multiple-shooting continuity defects.
    boundary_tolerance: float = 1e-6  # Stores tolerance for boundary residuals.
    com_height_tolerance: float = 1e-5  # Stores tolerance for COM height inequality residuals.
    reachability_tolerance: float = 1e-5  # Stores tolerance for reachability residuals.
    force_tolerance: float = 1e-6  # Stores tolerance for contact-force residuals.
    friction_tolerance: float = 1e-6  # Stores tolerance for friction-cone residuals.


class ConstraintSetBase:  # Defines base superclass for all constraint sets.
    """
    Base superclass for SRB constraints.

    Purpose:
        Store the robot model, boundary conditions, task settings,
        dimensions, and reusable validation helpers.
    """

    def __init__(  # Defines constructor.
        self,  # Refers to current object.
        robot_model: SingleRigidBodyDynamics,  # Receives robot model with SRB dynamics.
        boundary_conditions: BoundaryCondition,  # Receives SRB boundary conditions.
        settings: QuadrupedSRBTrotConstraintSettings,  # Receives SRB trot settings.
        tolerances: Optional[QuadrupedSRBTrotConstraintTolerances] = None,  # Receives optional tolerances.
    ) -> None:  # Returns nothing.

        if not isinstance(robot_model, SingleRigidBodyDynamics):  # Checks robot model type.
            raise TypeError("robot_model must inherit from SingleRigidBodyDynamics.")  # Raises type error.

        self.robot_model = robot_model  # Stores robot model.

        self.nx_srbd = 13  # Stores SRB state size [c, c_dot, q_base, omega].
        self.n_lambda = 3 * int(robot_model.number_of_contacts)  # Stores flat lambda size.

        self.boundary_conditions = boundary_conditions  # Stores boundary conditions.
        self.settings = settings  # Stores task-specific constraint settings.
        self.tolerances = tolerances or QuadrupedSRBTrotConstraintTolerances()  # Stores tolerances.

        self._validate_boundary_conditions(self.boundary_conditions)  # Validates boundary conditions.
        self._validate_settings(self.settings)  # Validates task settings.
        self._validate_tolerances(self.tolerances)  # Validates task tolerances.

    def is_casadi_type(  # Checks whether value is a CasADi object.
        self,  # Refers to current object.
        value: Any,  # Receives arbitrary value.
    ) -> bool:  # Returns True if CasADi type.

        if ca is None:  # Checks missing CasADi.
            return False  # Returns False when CasADi is unavailable.

        return isinstance(value, (ca.SX, ca.MX, ca.DM))  # Checks CasADi types.

    def as_vector(  # Converts input into validated vector.
        self,  # Refers to current object.
        value: ArrayLike,  # Receives input value.
        expected_size: int,  # Receives expected vector size.
        name: str,  # Receives variable name.
    ) -> np.ndarray:  # Returns NumPy vector.

        return self.robot_model.as_vector(value, expected_size, name)  # Delegates validation to robot model.

    def _concat(  # Concatenates numeric or symbolic residual blocks.
        self,  # Refers to current object.
        blocks: Sequence[Any],  # Receives list of residual blocks.
    ):  # Returns concatenated residual vector.

        blocks = [block for block in blocks if block is not None]  # Removes None blocks.

        if len(blocks) == 0:  # Checks empty list.
            return np.array([], dtype=float)  # Returns empty numeric vector.

        if any(self.is_casadi_type(block) for block in blocks):  # Checks symbolic case.
            return ca.vertcat(*blocks)  # Returns symbolic vertical concatenation.

        return np.concatenate([np.asarray(block, dtype=float).reshape(-1) for block in blocks])  # Returns numeric concatenation.

    def split_srbd_state(  # Splits SRB state.
        self,  # Refers to current object.
        x: Any,  # Receives SRB state.
    ):  # Returns c, cdot, qbase, omega.

        if self.is_casadi_type(x):  # Checks symbolic state.
            c = x[0:3]  # Extracts symbolic COM position.
            cdot = x[3:6]  # Extracts symbolic COM velocity.
            qbase = x[6:10]  # Extracts symbolic base quaternion.
            omega = x[10:13]  # Extracts symbolic angular velocity.
            return c, cdot, qbase, omega  # Returns symbolic components.

        x = self.as_vector(x, self.nx_srbd, "x_srbd")  # Validates numeric SRB state.
        c = x[0:3]  # Extracts COM position.
        cdot = x[3:6]  # Extracts COM velocity.
        qbase = x[6:10]  # Extracts base quaternion.
        omega = x[10:13]  # Extracts angular velocity.
        return c, cdot, qbase, omega  # Returns numeric components.

    def validate_lambda_flat(  # Validates flat contact-force vector.
        self,  # Refers to current object.
        lambda_flat: ArrayLike,  # Receives flat lambda vector.
    ) -> np.ndarray:  # Returns validated lambda vector.

        return self.as_vector(lambda_flat, self.n_lambda, "lambda_flat")  # Validates lambda size.

    def lambda_to_dict(  # Converts flat lambda into dictionary using robot-model helper.
        self,  # Refers to current object.
        lambda_flat: Any,  # Receives flat lambda vector.
    ) -> dict[str, Any]:  # Returns foot_name -> force dictionary.

        if hasattr(self.robot_model, "unpack_lambda"):  # Checks if robot model implements lambda unpacking.
            return self.robot_model.unpack_lambda(lambda_flat)  # Uses robot-model implementation.

        if self.is_casadi_type(lambda_flat):  # Checks symbolic fallback.
            return {  # Builds symbolic force dictionary.
                foot_name: lambda_flat[3 * i : 3 * i + 3]  # Extracts force slice.
                for i, foot_name in enumerate(self.robot_model.contact_frame_names)  # Iterates feet.
            }

        lambda_flat = self.validate_lambda_flat(lambda_flat)  # Validates numeric lambda vector.

        return {  # Builds numeric force dictionary.
            foot_name: lambda_flat[3 * i : 3 * i + 3]  # Extracts force slice.
            for i, foot_name in enumerate(self.robot_model.contact_frame_names)  # Iterates feet.
        }

    def orientation_to_quaternion_xyzw(  # Converts orientation reference to quaternion.
        self,  # Refers to current object.
        orientation: np.ndarray,  # Receives orientation reference.
        name: str,  # Receives variable name.
    ) -> np.ndarray:  # Returns quaternion xyzw.

        arr = np.asarray(orientation, dtype=float)  # Converts orientation to array.

        if arr.shape == (4,):  # Checks quaternion case.
            norm = np.linalg.norm(arr)  # Computes quaternion norm.
            if norm <= 0.0:  # Checks invalid quaternion.
                raise ValueError(f"{name} quaternion has zero norm.")  # Raises quaternion error.
            return arr / norm  # Returns normalized quaternion.

        if arr.shape == (3,):  # Checks RPY case.
            if pin is None:  # Checks Pinocchio availability.
                raise ImportError("Pinocchio is required to convert RPY to quaternion.")  # Raises import error.
            R = pin.rpy.rpyToMatrix(arr)  # Converts RPY to rotation matrix.
            return np.asarray(pin.Quaternion(R).coeffs(), dtype=float)  # Returns xyzw quaternion.

        if arr.shape == (3, 3):  # Checks rotation matrix case.
            if pin is None:  # Checks Pinocchio availability.
                raise ImportError("Pinocchio is required to convert rotation matrix to quaternion.")  # Raises import error.
            return np.asarray(pin.Quaternion(arr).coeffs(), dtype=float)  # Returns xyzw quaternion.

        raise ValueError(f"{name} must be shape (4,), (3,), or (3,3).")  # Raises orientation-shape error.

    def _validate_boundary_conditions(  # Validates boundary conditions.
        self,  # Refers to current object.
        boundary_conditions: BoundaryCondition,  # Receives boundary conditions.
    ) -> None:  # Returns nothing.

        boundary_conditions.x_initial = self.as_vector(boundary_conditions.x_initial, self.nx_srbd, "x_initial")  # Validates initial state.

        if boundary_conditions.x_final is not None:  # Checks final state.
            boundary_conditions.x_final = self.as_vector(boundary_conditions.x_final, self.nx_srbd, "x_final")  # Validates final state.

        if boundary_conditions.lambda_initial is not None:  # Checks initial lambda.
            boundary_conditions.lambda_initial = self.as_vector(boundary_conditions.lambda_initial, self.n_lambda, "lambda_initial")  # Validates initial lambda.

        if boundary_conditions.lambda_final is not None:  # Checks final lambda.
            boundary_conditions.lambda_final = self.as_vector(boundary_conditions.lambda_final, self.n_lambda, "lambda_final")  # Validates final lambda.

        for attr in ["initial_linear_velocity", "final_linear_velocity"]:  # Iterates linear velocity attributes.
            value = getattr(boundary_conditions, attr)  # Reads attribute value.
            if value is not None:  # Checks value exists.
                setattr(boundary_conditions, attr, self.as_vector(value, 3, attr))  # Validates 3D velocity.

        for attr in ["initial_linear_acceleration", "final_linear_acceleration"]:  # Iterates acceleration attributes.
            value = getattr(boundary_conditions, attr)  # Reads attribute value.
            if value is not None:  # Checks value exists.
                setattr(boundary_conditions, attr, self.as_vector(value, 3, attr))  # Validates 3D acceleration.

        for attr in ["initial_angular_velocity", "final_angular_velocity"]:  # Iterates angular velocity attributes.
            value = getattr(boundary_conditions, attr)  # Reads attribute value.
            if value is not None:  # Checks value exists.
                setattr(boundary_conditions, attr, self.as_vector(value, 3, attr))  # Validates 3D angular velocity.

        for attr in ["initial_twist", "final_twist"]:  # Iterates twist attributes.
            value = getattr(boundary_conditions, attr)  # Reads attribute value.
            if value is not None:  # Checks value exists.
                setattr(boundary_conditions, attr, self.as_vector(value, 6, attr))  # Validates 6D twist.

        if boundary_conditions.final_orientation is not None:  # Checks final orientation.
            boundary_conditions.final_orientation = self.orientation_to_quaternion_xyzw(  # Converts orientation to quaternion.
                boundary_conditions.final_orientation,  # Passes orientation reference.
                "final_orientation",  # Passes variable name.
            )

    def _validate_settings(  # Validates SRB trot settings.
        self,  # Refers to current object.
        settings: QuadrupedSRBTrotConstraintSettings,  # Receives settings object.
    ) -> None:  # Returns nothing.

        if settings.friction_coefficient <= 0.0:  # Checks friction coefficient.
            raise ValueError("friction_coefficient must be positive.")  # Raises friction error.

        if settings.com_height_min >= settings.com_height_max:  # Checks COM height range.
            raise ValueError("com_height_min must be smaller than com_height_max.")  # Raises height-bound error.

        if settings.max_reach <= 0.0:  # Checks reach radius.
            raise ValueError("max_reach must be positive.")  # Raises reach error.

        if settings.max_vertical_force <= 0.0:  # Checks vertical force limit.
            raise ValueError("max_vertical_force must be positive.")  # Raises force-limit error.

    def _validate_tolerances(  # Validates SRB trot tolerances.
        self,  # Refers to current object.
        tolerances: QuadrupedSRBTrotConstraintTolerances,  # Receives tolerances.
    ) -> None:  # Returns nothing.

        for name, value in tolerances.__dict__.items():  # Iterates tolerance values.
            if value <= 0.0:  # Checks positivity.
                raise ValueError(f"{name} must be positive.")  # Raises tolerance error.


class QuadrupedSRBTrotPathConstraints(ConstraintSetBase):  # Defines SRB trot path constraints.
    """
    Implements path constraints for SRB trotting.

    Path constraints are enforced at trajectory nodes or intervals:
        SRB dynamics residuals,
        COM height bounds,
        foot reachability,
        contact phase force constraints,
        friction cone constraints,
        vertical GRF limits.
    """

    def srbd_dynamics_residual_at_node(  # Evaluates continuous SRB dynamics residual.
        self,  # Refers to current object.
        x: Any,  # Receives SRB state at node k.
        xdot: Any,  # Receives SRB state derivative at node k.
        lambda_flat: Any,  # Receives flat contact force at node k.
        foot_positions: dict[str, Any],  # Receives fixed foothold positions at node k.
    ):  # Returns 6D force/moment residual.

        lambda_dict = self.lambda_to_dict(lambda_flat)  # Converts lambda vector to dictionary.

        return self.robot_model.srbd_dynamics_residual(  # Calls SRB residual from pinocchio_kin_dyn.py.
            x=x,  # Passes SRB state.
            xdot=xdot,  # Passes SRB derivative.
            lambda_dict=lambda_dict,  # Passes contact forces.
            foot_positions=foot_positions,  # Passes fixed foothold parameters.
        )

    def com_height_residuals(  # Computes COM height inequality residuals.
        self,  # Refers to current object.
        x: Any,  # Receives SRB state.
    ):  # Returns residuals >= 0 when valid.

        c, _, _, _ = self.split_srbd_state(x)  # Extracts COM position.

        lower_residual = c[2] - self.settings.com_height_min  # Enforces c_z >= min height.
        upper_residual = self.settings.com_height_max - c[2]  # Enforces c_z <= max height.

        if self.is_casadi_type(lower_residual):  # Checks symbolic residual.
            return ca.vertcat(lower_residual, upper_residual)  # Returns symbolic residual vector.

        return np.array([lower_residual, upper_residual], dtype=float)  # Returns numeric residual vector.

    def foot_reachability_residuals(  # Computes foot reachability residuals.
        self,  # Refers to current object.
        x: Any,  # Receives SRB state.
        foot_positions: dict[str, Any],  # Receives fixed footholds at node k.
        stance_feet: Sequence[str],  # Receives stance feet at node k.
    ):  # Returns residuals >= 0 when valid.

        c, _, _, _ = self.split_srbd_state(x)  # Extracts COM position.

        residuals = []  # Initializes residual list.

        for foot_name in stance_feet:  # Iterates stance feet.
            p = foot_positions[foot_name]  # Reads fixed foothold position.
            delta_xyz = c - p  # Computes TRUE 3D COM-to-foot vector.

            if self.is_casadi_type(delta_xyz):  # Checks symbolic case.
                reach_sq = ca.dot(delta_xyz, delta_xyz)  # Computes symbolic squared 3D reach.
                residuals.append(self.settings.max_reach**2 - reach_sq)  # Adds squared reach residual.
            else:  # Handles numeric case.
                reach_sq = float(delta_xyz @ delta_xyz)  # Computes numeric squared 3D reach.
                residuals.append(self.settings.max_reach**2 - reach_sq)  # Adds squared reach residual.

        return self._concat(residuals)  # Returns stacked residuals.

    def fixed_foothold_ground_residuals(  # Checks fixed footholds lie on the ground.
        self,  # Refers to current object.
        foot_positions: dict[str, Any],  # Receives fixed foothold positions.
    ):  # Returns residuals equal zero when valid.

        residuals = []  # Initializes residual list.

        for foot_name in self.robot_model.contact_frame_names:  # Iterates all feet.
            p = foot_positions[foot_name]  # Reads fixed foothold.
            residuals.append(p[2] - self.settings.ground_height)  # Adds z-ground residual.

        return self._concat(residuals)  # Returns stacked residuals.

    def contact_phase_force_equalities(  # Computes contact phase equality constraints.
        self,  # Refers to current object.
        lambda_flat: Any,  # Receives flat contact force.
        k: int,  # Receives node index.
    ):  # Returns equality residuals.

        lambda_dict = self.lambda_to_dict(lambda_flat)  # Converts lambda vector to dictionary.

        residuals = []  # Initializes residual list.

        for foot_name in self.robot_model.contact_frame_names:  # Iterates contact feet.
            in_contact = self.settings.contact_schedule.is_in_contact(foot_name, k)  # Checks contact schedule.

            if not in_contact:  # Checks swing foot.
                residuals.append(lambda_dict[foot_name])  # Enforces swing-foot force = 0.

        return self._concat(residuals)  # Returns equality residuals.

    def linear_friction_cone_residuals(  # Computes linearized friction cone residuals.
        self,  # Refers to current object.
        force: Any,  # Receives 3D force [fx, fy, fz].
    ):  # Returns residuals >= 0 when valid.

        fx = force[0]  # Extracts x force.
        fy = force[1]  # Extracts y force.
        fz = force[2]  # Extracts z force.

        mu = self.settings.friction_coefficient  # Reads friction coefficient.

        residuals = [  # Builds friction residuals.
            mu * fz - fx,  # Enforces fx <= mu fz.
            mu * fz + fx,  # Enforces -fx <= mu fz.
            mu * fz - fy,  # Enforces fy <= mu fz.
            mu * fz + fy,  # Enforces -fy <= mu fz.
            fz,  # Enforces fz >= 0.
        ]

        return self._concat(residuals)  # Returns residual vector.

    def contact_force_inequalities(  # Computes contact force inequality constraints.
        self,  # Refers to current object.
        lambda_flat: Any,  # Receives flat contact force.
        k: int,  # Receives node index.
    ) -> Any:  # Returns residuals >= 0 when valid.

        lambda_dict = self.lambda_to_dict(lambda_flat)  # Converts lambda vector to dictionary.
        residuals = []  # Initializes residual list.

        for foot_name in self.robot_model.contact_frame_names:  # Iterates feet.
            force = lambda_dict[foot_name]  # Reads foot force vector [fx, fy, fz].
            in_contact = self.settings.contact_schedule.is_in_contact(foot_name, k)  # Checks stance/swing.

            if in_contact:  # Handles active stance foot constraints.
                # 1. Maps your "max_friction_violation" & "max_negative_normal_force" check
                residuals.append(self.linear_friction_cone_residuals(force))  # Adds friction cone (fx, fy vs mu*fz).
                
                # 2. Maps upper thrust limit
                residuals.append(self.settings.max_vertical_force - force[2])  # Adds upper vertical force residual.

        return self._concat(residuals)  # Returns stacked inequality residuals.

    def lambda_bounds(  # Returns box bounds for one lambda vector.
        self,  # Refers to current object.
    ) -> tuple[np.ndarray, np.ndarray]:  # Returns lower and upper lambda bounds.

        lower = -np.inf * np.ones(self.n_lambda)  # Initializes lower bounds.
        upper = np.inf * np.ones(self.n_lambda)  # Initializes upper bounds.

        return lower, upper  # Returns lambda bounds.

    def srbd_state_bounds(  # Returns broad SRB state bounds.
        self,  # Refers to current object.
    ) -> tuple[np.ndarray, np.ndarray]:  # Returns lower and upper state bounds.

        lower = -np.inf * np.ones(self.nx_srbd)  # Initializes lower SRB state bounds.
        upper = np.inf * np.ones(self.nx_srbd)  # Initializes upper SRB state bounds.

        lower[2] = self.settings.com_height_min  # Applies COM height lower bound.
        upper[2] = self.settings.com_height_max  # Applies COM height upper bound.

        return lower, upper  # Returns SRB state bounds.

    def path_constraints_at_node(  # Computes all node-level path constraints.
        self,  # Refers to current object.
        x: Any,  # Receives SRB state.
        lambda_flat: Any,  # Receives flat contact force.
        foot_positions: dict[str, Any],  # Receives fixed footholds.
        k: int,  # Receives node index.
    ) -> dict[str, Any]:  # Returns equality and inequality residuals.

        # Determine active stance feet from schedule at node k
        stance_feet = [
            foot_name for foot_name in self.robot_model.contact_frame_names
            if self.settings.contact_schedule.is_in_contact(foot_name, k)
        ]

        # Collect all equality constraints (Forces swing foot forces to exactly 0)
        equalities = [
            self.contact_phase_force_equalities(lambda_flat, k)
        ]

        # Collect all inequality constraints (Friction cone, normal force limits, com height, reachability)
        inequalities = [
            self.com_height_residuals(x),
            self.foot_reachability_residuals(x, foot_positions, stance_feet),
            self.contact_force_inequalities(lambda_flat, k)  # Calls the force bounds above.
        ]

        return {
            "g": self._concat([eq for eq in equalities if eq.size > 0]),  # Enforced as g(x, u) == 0.
            "h": self._concat([ineq for ineq in inequalities if ineq.size > 0])  # Enforced as h(x, u) >= 0.
        }

class QuadrupedSRBTrotBoundaryConstraints(QuadrupedSRBTrotPathConstraints):  # Defines SRB boundary and continuity constraints.
    """
    Implements boundary constraints for SRB trotting.

    Boundary constraints include:
        initial state,
        final state,
        final orientation,
        initial/final velocity,
        initial/final acceleration,
        initial/final twist,
        contact-force endpoint constraints,
        continuity defects between shooting nodes.
    """

    def initial_state_residual(  # Computes initial-state residual.
        self,  # Refers to current object.
        x0: Any,  # Receives initial state decision.
    ):  # Returns equality residual.

        return x0 - self.boundary_conditions.x_initial  # Enforces x0 = x_initial.

    def final_state_residual(  # Computes final-state residual.
        self,  # Refers to current object.
        xT: Any,  # Receives final state decision.
    ):  # Returns equality residual.

        if self.boundary_conditions.x_final is None:  # Checks missing final state target.
            return np.array([], dtype=float)  # Returns empty residual.

        return xT - self.boundary_conditions.x_final  # Enforces xT = x_final.

    def initial_lambda_residual(  # Computes initial contact-force residual.
        self,  # Refers to current object.
        lambda0: Any,  # Receives initial flat lambda.
    ):  # Returns equality residual.

        if self.boundary_conditions.lambda_initial is None:  # Checks missing initial lambda target.
            return np.array([], dtype=float)  # Returns empty residual.

        return lambda0 - self.boundary_conditions.lambda_initial  # Enforces initial lambda.

    def final_lambda_residual(  # Computes final contact-force residual.
        self,  # Refers to current object.
        lambdaT: Any,  # Receives final flat lambda.
    ):  # Returns equality residual.

        if self.boundary_conditions.lambda_final is None:  # Checks missing final lambda target.
            return np.array([], dtype=float)  # Returns empty residual.

        return lambdaT - self.boundary_conditions.lambda_final  # Enforces final lambda.

    def final_orientation_residual(  # Computes final base orientation residual.
        self,  # Refers to current object.
        xT: Any,  # Receives final SRB state.
    ):  # Returns equality residual.

        if self.boundary_conditions.final_orientation is None:  # Checks missing final orientation.
            return np.array([], dtype=float)  # Returns empty residual.

        _, _, qbase, _ = self.split_srbd_state(xT)  # Extracts terminal base quaternion.

        return qbase - self.boundary_conditions.final_orientation  # Enforces final quaternion.

    def velocity_boundary_residuals(  # Computes initial/final velocity residuals.
        self,  # Refers to current object.
        x0: Any,  # Receives initial state.
        xT: Any,  # Receives final state.
    ):  # Returns equality residuals.

        _, v0, _, w0 = self.split_srbd_state(x0)  # Extracts initial velocities.
        _, vT, _, wT = self.split_srbd_state(xT)  # Extracts final velocities.

        residuals = []  # Initializes residual list.

        if self.boundary_conditions.initial_linear_velocity is not None:  # Checks initial linear velocity target.
            residuals.append(v0 - self.boundary_conditions.initial_linear_velocity)  # Adds initial velocity residual.

        if self.boundary_conditions.final_linear_velocity is not None:  # Checks final linear velocity target.
            residuals.append(vT - self.boundary_conditions.final_linear_velocity)  # Adds final velocity residual.

        if self.boundary_conditions.initial_angular_velocity is not None:  # Checks initial angular velocity target.
            residuals.append(w0 - self.boundary_conditions.initial_angular_velocity)  # Adds initial omega residual.

        if self.boundary_conditions.final_angular_velocity is not None:  # Checks final angular velocity target.
            residuals.append(wT - self.boundary_conditions.final_angular_velocity)  # Adds final omega residual.

        if self.boundary_conditions.initial_twist is not None:  # Checks initial twist target.
            residuals.append(self._concat([v0, w0]) - self.boundary_conditions.initial_twist)  # Adds initial twist residual.

        if self.boundary_conditions.final_twist is not None:  # Checks final twist target.
            residuals.append(self._concat([vT, wT]) - self.boundary_conditions.final_twist)  # Adds final twist residual.

        return self._concat(residuals)  # Returns stacked velocity residuals.

    def acceleration_boundary_residuals(  # Computes initial/final acceleration residuals.
        self,  # Refers to current object.
        xdot0: Optional[Any],  # Receives initial SRB derivative.
        xdotT: Optional[Any],  # Receives final SRB derivative.
    ):  # Returns equality residuals.

        residuals = []  # Initializes residual list.

        if self.boundary_conditions.initial_linear_acceleration is not None:  # Checks initial acceleration target.
            if xdot0 is None:  # Checks missing derivative.
                raise ValueError("xdot0 is required for initial_linear_acceleration constraint.")  # Raises missing derivative error.
            residuals.append(xdot0[3:6] - self.boundary_conditions.initial_linear_acceleration)  # Adds initial acceleration residual.

        if self.boundary_conditions.final_linear_acceleration is not None:  # Checks final acceleration target.
            if xdotT is None:  # Checks missing derivative.
                raise ValueError("xdotT is required for final_linear_acceleration constraint.")  # Raises missing derivative error.
            residuals.append(xdotT[3:6] - self.boundary_conditions.final_linear_acceleration)  # Adds final acceleration residual.

        return self._concat(residuals)  # Returns stacked acceleration residuals.

    def dynamics_defect_from_prediction(  # Computes one multiple-shooting continuity defect.
        self,  # Refers to current object.
        x_next: Any,  # Receives decision next state.
        predicted_next: Any,  # Receives state predicted by transcription integration.
    ):  # Returns equality residual.

        """
        Computes the interval continuity residual.

        This is not itself an integrator.

        The transcription layer first computes:

            predicted_next = integrate(x_k, lambda_k, dt)

        This function only returns:

            defect = x_{k+1} - predicted_next

        A valid trajectory makes this defect equal zero.
        """

        return x_next - predicted_next  # Returns continuity defect.

    def dynamics_constraints_from_predictions(  # Computes all multiple-shooting continuity defects.
        self,  # Refers to current object.
        X: Sequence[Any],  # Receives decision state trajectory.
        X_predicted_next: Sequence[Any],  # Receives integrated next-state predictions.
    ):  # Returns equality residual vector.

        defects = []  # Initializes defect list.

        for k in range(len(X_predicted_next)):  # Iterates intervals.
            defects.append(  # Adds interval defect.
                self.dynamics_defect_from_prediction(  # Computes defect.
                    x_next=X[k + 1],  # Passes next decision state.
                    predicted_next=X_predicted_next[k],  # Passes integrated prediction.
                )
            )

        return self._concat(defects)  # Returns stacked continuity defects.

    def boundary_constraints(  # Computes all boundary constraints.
        self,  # Refers to current object.
        x0: Any,  # Receives initial state.
        xT: Any,  # Receives final state.
        lambda0: Optional[Any] = None,  # Receives optional initial lambda.
        lambdaT: Optional[Any] = None,  # Receives optional final lambda.
        xdot0: Optional[Any] = None,  # Receives optional initial derivative.
        xdotT: Optional[Any] = None,  # Receives optional final derivative.
    ):  # Returns equality residual vector.

        residuals = [  # Creates boundary residual list.
            self.initial_state_residual(x0),  # Adds initial state residual.
            self.final_state_residual(xT),  # Adds final state residual.
            self.final_orientation_residual(xT),  # Adds final orientation residual.
            self.velocity_boundary_residuals(x0, xT),  # Adds velocity/twist residuals.
            self.acceleration_boundary_residuals(xdot0, xdotT),  # Adds acceleration residuals.
        ]

        if lambda0 is not None:  # Checks initial lambda provided.
            residuals.append(self.initial_lambda_residual(lambda0))  # Adds initial lambda residual.

        if lambdaT is not None:  # Checks final lambda provided.
            residuals.append(self.final_lambda_residual(lambdaT))  # Adds final lambda residual.

        return self._concat(residuals)  # Returns stacked boundary residuals.


class QuadrupedSRBTrotConstraints(QuadrupedSRBTrotBoundaryConstraints):  # Defines final SRB trot constraint set.
    """
    Final constraint set for centroidal SRB trotting.

    Combines:
        path constraints,
        boundary constraints,
        continuity constraints,
        SRB dynamics residual helpers.
    """

    pass  # Keeps behavior inherited from path and boundary classes.