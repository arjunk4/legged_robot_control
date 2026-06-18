from __future__ import annotations  # Enables postponed evaluation of type hints.

from dataclasses import dataclass  # Imports dataclass for lightweight data containers.
from typing import Optional, Tuple  # Imports optional and tuple typing helpers.

import numpy as np  # Imports NumPy for numerical arrays.

from traj_opt.pinocchio_kin_dyn import (  # Imports robot-model types from Pinocchio kinematics/dynamics file.
    RobotDynamics,  # Imports base class that provides robot dynamics and inherited kinematics.
    ArrayLike,  # Imports accepted array-like type alias.
)

from traj_opt.cost_function import CostFunction  # Imports cost-function class.


@dataclass  # Converts this class into a dataclass.
class BoundaryCondition:  # Stores boundary/task constraints.
    """
    Stores boundary/task constraints.

    x_initial:
        Fixed initial state.

    x_final:
        Optional fixed final full state.

    final_position:
        Optional final end-effector position target.

    final_orientation:
        Optional final end-effector orientation target as a 3x3 rotation matrix.
    """

    x_initial: np.ndarray  # Stores fixed initial state.
    x_final: Optional[np.ndarray] = None  # Stores optional fixed final state.
    final_position: Optional[np.ndarray] = None  # Stores optional final end-effector position.
    final_orientation: Optional[np.ndarray] = None  # Stores optional final end-effector orientation.


@dataclass  # Converts this class into a dataclass.
class ConstraintTolerance:  # Stores generic constraint tolerances.
    """
    Stores numerical tolerances.

    Tolerance means the allowed small numerical error.
    In optimization, equality constraints are often satisfied approximately,
    not perfectly.
    """

    dynamics_tolerance: float = 1e-6  # Stores dynamics residual tolerance.
    boundary_tolerance: float = 1e-6  # Stores boundary residual tolerance.
    path_tolerance: float = 1e-6  # Stores path residual tolerance.
    task_tolerance: float = 1e-6  # Stores task-space residual tolerance.


@dataclass  # Converts this class into a dataclass.
class ContactConstraintConfig:  # Stores quadruped contact-constraint settings.
    contact_schedule: object  # Stores contact schedule object.
    friction_coefficient: float = 0.6  # Stores friction coefficient.
    ground_height: float = 0.0  # Stores flat-ground height.
    swing_clearance: float = 0.03  # Stores minimum swing-foot clearance.


@dataclass  # Converts this class into a dataclass.
class QuadrupedConstraintTolerance:  # Stores quadruped-specific tolerances.
    stance_height_tolerance: float = 1e-4  # Stores stance-foot height tolerance.
    stance_velocity_tolerance: float = 1e-4  # Stores stance-foot velocity tolerance.
    swing_clearance_tolerance: float = 1e-4  # Stores swing-clearance tolerance.
    force_tolerance: float = 1e-6  # Stores contact-force tolerance.
    inverse_dynamics_tolerance: float = 1e-4  # Stores inverse-dynamics residual tolerance.


class ConstraintSetBase:  # Defines base superclass for all constraints.
    """
    Base superclass for all constraints.

    This class stores:
    - robot model
    - optional cost function
    - boundary conditions
    - numerical tolerances
    - type wrappers and validation helpers
    """

    def __init__(  # Defines constructor.
        self,  # Refers to current object.
        robot_model: RobotDynamics,  # Receives robot model with dynamics and inherited kinematics.
        cost_function: Optional[CostFunction] = None,  # Receives optional cost function.
        boundary_conditions: Optional[BoundaryCondition] = None,  # Receives optional boundary conditions.
        tolerances: Optional[ConstraintTolerance] = None,  # Receives optional generic tolerances.
    ) -> None:  # Returns nothing.

        if not isinstance(robot_model, RobotDynamics):  # Checks that robot model has dynamics functionality.
            raise TypeError(  # Raises type error for invalid robot model.
                "robot_model must inherit from RobotDynamics."
            )

        if cost_function is not None and not isinstance(cost_function, CostFunction):  # Checks cost-function type.
            raise TypeError(  # Raises type error for invalid cost function.
                "cost_function must be None or an instance of CostFunction."
            )

        self.robot_model = robot_model  # Stores robot model.

        self.cost_function = cost_function  # Stores cost function.

        self.nq = robot_model.nq  # Stores configuration dimension.

        self.nv = robot_model.nv  # Stores velocity dimension.

        self.nx = robot_model.nx  # Stores state dimension.

        self.nu = robot_model.nu  # Stores control dimension.

        if boundary_conditions is None:  # Checks whether boundary conditions were omitted.
            boundary_conditions = BoundaryCondition(  # Creates default boundary conditions.
                x_initial=np.zeros(self.nx),  # Uses zero initial state.
            )

        self.boundary_conditions = boundary_conditions  # Stores boundary conditions.

        self.tolerances = tolerances if tolerances is not None else ConstraintTolerance()  # Stores generic tolerances.

        self._validate_boundary_conditions(self.boundary_conditions)  # Validates boundary-condition dimensions.

        self._validate_tolerances(self.tolerances)  # Validates generic tolerances.

    # ------------------------------------------------------------------
    # Type wrappers
    # ------------------------------------------------------------------

    def as_vector(  # Converts input into validated vector.
        self,  # Refers to current object.
        value: ArrayLike,  # Receives input value.
        expected_size: int,  # Receives expected vector size.
        name: str,  # Receives variable name for error messages.
    ) -> np.ndarray:  # Returns NumPy vector.
        """
        Convert input into a clean NumPy vector.

        This allows the user to pass lists, tuples, or arrays,
        while the internal code always receives a NumPy array.
        """

        return self.robot_model.as_vector(  # Uses inherited robot-model vector validator from pinocchio_kin_dyn.py.
            value,  # Passes input value.
            expected_size,  # Passes expected size.
            name,  # Passes variable name.
        )

    def as_matrix(  # Converts input into validated matrix.
        self,  # Refers to current object.
        value: ArrayLike,  # Receives input value.
        expected_shape: Tuple[int, int],  # Receives expected matrix shape.
        name: str,  # Receives variable name for error messages.
    ) -> np.ndarray:  # Returns NumPy matrix.
        """
        Convert input into a clean NumPy matrix.
        """

        mat = np.asarray(value, dtype=float)  # Converts input to float NumPy array.

        if mat.shape != expected_shape:  # Checks matrix shape.
            raise ValueError(  # Raises shape error.
                f"{name} must have shape {expected_shape}, "
                f"but got shape {mat.shape}."
            )

        if not np.all(np.isfinite(mat)):  # Checks finite values.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric error.

        return mat  # Returns validated matrix.

    def split_state(  # Splits state into q and v.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives state vector.
    ) -> Tuple[np.ndarray, np.ndarray]:  # Returns q and v.
        """
        Split state x into q and v.

        x = [q, v]
        """

        return self.robot_model.split_state(x)  # Uses inherited robot-model state splitter from pinocchio_kin_dyn.py.

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_boundary_conditions(  # Validates boundary condition dimensions.
        self,  # Refers to current object.
        boundary_conditions: BoundaryCondition,  # Receives boundary conditions.
    ) -> None:  # Returns nothing.
        """
        Check boundary condition dimensions.
        """

        boundary_conditions.x_initial = self.as_vector(  # Validates initial state.
            boundary_conditions.x_initial,  # Passes initial state.
            self.nx,  # Passes state dimension.
            "x_initial",  # Passes variable name.
        )

        if boundary_conditions.x_final is not None:  # Checks optional final state.
            boundary_conditions.x_final = self.as_vector(  # Validates final state.
                boundary_conditions.x_final,  # Passes final state.
                self.nx,  # Passes state dimension.
                "x_final",  # Passes variable name.
            )

        if boundary_conditions.final_position is not None:  # Checks optional final position.
            boundary_conditions.final_position = self.as_vector(  # Validates final position.
                boundary_conditions.final_position,  # Passes final position.
                3,  # Passes 3D position size.
                "final_position",  # Passes variable name.
            )

        if boundary_conditions.final_orientation is not None:  # Checks optional final orientation.
            boundary_conditions.final_orientation = self.as_matrix(  # Validates final orientation.
                boundary_conditions.final_orientation,  # Passes final orientation.
                (3, 3),  # Passes rotation matrix shape.
                "final_orientation",  # Passes variable name.
            )

    def _validate_tolerances(  # Validates generic tolerances.
        self,  # Refers to current object.
        tolerances: ConstraintTolerance,  # Receives tolerance object.
    ) -> None:  # Returns nothing.
        """
        Check that all tolerances are positive.
        """

        values = [  # Stores tolerance values.
            tolerances.dynamics_tolerance,  # Adds dynamics tolerance.
            tolerances.boundary_tolerance,  # Adds boundary tolerance.
            tolerances.path_tolerance,  # Adds path tolerance.
            tolerances.task_tolerance,  # Adds task tolerance.
        ]

        if any(value <= 0.0 for value in values):  # Checks positivity.
            raise ValueError("All constraint tolerances must be positive.")  # Raises invalid tolerance error.

    def validate_state(  # Validates one state vector.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives state vector.
    ) -> np.ndarray:  # Returns validated state.
        """
        Validate one state vector.
        """

        return self.as_vector(x, self.nx, "x")  # Returns validated state vector.

    def validate_control(  # Validates one control vector.
        self,  # Refers to current object.
        u: ArrayLike,  # Receives control vector.
    ) -> np.ndarray:  # Returns validated control.
        """
        Validate one control vector.
        """

        return self.as_vector(u, self.nu, "u")  # Returns validated control vector.

    def validate_state_control_trajectory(  # Validates state and control trajectory arrays.
        self,  # Refers to current object.
        X: ArrayLike,  # Receives state trajectory.
        U: ArrayLike,  # Receives control trajectory.
    ) -> Tuple[np.ndarray, np.ndarray]:  # Returns validated X and U.
        """
        Validate trajectory arrays.

        X must have shape:
            (N + 1, nx)

        U must have shape:
            (N, nu)
        """

        X = np.asarray(X, dtype=float)  # Converts X to NumPy array.

        U = np.asarray(U, dtype=float)  # Converts U to NumPy array.

        if X.ndim != 2 or X.shape[1] != self.nx:  # Checks X shape.
            raise ValueError(  # Raises X shape error.
                f"X must have shape (N+1, {self.nx}), "
                f"but got {X.shape}."
            )

        if U.ndim != 2 or U.shape[1] != self.nu:  # Checks U shape.
            raise ValueError(  # Raises U shape error.
                f"U must have shape (N, {self.nu}), "
                f"but got {U.shape}."
            )

        if X.shape[0] != U.shape[0] + 1:  # Checks trajectory length consistency.
            raise ValueError(  # Raises consistency error.
                "X must contain exactly one more node than U. "
                "Expected X.shape[0] == U.shape[0] + 1."
            )

        if not np.all(np.isfinite(X)):  # Checks X finite values.
            raise ValueError("X contains NaN or infinity.")  # Raises numeric error.

        if not np.all(np.isfinite(U)):  # Checks U finite values.
            raise ValueError("U contains NaN or infinity.")  # Raises numeric error.

        return X, U  # Returns validated trajectories.


class DynamicsConstraints(ConstraintSetBase):  # Defines dynamics-constraint residual class.
    """
    Dynamics constraints.

    Integration is now handled in transcription_strategy.py.
    This class only keeps dynamics residual helpers if a predicted next state
    is supplied by the transcription layer.
    """

    def dynamics_defect(  # Computes dynamics defect from already integrated prediction.
        self,  # Refers to current object.
        x_next: ArrayLike,  # Receives decision-variable next state.
        predicted_next: ArrayLike,  # Receives integrated next state from transcription.
    ) -> np.ndarray:  # Returns defect vector.
        """
        Compute multiple-shooting dynamics defect.

        defect = x_next - predicted_next

        For a valid trajectory, this should be zero.
        """

        x_next = self.validate_state(x_next)  # Validates next state.

        predicted_next = self.validate_state(predicted_next)  # Validates predicted next state.

        return x_next - predicted_next  # Returns dynamics defect.

    def dynamics_constraints_from_predictions(  # Computes defects from predicted next-state trajectory.
        self,  # Refers to current object.
        X: ArrayLike,  # Receives decision state trajectory.
        X_predicted_next: ArrayLike,  # Receives predicted next states.
    ) -> np.ndarray:  # Returns stacked dynamics defects.
        """
        Stack dynamics defects using predictions from transcription_strategy.py.
        """

        X = np.asarray(X, dtype=float)  # Converts X to array.

        X_predicted_next = np.asarray(X_predicted_next, dtype=float)  # Converts predicted states to array.

        if X.ndim != 2 or X.shape[1] != self.nx:  # Checks X shape.
            raise ValueError(f"X must have shape (N+1, {self.nx}).")  # Raises shape error.

        if X_predicted_next.ndim != 2 or X_predicted_next.shape[1] != self.nx:  # Checks predicted shape.
            raise ValueError(f"X_predicted_next must have shape (N, {self.nx}).")  # Raises shape error.

        if X.shape[0] != X_predicted_next.shape[0] + 1:  # Checks length consistency.
            raise ValueError("X must have one more node than X_predicted_next.")  # Raises length error.

        defects = []  # Initializes defects list.

        for k in range(X_predicted_next.shape[0]):  # Iterates over intervals.
            defects.append(  # Adds one dynamics defect.
                self.dynamics_defect(  # Computes defect.
                    x_next=X[k + 1],  # Passes decision next state.
                    predicted_next=X_predicted_next[k],  # Passes predicted next state.
                )
            )

        return np.concatenate(defects)  # Returns flat defect vector.


class PathConstraints(DynamicsConstraints):  # Defines path-constraint class.
    """
    Path constraints.

    Path constraints are enforced along the trajectory, not only at the
    beginning or end. Examples:
    - joint limits
    - velocity limits
    - torque limits
    """

    def state_limit_residual(  # Computes state-limit inequality residual.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives state.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Return inequality residuals for state limits.

        Format is compatible with SciPy SLSQP inequality convention:

            residual >= 0

        For limits:
            lower <= value <= upper

        residuals are:
            value - lower >= 0
            upper - value >= 0
        """

        x = self.validate_state(x)  # Validates state.

        q, v = self.split_state(x)  # Splits state into q and v.

        q_min, q_max = self.robot_model.position_limits()  # Gets position limits from pinocchio_kin_dyn.py.

        v_min, v_max = self.robot_model.velocity_limits()  # Gets velocity limits from pinocchio_kin_dyn.py.

        return np.concatenate(  # Returns stacked residuals.
            [
                q - q_min,  # Residual for lower q limit.
                q_max - q,  # Residual for upper q limit.
                v - v_min,  # Residual for lower v limit.
                v_max - v,  # Residual for upper v limit.
            ]
        )

    def control_limit_residual(  # Computes control-limit inequality residual.
        self,  # Refers to current object.
        u: ArrayLike,  # Receives control.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Return inequality residuals for torque/input limits.

        residual >= 0 means the control is inside limits.
        """

        u = self.validate_control(u)  # Validates control.

        u_min, u_max = self.robot_model.torque_limits()  # Gets torque/control limits from pinocchio_kin_dyn.py.

        return np.concatenate(  # Returns stacked residuals.
            [
                u - u_min,  # Residual for lower control limit.
                u_max - u,  # Residual for upper control limit.
            ]
        )

    def path_constraints(  # Computes full path constraints over trajectory.
        self,  # Refers to current object.
        X: ArrayLike,  # Receives state trajectory.
        U: ArrayLike,  # Receives control trajectory.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Return all path inequality constraints.

        This stacks state-limit and control-limit residuals over time.
        """

        X, U = self.validate_state_control_trajectory(X, U)  # Validates trajectories.

        residuals = []  # Initializes residual list.

        for k in range(X.shape[0]):  # Iterates through state nodes.
            residuals.append(self.state_limit_residual(X[k]))  # Adds state-limit residual.

        for k in range(U.shape[0]):  # Iterates through control nodes.
            residuals.append(self.control_limit_residual(U[k]))  # Adds control-limit residual.

        return np.concatenate(residuals)  # Returns stacked residuals.


class BoundaryConstraints(PathConstraints):  # Defines boundary-constraint class.
    """
    Boundary constraints.

    These constrain:
    - initial state
    - final full state
    - final end-effector position
    - final end-effector orientation
    """

    def initial_state_residual(  # Computes initial-state residual.
        self,  # Refers to current object.
        x0: ArrayLike,  # Receives initial state decision.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Enforce fixed initial state.

            residual = x0 - x_initial

        For equality constraints, the solver tries to make residual = 0.
        """

        x0 = self.validate_state(x0)  # Validates initial state.

        return x0 - self.boundary_conditions.x_initial  # Returns initial-state residual.

    def final_state_residual(  # Computes final-state residual.
        self,  # Refers to current object.
        xT: ArrayLike,  # Receives final state decision.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Enforce optional fixed final full state.

        If x_final is not given, returns an empty vector.
        """

        xT = self.validate_state(xT)  # Validates final state.

        if self.boundary_conditions.x_final is None:  # Checks whether final state target exists.
            return np.array([], dtype=float)  # Returns empty residual.

        return xT - self.boundary_conditions.x_final  # Returns final-state residual.

    def final_position_residual(  # Computes final end-effector position residual.
        self,  # Refers to current object.
        xT: ArrayLike,  # Receives final state.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Enforce optional final end-effector position.

        Uses robot_model.end_effector_position(q), inherited from RobotKinematics.
        """

        xT = self.validate_state(xT)  # Validates final state.

        if self.boundary_conditions.final_position is None:  # Checks whether final position target exists.
            return np.array([], dtype=float)  # Returns empty residual.

        qT, _ = self.split_state(xT)  # Splits final state.

        try:  # Tries end-effector position computation.
            ee_position = self.robot_model.end_effector_position(qT)  # Computes final end-effector position from pinocchio_kin_dyn.py.
        except Exception as exc:  # Catches kinematics errors.
            raise RuntimeError(  # Raises clearer error.
                "Final end-effector position constraint failed."
            ) from exc

        return ee_position - self.boundary_conditions.final_position  # Returns position residual.

    def final_orientation_residual(  # Computes final end-effector orientation residual.
        self,  # Refers to current object.
        xT: ArrayLike,  # Receives final state.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Enforce optional final end-effector orientation.

        The residual is a 3D rotation-vector error:

            log3(R_desiredᵀ R_current)

        This is better than subtracting rotation matrices directly.
        """

        xT = self.validate_state(xT)  # Validates final state.

        if self.boundary_conditions.final_orientation is None:  # Checks whether final orientation target exists.
            return np.array([], dtype=float)  # Returns empty residual.

        try:  # Tries importing Pinocchio.
            import pinocchio as pin  # Imports Pinocchio for log3.
        except ImportError as exc:  # Catches missing Pinocchio.
            raise ImportError(  # Raises clearer import error.
                "Pinocchio is needed for final orientation constraints."
            ) from exc

        qT, _ = self.split_state(xT)  # Splits final state.

        try:  # Tries orientation residual computation.
            R_current = self.robot_model.end_effector_rotation(qT)  # Computes current final orientation from pinocchio_kin_dyn.py.

            R_desired = self.boundary_conditions.final_orientation  # Reads desired final orientation.

            R_error = R_desired.T @ R_current  # Computes relative rotation error.

            orientation_error = pin.log3(R_error)  # Converts rotation error into 3D vector.
        except Exception as exc:  # Catches orientation errors.
            raise RuntimeError(  # Raises clearer error.
                "Final end-effector orientation constraint failed."
            ) from exc

        return np.asarray(orientation_error, dtype=float)  # Returns orientation residual.

    def boundary_constraints(  # Computes all boundary constraints.
        self,  # Refers to current object.
        x0: ArrayLike,  # Receives initial state.
        xT: ArrayLike,  # Receives final state.
    ) -> np.ndarray:  # Returns residual vector.
        """
        Stack all boundary equality constraints.

        Equality constraints should become zero.
        """

        return np.concatenate(  # Stacks boundary residuals.
            [
                self.initial_state_residual(x0),  # Adds initial-state residual.
                self.final_state_residual(xT),  # Adds final-state residual.
                self.final_position_residual(xT),  # Adds final-position residual.
                self.final_orientation_residual(xT),  # Adds final-orientation residual.
            ]
        )


class VariableBounds(BoundaryConstraints):  # Defines variable-bound class.
    """
    Variable bounds.

    These are box limits passed directly to an optimizer.

    Example:
        q_min <= q <= q_max
        v_min <= v <= v_max
        u_min <= u <= u_max
    """

    def state_bounds(self) -> Tuple[np.ndarray, np.ndarray]:  # Returns state bounds.
        """
        Return lower and upper bounds for one state x = [q, v].
        """

        q_min, q_max = self.robot_model.position_limits()  # Gets position limits from pinocchio_kin_dyn.py.

        v_min, v_max = self.robot_model.velocity_limits()  # Gets velocity limits from pinocchio_kin_dyn.py.

        lower = np.concatenate([q_min, v_min])  # Builds lower state bound.

        upper = np.concatenate([q_max, v_max])  # Builds upper state bound.

        return lower, upper  # Returns state bounds.

    def control_bounds(self) -> Tuple[np.ndarray, np.ndarray]:  # Returns control bounds.
        """
        Return lower and upper bounds for one control u.
        """

        u_min, u_max = self.robot_model.torque_limits()  # Gets torque limits from pinocchio_kin_dyn.py.

        return u_min, u_max  # Returns control bounds.

    def trajectory_variable_bounds(  # Builds flattened trajectory bounds.
        self,  # Refers to current object.
        N: int,  # Receives number of intervals.
    ) -> Tuple[np.ndarray, np.ndarray]:  # Returns lower and upper bound vectors.
        """
        Return lower and upper bounds for all trajectory variables.

        For multiple shooting:
            X_0, ..., X_N
            U_0, ..., U_{N-1}

        So the flattened decision variable is usually:

            z = [X_0, X_1, ..., X_N, U_0, ..., U_{N-1}]
        """

        if not isinstance(N, int):  # Checks N type.
            raise TypeError("N must be an integer.")  # Raises type error.

        if N <= 0:  # Checks N positivity.
            raise ValueError("N must be positive.")  # Raises value error.

        x_lower, x_upper = self.state_bounds()  # Gets one-node state bounds.

        u_lower, u_upper = self.control_bounds()  # Gets one-node control bounds.

        lower = []  # Initializes lower-bound list.

        upper = []  # Initializes upper-bound list.

        for _ in range(N + 1):  # Iterates over state nodes.
            lower.append(x_lower)  # Adds lower state bound.
            upper.append(x_upper)  # Adds upper state bound.

        for _ in range(N):  # Iterates over control nodes.
            lower.append(u_lower)  # Adds lower control bound.
            upper.append(u_upper)  # Adds upper control bound.

        return np.concatenate(lower), np.concatenate(upper)  # Returns flattened lower and upper bounds.

    def variable_bounds(  # Builds SciPy-style bounds.
        self,  # Refers to current object.
        N: int,  # Receives number of intervals.
    ) -> list[Tuple[float, float]]:  # Returns list of bound tuples.
        """
        Return bounds in SciPy-compatible format.

        SciPy expects:
            [(lower_0, upper_0), (lower_1, upper_1), ...]
        """

        lower, upper = self.trajectory_variable_bounds(N)  # Gets lower and upper vectors.

        return [(float(l), float(u)) for l, u in zip(lower, upper)]  # Returns SciPy-compatible bounds.


class ConstraintSet(VariableBounds):  # Defines final standard constraint set.
    """
    Final superclass used by the OCP.

    Because it inherits from VariableBounds, which inherits from
    BoundaryConstraints, PathConstraints, DynamicsConstraints,
    and ConstraintSetBase, it gets:

    - path_constraints()
    - boundary_constraints()
    - variable_bounds()

    Dynamics integration/defects are handled in transcription_strategy.py.
    """

    pass  # Keeps inherited behavior.


class QuadrupedContactConstraintsMixin(ConstraintSet):  # Defines quadruped contact-constraint mixin.
    """
    Adds quadruped contact constraints.

    This class inherits ConstraintSet so it can use:
    - split_state()
    - path_constraints()
    - boundary_constraints()
    - state/control bounds
    """

    def unpack_lambda(  # Converts flat lambda vector into foot-force dictionary.
        self,  # Refers to current object.
        lambda_flat: ArrayLike,  # Receives flat contact-force vector.
    ) -> dict[str, np.ndarray]:  # Returns foot-name to 3D force dictionary.

        lambda_flat = self.as_vector(  # Validates lambda vector.
            lambda_flat,  # Passes lambda vector.
            3 * self.robot_model.number_of_contacts,  # Passes expected lambda size.
            "lambda_flat",  # Passes variable name.
        )

        lambda_dict = {}  # Initializes lambda dictionary.

        for i, foot_name in enumerate(self.robot_model.contact_frame_names):  # Iterates over registered contacts.
            lambda_dict[foot_name] = lambda_flat[3 * i : 3 * i + 3]  # Stores 3D force for this foot.

        return lambda_dict  # Returns contact-force dictionary.

    def contact_point_position(  # Computes contact point position.
        self,  # Refers to current object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives foot/contact frame name.
    ) -> np.ndarray:  # Returns 3D position.

        if hasattr(self.robot_model, "foot_tip_position"):  # Checks if true foot-tip function exists.
            return self.robot_model.foot_tip_position(q, foot_name)  # Uses quadruped foot-tip kinematics.

        return self.robot_model.foot_position(q, foot_name)  # Falls back to registered frame position.

    def foot_height(  # Computes foot/contact height above ground.
        self,  # Refers to current object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives foot/contact frame name.
    ) -> float:  # Returns scalar height.

        p = self.contact_point_position(q, foot_name)  # Computes contact point position.

        return float(p[2] - self.contact_config.ground_height)  # Returns height above ground.

    def stance_foot_height_residual(  # Computes stance-foot height equality residual.
        self,  # Refers to current object.
        q: ArrayLike,  # Receives configuration.
        foot_name: str,  # Receives stance foot name.
    ) -> float:  # Returns scalar residual.

        return self.foot_height(q, foot_name)  # Returns height residual, desired zero.

    def stance_foot_velocity_residual(  # Computes stance-foot velocity equality residual.
        self,  # Refers to current object.
        q: ArrayLike,  # Receives configuration.
        v: ArrayLike,  # Receives velocity.
        foot_name: str,  # Receives stance foot name.
    ) -> np.ndarray:  # Returns 3D residual.

        return self.robot_model.foot_linear_velocity(  # Computes inherited foot linear velocity.
            q=q,  # Passes configuration.
            v=v,  # Passes velocity.
            foot_name=foot_name,  # Passes foot name.
        )

    def swing_foot_clearance_residual(  # Computes swing-foot clearance inequality residual.
        self,  # Refers to current object.
        q: ArrayLike,  # Receives configuration.
        foot_name: str,  # Receives swing foot name.
    ) -> float:  # Returns scalar residual.

        height = self.foot_height(q, foot_name)  # Computes current foot height.

        return height - self.contact_config.swing_clearance  # Returns clearance residual, desired >= 0.

    def swing_foot_force_residual(  # Computes swing-foot force equality residual.
        self,  # Refers to current object.
        lambda_dict: dict[str, np.ndarray],  # Receives contact-force dictionary.
        foot_name: str,  # Receives swing foot name.
    ) -> np.ndarray:  # Returns 3D force residual.

        return lambda_dict.get(  # Returns force if present.
            foot_name,  # Uses foot name as key.
            np.zeros(3),  # Uses zero if missing.
        )

    def normal_force_residual(  # Computes normal-force inequality residual.
        self,  # Refers to current object.
        lambda_dict: dict[str, np.ndarray],  # Receives contact-force dictionary.
        foot_name: str,  # Receives stance foot name.
    ) -> float:  # Returns scalar residual.

        force = lambda_dict[foot_name]  # Gets foot force.

        return float(force[2])  # Returns vertical force, desired >= 0.

    def linear_friction_cone_residuals(  # Computes linearized friction-cone residuals.
        self,  # Refers to current object.
        lambda_dict: dict[str, np.ndarray],  # Receives contact-force dictionary.
        foot_name: str,  # Receives stance foot name.
    ) -> np.ndarray:  # Returns inequality residual vector.

        force = lambda_dict[foot_name]  # Gets foot force.

        fx = force[0]  # Extracts x force.

        fy = force[1]  # Extracts y force.

        fz = force[2]  # Extracts z force.

        mu = self.contact_config.friction_coefficient  # Reads friction coefficient.

        return np.array(  # Returns linear friction residuals.
            [
                mu * fz - fx,  # Enforces fx <= mu fz.
                mu * fz + fx,  # Enforces -fx <= mu fz.
                mu * fz - fy,  # Enforces fy <= mu fz.
                mu * fz + fy,  # Enforces -fy <= mu fz.
                fz,  # Enforces fz >= 0.
            ],
            dtype=float,  # Uses float dtype.
        )

    def inverse_dynamics_contact_residual(  # Computes inverse-dynamics contact residual.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives state.
        qdd: ArrayLike,  # Receives acceleration.
        u: ArrayLike,  # Receives control.
        lambda_flat: ArrayLike,  # Receives flat contact-force vector.
    ) -> np.ndarray:  # Returns residual vector.

        q, v = self.split_state(x)  # Splits state into q and v.

        lambda_dict = self.unpack_lambda(lambda_flat)  # Converts lambda vector into dictionary.

        return self.robot_model.inverse_dynamics_contact_residual(  # Calls inherited robot dynamics residual.
            q=q,  # Passes configuration.
            v=v,  # Passes velocity.
            qdd=qdd,  # Passes acceleration.
            u=u,  # Passes actuator control.
            contact_forces=lambda_dict,  # Passes contact-force dictionary.
        )

    def contact_constraints_at_node(  # Computes all contact constraints at one node.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives state.
        qdd: ArrayLike,  # Receives acceleration estimate.
        u: ArrayLike,  # Receives control.
        lambda_flat: ArrayLike,  # Receives flat contact-force vector.
        k: int,  # Receives node index.
    ) -> dict[str, list]:  # Returns equality and inequality residual lists.

        q, v = self.split_state(x)  # Splits state into q and v.

        lambda_dict = self.unpack_lambda(lambda_flat)  # Converts lambda vector into dictionary.

        equality_constraints = []  # Initializes equality residual list.

        inequality_constraints = []  # Initializes inequality residual list.

        for foot_name in self.robot_model.contact_frame_names:  # Iterates through registered contact feet.
            in_contact = self.contact_config.contact_schedule.is_in_contact(  # Checks contact schedule.
                foot_name,  # Passes foot name.
                k,  # Passes node index.
            )

            if in_contact:  # Handles stance-foot constraints.
                equality_constraints.append(  # Adds stance height equality residual.
                    self.stance_foot_height_residual(  # Computes stance height residual.
                        q,  # Passes configuration.
                        foot_name,  # Passes foot name.
                    )
                )

                equality_constraints.extend(  # Adds stance velocity equality residual.
                    self.stance_foot_velocity_residual(  # Computes stance foot velocity.
                        q,  # Passes configuration.
                        v,  # Passes velocity.
                        foot_name,  # Passes foot name.
                    )
                )

                inequality_constraints.extend(  # Adds friction-cone inequalities.
                    self.linear_friction_cone_residuals(  # Computes friction residuals.
                        lambda_dict,  # Passes force dictionary.
                        foot_name,  # Passes foot name.
                    )
                )

            else:  # Handles swing-foot constraints.
                equality_constraints.extend(  # Adds zero swing-force equality residual.
                    self.swing_foot_force_residual(  # Computes swing force residual.
                        lambda_dict,  # Passes force dictionary.
                        foot_name,  # Passes foot name.
                    )
                )

                inequality_constraints.append(  # Adds swing clearance inequality residual.
                    self.swing_foot_clearance_residual(  # Computes clearance residual.
                        q,  # Passes configuration.
                        foot_name,  # Passes foot name.
                    )
                )

        equality_constraints.extend(  # Adds inverse-dynamics contact residual.
            self.inverse_dynamics_contact_residual(  # Computes full dynamics residual.
                x=x,  # Passes state.
                qdd=qdd,  # Passes acceleration.
                u=u,  # Passes control.
                lambda_flat=lambda_flat,  # Passes contact forces.
            )
        )

        return {  # Returns residual dictionary.
            "eq": equality_constraints,  # Stores equality residuals.
            "ineq": inequality_constraints,  # Stores inequality residuals.
        }


class QuadrupedVariableBoundsMixin(ConstraintSet):  # Defines quadruped variable-bound mixin.
    """
    Adds contact-force bounds.

    This class inherits ConstraintSet so it can use:
    - state_bounds()
    - control_bounds()
    """

    def contact_force_bounds(  # Returns lambda/contact-force bounds.
        self,  # Refers to current object.
    ) -> tuple[np.ndarray, np.ndarray]:  # Returns lower and upper lambda bounds.

        n_lambda = 3 * self.robot_model.number_of_contacts  # Computes number of lambda variables per node.

        lower = -np.inf * np.ones(n_lambda)  # Sets lower lambda bounds to negative infinity.

        upper = np.inf * np.ones(n_lambda)  # Sets upper lambda bounds to positive infinity.

        return lower, upper  # Returns lambda bounds.

    def quadruped_node_variable_bounds(  # Returns one-node quadruped bounds.
        self,  # Refers to current object.
    ) -> tuple[np.ndarray, np.ndarray]:  # Returns lower and upper bounds.

        x_min, x_max = self.state_bounds()  # Gets state bounds.

        u_min, u_max = self.control_bounds()  # Gets control bounds.

        lambda_min, lambda_max = self.contact_force_bounds()  # Gets lambda bounds.

        lower = np.concatenate(  # Builds lower bound vector.
            [
                x_min,  # Adds state lower bounds.
                u_min,  # Adds control lower bounds.
                lambda_min,  # Adds lambda lower bounds.
            ]
        )

        upper = np.concatenate(  # Builds upper bound vector.
            [
                x_max,  # Adds state upper bounds.
                u_max,  # Adds control upper bounds.
                lambda_max,  # Adds lambda upper bounds.
            ]
        )

        return lower, upper  # Returns node bounds.


class QuadrupedConstraintSet(  # Defines final quadruped contact-aware constraint set.
    QuadrupedContactConstraintsMixin,  # Inherits contact constraints.
    QuadrupedVariableBoundsMixin,  # Inherits quadruped bounds.
):
    """
    Final quadruped contact-aware constraint set.

    It combines:
    - generic state/control/path/boundary constraints,
    - quadruped contact constraints,
    - contact-force bounds.
    """

    def __init__(  # Defines constructor.
        self,  # Refers to current object.
        robot_model: RobotDynamics,  # Receives robot model with dynamics and kinematics.
        cost_function: Optional[CostFunction],  # Receives optional cost function.
        boundary_conditions: BoundaryCondition,  # Receives boundary conditions.
        contact_config: ContactConstraintConfig,  # Receives contact settings.
        tolerances: Optional[ConstraintTolerance] = None,  # Receives optional generic tolerances.
        quadruped_tolerances: Optional[QuadrupedConstraintTolerance] = None,  # Receives optional quadruped tolerances.
    ) -> None:  # Returns nothing.

        super().__init__(  # Initializes inherited generic constraint set.
            robot_model=robot_model,  # Passes robot model.
            cost_function=cost_function,  # Passes cost function.
            boundary_conditions=boundary_conditions,  # Passes boundary conditions.
            tolerances=tolerances,  # Passes generic tolerances.
        )

        self.contact_config = contact_config  # Stores contact configuration.

        self.quadruped_tolerances = (  # Stores quadruped-specific tolerances.
            quadruped_tolerances  # Uses provided quadruped tolerances.
            if quadruped_tolerances is not None  # Checks whether provided.
            else QuadrupedConstraintTolerance()  # Uses default quadruped tolerances.
        )