from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Literal

import numpy as np

from traj_opt.robot_model_pinocchio import RobotModelPinocchio, ArrayLike
from traj_opt.cost_function import CostFunction


IntegratorName = Literal["euler", "rk4"]


@dataclass
class BoundaryCondition:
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

    x_initial: np.ndarray
    x_final: Optional[np.ndarray] = None
    final_position: Optional[np.ndarray] = None
    final_orientation: Optional[np.ndarray] = None


@dataclass
class ConstraintTolerance:
    """
    Stores numerical tolerances.

    Tolerance means the allowed small numerical error.
    In optimization, equality constraints are often satisfied approximately,
    not perfectly.
    """

    dynamics_tolerance: float = 1e-6
    boundary_tolerance: float = 1e-6
    path_tolerance: float = 1e-6
    task_tolerance: float = 1e-6

@dataclass
class ContactConstraintConfig:
    contact_schedule: object
    friction_coefficient: float = 0.6
    ground_height: float = 0.0
    swing_clearance: float = 0.03


@dataclass
class QuadrupedConstraintTolerance:
    stance_height_tolerance: float = 1e-4
    stance_velocity_tolerance: float = 1e-4
    swing_clearance_tolerance: float = 1e-4
    force_tolerance: float = 1e-6
    inverse_dynamics_tolerance: float = 1e-4



class ConstraintSetBase:
    """
    Base superclass for all constraints.

    This class stores:
    - robot model
    - optional cost function
    - boundary conditions
    - numerical tolerances
    - type wrappers and validation helpers
    """

    def __init__(
        self,
        robot_model: RobotModelPinocchio,
        cost_function: Optional[CostFunction] = None,
        boundary_conditions: Optional[BoundaryCondition] = None,
        tolerances: Optional[ConstraintTolerance] = None,
    ) -> None:

        if not isinstance(robot_model, RobotModelPinocchio):
            raise TypeError(
                "robot_model must be an instance of RobotModelPinocchio."
            )

        if cost_function is not None and not isinstance(cost_function, CostFunction):
            raise TypeError(
                "cost_function must be None or an instance of CostFunction."
            )

        self.robot_model = robot_model
        self.cost_function = cost_function

        self.nq = robot_model.nq
        self.nv = robot_model.nv
        self.nx = robot_model.nx
        self.nu = robot_model.nu

        if boundary_conditions is None:
            boundary_conditions = BoundaryCondition(
                x_initial=np.zeros(self.nx),
            )

        self.boundary_conditions = boundary_conditions
        self.tolerances = tolerances if tolerances is not None else ConstraintTolerance()

        self._validate_boundary_conditions(self.boundary_conditions)
        self._validate_tolerances(self.tolerances)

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
        Convert input into a clean NumPy vector.

        This allows the user to pass lists, tuples, or arrays,
        while the internal code always receives a NumPy array.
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

    def _validate_boundary_conditions(
        self,
        boundary_conditions: BoundaryCondition,
    ) -> None:
        """
        Check boundary condition dimensions.
        """

        boundary_conditions.x_initial = self.as_vector(
            boundary_conditions.x_initial,
            self.nx,
            "x_initial",
        )

        if boundary_conditions.x_final is not None:
            boundary_conditions.x_final = self.as_vector(
                boundary_conditions.x_final,
                self.nx,
                "x_final",
            )

        if boundary_conditions.final_position is not None:
            boundary_conditions.final_position = self.as_vector(
                boundary_conditions.final_position,
                3,
                "final_position",
            )

        if boundary_conditions.final_orientation is not None:
            boundary_conditions.final_orientation = self.as_matrix(
                boundary_conditions.final_orientation,
                (3, 3),
                "final_orientation",
            )

    def _validate_tolerances(self, tolerances: ConstraintTolerance) -> None:
        """
        Check that all tolerances are positive.
        """

        values = [
            tolerances.dynamics_tolerance,
            tolerances.boundary_tolerance,
            tolerances.path_tolerance,
            tolerances.task_tolerance,
        ]

        if any(value <= 0.0 for value in values):
            raise ValueError("All constraint tolerances must be positive.")

    def validate_state(self, x: ArrayLike) -> np.ndarray:
        """
        Validate one state vector.
        """

        return self.as_vector(x, self.nx, "x")

    def validate_control(self, u: ArrayLike) -> np.ndarray:
        """
        Validate one control vector.
        """

        return self.as_vector(u, self.nu, "u")

    def validate_state_control_trajectory(
        self,
        X: ArrayLike,
        U: ArrayLike,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Validate trajectory arrays.

        X must have shape:
            (N + 1, nx)

        U must have shape:
            (N, nu)
        """

        X = np.asarray(X, dtype=float)
        U = np.asarray(U, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.nx:
            raise ValueError(
                f"X must have shape (N+1, {self.nx}), "
                f"but got {X.shape}."
            )

        if U.ndim != 2 or U.shape[1] != self.nu:
            raise ValueError(
                f"U must have shape (N, {self.nu}), "
                f"but got {U.shape}."
            )

        if X.shape[0] != U.shape[0] + 1:
            raise ValueError(
                "X must contain exactly one more node than U. "
                "Expected X.shape[0] == U.shape[0] + 1."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinity.")

        if not np.all(np.isfinite(U)):
            raise ValueError("U contains NaN or infinity.")

        return X, U


class DynamicsConstraints(ConstraintSetBase):
    """
    Dynamics constraints.

    These enforce the robot equation of motion between trajectory nodes.
    """

    def continuous_dynamics(
        self,
        x: ArrayLike,
        u: ArrayLike,
    ) -> np.ndarray:
        """
        Return continuous-time dynamics:

            xdot = f(x, u)

        Internally this calls RobotModelPinocchio.dynamics(x, u).
        """

        x = self.validate_state(x)
        u = self.validate_control(u)

        try:
            return self.robot_model.dynamics(x, u)
        except Exception as exc:
            raise RuntimeError("Continuous dynamics evaluation failed.") from exc

    def euler_step(
        self,
        x: ArrayLike,
        u: ArrayLike,
        dt: float,
    ) -> np.ndarray:
        """
        One forward Euler integration step.

        Euler method:
            x_next = x + dt * f(x, u)

        It is simple, but less accurate than RK4.
        """

        if dt <= 0.0:
            raise ValueError("dt must be positive.")

        x = self.validate_state(x)
        u = self.validate_control(u)

        xdot = self.continuous_dynamics(x, u)

        return x + dt * xdot

    def rk4_step(
        self,
        x: ArrayLike,
        u: ArrayLike,
        dt: float,
    ) -> np.ndarray:
        """
        One Runge-Kutta 4 integration step.

        RK4 is more accurate than Euler because it samples dynamics
        at multiple points inside the time interval.
        """

        if dt <= 0.0:
            raise ValueError("dt must be positive.")

        x = self.validate_state(x)
        u = self.validate_control(u)

        try:
            k1 = self.continuous_dynamics(x, u)
            k2 = self.continuous_dynamics(x + 0.5 * dt * k1, u)
            k3 = self.continuous_dynamics(x + 0.5 * dt * k2, u)
            k4 = self.continuous_dynamics(x + dt * k3, u)
        except Exception as exc:
            raise RuntimeError("RK4 integration failed.") from exc

        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def integrate(
        self,
        x: ArrayLike,
        u: ArrayLike,
        dt: float,
        integrator: IntegratorName = "rk4",
    ) -> np.ndarray:
        """
        Integrate dynamics over one segment.

        integrator:
            "euler" or "rk4"
        """

        if integrator == "euler":
            return self.euler_step(x, u, dt)

        if integrator == "rk4":
            return self.rk4_step(x, u, dt)

        raise ValueError(
            f"Unknown integrator '{integrator}'. Use 'euler' or 'rk4'."
        )

    def dynamics_defect(
        self,
        x_k: ArrayLike,
        u_k: ArrayLike,
        x_next: ArrayLike,
        dt: float,
        integrator: IntegratorName = "rk4",
    ) -> np.ndarray:
        """
        Compute multiple-shooting dynamics defect.

        defect = x_next - integrated_x_next

        For a valid trajectory, this should be zero.
        """

        x_k = self.validate_state(x_k)
        x_next = self.validate_state(x_next)
        u_k = self.validate_control(u_k)

        predicted_next = self.integrate(
            x=x_k,
            u=u_k,
            dt=dt,
            integrator=integrator,
        )

        return x_next - predicted_next

    def dynamics_constraints(
        self,
        X: ArrayLike,
        U: ArrayLike,
        dt: float,
        integrator: IntegratorName = "rk4",
    ) -> np.ndarray:
        """
        Compute all dynamics continuity constraints over the trajectory.

        For N control intervals:
            X has N+1 states
            U has N controls

        Returns a flat vector containing all defects.
        """

        X, U = self.validate_state_control_trajectory(X, U)

        defects = []

        for k in range(U.shape[0]):
            defect_k = self.dynamics_defect(
                x_k=X[k],
                u_k=U[k],
                x_next=X[k + 1],
                dt=dt,
                integrator=integrator,
            )
            defects.append(defect_k)

        return np.concatenate(defects)


class PathConstraints(DynamicsConstraints):
    """
    Path constraints.

    Path constraints are enforced along the trajectory, not only at the
    beginning or end. Examples:
    - joint limits
    - velocity limits
    - torque limits
    """

    def state_limit_residual(self, x: ArrayLike) -> np.ndarray:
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

        x = self.validate_state(x)
        q, v = self.split_state(x)

        q_min, q_max = self.robot_model.position_limits()
        v_min, v_max = self.robot_model.velocity_limits()

        return np.concatenate(
            [
                q - q_min,
                q_max - q,
                v - v_min,
                v_max - v,
            ]
        )

    def control_limit_residual(self, u: ArrayLike) -> np.ndarray:
        """
        Return inequality residuals for torque/input limits.

        residual >= 0 means the control is inside limits.
        """

        u = self.validate_control(u)

        u_min, u_max = self.robot_model.torque_limits()

        return np.concatenate(
            [
                u - u_min,
                u_max - u,
            ]
        )

    def path_constraints(
        self,
        X: ArrayLike,
        U: ArrayLike,
    ) -> np.ndarray:
        """
        Return all path inequality constraints.

        This stacks state-limit and control-limit residuals over time.
        """

        X, U = self.validate_state_control_trajectory(X, U)

        residuals = []

        for k in range(X.shape[0]):
            residuals.append(self.state_limit_residual(X[k]))

        for k in range(U.shape[0]):
            residuals.append(self.control_limit_residual(U[k]))

        return np.concatenate(residuals)


class BoundaryConstraints(PathConstraints):
    """
    Boundary constraints.

    These constrain:
    - initial state
    - final full state
    - final end-effector position
    - final end-effector orientation
    """

    def initial_state_residual(self, x0: ArrayLike) -> np.ndarray:
        """
        Enforce fixed initial state.

            residual = x0 - x_initial

        For equality constraints, the solver tries to make residual = 0.
        """

        x0 = self.validate_state(x0)
        return x0 - self.boundary_conditions.x_initial

    def final_state_residual(self, xT: ArrayLike) -> np.ndarray:
        """
        Enforce optional fixed final full state.

        If x_final is not given, returns an empty vector.
        """

        xT = self.validate_state(xT)

        if self.boundary_conditions.x_final is None:
            return np.array([], dtype=float)

        return xT - self.boundary_conditions.x_final

    def final_position_residual(self, xT: ArrayLike) -> np.ndarray:
        """
        Enforce optional final end-effector position.

        Uses RobotModelPinocchio.end_effector_position(q).
        """

        xT = self.validate_state(xT)

        if self.boundary_conditions.final_position is None:
            return np.array([], dtype=float)

        qT, _ = self.split_state(xT)

        try:
            ee_position = self.robot_model.end_effector_position(qT)
        except Exception as exc:
            raise RuntimeError(
                "Final end-effector position constraint failed."
            ) from exc

        return ee_position - self.boundary_conditions.final_position

    def final_orientation_residual(self, xT: ArrayLike) -> np.ndarray:
        """
        Enforce optional final end-effector orientation.

        The residual is a 3D rotation-vector error:

            log3(R_desiredᵀ R_current)

        This is better than subtracting rotation matrices directly.
        """

        xT = self.validate_state(xT)

        if self.boundary_conditions.final_orientation is None:
            return np.array([], dtype=float)

        try:
            import pinocchio as pin
        except ImportError as exc:
            raise ImportError(
                "Pinocchio is needed for final orientation constraints."
            ) from exc

        qT, _ = self.split_state(xT)

        try:
            R_current = self.robot_model.end_effector_rotation(qT)
            R_desired = self.boundary_conditions.final_orientation
            R_error = R_desired.T @ R_current
            orientation_error = pin.log3(R_error)
        except Exception as exc:
            raise RuntimeError(
                "Final end-effector orientation constraint failed."
            ) from exc

        return np.asarray(orientation_error, dtype=float)

    def boundary_constraints(
        self,
        x0: ArrayLike,
        xT: ArrayLike,
    ) -> np.ndarray:
        """
        Stack all boundary equality constraints.

        Equality constraints should become zero.
        """

        return np.concatenate(
            [
                self.initial_state_residual(x0),
                self.final_state_residual(xT),
                self.final_position_residual(xT),
                self.final_orientation_residual(xT),
            ]
        )


class VariableBounds(BoundaryConstraints):
    """
    Variable bounds.

    These are box limits passed directly to an optimizer.

    Example:
        q_min <= q <= q_max
        v_min <= v <= v_max
        u_min <= u <= u_max
    """

    def state_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return lower and upper bounds for one state x = [q, v].
        """

        q_min, q_max = self.robot_model.position_limits()
        v_min, v_max = self.robot_model.velocity_limits()

        lower = np.concatenate([q_min, v_min])
        upper = np.concatenate([q_max, v_max])

        return lower, upper

    def control_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return lower and upper bounds for one control u.
        """

        u_min, u_max = self.robot_model.torque_limits()
        return u_min, u_max

    def trajectory_variable_bounds(
        self,
        N: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return lower and upper bounds for all trajectory variables.

        For multiple shooting:
            X_0, ..., X_N
            U_0, ..., U_{N-1}

        So the flattened decision variable is usually:

            z = [X_0, X_1, ..., X_N, U_0, ..., U_{N-1}]
        """

        if not isinstance(N, int):
            raise TypeError("N must be an integer.")

        if N <= 0:
            raise ValueError("N must be positive.")

        x_lower, x_upper = self.state_bounds()
        u_lower, u_upper = self.control_bounds()

        lower = []
        upper = []

        for _ in range(N + 1):
            lower.append(x_lower)
            upper.append(x_upper)

        for _ in range(N):
            lower.append(u_lower)
            upper.append(u_upper)

        return np.concatenate(lower), np.concatenate(upper)

    def variable_bounds(
        self,
        N: int,
    ) -> list[Tuple[float, float]]:
        """
        Return bounds in SciPy-compatible format.

        SciPy expects:
            [(lower_0, upper_0), (lower_1, upper_1), ...]
        """

        lower, upper = self.trajectory_variable_bounds(N)

        return [(float(l), float(u)) for l, u in zip(lower, upper)]


class ConstraintSet(VariableBounds):
    """
    Final superclass used by the OCP.

    Because it inherits from VariableBounds, which inherits from
    BoundaryConstraints, PathConstraints, DynamicsConstraints,
    and ConstraintSetBase, it gets:

    - dynamics_constraints()
    - path_constraints()
    - boundary_constraints()
    - variable_bounds()
    """

    pass


class QuadrupedContactConstraintsMixin:
    def unpack_lambda(
        self,
        lambda_flat,
    ) -> dict[str, np.ndarray]:

        return self.robot_model.unpack_contact_forces(
            lambda_flat
        )

    def stance_foot_height_residual(
        self,
        q,
        foot_name: str,
    ) -> float:

        return self.robot_model.foot_height(
            q=q,
            foot_name=foot_name,
            ground_height=self.contact_config.ground_height,
        )

    def stance_foot_velocity_residual(
        self,
        q,
        v,
        foot_name: str,
    ) -> np.ndarray:

        return self.robot_model.foot_linear_velocity(
            q=q,
            v=v,
            foot_name=foot_name,
        )

    def swing_foot_clearance_residual(
        self,
        q,
        foot_name: str,
    ) -> float:

        height = self.robot_model.foot_height(
            q=q,
            foot_name=foot_name,
            ground_height=self.contact_config.ground_height,
        )

        return height - self.contact_config.swing_clearance

    def swing_foot_force_residual(
        self,
        lambda_dict: dict[str, np.ndarray],
        foot_name: str,
    ) -> np.ndarray:

        return lambda_dict.get(
            foot_name,
            np.zeros(3),
        )

    def normal_force_residual(
        self,
        lambda_dict: dict[str, np.ndarray],
        foot_name: str,
    ) -> float:

        force = lambda_dict[foot_name]

        return float(force[2])

    def linear_friction_cone_residuals(
        self,
        lambda_dict: dict[str, np.ndarray],
        foot_name: str,
    ) -> np.ndarray:

        force = lambda_dict[foot_name]

        fx = force[0]

        fy = force[1]

        fz = force[2]

        mu = self.contact_config.friction_coefficient

        return np.array(
            [
                mu * fz - fx,
                mu * fz + fx,
                mu * fz - fy,
                mu * fz + fy,
                fz,
            ],
            dtype=float,
        )

    def inverse_dynamics_contact_residual(
        self,
        x,
        qdd,
        u,
        lambda_flat,
    ) -> np.ndarray:

        q, v = self.split_state(x)

        lambda_dict = self.unpack_lambda(
            lambda_flat
        )

        return self.robot_model.inverse_dynamics_contact_residual(
            q=q,
            v=v,
            qdd=qdd,
            u=u,
            contact_forces=lambda_dict,
        )

    def contact_constraints_at_node(
        self,
        x,
        qdd,
        u,
        lambda_flat,
        k: int,
    ) -> dict[str, list]:

        q, v = self.split_state(x)

        lambda_dict = self.unpack_lambda(
            lambda_flat
        )

        equality_constraints = []

        inequality_constraints = []

        for foot_name in self.robot_model.contact_frame_names:

            in_contact = self.contact_config.contact_schedule.is_in_contact(
                foot_name,
                k,
            )

            if in_contact:
                equality_constraints.append(
                    self.stance_foot_height_residual(
                        q,
                        foot_name,
                    )
                )

                equality_constraints.extend(
                    self.stance_foot_velocity_residual(
                        q,
                        v,
                        foot_name,
                    )
                )

                inequality_constraints.extend(
                    self.linear_friction_cone_residuals(
                        lambda_dict,
                        foot_name,
                    )
                )

            else:
                equality_constraints.extend(
                    self.swing_foot_force_residual(
                        lambda_dict,
                        foot_name,
                    )
                )

                inequality_constraints.append(
                    self.swing_foot_clearance_residual(
                        q,
                        foot_name,
                    )
                )

        equality_constraints.extend(
            self.inverse_dynamics_contact_residual(
                x=x,
                qdd=qdd,
                u=u,
                lambda_flat=lambda_flat,
            )
        )

        return {
            "eq": equality_constraints,
            "ineq": inequality_constraints,
        }
    

class QuadrupedVariableBoundsMixin:
    def contact_force_bounds(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:

        n_lambda = 3 * self.robot_model.number_of_contacts

        lower = -np.inf * np.ones(n_lambda)

        upper = np.inf * np.ones(n_lambda)

        return lower, upper

    def quadruped_node_variable_bounds(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:

        x_min, x_max = self.state_bounds()

        u_min, u_max = self.control_bounds()

        lambda_min, lambda_max = self.contact_force_bounds()

        lower = np.concatenate(
            [
                x_min,
                u_min,
                lambda_min,
            ]
        )

        upper = np.concatenate(
            [
                x_max,
                u_max,
                lambda_max,
            ]
        )

        return lower, upper
    

class QuadrupedConstraintSet(
    QuadrupedContactConstraintsMixin,
    QuadrupedVariableBoundsMixin,
    ConstraintSet,
):
    def __init__(
        self,
        robot_model,
        cost_function,
        boundary_conditions,
        contact_config: ContactConstraintConfig,
        tolerances: Optional[ConstraintTolerance] = None,
        quadruped_tolerances: Optional[QuadrupedConstraintTolerance] = None,
    ) -> None:

        super().__init__(
            robot_model=robot_model,
            cost_function=cost_function,
            boundary_conditions=boundary_conditions,
            tolerances=tolerances,
        )

        self.contact_config = contact_config

        self.quadruped_tolerances = (
            quadruped_tolerances
            if quadruped_tolerances is not None
            else QuadrupedConstraintTolerance()
        )