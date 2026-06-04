from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Literal, Dict, Any

import numpy as np

from traj_opt.robot_model_pinocchio import RobotModelPinocchio, ArrayLike
from traj_opt.cost_function import CostFunction
from traj_opt.constraint_set import ConstraintSet


IntegratorName = Literal["euler", "rk4"]


@dataclass
class TranscriptionConfig:
    """
    Stores transcription settings.

    N:
        Number of shooting intervals.

    T:
        Total motion duration.

    dt:
        Time step. If dt is not given, it is computed as T / N.

    integrator:
        Numerical integration method, currently "euler" or "rk4".
    """

    N: int
    T: float
    dt: Optional[float] = None
    integrator: IntegratorName = "rk4"


@dataclass
class InitialGuess:
    """
    Stores an initial trajectory guess.

    X:
        State trajectory with shape (N + 1, nx).

    U:
        Control trajectory with shape (N, nu).
    """

    X: np.ndarray
    U: np.ndarray


@dataclass
class QuadrupedInitialGuess:
    X: np.ndarray
    U: np.ndarray
    Lambda: np.ndarray


class TranscriptionStrategyBase:
    """
    Base superclass for transcription strategies.

    A transcription strategy converts the continuous OCP into an NLP.

    For multiple shooting, the decision variable is:

        z = [X_0, X_1, ..., X_N, U_0, ..., U_{N-1}]
    """

    def __init__(
        self,
        robot_model: RobotModelPinocchio,
        cost_function: CostFunction,
        constraint_set: ConstraintSet,
        config: TranscriptionConfig,
    ) -> None:

        if not isinstance(robot_model, RobotModelPinocchio):
            raise TypeError(
                "robot_model must be an instance of RobotModelPinocchio."
            )

        if not isinstance(cost_function, CostFunction):
            raise TypeError(
                "cost_function must be an instance of CostFunction."
            )

        if not isinstance(constraint_set, ConstraintSet):
            raise TypeError(
                "constraint_set must be an instance of ConstraintSet."
            )

        self.robot_model = robot_model
        self.cost_function = cost_function
        self.constraint_set = constraint_set
        self.config = config

        self.nq = robot_model.nq
        self.nv = robot_model.nv
        self.nx = robot_model.nx
        self.nu = robot_model.nu

        self.validate_config()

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

    # ------------------------------------------------------------------
    # Config and trajectory validation
    # ------------------------------------------------------------------

    def validate_config(self) -> None:
        """
        Validate transcription settings.
        """

        if not isinstance(self.config.N, int):
            raise TypeError("config.N must be an integer.")

        if self.config.N <= 0:
            raise ValueError("config.N must be positive.")

        if self.config.T <= 0.0:
            raise ValueError("config.T must be positive.")

        if self.config.dt is None:
            self.config.dt = self.config.T / self.config.N

        if self.config.dt <= 0.0:
            raise ValueError("config.dt must be positive.")

        if self.config.integrator not in ("euler", "rk4"):
            raise ValueError("config.integrator must be 'euler' or 'rk4'.")

    def validate_trajectory(
        self,
        X: ArrayLike,
        U: ArrayLike,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Validate state and control trajectories.

        X shape:
            (N + 1, nx)

        U shape:
            (N, nu)
        """

        X = np.asarray(X, dtype=float)
        U = np.asarray(U, dtype=float)

        expected_X_shape = (self.config.N + 1, self.nx)
        expected_U_shape = (self.config.N, self.nu)

        if X.shape != expected_X_shape:
            raise ValueError(
                f"X must have shape {expected_X_shape}, "
                f"but got {X.shape}."
            )

        if U.shape != expected_U_shape:
            raise ValueError(
                f"U must have shape {expected_U_shape}, "
                f"but got {U.shape}."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinity.")

        if not np.all(np.isfinite(U)):
            raise ValueError("U contains NaN or infinity.")

        return X, U

    # ------------------------------------------------------------------
    # Pack / unpack decision variables
    # ------------------------------------------------------------------

    def number_of_decision_variables(self) -> int:
        """
        Number of scalar optimization variables.

        z contains all states and controls.
        """

        N = self.config.N
        return (N + 1) * self.nx + N * self.nu

    def pack_decision_variables(
        self,
        X: ArrayLike,
        U: ArrayLike,
    ) -> np.ndarray:
        """
        Convert trajectory arrays into one flat vector z.

        Optimizers such as SciPy expect one vector of decision variables.
        """

        X, U = self.validate_trajectory(X, U)
        return np.concatenate([X.reshape(-1), U.reshape(-1)])

    def unpack_decision_variables(
        self,
        z: ArrayLike,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert flat vector z back into X and U arrays.
        """

        expected_size = self.number_of_decision_variables()
        z = self.as_vector(z, expected_size, "z")

        N = self.config.N

        X_size = (N + 1) * self.nx

        X_flat = z[:X_size]
        U_flat = z[X_size:]

        X = X_flat.reshape((N + 1, self.nx))
        U = U_flat.reshape((N, self.nu))

        return X, U


class MultipleShooting(TranscriptionStrategyBase):
    """
    Multiple shooting transcription.

    The optimizer chooses both:
    - state nodes X_0 ... X_N
    - control nodes U_0 ... U_{N-1}

    Dynamics are enforced using continuity constraints:

        X_{k+1} - integrate(X_k, U_k, dt) = 0
    """

    def create_initial_guess(
        self,
        x_initial: Optional[ArrayLike] = None,
        x_final: Optional[ArrayLike] = None,
        u_initial: Optional[ArrayLike] = None,
    ) -> InitialGuess:
        """
        Create a simple initial guess.

        If x_final is given, states are linearly interpolated from
        x_initial to x_final.

        If x_final is not given, all states are initialized as x_initial.
        """

        N = self.config.N

        if x_initial is None:
            x_initial = self.constraint_set.boundary_conditions.x_initial

        x_initial = self.as_vector(x_initial, self.nx, "x_initial")

        if x_final is not None:
            x_final = self.as_vector(x_final, self.nx, "x_final")
            X = np.zeros((N + 1, self.nx))

            for k in range(N + 1):
                alpha = k / N
                X[k] = (1.0 - alpha) * x_initial + alpha * x_final
        else:
            X = np.tile(x_initial, (N + 1, 1))

        if u_initial is None:
            u_initial = np.zeros(self.nu)

        u_initial = self.as_vector(u_initial, self.nu, "u_initial")
        U = np.tile(u_initial, (N, 1))

        return InitialGuess(X=X, U=U)

    def objective(self, z: ArrayLike) -> float:
        """
        NLP objective function.

        objective =
            sum_k dt * running_cost(X_k, U_k)
            + terminal_cost(X_N)
        """

        X, U = self.unpack_decision_variables(z)

        dt = float(self.config.dt)
        total_cost = 0.0

        try:
            for k in range(self.config.N):
                total_cost += dt * self.cost_function.running_cost(X[k], U[k])

            total_cost += self.cost_function.terminal_cost(X[-1])

        except Exception as exc:
            raise RuntimeError("Objective evaluation failed.") from exc

        return float(total_cost)

    def equality_constraints(self, z: ArrayLike) -> np.ndarray:
        """
        Equality constraints for the NLP.

        Equality constraints should become zero.

        Includes:
        - dynamics continuity constraints
        - boundary constraints
        """

        X, U = self.unpack_decision_variables(z)

        try:
            dynamics_eq = self.constraint_set.dynamics_constraints(
                X=X,
                U=U,
                dt=float(self.config.dt),
                integrator=self.config.integrator,
            )

            boundary_eq = self.constraint_set.boundary_constraints(
                x0=X[0],
                xT=X[-1],
            )

        except Exception as exc:
            raise RuntimeError("Equality constraint evaluation failed.") from exc

        return np.concatenate([dynamics_eq, boundary_eq])

    def inequality_constraints(self, z: ArrayLike) -> np.ndarray:
        """
        Inequality constraints for the NLP.

        Uses SciPy SLSQP convention:

            constraint(z) >= 0

        Includes:
        - state limits
        - velocity limits
        - torque limits
        """

        X, U = self.unpack_decision_variables(z)

        try:
            return self.constraint_set.path_constraints(X, U)
        except Exception as exc:
            raise RuntimeError("Inequality constraint evaluation failed.") from exc

    def scipy_constraints(self) -> list[dict[str, Any]]:
        """
        Return SciPy-compatible constraint dictionaries.

        SciPy SLSQP expects:
            {'type': 'eq', 'fun': function}
            {'type': 'ineq', 'fun': function}
        """

        return [
            {
                "type": "eq",
                "fun": self.equality_constraints,
            },
            {
                "type": "ineq",
                "fun": self.inequality_constraints,
            },
        ]

    def scipy_bounds(self) -> list[Tuple[float, float]]:
        """
        Return SciPy-compatible variable bounds.
        """

        return self.constraint_set.variable_bounds(self.config.N)

    def transcribe(
        self,
        initial_guess: Optional[InitialGuess] = None,
    ) -> Dict[str, Any]:
        """
        Create the complete finite-dimensional NLP package.

        The solver can use this output directly.
        """

        if initial_guess is None:
            initial_guess = self.create_initial_guess()

        X0, U0 = self.validate_trajectory(initial_guess.X, initial_guess.U)
        z0 = self.pack_decision_variables(X0, U0)

        return {
            "z0": z0,
            "objective": self.objective,
            "constraints": self.scipy_constraints(),
            "bounds": self.scipy_bounds(),
            "unpack": self.unpack_decision_variables,
            "pack": self.pack_decision_variables,
            "N": self.config.N,
            "T": self.config.T,
            "dt": self.config.dt,
            "integrator": self.config.integrator,
        }


class DirectCollocation(TranscriptionStrategyBase):
    """
    Placeholder for future direct-collocation implementation.

    Direct collocation approximates state trajectories using polynomials
    and enforces dynamics at collocation points instead of only integrating
    segment endpoints.
    """

    def transcribe(self, *args, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(
            "DirectCollocation is not implemented yet. "
            "Use MultipleShooting for now."
        )


class DDPILQR(TranscriptionStrategyBase):
    """
    Placeholder for future DDP/iLQR implementation.

    DDP/iLQR uses forward rollout and backward passes to compute local
    feedback corrections.
    """

    def transcribe(self, *args, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(
            "DDP/iLQR is not implemented yet. "
            "Use MultipleShooting for now."
        )


class TranscriptionStrategy(MultipleShooting):
    """
    Final superclass currently using multiple shooting.

    Later, you can either:
    - use MultipleShooting directly
    - implement DirectCollocation
    - implement DDPILQR
    """

    pass


class QuadrupedContactTranscriptionMixin:
    def lambda_size(self) -> int:
        return 3 * self.robot_model.number_of_contacts

    def validate_quadruped_trajectory(
        self,
        X: np.ndarray,
        U: np.ndarray,
        Lambda: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        X = np.asarray(X, dtype=float)

        U = np.asarray(U, dtype=float)

        Lambda = np.asarray(Lambda, dtype=float)

        if X.ndim != 2 or X.shape != (self.config.N + 1, self.nx):
            raise ValueError(
                f"X must have shape ({self.config.N + 1}, {self.nx})."
            )

        if U.ndim != 2 or U.shape != (self.config.N, self.nu):
            raise ValueError(
                f"U must have shape ({self.config.N}, {self.nu})."
            )

        if Lambda.ndim != 2 or Lambda.shape != (self.config.N, self.lambda_size()):
            raise ValueError(
                f"Lambda must have shape ({self.config.N}, {self.lambda_size()})."
            )

        return X, U, Lambda

    def pack_quadruped_decision_variables(
        self,
        X: np.ndarray,
        U: np.ndarray,
        Lambda: np.ndarray,
    ) -> np.ndarray:

        X, U, Lambda = self.validate_quadruped_trajectory(
            X,
            U,
            Lambda,
        )

        return np.concatenate(
            [
                X.reshape(-1),
                U.reshape(-1),
                Lambda.reshape(-1),
            ]
        )

    def unpack_quadruped_decision_variables(
        self,
        z: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        z = np.asarray(z, dtype=float).reshape(-1)

        nx_total = (self.config.N + 1) * self.nx

        nu_total = self.config.N * self.nu

        nlambda_total = self.config.N * self.lambda_size()

        expected_size = nx_total + nu_total + nlambda_total

        if z.shape[0] != expected_size:
            raise ValueError(
                f"z must have size {expected_size}, but got {z.shape[0]}."
            )

        X = z[:nx_total].reshape(
            self.config.N + 1,
            self.nx,
        )

        U = z[
            nx_total : nx_total + nu_total
        ].reshape(
            self.config.N,
            self.nu,
        )

        Lambda = z[
            nx_total + nu_total :
        ].reshape(
            self.config.N,
            self.lambda_size(),
        )

        return X, U, Lambda
    

class QuadrupedMultipleShooting(
    QuadrupedContactTranscriptionMixin,
    MultipleShooting,
):
    def create_initial_guess(
        self,
        x_initial: Optional[np.ndarray] = None,
    ) -> QuadrupedInitialGuess:

        if x_initial is None:
            x_initial = self.constraint_set.boundary_conditions.x_initial

        x_initial = self.as_vector(
            x_initial,
            self.nx,
            "x_initial",
        )

        X = np.zeros(
            (
                self.config.N + 1,
                self.nx,
            )
        )

        U = np.zeros(
            (
                self.config.N,
                self.nu,
            )
        )

        Lambda = np.zeros(
            (
                self.config.N,
                self.lambda_size(),
            )
        )

        for k in range(self.config.N + 1):
            X[k] = x_initial

        for k in range(self.config.N):
            stance_feet = self.constraint_set.contact_config.contact_schedule.get_stance_feet(k)

            normal_force = 9.81 / max(
                len(stance_feet),
                1,
            )

            for i, foot_name in enumerate(self.robot_model.contact_frame_names):
                if foot_name in stance_feet:
                    Lambda[k, 3 * i + 2] = normal_force

        return QuadrupedInitialGuess(
            X=X,
            U=U,
            Lambda=Lambda,
        )

    def objective(
        self,
        z: np.ndarray,
    ) -> float:

        X, U, Lambda = self.unpack_quadruped_decision_variables(z)

        cost = 0.0

        for k in range(self.config.N):
            if hasattr(
                self.cost_function,
                "quadruped_running_cost",
            ):
                cost += self.cost_function.quadruped_running_cost(
                    x=X[k],
                    u=U[k],
                    k=k,
                    contact_schedule=self.constraint_set.contact_config.contact_schedule,
                )
            else:
                cost += self.cost_function.running_cost(
                    X[k],
                    U[k],
                )

        if hasattr(
            self.cost_function,
            "quadruped_terminal_cost",
        ):
            cost += self.cost_function.quadruped_terminal_cost(
                X[-1]
            )
        else:
            cost += self.cost_function.terminal_cost(
                X[-1]
            )

        return float(cost)

    def equality_constraints(
        self,
        z: np.ndarray,
    ) -> np.ndarray:

        X, U, Lambda = self.unpack_quadruped_decision_variables(z)

        residuals = []

        residuals.append(
            self.constraint_set.boundary_constraints(
                X[0],
                X[-1],
            )
        )

        for k in range(self.config.N):
            x_k = X[k]

            x_next = X[k + 1]

            u_k = U[k]

            q_k, v_k = self.constraint_set.split_state(x_k)

            q_next, v_next = self.constraint_set.split_state(x_next)

            qdd_k = (
                v_next - v_k
            ) / self.config.dt

            node_constraints = self.constraint_set.contact_constraints_at_node(
                x=x_k,
                qdd=qdd_k,
                u=u_k,
                lambda_flat=Lambda[k],
                k=k,
            )

            residuals.extend(
                np.asarray(
                    node_constraints["eq"],
                    dtype=float,
                ).reshape(-1)
            )

        return np.concatenate(
            [
                np.asarray(r, dtype=float).reshape(-1)
                for r in residuals
            ]
        )

    def inequality_constraints(
        self,
        z: np.ndarray,
    ) -> np.ndarray:

        X, U, Lambda = self.unpack_quadruped_decision_variables(z)

        residuals = []

        residuals.append(
            self.constraint_set.path_constraints(
                X,
                U,
            )
        )

        for k in range(self.config.N):
            x_k = X[k]

            x_next = X[k + 1]

            u_k = U[k]

            q_k, v_k = self.constraint_set.split_state(x_k)

            q_next, v_next = self.constraint_set.split_state(x_next)

            qdd_k = (
                v_next - v_k
            ) / self.config.dt

            node_constraints = self.constraint_set.contact_constraints_at_node(
                x=x_k,
                qdd=qdd_k,
                u=u_k,
                lambda_flat=Lambda[k],
                k=k,
            )

            residuals.extend(
                np.asarray(
                    node_constraints["ineq"],
                    dtype=float,
                ).reshape(-1)
            )

        return np.concatenate(
            [
                np.asarray(r, dtype=float).reshape(-1)
                for r in residuals
            ]
        )

    def scipy_constraints(
        self,
    ) -> list[dict]:

        return [
            {
                "type": "eq",
                "fun": self.equality_constraints,
            },
            {
                "type": "ineq",
                "fun": self.inequality_constraints,
            },
        ]

    def scipy_bounds(
        self,
    ) -> list[tuple[float, float]]:

        x_lower, x_upper = self.constraint_set.state_bounds()

        u_lower, u_upper = self.constraint_set.control_bounds()

        lambda_lower, lambda_upper = self.constraint_set.contact_force_bounds()

        lower = []

        upper = []

        for _ in range(self.config.N + 1):
            lower.append(x_lower)
            upper.append(x_upper)

        for _ in range(self.config.N):
            lower.append(u_lower)
            upper.append(u_upper)

        for _ in range(self.config.N):
            lower.append(lambda_lower)
            upper.append(lambda_upper)

        lower = np.concatenate(lower)

        upper = np.concatenate(upper)

        return [
            (
                float(l),
                float(u),
            )
            for l, u in zip(
                lower,
                upper,
            )
        ]

    def transcribe(
        self,
        initial_guess: Optional[QuadrupedInitialGuess] = None,
    ) -> dict:

        if initial_guess is None:
            initial_guess = self.create_initial_guess()

        z0 = self.pack_quadruped_decision_variables(
            initial_guess.X,
            initial_guess.U,
            initial_guess.Lambda,
        )

        return {
            "z0": z0,
            "objective": self.objective,
            "constraints": self.scipy_constraints(),
            "bounds": self.scipy_bounds(),
        }
    

class QuadrupedTranscriptionStrategy(QuadrupedMultipleShooting):
    pass