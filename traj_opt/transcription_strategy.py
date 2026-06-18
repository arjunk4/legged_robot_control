from __future__ import annotations  # Enables postponed evaluation of type hints.

from dataclasses import dataclass  # Imports dataclass for lightweight data containers.
from typing import Optional, Tuple, Literal, Dict, Any  # Imports typing helpers.

import numpy as np  # Imports NumPy for numerical arrays.

from traj_opt.pinocchio_kin_dyn import RobotDynamics, ArrayLike  # Imports robot dynamics base class and array type.
from traj_opt.cost_function import CostFunction  # Imports cost-function class.
from traj_opt.constraint_set import ConstraintSet  # Imports general constraint-set class.


IntegratorName = Literal["euler", "rk4"]  # Defines supported integration methods.


@dataclass  # Converts this class into a dataclass.
class TranscriptionConfig:  # Stores transcription/discretization settings.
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

    N: int  # Stores number of shooting intervals.
    T: float  # Stores total trajectory duration.
    dt: Optional[float] = None  # Stores timestep, optionally computed from T / N.
    integrator: IntegratorName = "rk4"  # Stores selected numerical integrator.


@dataclass  # Converts this class into a dataclass.
class InitialGuess:  # Stores initial guess for standard OCP.
    """
    Stores an initial trajectory guess.

    X:
        State trajectory with shape (N + 1, nx).

    U:
        Control trajectory with shape (N, nu).
    """

    X: np.ndarray  # Stores state trajectory.
    U: np.ndarray  # Stores control trajectory.


@dataclass  # Converts this class into a dataclass.
class QuadrupedInitialGuess:  # Stores initial guess for quadruped contact OCP.
    X: np.ndarray  # Stores state trajectory.
    U: np.ndarray  # Stores control trajectory.
    Lambda: np.ndarray  # Stores contact-force trajectory.


class TranscriptionStrategyBase:  # Defines base class for transcription strategies.
    """
    Base superclass for transcription strategies.

    A transcription strategy converts the continuous OCP into an NLP.

    For multiple shooting, the decision variable is:

        z = [X_0, X_1, ..., X_N, U_0, ..., U_{N-1}]
    """

    def __init__(  # Defines constructor.
        self,  # Refers to current object.
        robot_model: RobotDynamics,  # Receives robot model with dynamics functionality.
        cost_function: CostFunction,  # Receives cost-function object.
        constraint_set: ConstraintSet,  # Receives constraint-set object.
        config: TranscriptionConfig,  # Receives transcription configuration.
    ) -> None:  # Returns nothing.

        if not isinstance(robot_model, RobotDynamics):  # Checks robot model has dynamics functionality.
            raise TypeError(  # Raises type error.
                "robot_model must inherit from RobotDynamics."
            )

        if not isinstance(cost_function, CostFunction):  # Checks cost-function type.
            raise TypeError(  # Raises type error.
                "cost_function must be an instance of CostFunction."
            )

        if not isinstance(constraint_set, ConstraintSet):  # Checks constraint-set type.
            raise TypeError(  # Raises type error.
                "constraint_set must be an instance of ConstraintSet."
            )

        self.robot_model = robot_model  # Stores robot model.
        self.cost_function = cost_function  # Stores cost function.
        self.constraint_set = constraint_set  # Stores constraint set.
        self.config = config  # Stores transcription configuration.

        self.nq = robot_model.nq  # Stores configuration dimension.
        self.nv = robot_model.nv  # Stores velocity dimension.
        self.nx = robot_model.nx  # Stores state dimension.
        self.nu = robot_model.nu  # Stores control dimension.

        self.validate_config()  # Validates transcription configuration.

    # ------------------------------------------------------------------
    # Type wrappers
    # ------------------------------------------------------------------

    def as_vector(  # Converts input into a validated vector.
        self,  # Refers to current object.
        value: ArrayLike,  # Receives input value.
        expected_size: int,  # Receives expected vector size.
        name: str,  # Receives variable name for error messages.
    ) -> np.ndarray:  # Returns NumPy vector.
        """
        Convert input into a clean NumPy vector.
        """

        arr = np.asarray(value, dtype=float).reshape(-1)  # Converts input to flat float array.

        if arr.shape[0] != expected_size:  # Checks vector size.
            raise ValueError(  # Raises size error.
                f"{name} must have size {expected_size}, "
                f"but got size {arr.shape[0]}."
            )

        if not np.all(np.isfinite(arr)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric error.

        return arr  # Returns validated vector.

    def as_matrix(  # Converts input into validated matrix.
        self,  # Refers to current object.
        value: ArrayLike,  # Receives input value.
        expected_shape: Tuple[int, int],  # Receives expected matrix shape.
        name: str,  # Receives variable name for error messages.
    ) -> np.ndarray:  # Returns NumPy matrix.
        """
        Convert input into a clean NumPy matrix.
        """

        mat = np.asarray(value, dtype=float)  # Converts input to float array.

        if mat.shape != expected_shape:  # Checks matrix shape.
            raise ValueError(  # Raises shape error.
                f"{name} must have shape {expected_shape}, "
                f"but got shape {mat.shape}."
            )

        if not np.all(np.isfinite(mat)):  # Checks finite values.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric error.

        return mat  # Returns validated matrix.

    # ------------------------------------------------------------------
    # Config and trajectory validation
    # ------------------------------------------------------------------

    def validate_config(self) -> None:  # Validates transcription settings.
        """
        Validate transcription settings.
        """

        if not isinstance(self.config.N, int):  # Checks N type.
            raise TypeError("config.N must be an integer.")  # Raises type error.

        if self.config.N <= 0:  # Checks N positivity.
            raise ValueError("config.N must be positive.")  # Raises value error.

        if self.config.T <= 0.0:  # Checks total duration positivity.
            raise ValueError("config.T must be positive.")  # Raises value error.

        if self.config.dt is None:  # Checks whether timestep is omitted.
            self.config.dt = self.config.T / self.config.N  # Computes timestep from duration and intervals.

        if self.config.dt <= 0.0:  # Checks timestep positivity.
            raise ValueError("config.dt must be positive.")  # Raises value error.

        if self.config.integrator not in ("euler", "rk4"):  # Checks supported integrator name.
            raise ValueError("config.integrator must be 'euler' or 'rk4'.")  # Raises value error.

    def validate_trajectory(  # Validates standard X and U trajectories.
        self,  # Refers to current object.
        X: ArrayLike,  # Receives state trajectory.
        U: ArrayLike,  # Receives control trajectory.
    ) -> Tuple[np.ndarray, np.ndarray]:  # Returns validated X and U.
        """
        Validate state and control trajectories.

        X shape:
            (N + 1, nx)

        U shape:
            (N, nu)
        """

        X = np.asarray(X, dtype=float)  # Converts state trajectory to array.
        U = np.asarray(U, dtype=float)  # Converts control trajectory to array.

        expected_X_shape = (self.config.N + 1, self.nx)  # Builds expected X shape.
        expected_U_shape = (self.config.N, self.nu)  # Builds expected U shape.

        if X.shape != expected_X_shape:  # Checks X shape.
            raise ValueError(  # Raises shape error.
                f"X must have shape {expected_X_shape}, "
                f"but got {X.shape}."
            )

        if U.shape != expected_U_shape:  # Checks U shape.
            raise ValueError(  # Raises shape error.
                f"U must have shape {expected_U_shape}, "
                f"but got {U.shape}."
            )

        if not np.all(np.isfinite(X)):  # Checks X finite values.
            raise ValueError("X contains NaN or infinity.")  # Raises numeric error.

        if not np.all(np.isfinite(U)):  # Checks U finite values.
            raise ValueError("U contains NaN or infinity.")  # Raises numeric error.

        return X, U  # Returns validated trajectories.

    # ------------------------------------------------------------------
    # Dynamics discretization helpers
    # ------------------------------------------------------------------

    def continuous_dynamics(  # Evaluates continuous-time robot dynamics.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives state vector.
        u: ArrayLike,  # Receives control vector.
    ) -> np.ndarray:  # Returns state derivative.
        """
        Return continuous-time dynamics:

            xdot = f(x, u)

        Internally this calls robot_model.dynamics(x, u).
        """

        x = self.as_vector(x, self.nx, "x")  # Validates state vector.
        u = self.as_vector(u, self.nu, "u")  # Validates control vector.

        try:  # Tries dynamics evaluation.
            return self.robot_model.dynamics(x, u)  # Calls robot-model continuous dynamics.
        except Exception as exc:  # Catches dynamics errors.
            raise RuntimeError("Continuous dynamics evaluation failed.") from exc  # Raises clearer error.

    def euler_step(  # Computes one Euler integration step.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives current state.
        u: ArrayLike,  # Receives current control.
        dt: float,  # Receives timestep.
    ) -> np.ndarray:  # Returns next state.
        """
        One forward Euler integration step.

        Euler method:
            x_next = x + dt * f(x, u)
        """

        if dt <= 0.0:  # Checks timestep positivity.
            raise ValueError("dt must be positive.")  # Raises value error.

        x = self.as_vector(x, self.nx, "x")  # Validates state vector.
        u = self.as_vector(u, self.nu, "u")  # Validates control vector.

        xdot = self.continuous_dynamics(x, u)  # Computes state derivative.

        return x + dt * xdot  # Returns Euler-integrated next state.

    def rk4_step(  # Computes one RK4 integration step.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives current state.
        u: ArrayLike,  # Receives current control.
        dt: float,  # Receives timestep.
    ) -> np.ndarray:  # Returns next state.
        """
        One Runge-Kutta 4 integration step.

        RK4 samples dynamics at four points inside the interval.
        """

        if dt <= 0.0:  # Checks timestep positivity.
            raise ValueError("dt must be positive.")  # Raises value error.

        x = self.as_vector(x, self.nx, "x")  # Validates state vector.
        u = self.as_vector(u, self.nu, "u")  # Validates control vector.

        try:  # Tries RK4 computation.
            k1 = self.continuous_dynamics(x, u)  # Computes first slope.
            k2 = self.continuous_dynamics(x + 0.5 * dt * k1, u)  # Computes second slope.
            k3 = self.continuous_dynamics(x + 0.5 * dt * k2, u)  # Computes third slope.
            k4 = self.continuous_dynamics(x + dt * k3, u)  # Computes fourth slope.
        except Exception as exc:  # Catches RK4 errors.
            raise RuntimeError("RK4 integration failed.") from exc  # Raises clearer error.

        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)  # Returns RK4-integrated next state.

    def integrate(  # Selects and applies one integration method.
        self,  # Refers to current object.
        x: ArrayLike,  # Receives current state.
        u: ArrayLike,  # Receives current control.
        dt: float,  # Receives timestep.
        integrator: IntegratorName = "rk4",  # Receives integrator name.
    ) -> np.ndarray:  # Returns next state.
        """
        Integrate dynamics over one segment.

        integrator:
            "euler" or "rk4"
        """

        if integrator == "euler":  # Checks Euler case.
            return self.euler_step(x, u, dt)  # Returns Euler step.

        if integrator == "rk4":  # Checks RK4 case.
            return self.rk4_step(x, u, dt)  # Returns RK4 step.

        raise ValueError(  # Raises unsupported-integrator error.
            f"Unknown integrator '{integrator}'. Use 'euler' or 'rk4'."
        )

    # ------------------------------------------------------------------
    # Pack / unpack decision variables
    # ------------------------------------------------------------------

    def number_of_decision_variables(self) -> int:  # Computes number of scalar decision variables.
        """
        Number of scalar optimization variables.

        z contains all states and controls.
        """

        N = self.config.N  # Gets number of intervals.
        return (N + 1) * self.nx + N * self.nu  # Returns state and control variable count.

    def pack_decision_variables(  # Packs X and U into flat vector.
        self,  # Refers to current object.
        X: ArrayLike,  # Receives state trajectory.
        U: ArrayLike,  # Receives control trajectory.
    ) -> np.ndarray:  # Returns flat decision vector.
        """
        Convert trajectory arrays into one flat vector z.

        Optimizers such as SciPy expect one vector of decision variables.
        """

        X, U = self.validate_trajectory(X, U)  # Validates trajectories.
        return np.concatenate([X.reshape(-1), U.reshape(-1)])  # Returns flattened decision variables.

    def unpack_decision_variables(  # Unpacks flat vector into X and U.
        self,  # Refers to current object.
        z: ArrayLike,  # Receives flat decision vector.
    ) -> Tuple[np.ndarray, np.ndarray]:  # Returns X and U.
        """
        Convert flat vector z back into X and U arrays.
        """

        expected_size = self.number_of_decision_variables()  # Computes expected z size.
        z = self.as_vector(z, expected_size, "z")  # Validates z.

        N = self.config.N  # Gets number of intervals.

        X_size = (N + 1) * self.nx  # Computes flattened state trajectory size.

        X_flat = z[:X_size]  # Extracts flattened X.
        U_flat = z[X_size:]  # Extracts flattened U.

        X = X_flat.reshape((N + 1, self.nx))  # Reshapes X.
        U = U_flat.reshape((N, self.nu))  # Reshapes U.

        return X, U  # Returns trajectories.


class MultipleShooting(TranscriptionStrategyBase):  # Defines multiple-shooting transcription.
    """
    Multiple shooting transcription.

    The optimizer chooses both:
    - state nodes X_0 ... X_N
    - control nodes U_0 ... U_{N-1}
    """

    def create_initial_guess(  # Creates initial guess for standard multiple shooting.
        self,  # Refers to current object.
        x_initial: Optional[ArrayLike] = None,  # Receives optional initial state.
        x_final: Optional[ArrayLike] = None,  # Receives optional final state.
        u_initial: Optional[ArrayLike] = None,  # Receives optional initial control.
    ) -> InitialGuess:  # Returns InitialGuess object.
        """
        Create a simple initial guess.
        """

        N = self.config.N  # Gets number of intervals.

        if x_initial is None:  # Checks if initial state was omitted.
            x_initial = self.constraint_set.boundary_conditions.x_initial  # Uses constraint-set initial state.

        x_initial = self.as_vector(x_initial, self.nx, "x_initial")  # Validates initial state.

        if x_final is not None:  # Checks whether final state was supplied.
            x_final = self.as_vector(x_final, self.nx, "x_final")  # Validates final state.
            X = np.zeros((N + 1, self.nx))  # Allocates interpolated state trajectory.

            for k in range(N + 1):  # Iterates through state nodes.
                alpha = k / N  # Computes interpolation fraction.
                X[k] = (1.0 - alpha) * x_initial + alpha * x_final  # Interpolates state.
        else:  # Handles no final state.
            X = np.tile(x_initial, (N + 1, 1))  # Repeats initial state at all nodes.

        if u_initial is None:  # Checks if initial control was omitted.
            u_initial = np.zeros(self.nu)  # Uses zero control.

        u_initial = self.as_vector(u_initial, self.nu, "u_initial")  # Validates initial control.
        U = np.tile(u_initial, (N, 1))  # Repeats control at all intervals.

        return InitialGuess(X=X, U=U)  # Returns initial guess.

    def objective(self, z: ArrayLike) -> float:  # Computes NLP objective.
        """
        NLP objective function.
        """

        X, U = self.unpack_decision_variables(z)  # Unpacks decision variables.

        dt = float(self.config.dt)  # Gets timestep.
        total_cost = 0.0  # Initializes total cost.

        try:  # Tries objective evaluation.
            for k in range(self.config.N):  # Iterates through intervals.
                total_cost += dt * self.cost_function.running_cost(X[k], U[k])  # Adds running cost.

            total_cost += self.cost_function.terminal_cost(X[-1])  # Adds terminal cost.

        except Exception as exc:  # Catches cost errors.
            raise RuntimeError("Objective evaluation failed.") from exc  # Raises clearer error.

        return float(total_cost)  # Returns scalar objective.

    def dynamics_defect(  # Computes one multiple-shooting dynamics defect.
        self,  # Refers to current object.
        x_k: ArrayLike,  # Receives current state.
        u_k: ArrayLike,  # Receives current control.
        x_next: ArrayLike,  # Receives next state.
    ) -> np.ndarray:  # Returns dynamics defect.
        """
        Compute defect:

            defect = x_next - integrate(x_k, u_k, dt)
        """

        x_k = self.as_vector(x_k, self.nx, "x_k")  # Validates current state.
        u_k = self.as_vector(u_k, self.nu, "u_k")  # Validates current control.
        x_next = self.as_vector(x_next, self.nx, "x_next")  # Validates next state.

        predicted_next = self.integrate(  # Integrates dynamics forward.
            x=x_k,  # Passes current state.
            u=u_k,  # Passes current control.
            dt=float(self.config.dt),  # Passes timestep.
            integrator=self.config.integrator,  # Passes integrator.
        )

        return x_next - predicted_next  # Returns shooting defect.

    def dynamics_constraints(  # Computes all dynamics defects.
        self,  # Refers to current object.
        X: ArrayLike,  # Receives state trajectory.
        U: ArrayLike,  # Receives control trajectory.
    ) -> np.ndarray:  # Returns stacked dynamics defects.
        """
        Compute all dynamics continuity constraints.
        """

        X, U = self.validate_trajectory(X, U)  # Validates trajectories.

        defects = []  # Initializes defect list.

        for k in range(self.config.N):  # Iterates through intervals.
            defects.append(  # Stores defect.
                self.dynamics_defect(  # Computes defect at interval k.
                    x_k=X[k],  # Passes current state.
                    u_k=U[k],  # Passes current control.
                    x_next=X[k + 1],  # Passes next state.
                )
            )

        return np.concatenate(defects)  # Returns flat defect vector.

    def equality_constraints(self, z: ArrayLike) -> np.ndarray:  # Computes equality constraints.
        """
        Equality constraints for the NLP.
        """

        X, U = self.unpack_decision_variables(z)  # Unpacks decision variables.

        try:  # Tries equality-constraint evaluation.
            dynamics_eq = self.dynamics_constraints(X, U)  # Computes dynamics defects using transcription integration.

            boundary_eq = self.constraint_set.boundary_constraints(  # Computes boundary constraints.
                x0=X[0],  # Passes initial state.
                xT=X[-1],  # Passes final state.
            )

        except Exception as exc:  # Catches equality errors.
            raise RuntimeError("Equality constraint evaluation failed.") from exc  # Raises clearer error.

        return np.concatenate([dynamics_eq, boundary_eq])  # Returns stacked equality residuals.

    def inequality_constraints(self, z: ArrayLike) -> np.ndarray:  # Computes inequality constraints.
        """
        Inequality constraints for the NLP.
        """

        X, U = self.unpack_decision_variables(z)  # Unpacks decision variables.

        try:  # Tries path-constraint evaluation.
            return self.constraint_set.path_constraints(X, U)  # Returns path constraints.
        except Exception as exc:  # Catches inequality errors.
            raise RuntimeError("Inequality constraint evaluation failed.") from exc  # Raises clearer error.

    def scipy_constraints(self) -> list[dict[str, Any]]:  # Builds SciPy constraint dictionaries.
        """
        Return SciPy-compatible constraint dictionaries.
        """

        return [  # Returns constraint list.
            {  # Equality constraint dictionary.
                "type": "eq",  # Marks equality constraint.
                "fun": self.equality_constraints,  # Supplies equality function.
            },
            {  # Inequality constraint dictionary.
                "type": "ineq",  # Marks inequality constraint.
                "fun": self.inequality_constraints,  # Supplies inequality function.
            },
        ]

    def scipy_bounds(self) -> list[Tuple[float, float]]:  # Returns SciPy bounds.
        """
        Return SciPy-compatible variable bounds.
        """

        return self.constraint_set.variable_bounds(self.config.N)  # Uses constraint-set variable bounds.

    def transcribe(  # Builds complete NLP package.
        self,  # Refers to current object.
        initial_guess: Optional[InitialGuess] = None,  # Receives optional initial guess.
    ) -> Dict[str, Any]:  # Returns NLP dictionary.
        """
        Create the complete finite-dimensional NLP package.
        """

        if initial_guess is None:  # Checks if initial guess was omitted.
            initial_guess = self.create_initial_guess()  # Creates default initial guess.

        X0, U0 = self.validate_trajectory(initial_guess.X, initial_guess.U)  # Validates initial guess.
        z0 = self.pack_decision_variables(X0, U0)  # Packs initial guess.

        return {  # Returns NLP package.
            "z0": z0,  # Stores initial decision vector.
            "objective": self.objective,  # Stores objective function.
            "constraints": self.scipy_constraints(),  # Stores constraints.
            "bounds": self.scipy_bounds(),  # Stores bounds.
            "unpack": self.unpack_decision_variables,  # Stores unpack function.
            "pack": self.pack_decision_variables,  # Stores pack function.
            "N": self.config.N,  # Stores horizon intervals.
            "T": self.config.T,  # Stores total duration.
            "dt": self.config.dt,  # Stores timestep.
            "integrator": self.config.integrator,  # Stores integrator name.
        }


class DirectCollocation(TranscriptionStrategyBase):  # Defines placeholder direct-collocation transcription.
    """
    Placeholder for future direct-collocation implementation.
    """

    def transcribe(self, *args, **kwargs) -> Dict[str, Any]:  # Placeholder transcribe method.
        raise NotImplementedError(  # Raises not implemented error.
            "DirectCollocation is not implemented yet. "
            "Use MultipleShooting for now."
        )


class DDPILQR(TranscriptionStrategyBase):  # Defines placeholder DDP/iLQR transcription.
    """
    Placeholder for future DDP/iLQR implementation.
    """

    def transcribe(self, *args, **kwargs) -> Dict[str, Any]:  # Placeholder transcribe method.
        raise NotImplementedError(  # Raises not implemented error.
            "DDP/iLQR is not implemented yet. "
            "Use MultipleShooting for now."
        )


class TranscriptionStrategy(MultipleShooting):  # Defines default transcription strategy.
    """
    Final superclass currently using multiple shooting.
    """

    pass  # Uses MultipleShooting behavior directly.


class QuadrupedContactTranscriptionMixin:  # Defines contact-aware decision-variable helpers.
    def lambda_size(self) -> int:  # Returns lambda/contact-force vector size per node.
        return 3 * self.robot_model.number_of_contacts  # Uses 3D force per contact.

    def validate_quadruped_trajectory(  # Validates X, U, and Lambda trajectories.
        self,  # Refers to current object.
        X: np.ndarray,  # Receives state trajectory.
        U: np.ndarray,  # Receives control trajectory.
        Lambda: np.ndarray,  # Receives contact-force trajectory.
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # Returns validated trajectories.

        X = np.asarray(X, dtype=float)  # Converts X to array.

        U = np.asarray(U, dtype=float)  # Converts U to array.

        Lambda = np.asarray(Lambda, dtype=float)  # Converts Lambda to array.

        if X.ndim != 2 or X.shape != (self.config.N + 1, self.nx):  # Checks X shape.
            raise ValueError(  # Raises shape error.
                f"X must have shape ({self.config.N + 1}, {self.nx})."
            )

        if U.ndim != 2 or U.shape != (self.config.N, self.nu):  # Checks U shape.
            raise ValueError(  # Raises shape error.
                f"U must have shape ({self.config.N}, {self.nu})."
            )

        if Lambda.ndim != 2 or Lambda.shape != (self.config.N, self.lambda_size()):  # Checks Lambda shape.
            raise ValueError(  # Raises shape error.
                f"Lambda must have shape ({self.config.N}, {self.lambda_size()})."
            )

        if not np.all(np.isfinite(X)):  # Checks X finite values.
            raise ValueError("X contains NaN or infinity.")  # Raises numeric error.

        if not np.all(np.isfinite(U)):  # Checks U finite values.
            raise ValueError("U contains NaN or infinity.")  # Raises numeric error.

        if not np.all(np.isfinite(Lambda)):  # Checks Lambda finite values.
            raise ValueError("Lambda contains NaN or infinity.")  # Raises numeric error.

        return X, U, Lambda  # Returns validated trajectories.

    def quadruped_number_of_decision_variables(self) -> int:  # Computes quadruped decision-variable count.
        N = self.config.N  # Gets number of intervals.

        return (  # Returns total scalar decision variables.
            (N + 1) * self.nx  # Counts state variables.
            + N * self.nu  # Counts control variables.
            + N * self.lambda_size()  # Counts contact-force variables.
        )

    def pack_quadruped_decision_variables(  # Packs X, U, Lambda into flat vector.
        self,  # Refers to current object.
        X: np.ndarray,  # Receives state trajectory.
        U: np.ndarray,  # Receives control trajectory.
        Lambda: np.ndarray,  # Receives contact-force trajectory.
    ) -> np.ndarray:  # Returns flat decision vector.

        X, U, Lambda = self.validate_quadruped_trajectory(  # Validates inputs.
            X,  # Passes X.
            U,  # Passes U.
            Lambda,  # Passes Lambda.
        )

        return np.concatenate(  # Returns concatenated decision vector.
            [
                X.reshape(-1),  # Flattens X.
                U.reshape(-1),  # Flattens U.
                Lambda.reshape(-1),  # Flattens Lambda.
            ]
        )

    def unpack_quadruped_decision_variables(  # Unpacks flat vector into X, U, Lambda.
        self,  # Refers to current object.
        z: np.ndarray,  # Receives flat decision vector.
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # Returns X, U, Lambda.

        expected_size = self.quadruped_number_of_decision_variables()  # Computes expected z size.

        z = self.as_vector(z, expected_size, "z")  # Validates z vector.

        nx_total = (self.config.N + 1) * self.nx  # Computes flattened X size.

        nu_total = self.config.N * self.nu  # Computes flattened U size.

        nlambda_total = self.config.N * self.lambda_size()  # Computes flattened Lambda size.

        X = z[:nx_total].reshape(  # Extracts and reshapes X.
            self.config.N + 1,  # Passes number of state nodes.
            self.nx,  # Passes state dimension.
        )

        U = z[  # Extracts and reshapes U.
            nx_total : nx_total + nu_total  # Selects U slice.
        ].reshape(
            self.config.N,  # Passes number of control nodes.
            self.nu,  # Passes control dimension.
        )

        Lambda = z[  # Extracts and reshapes Lambda.
            nx_total + nu_total : nx_total + nu_total + nlambda_total  # Selects Lambda slice.
        ].reshape(
            self.config.N,  # Passes number of contact-force nodes.
            self.lambda_size(),  # Passes lambda dimension.
        )

        return X, U, Lambda  # Returns trajectories.


class QuadrupedMultipleShooting(  # Defines quadruped contact-aware multiple shooting.
    QuadrupedContactTranscriptionMixin,  # Inherits quadruped packing/unpacking helpers.
    MultipleShooting,  # Inherits standard multiple-shooting behavior.
):
    def create_initial_guess(  # Creates quadruped initial guess.
        self,  # Refers to current object.
        x_initial: Optional[np.ndarray] = None,  # Receives optional initial state.
    ) -> QuadrupedInitialGuess:  # Returns quadruped initial guess.

        if x_initial is None:  # Checks if initial state was omitted.
            x_initial = self.constraint_set.boundary_conditions.x_initial  # Uses boundary initial state.

        x_initial = self.as_vector(  # Validates initial state.
            x_initial,  # Passes initial state.
            self.nx,  # Passes state dimension.
            "x_initial",  # Passes error label.
        )

        X = np.zeros(  # Allocates state trajectory.
            (
                self.config.N + 1,  # Uses N + 1 state nodes.
                self.nx,  # Uses state dimension.
            )
        )

        U = np.zeros(  # Allocates control trajectory.
            (
                self.config.N,  # Uses N control nodes.
                self.nu,  # Uses control dimension.
            )
        )

        Lambda = np.zeros(  # Allocates contact-force trajectory.
            (
                self.config.N,  # Uses N contact-force nodes.
                self.lambda_size(),  # Uses lambda dimension.
            )
        )

        for k in range(self.config.N + 1):  # Iterates over state nodes.
            X[k] = x_initial  # Repeats initial state.

        for k in range(self.config.N):  # Iterates over contact-force nodes.
            stance_feet = self.constraint_set.contact_config.contact_schedule.get_stance_feet(k)  # Gets stance feet.

            normal_force = 9.81 / max(  # Estimates normal force per stance foot.
                len(stance_feet),  # Uses number of stance feet.
                1,  # Avoids division by zero.
            )

            for i, foot_name in enumerate(self.robot_model.contact_frame_names):  # Iterates registered contact frames.
                if foot_name in stance_feet:  # Checks whether foot is in stance.
                    Lambda[k, 3 * i + 2] = normal_force  # Initializes vertical contact force.

        return QuadrupedInitialGuess(  # Returns quadruped initial guess.
            X=X,  # Stores X.
            U=U,  # Stores U.
            Lambda=Lambda,  # Stores Lambda.
        )

    def objective(  # Computes quadruped NLP objective.
        self,  # Refers to current object.
        z: np.ndarray,  # Receives flat decision vector.
    ) -> float:  # Returns scalar cost.

        X, U, Lambda = self.unpack_quadruped_decision_variables(z)  # Unpacks quadruped variables.

        cost = 0.0  # Initializes cost.

        dt = float(self.config.dt)  # Gets timestep.

        for k in range(self.config.N):  # Iterates through intervals.
            if hasattr(self.cost_function, "quadruped_running_cost"):  # Checks quadruped-specific running cost.
                cost += dt * self.cost_function.quadruped_running_cost(  # Adds quadruped running cost.
                    x=X[k],  # Passes state.
                    u=U[k],  # Passes control.
                    k=k,  # Passes node index.
                    contact_schedule=self.constraint_set.contact_config.contact_schedule,  # Passes contact schedule.
                )
            else:  # Falls back to standard running cost.
                cost += dt * self.cost_function.running_cost(  # Adds standard running cost.
                    X[k],  # Passes state.
                    U[k],  # Passes control.
                )

        if hasattr(self.cost_function, "quadruped_terminal_cost"):  # Checks quadruped-specific terminal cost.
            cost += self.cost_function.quadruped_terminal_cost(X[-1])  # Adds quadruped terminal cost.
        else:  # Falls back to standard terminal cost.
            cost += self.cost_function.terminal_cost(X[-1])  # Adds standard terminal cost.

        return float(cost)  # Returns scalar cost.

    def equality_constraints(  # Computes quadruped equality constraints.
        self,  # Refers to current object.
        z: np.ndarray,  # Receives flat decision vector.
    ) -> np.ndarray:  # Returns equality residual vector.

        X, U, Lambda = self.unpack_quadruped_decision_variables(z)  # Unpacks decision variables.

        residuals = []  # Initializes residual list.

        residuals.append(  # Adds boundary constraints.
            self.constraint_set.boundary_constraints(  # Computes boundary residuals.
                X[0],  # Passes initial state.
                X[-1],  # Passes final state.
            )
        )

        residuals.append(  # Adds dynamics continuity constraints.
            self.dynamics_constraints(  # Computes multiple-shooting defects.
                X,  # Passes state trajectory.
                U,  # Passes control trajectory.
            )
        )

        for k in range(self.config.N):  # Iterates through contact nodes.
            x_k = X[k]  # Gets current state.

            x_next = X[k + 1]  # Gets next state.

            u_k = U[k]  # Gets current control.

            _, v_k = self.constraint_set.split_state(x_k)  # Extracts current velocity.

            _, v_next = self.constraint_set.split_state(x_next)  # Extracts next velocity.

            qdd_k = (  # Estimates acceleration by finite difference.
                v_next - v_k  # Computes velocity change.
            ) / float(self.config.dt)  # Divides by timestep.

            node_constraints = self.constraint_set.contact_constraints_at_node(  # Computes contact constraints at node.
                x=x_k,  # Passes current state.
                qdd=qdd_k,  # Passes acceleration estimate.
                u=u_k,  # Passes control.
                lambda_flat=Lambda[k],  # Passes contact forces.
                k=k,  # Passes node index.
            )

            residuals.extend(  # Adds equality contact constraints.
                np.asarray(  # Converts node equality list to array.
                    node_constraints["eq"],  # Reads equality residuals.
                    dtype=float,  # Uses float dtype.
                ).reshape(-1)  # Flattens residuals.
            )

        return np.concatenate(  # Concatenates all residuals.
            [
                np.asarray(r, dtype=float).reshape(-1)  # Converts each residual block to flat array.
                for r in residuals  # Iterates residual blocks.
            ]
        )

    def inequality_constraints(  # Computes quadruped inequality constraints.
        self,  # Refers to current object.
        z: np.ndarray,  # Receives flat decision vector.
    ) -> np.ndarray:  # Returns inequality residual vector.

        X, U, Lambda = self.unpack_quadruped_decision_variables(z)  # Unpacks decision variables.

        residuals = []  # Initializes residual list.

        residuals.append(  # Adds standard path constraints.
            self.constraint_set.path_constraints(  # Computes path residuals.
                X,  # Passes state trajectory.
                U,  # Passes control trajectory.
            )
        )

        for k in range(self.config.N):  # Iterates through contact nodes.
            x_k = X[k]  # Gets current state.

            x_next = X[k + 1]  # Gets next state.

            u_k = U[k]  # Gets current control.

            _, v_k = self.constraint_set.split_state(x_k)  # Extracts current velocity.

            _, v_next = self.constraint_set.split_state(x_next)  # Extracts next velocity.

            qdd_k = (  # Estimates acceleration by finite difference.
                v_next - v_k  # Computes velocity change.
            ) / float(self.config.dt)  # Divides by timestep.

            node_constraints = self.constraint_set.contact_constraints_at_node(  # Computes contact constraints at node.
                x=x_k,  # Passes current state.
                qdd=qdd_k,  # Passes acceleration estimate.
                u=u_k,  # Passes control.
                lambda_flat=Lambda[k],  # Passes contact force vector.
                k=k,  # Passes node index.
            )

            residuals.extend(  # Adds inequality contact constraints.
                np.asarray(  # Converts node inequality list to array.
                    node_constraints["ineq"],  # Reads inequality residuals.
                    dtype=float,  # Uses float dtype.
                ).reshape(-1)  # Flattens residuals.
            )

        return np.concatenate(  # Concatenates all residuals.
            [
                np.asarray(r, dtype=float).reshape(-1)  # Converts each residual block to flat array.
                for r in residuals  # Iterates residual blocks.
            ]
        )

    def scipy_constraints(self) -> list[dict]:  # Builds SciPy-compatible quadruped constraints.
        return [  # Returns constraint list.
            {  # Equality constraint dictionary.
                "type": "eq",  # Marks equality constraint.
                "fun": self.equality_constraints,  # Provides equality function.
            },
            {  # Inequality constraint dictionary.
                "type": "ineq",  # Marks inequality constraint.
                "fun": self.inequality_constraints,  # Provides inequality function.
            },
        ]

    def scipy_bounds(self) -> list[tuple[float, float]]:  # Builds SciPy-compatible quadruped bounds.

        x_lower, x_upper = self.constraint_set.state_bounds()  # Gets state bounds.

        u_lower, u_upper = self.constraint_set.control_bounds()  # Gets control bounds.

        lambda_lower, lambda_upper = self.constraint_set.contact_force_bounds()  # Gets contact-force bounds.

        lower = []  # Initializes lower-bound blocks.

        upper = []  # Initializes upper-bound blocks.

        for _ in range(self.config.N + 1):  # Adds state bounds for all state nodes.
            lower.append(x_lower)  # Adds lower state bound.
            upper.append(x_upper)  # Adds upper state bound.

        for _ in range(self.config.N):  # Adds control bounds for all control nodes.
            lower.append(u_lower)  # Adds lower control bound.
            upper.append(u_upper)  # Adds upper control bound.

        for _ in range(self.config.N):  # Adds contact-force bounds for all lambda nodes.
            lower.append(lambda_lower)  # Adds lower lambda bound.
            upper.append(lambda_upper)  # Adds upper lambda bound.

        lower = np.concatenate(lower)  # Concatenates lower bounds.

        upper = np.concatenate(upper)  # Concatenates upper bounds.

        return [  # Returns SciPy bounds list.
            (
                float(l),  # Converts lower bound to float.
                float(u),  # Converts upper bound to float.
            )
            for l, u in zip(  # Iterates lower/upper pairs.
                lower,  # Passes lower vector.
                upper,  # Passes upper vector.
            )
        ]

    def transcribe(  # Builds quadruped NLP package.
        self,  # Refers to current object.
        initial_guess: Optional[QuadrupedInitialGuess] = None,  # Receives optional quadruped initial guess.
    ) -> dict:  # Returns NLP dictionary.

        if initial_guess is None:  # Checks if initial guess was omitted.
            initial_guess = self.create_initial_guess()  # Creates default quadruped initial guess.

        z0 = self.pack_quadruped_decision_variables(  # Packs quadruped decision variables.
            initial_guess.X,  # Passes initial state trajectory.
            initial_guess.U,  # Passes initial control trajectory.
            initial_guess.Lambda,  # Passes initial contact-force trajectory.
        )

        return {  # Returns NLP package.
            "z0": z0,  # Stores initial decision vector.
            "objective": self.objective,  # Stores objective function.
            "constraints": self.scipy_constraints(),  # Stores constraints.
            "bounds": self.scipy_bounds(),  # Stores bounds.
            "unpack": self.unpack_quadruped_decision_variables,  # Stores unpack function.
            "pack": self.pack_quadruped_decision_variables,  # Stores pack function.
            "N": self.config.N,  # Stores horizon intervals.
            "T": self.config.T,  # Stores total duration.
            "dt": self.config.dt,  # Stores timestep.
            "integrator": self.config.integrator,  # Stores integrator name.
        }


class QuadrupedTranscriptionStrategy(QuadrupedMultipleShooting):  # Defines final quadruped transcription class.
    pass  # Uses QuadrupedMultipleShooting behavior directly.