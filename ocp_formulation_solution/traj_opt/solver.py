from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Any, Dict, Tuple

import numpy as np

from robot_arm_to.traj_opt.transcription_strategy import TranscriptionStrategyBase


@dataclass
class SolverOptions:
    """
    Stores solver settings.

    max_iter:
        Maximum number of optimizer iterations.

    tolerance:
        Numerical tolerance used by the optimizer.

    display:
        If True, print optimizer progress.

    solver_name:
        Name of the solver being used.
    """

    max_iter: int = 500
    tolerance: float = 1e-6
    display: bool = True
    solver_name: str = "SLSQP"


@dataclass
class SolverResult:
    """
    Stores the result of the optimization.

    success:
        Whether the optimizer reports convergence.

    message:
        Solver message.

    cost:
        Final objective value.

    z_opt:
        Optimized flat decision vector.

    X_opt:
        Optimized state trajectory.

    U_opt:
        Optimized control trajectory.

    raw_result:
        Original solver-specific result object.
    """

    success: bool
    message: str
    cost: float
    z_opt: np.ndarray
    X_opt: np.ndarray
    U_opt: np.ndarray
    raw_result: Any


class SolverBase:
    """
    Base superclass for OCP solvers.

    This class receives a transcription object, asks it to create the NLP,
    and then solves that NLP using a numerical optimizer.
    """

    def __init__(
        self,
        transcription: TranscriptionStrategyBase,
        options: Optional[SolverOptions] = None,
    ) -> None:

        if not isinstance(transcription, TranscriptionStrategyBase):
            raise TypeError(
                "transcription must be an instance of TranscriptionStrategyBase."
            )

        self.transcription = transcription
        self.options = options if options is not None else SolverOptions()

        self._validate_options(self.options)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_options(self, options: SolverOptions) -> None:
        """
        Validate solver options.
        """

        if not isinstance(options.max_iter, int):
            raise TypeError("max_iter must be an integer.")

        if options.max_iter <= 0:
            raise ValueError("max_iter must be positive.")

        if options.tolerance <= 0.0:
            raise ValueError("tolerance must be positive.")

        if not isinstance(options.display, bool):
            raise TypeError("display must be a boolean.")

    def validate_nlp(self, nlp: Dict[str, Any]) -> None:
        """
        Check that the NLP dictionary contains the fields required by solvers.
        """

        required_keys = [
            "z0",
            "objective",
            "constraints",
            "bounds",
            "unpack",
        ]

        for key in required_keys:
            if key not in nlp:
                raise KeyError(f"NLP dictionary is missing required key: {key}")

        z0 = np.asarray(nlp["z0"], dtype=float).reshape(-1)

        if z0.ndim != 1:
            raise ValueError("nlp['z0'] must be a flat vector.")

        if not np.all(np.isfinite(z0)):
            raise ValueError("nlp['z0'] contains NaN or infinity.")

        if not callable(nlp["objective"]):
            raise TypeError("nlp['objective'] must be callable.")

        if not callable(nlp["unpack"]):
            raise TypeError("nlp['unpack'] must be callable.")

        if not isinstance(nlp["constraints"], list):
            raise TypeError("nlp['constraints'] must be a list.")

        if not isinstance(nlp["bounds"], list):
            raise TypeError("nlp['bounds'] must be a list.")

    def validate_solution(
        self,
        z_opt: np.ndarray,
        X_opt: np.ndarray,
        U_opt: np.ndarray,
    ) -> None:
        """
        Check optimized outputs for numerical validity.
        """

        if not np.all(np.isfinite(z_opt)):
            raise ValueError("z_opt contains NaN or infinity.")

        if not np.all(np.isfinite(X_opt)):
            raise ValueError("X_opt contains NaN or infinity.")

        if not np.all(np.isfinite(U_opt)):
            raise ValueError("U_opt contains NaN or infinity.")

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def solve(self) -> SolverResult:
        """
        Solve the OCP.

        Subclasses must implement this method.
        """

        raise NotImplementedError(
            "SolverBase.solve() is abstract. Use a concrete solver subclass."
        )


class ScipySLSQP(SolverBase):
    """
    SciPy SLSQP solver.

    SLSQP can handle:
    - nonlinear objective
    - equality constraints
    - inequality constraints
    - variable bounds

    This makes it suitable for your current multiple-shooting NLP.
    """

    def solve(self) -> SolverResult:
        """
        Solve the multiple-shooting NLP using scipy.optimize.minimize.
        """

        try:
            from scipy.optimize import minimize
        except ImportError as exc:
            raise ImportError(
                "SciPy is required for ScipySLSQP. Install it using pip or apt."
            ) from exc

        nlp = self.transcription.transcribe()
        self.validate_nlp(nlp)

        z0 = np.asarray(nlp["z0"], dtype=float).reshape(-1)

        try:
            raw_result = minimize(
                fun=nlp["objective"],
                x0=z0,
                method="SLSQP",
                bounds=nlp["bounds"],
                constraints=nlp["constraints"],
                options={
                    "maxiter": self.options.max_iter,
                    "ftol": self.options.tolerance,
                    "disp": self.options.display,
                },
            )
        except Exception as exc:
            raise RuntimeError("SciPy SLSQP optimization failed.") from exc

        z_opt = np.asarray(raw_result.x, dtype=float).reshape(-1)

        try:
            X_opt, U_opt = nlp["unpack"](z_opt)
        except Exception as exc:
            raise RuntimeError("Failed to unpack optimized decision vector.") from exc

        self.validate_solution(z_opt, X_opt, U_opt)

        return SolverResult(
            success=bool(raw_result.success),
            message=str(raw_result.message),
            cost=float(raw_result.fun),
            z_opt=z_opt,
            X_opt=X_opt,
            U_opt=U_opt,
            raw_result=raw_result,
        )


class ScipyTrustConstr(SolverBase):
    """
    SciPy trust-constr placeholder-style implementation.

    trust-constr is another constrained optimizer in SciPy.
    However, it usually works best with explicitly supplied Jacobians.
    This minimal version can be used experimentally, but SLSQP is simpler
    for your first implementation.
    """

    def solve(self) -> SolverResult:
        """
        Solve using scipy.optimize.minimize(method='trust-constr').
        """

        try:
            from scipy.optimize import minimize
        except ImportError as exc:
            raise ImportError(
                "SciPy is required for ScipyTrustConstr."
            ) from exc

        nlp = self.transcription.transcribe()
        self.validate_nlp(nlp)

        z0 = np.asarray(nlp["z0"], dtype=float).reshape(-1)

        try:
            raw_result = minimize(
                fun=nlp["objective"],
                x0=z0,
                method="trust-constr",
                bounds=None,
                constraints=nlp["constraints"],
                options={
                    "maxiter": self.options.max_iter,
                    "verbose": 3 if self.options.display else 0,
                    "gtol": self.options.tolerance,
                },
            )
        except Exception as exc:
            raise RuntimeError("SciPy trust-constr optimization failed.") from exc

        z_opt = np.asarray(raw_result.x, dtype=float).reshape(-1)

        try:
            X_opt, U_opt = nlp["unpack"](z_opt)
        except Exception as exc:
            raise RuntimeError("Failed to unpack optimized decision vector.") from exc

        self.validate_solution(z_opt, X_opt, U_opt)

        return SolverResult(
            success=bool(raw_result.success),
            message=str(raw_result.message),
            cost=float(raw_result.fun),
            z_opt=z_opt,
            X_opt=X_opt,
            U_opt=U_opt,
            raw_result=raw_result,
        )


class IPOPT(SolverBase):
    """
    Placeholder for IPOPT-based implementation.

    IPOPT is very suitable for nonlinear constrained OCPs, but it usually
    needs a CasADi or cyipopt backend. Since your current classes are
    NumPy-based, this is left as a future symbolic/backend-specific solver.
    """

    def solve(self) -> SolverResult:
        raise NotImplementedError(
            "IPOPT is not implemented in this NumPy version. "
            "Use ScipySLSQP for now, or later create a CasADi-based solver."
        )


class CrocoddylDDP(SolverBase):
    """
    Placeholder for Crocoddyl DDP/FDDP implementation.

    Crocoddyl uses a different problem representation built around action
    models, residuals, and DDP solvers, so it should be implemented as a
    separate backend later.
    """

    def solve(self) -> SolverResult:
        raise NotImplementedError(
            "CrocoddylDDP is not implemented here. "
            "Use ScipySLSQP for the current multiple-shooting pipeline."
        )


class AcadosSolver(SolverBase):
    """
    Placeholder for acados implementation.

    acados is useful for fast NMPC/OCP solving, but requires a different
    model export and solver-generation workflow.
    """

    def solve(self) -> SolverResult:
        raise NotImplementedError(
            "AcadosSolver is not implemented here. "
            "Use ScipySLSQP for the current multiple-shooting pipeline."
        )


class Solver(ScipySLSQP):
    """
    Final solver superclass currently using SciPy SLSQP.

    Since your current transcription is multiple shooting with nonlinear
    equality constraints, nonlinear inequality constraints, and bounds,
    SLSQP is the simplest solver to connect first.
    """

    pass