from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import casadi as ca


@dataclass
class CasadiOCPResult:
    success: bool
    message: str
    cost: float
    X: np.ndarray
    U: np.ndarray
    Lambda: np.ndarray
    solver_stats: dict


class CasadiModelBase:
    def __init__(
        self,
        mass: float,
        com_height: float,
        friction_coefficient: float,
        gravity: float = 9.81,
    ) -> None:

        self.nx = 6

        self.nu = 2

        self.mass = float(mass)

        self.com_height = float(com_height)

        self.gravity = float(gravity)

        self.friction_coefficient = float(friction_coefficient)

        if self.mass <= 0.0:
            raise ValueError("mass must be positive.")

        if self.com_height <= 0.0:
            raise ValueError("com_height must be positive.")

        if self.friction_coefficient <= 0.0:
            raise ValueError("friction_coefficient must be positive.")

    def split_contact_forces(
        self,
        lambda_k: ca.MX,
    ) -> list[ca.MX]:

        forces = []

        for i in range(self.number_of_feet):

            start = 3 * i

            stop = start + 3

            forces.append(lambda_k[start:stop])

        return forces

    def total_contact_force(
        self,
        lambda_k: ca.MX,
    ) -> ca.MX:

        total = ca.MX.zeros(3)

        for force in self.split_contact_forces(lambda_k):

            total += force

        return total

    def dynamics(
        self,
        x: ca.MX,
        u: ca.MX,
        lambda_k: ca.MX,
    ) -> ca.MX:

        total_force = self.total_contact_force(lambda_k)

        px_dot = x[2]

        py_dot = x[3]

        vx_dot = total_force[0] / self.mass

        vy_dot = total_force[1] / self.mass

        cop_x_dot = u[0]

        cop_y_dot = u[1]

        return ca.vertcat(
            px_dot,
            py_dot,
            vx_dot,
            vy_dot,
            cop_x_dot,
            cop_y_dot,
        )


class QuadrupedCasadiModel(CasadiModelBase):
    def __init__(
        self,
        foot_names: Sequence[str],
        mass: float,
        com_height: float,
        friction_coefficient: float,
        gravity: float = 9.81,
    ) -> None:

        self.foot_names = list(foot_names)

        self.number_of_feet = len(self.foot_names)

        self.nlambda = 3 * self.number_of_feet

        super().__init__(
            mass=mass,
            com_height=com_height,
            friction_coefficient=friction_coefficient,
            gravity=gravity,
        )

    def contact_force_for_foot(
        self,
        lambda_k: ca.MX,
        foot_index: int,
    ) -> ca.MX:

        start = 3 * foot_index

        stop = start + 3

        return lambda_k[start:stop]

    def vertical_force_sum(
        self,
        lambda_k: ca.MX,
    ) -> ca.MX:

        total_fz = 0.0

        for i in range(self.number_of_feet):

            total_fz += lambda_k[3 * i + 2]

        return total_fz


class WalkingOCP:
    def __init__(
        self,
        model: QuadrupedCasadiModel,
        contact_schedule,
        com_reference,
        swing_reference,
        dt: float,
        horizon_nodes: int,
    ) -> None:

        self.model = model

        self.contact_schedule = contact_schedule

        self.com_reference = com_reference

        self.swing_reference = swing_reference

        self.dt = float(dt)

        self.N = int(horizon_nodes)

        if self.dt <= 0.0:
            raise ValueError("dt must be positive.")

        if self.N <= 1:
            raise ValueError("horizon_nodes must be greater than 1.")

        self.opti = ca.Opti()

        self.X = self.opti.variable(
            self.model.nx,
            self.N,
        )

        self.U = self.opti.variable(
            self.model.nu,
            self.N - 1,
        )

        self.Lambda = self.opti.variable(
            self.model.nlambda,
            self.N - 1,
        )

        self.objective = 0.0

    def add_dynamics_constraints(
        self,
    ) -> None:

        for k in range(self.N - 1):

            x_k = self.X[:, k]

            u_k = self.U[:, k]

            lambda_k = self.Lambda[:, k]

            x_next = x_k + self.dt * self.model.dynamics(
                x=x_k,
                u=u_k,
                lambda_k=lambda_k,
            )

            self.opti.subject_to(
                self.X[:, k + 1] == x_next
            )

    def add_initial_condition(
        self,
        x0: np.ndarray,
    ) -> None:

        x0 = np.asarray(
            x0,
            dtype=float,
        ).reshape(-1)

        if x0.shape[0] != self.model.nx:
            raise ValueError(
                f"x0 must have shape ({self.model.nx},)."
            )

        self.opti.subject_to(
            self.X[:, 0] == x0
        )

    def add_terminal_position_constraint(
        self,
        target_xy: np.ndarray,
    ) -> None:

        target_xy = np.asarray(
            target_xy,
            dtype=float,
        ).reshape(-1)

        if target_xy.shape[0] != 2:
            raise ValueError("target_xy must have shape (2,).")

        self.opti.subject_to(
            self.X[0:2, -1] == target_xy
        )

    def add_contact_constraints(
        self,
    ) -> None:

        mu = self.model.friction_coefficient

        mg = self.model.mass * self.model.gravity

        for k in range(self.N - 1):

            total_fz = self.model.vertical_force_sum(
                self.Lambda[:, k]
            )

            self.opti.subject_to(
                total_fz == mg
            )

            for i, foot_name in enumerate(self.model.foot_names):

                force = self.model.contact_force_for_foot(
                    self.Lambda[:, k],
                    i,
                )

                fx = force[0]

                fy = force[1]

                fz = force[2]

                if self.contact_schedule.is_in_contact(
                    foot_name,
                    k,
                ):

                    self.opti.subject_to(fz >= 0.0)

                    self.opti.subject_to(fx <= mu * fz)

                    self.opti.subject_to(-fx <= mu * fz)

                    self.opti.subject_to(fy <= mu * fz)

                    self.opti.subject_to(-fy <= mu * fz)

                else:

                    self.opti.subject_to(fx == 0.0)

                    self.opti.subject_to(fy == 0.0)

                    self.opti.subject_to(fz == 0.0)

    def add_reference_tracking_cost(
        self,
        w_com_position: float = 100.0,
        w_com_velocity: float = 10.0,
        w_terminal: float = 500.0,
    ) -> None:

        com_pos_ref = np.asarray(
            self.com_reference.position,
            dtype=float,
        )

        com_vel_ref = np.asarray(
            self.com_reference.velocity,
            dtype=float,
        )

        if com_pos_ref.shape[0] != self.N:
            raise ValueError("COM reference length must match horizon_nodes.")

        if com_vel_ref.shape[0] != self.N:
            raise ValueError("COM velocity reference length must match horizon_nodes.")

        for k in range(self.N):

            x_k = self.X[:, k]

            pos_error = x_k[0:2] - com_pos_ref[k, 0:2]

            vel_error = x_k[2:4] - com_vel_ref[k, 0:2]

            self.objective += (
                w_com_position * ca.sumsqr(pos_error)
            )

            self.objective += (
                w_com_velocity * ca.sumsqr(vel_error)
            )

        terminal_error = (
            self.X[0:2, -1]
            - com_pos_ref[-1, 0:2]
        )

        self.objective += (
            w_terminal * ca.sumsqr(terminal_error)
        )

    def add_regularization_cost(
        self,
        w_control: float = 1e-2,
        w_lambda: float = 1e-5,
    ) -> None:

        for k in range(self.N - 1):

            self.objective += (
                w_control
                * ca.sumsqr(self.U[:, k])
            )

            self.objective += (
                w_lambda
                * ca.sumsqr(self.Lambda[:, k])
            )

    def set_initial_guess(
        self,
    ) -> None:

        com_pos_ref = np.asarray(
            self.com_reference.position,
            dtype=float,
        )

        com_vel_ref = np.asarray(
            self.com_reference.velocity,
            dtype=float,
        )

        for k in range(self.N):

            x_guess = np.zeros(self.model.nx)

            x_guess[0:2] = com_pos_ref[k, 0:2]

            x_guess[2:4] = com_vel_ref[k, 0:2]

            x_guess[4:6] = com_pos_ref[k, 0:2]

            self.opti.set_initial(
                self.X[:, k],
                x_guess,
            )

        for k in range(self.N - 1):

            self.opti.set_initial(
                self.U[:, k],
                np.zeros(self.model.nu),
            )

            lambda_guess = np.zeros(
                self.model.nlambda
            )

            stance_feet = self.contact_schedule.get_stance_feet(k)

            normal_force = (
                self.model.mass
                * self.model.gravity
                / len(stance_feet)
            )

            for i, foot_name in enumerate(self.model.foot_names):

                if foot_name in stance_feet:

                    lambda_guess[3 * i + 2] = normal_force

            self.opti.set_initial(
                self.Lambda[:, k],
                lambda_guess,
            )

    def build(
        self,
        x0: np.ndarray,
    ) -> None:

        self.add_initial_condition(x0)

        self.add_dynamics_constraints()

        self.add_contact_constraints()

        self.add_reference_tracking_cost()

        self.add_regularization_cost()

        self.set_initial_guess()

        self.opti.minimize(
            self.objective
        )

    def solve(
        self,
        ipopt_print_level: int = 5,
        max_iter: int = 500,
    ) -> CasadiOCPResult:

        p_opts = {
            "print_time": True,
        }

        s_opts = {
            "print_level": ipopt_print_level,
            "max_iter": max_iter,
            "tol": 1e-6,
        }

        self.opti.solver(
            "ipopt",
            p_opts,
            s_opts,
        )

        try:
            sol = self.opti.solve()

            success = True

            message = "IPOPT solved successfully."

            X = np.asarray(
                sol.value(self.X),
                dtype=float,
            ).T

            U = np.asarray(
                sol.value(self.U),
                dtype=float,
            ).T

            Lambda = np.asarray(
                sol.value(self.Lambda),
                dtype=float,
            ).T

            cost = float(
                sol.value(self.objective)
            )

            stats = self.opti.stats()

        except RuntimeError as exc:
            success = False

            message = str(exc)

            X = np.full(
                (self.N, self.model.nx),
                np.nan,
                dtype=float,
            )

            U = np.full(
                (self.N - 1, self.model.nu),
                np.nan,
                dtype=float,
            )

            Lambda = np.full(
                (self.N - 1, self.model.nlambda),
                np.nan,
                dtype=float,
            )

            cost = float("nan")

            stats = {}

        return CasadiOCPResult(
            success=success,
            message=message,
            cost=cost,
            X=X,
            U=U,
            Lambda=Lambda,
            solver_stats=stats,
        )