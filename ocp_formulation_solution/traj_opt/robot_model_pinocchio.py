from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import pinocchio as pin
    from pinocchio.robot_wrapper import RobotWrapper
except ImportError as exc:
    raise ImportError(
        "Could not import Pinocchio. Check your PYTHONPATH, e.g. "
        "/opt/openrobots/lib/python3.12/site-packages."
    ) from exc


ArrayLike = Sequence[float] | np.ndarray


@dataclass
class RobotLimits:
    q_min: np.ndarray
    q_max: np.ndarray
    v_min: np.ndarray
    v_max: np.ndarray
    u_min: np.ndarray
    u_max: np.ndarray


class RobotModelBase:
    """
    Base superclass.

    This class owns the actual robot object, model, data, dimensions,
    type wrappers, and internal helper methods.
    """

    def __init__(
        self,
        urdf_path: str | Path,
        mesh_dirs: Optional[Sequence[str | Path]] = None,
        end_effector_name: Optional[str] = None,
        torque_limit: float | ArrayLike = 100.0,
        velocity_limit: Optional[float | ArrayLike] = None,
        ignore_gravity: bool = False,
        load_visual_model: bool = True,
        load_collision_model: bool = True,
    ) -> None:

        self.urdf_path = Path(urdf_path).expanduser().resolve()

        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF file not found: {self.urdf_path}")

        if mesh_dirs is None:
            mesh_dirs = [self.urdf_path.parent]

        self.mesh_dirs = [str(Path(p).expanduser()) for p in mesh_dirs]

        try:
            self.robot = RobotWrapper.BuildFromURDF(
                str(self.urdf_path),
                self.mesh_dirs,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load robot from URDF. For robotpkg UR5, use "
                "mesh_dirs=['/opt/openrobots/share'], not the deeper "
                "example-robot-data/robots folder."
            ) from exc

        self.model = self.robot.model
        self.data = self.model.createData()

        self.visual_model = self.robot.visual_model if load_visual_model else None
        self.collision_model = self.robot.collision_model if load_collision_model else None

        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)
        self.nx = self.nq + self.nv
        self.nu = self.nv

        if ignore_gravity:
            self.model.gravity.linear[:] = 0.0

        self.ignore_gravity = bool(ignore_gravity)

        self.end_effector_name = self._resolve_end_effector_name(end_effector_name)
        self.end_effector_joint_id = self._get_joint_id_if_exists(self.end_effector_name)
        self.end_effector_frame_id = self._get_frame_id_if_exists(self.end_effector_name)

        self.limits = self._build_limits(
            torque_limit=torque_limit,
            velocity_limit=velocity_limit,
        )

        self.viewer_initialized = False

    # ------------------------------------------------------------------
    # Type conversion / validation helpers
    # ------------------------------------------------------------------

    def as_vector(self, value: ArrayLike, expected_size: int, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=float).reshape(-1)

        if arr.shape[0] != expected_size:
            raise ValueError(
                f"{name} must have size {expected_size}, "
                f"but got size {arr.shape[0]}."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinity.")

        return arr

    def split_state(self, x: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        x = self.as_vector(x, self.nx, "x")
        q = x[: self.nq]
        v = x[self.nq :]
        return q, v

    def make_state(self, q: ArrayLike, v: ArrayLike) -> np.ndarray:
        q = self.as_vector(q, self.nq, "q")
        v = self.as_vector(v, self.nv, "v")
        return np.concatenate([q, v])

    def zero_configuration(self) -> np.ndarray:
        return np.zeros(self.nq)

    def zero_velocity(self) -> np.ndarray:
        return np.zeros(self.nv)

    def zero_state(self) -> np.ndarray:
        return np.zeros(self.nx)

    def zero_control(self) -> np.ndarray:
        return np.zeros(self.nu)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_end_effector_name(self, name: Optional[str]) -> str:
        if name is None:
            return str(self.model.names[-1])

        if name in self.model.names:
            return str(name)

        for frame in self.model.frames:
            if frame.name == name:
                return str(name)

        raise ValueError(
            f"End-effector name '{name}' was not found as a joint or frame."
        )

    def _get_joint_id_if_exists(self, name: str) -> Optional[int]:
        if name in self.model.names:
            return int(self.robot.index(name))
        return None

    def _get_frame_id_if_exists(self, name: str) -> Optional[int]:
        try:
            frame_id = int(self.model.getFrameId(name))

            if frame_id < len(self.model.frames):
                if self.model.frames[frame_id].name == name:
                    return frame_id

        except Exception:
            return None

        return None

    def _scalar_or_vector_limit(
        self,
        value: float | ArrayLike,
        size: int,
        name: str,
    ) -> np.ndarray:

        arr = np.asarray(value, dtype=float).reshape(-1)

        if arr.shape[0] == 1:
            arr = np.full(size, float(arr[0]))

        if arr.shape[0] != size:
            raise ValueError(
                f"{name} must be scalar or size {size}, "
                f"but got size {arr.shape[0]}."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinity.")

        if np.any(arr <= 0.0):
            raise ValueError(f"{name} must contain positive values.")

        return arr

    def _build_limits(
        self,
        torque_limit: float | ArrayLike,
        velocity_limit: Optional[float | ArrayLike],
    ) -> RobotLimits:

        q_min = np.asarray(self.model.lowerPositionLimit, dtype=float).reshape(-1)
        q_max = np.asarray(self.model.upperPositionLimit, dtype=float).reshape(-1)

        if velocity_limit is None:
            v_abs = np.asarray(self.model.velocityLimit, dtype=float).reshape(-1)

            if v_abs.shape[0] != self.nv:
                v_abs = np.full(self.nv, 10.0)

            v_abs = np.where(np.isfinite(v_abs), v_abs, 10.0)
        else:
            v_abs = self._scalar_or_vector_limit(
                velocity_limit,
                self.nv,
                "velocity_limit",
            )

        u_abs = self._scalar_or_vector_limit(
            torque_limit,
            self.nu,
            "torque_limit",
        )

        return RobotLimits(
            q_min=q_min,
            q_max=q_max,
            v_min=-np.abs(v_abs),
            v_max=np.abs(v_abs),
            u_min=-np.abs(u_abs),
            u_max=np.abs(u_abs),
        )

    # ------------------------------------------------------------------
    # Model-information subclass. Reports or exposes robot metadata.
    # ------------------------------------------------------------------
    def joint_names(self) -> list[str]:
        return list(self.model.names)

    def print_summary(self) -> None:
        print("Robot summary")
        print("-------------")
        print(f"URDF: {self.urdf_path}")
        print(f"mesh_dirs: {self.mesh_dirs}")
        print(f"nq = {self.nq}")
        print(f"nv = {self.nv}")
        print(f"nx = {self.nx}")
        print(f"nu = {self.nu}")
        print(f"end_effector_name = {self.end_effector_name}")
        print(f"end_effector_joint_id = {self.end_effector_joint_id}")
        print(f"end_effector_frame_id = {self.end_effector_frame_id}")
        print("joint names:")
        for name in self.model.names:
            print(f"  - {name}")


class RobotKinematics(RobotModelBase):
    """
    Kinematics subclass.

    Kinematics means motion geometry: position, orientation, Jacobians.
    """

    def forward_kinematics(self, q: ArrayLike) -> pin.SE3:
        q = self.as_vector(q, self.nq, "q")

        try:
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
        except Exception as exc:
            raise RuntimeError("Forward kinematics failed.") from exc

        if self.end_effector_frame_id is not None:
            return self.data.oMf[self.end_effector_frame_id]

        if self.end_effector_joint_id is not None:
            return self.data.oMi[self.end_effector_joint_id]

        raise RuntimeError("No valid end-effector frame or joint ID found.")

    def end_effector_position(self, q: ArrayLike) -> np.ndarray:
        return np.asarray(self.forward_kinematics(q).translation, dtype=float)

    def end_effector_rotation(self, q: ArrayLike) -> np.ndarray:
        return np.asarray(self.forward_kinematics(q).rotation, dtype=float)

    def end_effector_quaternion_xyzw(self, q: ArrayLike) -> np.ndarray:
        R = self.end_effector_rotation(q)
        quat = pin.Quaternion(R).coeffs()
        return np.asarray(quat, dtype=float)

    def frame_jacobian(
        self,
        q: ArrayLike,
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
    ) -> np.ndarray:

        if self.end_effector_frame_id is None:
            raise RuntimeError("Frame Jacobian requires a valid end-effector frame ID.")

        q = self.as_vector(q, self.nq, "q")

        try:
            pin.computeJointJacobians(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            J = pin.getFrameJacobian(
                self.model,
                self.data,
                self.end_effector_frame_id,
                reference_frame,
            )
        except Exception as exc:
            raise RuntimeError("Frame Jacobian computation failed.") from exc

        return np.asarray(J, dtype=float)

    def ik_position_cost(
        self,
        q: ArrayLike,
        target_position: ArrayLike,
        q_regularization_reference: Optional[ArrayLike] = None,
        regularization_weight: float = 1e-4,
    ) -> float:

        q = self.as_vector(q, self.nq, "q")
        target_position = self.as_vector(target_position, 3, "target_position")

        ee_pos = self.end_effector_position(q)
        pos_error = ee_pos - target_position

        cost = float(pos_error @ pos_error)

        if q_regularization_reference is not None:
            q_ref = self.as_vector(
                q_regularization_reference,
                self.nq,
                "q_regularization_reference",
            )
            dq = q - q_ref
            cost += float(regularization_weight * (dq @ dq))

        return cost


class RobotDynamics(RobotKinematics):
    """
    Dynamics subclass.

    Dynamics means force/torque-based motion:
    mass matrix, acceleration, gravity, Coriolis/centrifugal effects.
    """

    def dynamics(self, x: ArrayLike, u: ArrayLike) -> np.ndarray:
        q, v = self.split_state(x)
        u = self.as_vector(u, self.nu, "u")

        try:
            qdd = pin.aba(self.model, self.data, q, v, u)
        except Exception as exc:
            raise RuntimeError("Forward dynamics with pin.aba failed.") from exc

        return np.concatenate([v, np.asarray(qdd, dtype=float)])

    def acceleration(self, q: ArrayLike, v: ArrayLike, u: ArrayLike) -> np.ndarray:
        q = self.as_vector(q, self.nq, "q")
        v = self.as_vector(v, self.nv, "v")
        u = self.as_vector(u, self.nu, "u")

        try:
            qdd = pin.aba(self.model, self.data, q, v, u)
        except Exception as exc:
            raise RuntimeError("Acceleration computation failed.") from exc

        return np.asarray(qdd, dtype=float)

    def mass_matrix(self, q: ArrayLike) -> np.ndarray:
        q = self.as_vector(q, self.nq, "q")

        try:
            M = pin.crba(self.model, self.data, q)
            M = np.asarray(M, dtype=float)
            M = 0.5 * (M + M.T)
        except Exception as exc:
            raise RuntimeError("Mass matrix computation with pin.crba failed.") from exc

        return M

    def nonlinear_effects(self, q: ArrayLike, v: ArrayLike) -> np.ndarray:
        q = self.as_vector(q, self.nq, "q")
        v = self.as_vector(v, self.nv, "v")

        try:
            nle = pin.nonLinearEffects(self.model, self.data, q, v)
        except Exception as exc:
            raise RuntimeError("Nonlinear effects computation failed.") from exc

        return np.asarray(nle, dtype=float)

    def gravity_torque(self, q: ArrayLike) -> np.ndarray:
        q = self.as_vector(q, self.nq, "q")

        try:
            g = pin.computeGeneralizedGravity(self.model, self.data, q)
        except Exception as exc:
            raise RuntimeError("Gravity torque computation failed.") from exc

        return np.asarray(g, dtype=float)

    def inverse_dynamics(
        self,
        q: ArrayLike,
        v: ArrayLike,
        qdd: ArrayLike,
    ) -> np.ndarray:

        q = self.as_vector(q, self.nq, "q")
        v = self.as_vector(v, self.nv, "v")
        qdd = self.as_vector(qdd, self.nv, "qdd")

        try:
            tau = pin.rnea(self.model, self.data, q, v, qdd)
        except Exception as exc:
            raise RuntimeError("Inverse dynamics with pin.rnea failed.") from exc

        return np.asarray(tau, dtype=float)


class RobotLimitsMixin(RobotDynamics):
    """
    Limits subclass.

    Contains joint-position, joint-velocity, and motor-torque limits.
    """

    def get_limits(self) -> RobotLimits:
        return self.limits

    def position_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.limits.q_min.copy(), self.limits.q_max.copy()

    def velocity_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.limits.v_min.copy(), self.limits.v_max.copy()

    def torque_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.limits.u_min.copy(), self.limits.u_max.copy()

    def clip_configuration(self, q: ArrayLike) -> np.ndarray:
        q = self.as_vector(q, self.nq, "q")
        return np.clip(q, self.limits.q_min, self.limits.q_max)

    def is_state_within_limits(self, x: ArrayLike) -> bool:
        q, v = self.split_state(x)

        return bool(
            np.all(q >= self.limits.q_min)
            and np.all(q <= self.limits.q_max)
            and np.all(v >= self.limits.v_min)
            and np.all(v <= self.limits.v_max)
        )

    def is_control_within_limits(self, u: ArrayLike) -> bool:
        u = self.as_vector(u, self.nu, "u")

        return bool(
            np.all(u >= self.limits.u_min)
            and np.all(u <= self.limits.u_max)
        )


class RobotVisualization(RobotLimitsMixin):
    """
    Visualization subclass.

    Contains Gepetto display methods.
    """

    def init_viewer(self, load_model: bool = True) -> None:
        try:
            self.robot.initViewer(loadModel=load_model)
            self.viewer_initialized = True
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize Gepetto Viewer. Check that gepetto-gui "
                "is running and gepetto.corbaserver is installed."
            ) from exc

    def display(self, q: ArrayLike) -> None:
        q = self.as_vector(q, self.nq, "q")

        if not self.viewer_initialized:
            raise RuntimeError("Viewer is not initialized. Call init_viewer() first.")

        try:
            self.robot.display(q)
        except Exception as exc:
            raise RuntimeError("Robot display failed.") from exc


class RobotModelPinocchio(RobotVisualization):
    """
    Final superclass used by the rest of the trajectory-optimization code.

    Because it inherits from RobotVisualization, which inherits from
    RobotLimitsMixin, RobotDynamics, RobotKinematics, RobotModelInfo,
    and RobotModelBase, it gets all methods from the full chain.
    """

    pass