from __future__ import annotations  # Enables modern type hints inside this file.

from dataclasses import dataclass  # Imports dataclass for structured result containers.
from pathlib import Path  # Imports Path for robust path handling.
from typing import Optional, Sequence, Tuple, Literal, Union  # Imports typing utilities.

import numpy as np  # Imports NumPy for vector and matrix operations.

try:  # Tries to import CasADi.
    import casadi as ca  # Imports CasADi for symbolic variables and AD-ready expressions.
except ImportError:  # Catches missing CasADi installation.
    ca = None  # Keeps CasADi optional so numeric Pinocchio functionality still works.

try:  # Tries to import Pinocchio and its RobotWrapper.
    import pinocchio as pin  # Imports Pinocchio as pin.
    from pinocchio.robot_wrapper import RobotWrapper  # Imports Pinocchio RobotWrapper.
except ImportError as exc:  # Catches missing Pinocchio installation errors.
    raise ImportError(  # Raises a clearer error message.
        "Could not import Pinocchio. Check your PYTHONPATH, e.g. "
        "/opt/openrobots/lib/python3.10/site-packages."
    ) from exc  # Keeps the original import error context.


ArrayLike = Sequence[float] | np.ndarray  # Defines accepted array-like numerical inputs.
CasadiLike = Union["ca.SX", "ca.MX", "ca.DM"]  # Defines accepted CasADi symbolic/numeric input types.
VectorLike = ArrayLike | CasadiLike  # Defines inputs that may be NumPy-like or CasADi-like.
ModelFileType = Literal["urdf", "mjcf"]  # Defines supported robot model file formats.
RenderMode = Literal["none", "viewer"]  # Defines supported visualization modes.


class HelperClass:
    """
    Base marker class for lightweight helper/data classes.

    This class exists only for organization and type grouping.
    It does not enforce abstract methods because RobotLimits,
    ContactPoint, COMReference, FootstepReference, SwingFootReference,
    and ContactSchedule do not share common behavior.
    """

    pass


@dataclass  # Converts this class into a dataclass.
class RobotLimits(HelperClass):  # Stores robot limits.
    q_min: np.ndarray  # Stores minimum joint positions.
    q_max: np.ndarray  # Stores maximum joint positions.
    v_min: np.ndarray  # Stores minimum joint velocities.
    v_max: np.ndarray  # Stores maximum joint velocities.
    u_min: np.ndarray  # Stores minimum controls or torques.
    u_max: np.ndarray  # Stores maximum controls or torques.


@dataclass  # Converts this class into a dataclass.
class COMReference(HelperClass):  # Stores COM reference trajectory data.
    position: np.ndarray  # Stores COM position trajectory with shape (N, 3).
    velocity: np.ndarray  # Stores COM velocity trajectory with shape (N, 3).
    acceleration: np.ndarray  # Stores COM acceleration trajectory with shape (N, 3).


class RobotModelBase:  # Defines base robot model class.
    """
    Base superclass.

    This class owns the robot model file, Pinocchio robot object,
    model, data, dimensions, type wrappers, and helper methods.
    """

    def __init__(  # Defines the robot constructor.
        self,  # Refers to the current object.
        model_path: str | Path | None = None,  # Receives either a URDF or MJCF model path.
        urdf_path: str | Path | None = None,  # Keeps old URDF argument for backward compatibility.
        mesh_dirs: Optional[Sequence[str | Path]] = None,  # Receives optional mesh directories.
        end_effector_name: Optional[str] = None,  # Receives optional end-effector joint/frame name.
        torque_limit: float | ArrayLike = 100.0,  # Receives scalar/vector torque limit.
        velocity_limit: Optional[float | ArrayLike] = None,  # Receives optional velocity limit.
        ignore_gravity: bool = False,  # Allows disabling gravity in Pinocchio.
        load_visual_model: bool = True,  # Controls whether visual model is loaded.
        load_collision_model: bool = True,  # Controls whether collision model is loaded.
        base_velocity_dofs: int = 0,  # Uses 0 for fixed-base robots and 6 for floating-base quadrupeds.
    ) -> None:  # Indicates this constructor returns nothing.

        if model_path is None and urdf_path is None:  # Checks that at least one model path is provided.
            raise ValueError("Provide either model_path or urdf_path.")  # Raises clear error.

        if model_path is None:  # Checks whether only old urdf_path was provided.
            model_path = urdf_path  # Uses urdf_path as the general model path.

        self.model_path = Path(model_path).expanduser().resolve()  # Stores absolute model path.

        self.urdf_path = self.model_path if self.model_path.suffix.lower() == ".urdf" else None  # Stores URDF path only for URDF models.

        self.model_format = self._detect_model_format(self.model_path)  # Detects whether file is URDF or MJCF.

        if not self.model_path.exists():  # Checks that the model file exists.
            raise FileNotFoundError(f"Robot model file not found: {self.model_path}")  # Raises file error.

        if mesh_dirs is None:  # Checks whether mesh directories were omitted.
            mesh_dirs = [self.model_path.parent]  # Uses model parent directory as default mesh path.

        self.mesh_dirs = [str(Path(p).expanduser().resolve()) for p in mesh_dirs]  # Stores absolute mesh dirs.

        self.robot = self._build_robot_wrapper_from_model_file(  # Loads Pinocchio RobotWrapper from URDF or MJCF.
            model_path=self.model_path,  # Passes model file path.
            model_format=self.model_format,  # Passes detected file format.
            mesh_dirs=self.mesh_dirs,  # Passes mesh directories.
        )

        self.model = self.robot.model  # Stores Pinocchio model.

        self.data = self.model.createData()  # Creates Pinocchio data object.

        self.visual_model = self.robot.visual_model if load_visual_model else None  # Stores visual model.

        self.collision_model = self.robot.collision_model if load_collision_model else None  # Stores collision model.

        self.nq = int(self.model.nq)  # Stores configuration dimension.

        self.nv = int(self.model.nv)  # Stores velocity dimension.

        self.nx = self.nq + self.nv  # Stores state dimension.

        self.base_velocity_dofs = int(base_velocity_dofs)  # Stores number of unactuated base velocity DOFs.

        self.nu = self.nv - self.base_velocity_dofs  # Sets control dimension after removing unactuated base DOFs.

        if self.nu <= 0:  # Checks that at least one actuated DOF remains.
            raise ValueError("Computed control dimension nu must be positive.")  # Raises error if actuation setup is invalid.

        if ignore_gravity:  # Checks if gravity should be disabled.
            self.model.gravity.linear[:] = 0.0  # Sets Pinocchio gravity vector to zero.

        self.ignore_gravity = bool(ignore_gravity)  # Stores gravity flag.

        self.end_effector_name = self._resolve_end_effector_name(end_effector_name)  # Resolves end-effector name.

        self.end_effector_joint_id = self._get_joint_id_if_exists(self.end_effector_name)  # Gets joint ID if valid.

        self.end_effector_frame_id = self._get_frame_id_if_exists(self.end_effector_name)  # Gets frame ID if valid.

        self.limits = self._build_limits(  # Builds position, velocity, and torque limits.
            torque_limit=torque_limit,  # Passes torque limit.
            velocity_limit=velocity_limit,  # Passes velocity limit.
        )

        self.contact_points: dict[str, ContactPoint] = {}  # Stores named contact points such as FL, FR, RL, RR.

        self.contact_frame_names: list[str] = []  # Stores contact frame names in a fixed order.

        self.contact_frame_ids: list[int] = []  # Stores contact frame IDs in the same fixed order.

        self.number_of_contacts = 0  # Stores the number of registered contact points.

    def _detect_model_format(self, model_path: Path) -> str:  # Detects model format from file extension.
        suffix = model_path.suffix.lower()  # Reads lowercase file extension.

        if suffix == ".urdf":  # Checks for URDF.
            return "urdf"  # Returns URDF format.

        if suffix == ".xml":  # Checks for XML.
            return "mjcf"  # Treats XML as MuJoCo MJCF.

        raise ValueError(  # Raises unsupported format error.
            f"Unsupported robot model format '{suffix}'. Use .urdf or .xml."
        )

    def _build_robot_wrapper_from_model_file(  # Builds Pinocchio RobotWrapper from URDF or MJCF.
        self,  # Refers to current object.
        model_path: Path,  # Receives model path.
        model_format: str,  # Receives detected model format.
        mesh_dirs: Sequence[str],  # Receives mesh directories.
    ) -> RobotWrapper:  # Returns Pinocchio RobotWrapper.

        try:  # Tries to load model.
            if model_format == "urdf":  # Checks URDF case.
                return RobotWrapper.BuildFromURDF(  # Builds from URDF.
                    str(model_path),  # Passes URDF path.
                    list(mesh_dirs),  # Passes mesh directories.
                )

            if model_format == "mjcf":  # Checks MJCF case.
                if not hasattr(RobotWrapper, "BuildFromMJCF"):  # Checks Pinocchio version support.
                    raise RuntimeError(  # Raises clear version error.
                        "This Pinocchio installation does not provide "
                        "RobotWrapper.BuildFromMJCF. Install Pinocchio >= 3.2.0."
                    )

                return RobotWrapper.BuildFromMJCF(  # Builds from MuJoCo MJCF.
                    str(model_path),  # Passes MJCF path.
                )

        except Exception as exc:  # Catches loading errors.
            raise RuntimeError(  # Raises clearer error.
                f"Failed to load {model_format.upper()} robot model from: {model_path}"
            ) from exc  # Keeps original exception.

        raise ValueError(f"Unsupported model format: {model_format}")  # Raises fallback error.

    def as_vector(self, value: ArrayLike, expected_size: int, name: str) -> np.ndarray:  # Converts input to vector.
        arr = np.asarray(value, dtype=float).reshape(-1)  # Converts input to flat float array.

        if arr.shape[0] != expected_size:  # Checks expected vector size.
            raise ValueError(  # Raises size error.
                f"{name} must have size {expected_size}, "
                f"but got size {arr.shape[0]}."
            )

        if not np.all(np.isfinite(arr)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric validity error.

        return arr  # Returns validated vector.

    def is_casadi_type(self, value) -> bool:  # Checks whether value is a CasADi symbolic/numeric object.
        if ca is None:  # Checks whether CasADi is unavailable.
            return False  # Returns False because no CasADi types exist.

        return isinstance(value, (ca.SX, ca.MX, ca.DM))  # Returns True for CasADi SX, MX, or DM objects.

    def symbolic_vector(  # Creates a CasADi symbolic vector.
        self,  # Refers to current object.
        name: str,  # Receives symbolic variable name.
        size: int,  # Receives symbolic vector size.
        backend: Literal["SX", "MX"] = "SX",  # Selects CasADi symbolic backend.
    ):  # Returns a CasADi SX or MX symbolic vector.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        if size <= 0:  # Checks symbolic vector size.
            raise ValueError("size must be positive.")  # Raises invalid size error.

        if backend == "SX":  # Checks SX backend.
            return ca.SX.sym(name, size)  # Returns SX symbolic vector.

        if backend == "MX":  # Checks MX backend.
            return ca.MX.sym(name, size)  # Returns MX symbolic vector.

        raise ValueError("backend must be 'SX' or 'MX'.")  # Raises backend error.

    def split_state(self, x: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:  # Splits state into q and v.
        x = self.as_vector(x, self.nx, "x")  # Validates state vector.
        q = x[: self.nq]  # Extracts configuration.
        v = x[self.nq :]  # Extracts velocity.
        return q, v  # Returns q and v.

    def split_state_ca(self, x: CasadiLike):  # Splits symbolic state into q and v.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        if not self.is_casadi_type(x):  # Checks whether x is a CasADi object.
            raise TypeError("x must be a CasADi SX, MX, or DM object.")  # Raises symbolic type error.

        q = x[: self.nq]  # Extracts symbolic configuration.
        v = x[self.nq : self.nq + self.nv]  # Extracts symbolic velocity.
        return q, v  # Returns symbolic q and v.

    def make_state(self, q: ArrayLike, v: ArrayLike) -> np.ndarray:  # Builds state from q and v.
        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        return np.concatenate([q, v])  # Returns concatenated state.

    def make_state_ca(self, q: CasadiLike, v: CasadiLike):  # Builds symbolic state from q and v.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        if not self.is_casadi_type(q):  # Checks whether q is a CasADi object.
            raise TypeError("q must be a CasADi SX, MX, or DM object.")  # Raises symbolic type error.

        if not self.is_casadi_type(v):  # Checks whether v is a CasADi object.
            raise TypeError("v must be a CasADi SX, MX, or DM object.")  # Raises symbolic type error.

        return ca.vertcat(q, v)  # Returns symbolic concatenated state.

    def zero_configuration(self) -> np.ndarray:  # Creates zero configuration.
        return np.zeros(self.nq)  # Returns zero q.

    def zero_velocity(self) -> np.ndarray:  # Creates zero velocity.
        return np.zeros(self.nv)  # Returns zero v.

    def zero_state(self) -> np.ndarray:  # Creates zero state.
        return np.zeros(self.nx)  # Returns zero x.

    def zero_state_ca(self):  # Creates symbolic/numeric CasADi zero state.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        return ca.DM.zeros(self.nx)  # Returns CasADi zero state.

    def zero_control(self) -> np.ndarray:  # Creates zero control.
        return np.zeros(self.nu)  # Returns zero u.

    def zero_control_ca(self):  # Creates symbolic/numeric CasADi zero control.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        return ca.DM.zeros(self.nu)  # Returns CasADi zero control.

    def _resolve_end_effector_name(self, name: Optional[str]) -> str:  # Resolves end-effector name.
        if name is None:  # Checks if no name was supplied.
            return str(self.model.names[-1])  # Uses last Pinocchio joint name.

        if name in self.model.names:  # Checks if name is a joint name.
            return str(name)  # Returns joint name.

        for frame in self.model.frames:  # Iterates through Pinocchio frames.
            if frame.name == name:  # Checks if frame name matches.
                return str(name)  # Returns frame name.

        raise ValueError(  # Raises error if name was not found.
            f"End-effector name '{name}' was not found as a joint or frame."
        )

    def _get_joint_id_if_exists(self, name: str) -> Optional[int]:  # Gets joint ID if name exists.
        if name in self.model.names:  # Checks joint-name list.
            return int(self.robot.index(name))  # Returns joint ID.
        return None  # Returns None if not found.

    def _get_frame_id_if_exists(self, name: str) -> Optional[int]:  # Gets frame ID if name exists.
        try:  # Tries to query frame ID.
            frame_id = int(self.model.getFrameId(name))  # Gets frame ID.

            if frame_id < len(self.model.frames):  # Checks frame ID is in range.
                if self.model.frames[frame_id].name == name:  # Confirms actual frame name.
                    return frame_id  # Returns frame ID.

        except Exception:  # Catches errors from missing frame.
            return None  # Returns None for missing frame.

        return None  # Returns None if validation failed.

    def _scalar_or_vector_limit(self, value: float | ArrayLike, size: int, name: str) -> np.ndarray:  # Builds limit vector.
        arr = np.asarray(value, dtype=float).reshape(-1)  # Converts input to flat float array.

        if arr.shape[0] == 1:  # Checks scalar input.
            arr = np.full(size, float(arr[0]))  # Broadcasts scalar to vector.

        if arr.shape[0] != size:  # Checks vector size.
            raise ValueError(  # Raises size error.
                f"{name} must be scalar or size {size}, "
                f"but got size {arr.shape[0]}."
            )

        if not np.all(np.isfinite(arr)):  # Checks finite values.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric error.

        if np.any(arr <= 0.0):  # Checks positive values.
            raise ValueError(f"{name} must contain positive values.")  # Raises positivity error.

        return arr  # Returns limit vector.

    def _build_limits(  # Builds robot limits.
        self,  # Refers to current object.
        torque_limit: float | ArrayLike,  # Receives torque limit.
        velocity_limit: Optional[float | ArrayLike],  # Receives optional velocity limit.
    ) -> RobotLimits:  # Returns RobotLimits object.

        q_min = np.asarray(self.model.lowerPositionLimit, dtype=float).reshape(-1)  # Reads lower q limits.
        q_max = np.asarray(self.model.upperPositionLimit, dtype=float).reshape(-1)  # Reads upper q limits.

        if velocity_limit is None:  # Checks whether user supplied velocity limit.
            v_abs = np.asarray(self.model.velocityLimit, dtype=float).reshape(-1)  # Reads model velocity limits.

            if v_abs.shape[0] != self.nv:  # Checks velocity-limit size.
                v_abs = np.full(self.nv, 10.0)  # Uses fallback velocity limit.

            v_abs = np.where(np.isfinite(v_abs), v_abs, 10.0)  # Replaces invalid limits with fallback.
        else:  # Handles user-supplied velocity limit.
            v_abs = self._scalar_or_vector_limit(velocity_limit, self.nv, "velocity_limit")  # Builds velocity limit.

        u_abs = self._scalar_or_vector_limit(torque_limit, self.nu, "torque_limit")  # Builds torque limit.

        return RobotLimits(  # Returns RobotLimits object.
            q_min=q_min,  # Stores lower q limits.
            q_max=q_max,  # Stores upper q limits.
            v_min=-np.abs(v_abs),  # Stores lower velocity limits.
            v_max=np.abs(v_abs),  # Stores upper velocity limits.
            u_min=-np.abs(u_abs),  # Stores lower torque limits.
            u_max=np.abs(u_abs),  # Stores upper torque limits.
        )

    def get_limits(self) -> RobotLimits:  # Returns full limit object.
        return self.limits  # Returns limits.

    def position_limits(self) -> Tuple[np.ndarray, np.ndarray]:  # Returns position limits.
        return self.limits.q_min.copy(), self.limits.q_max.copy()  # Returns copies.

    def velocity_limits(self) -> Tuple[np.ndarray, np.ndarray]:  # Returns velocity limits.
        return self.limits.v_min.copy(), self.limits.v_max.copy()  # Returns copies.

    def torque_limits(self) -> Tuple[np.ndarray, np.ndarray]:  # Returns torque limits.
        return self.limits.u_min.copy(), self.limits.u_max.copy()  # Returns copies.

    def clip_configuration(self, q: ArrayLike) -> np.ndarray:  # Clips q to limits.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        return np.clip(q, self.limits.q_min, self.limits.q_max)  # Returns clipped q.

    def is_state_within_limits(self, x: ArrayLike) -> bool:  # Checks state limits.
        q, v = self.split_state(x)  # Splits state.

        return bool(  # Converts result to Python bool.
            np.all(q >= self.limits.q_min)  # Checks lower q limit.
            and np.all(q <= self.limits.q_max)  # Checks upper q limit.
            and np.all(v >= self.limits.v_min)  # Checks lower v limit.
            and np.all(v <= self.limits.v_max)  # Checks upper v limit.
        )

    def is_control_within_limits(self, u: ArrayLike) -> bool:  # Checks control limits.
        u = self.as_vector(u, self.nu, "u")  # Validates u.

        return bool(  # Converts result to Python bool.
            np.all(u >= self.limits.u_min)  # Checks lower torque/control limit.
            and np.all(u <= self.limits.u_max)  # Checks upper torque/control limit.
        )

    def state_limit_residual_ca(self, x):  # Builds symbolic state-limit residuals for inequality constraints.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        q, v = self.split_state_ca(x)  # Splits symbolic state.

        q_min = ca.DM(self.limits.q_min)  # Converts q lower limits to CasADi DM.
        q_max = ca.DM(self.limits.q_max)  # Converts q upper limits to CasADi DM.
        v_min = ca.DM(self.limits.v_min)  # Converts v lower limits to CasADi DM.
        v_max = ca.DM(self.limits.v_max)  # Converts v upper limits to CasADi DM.

        return ca.vertcat(q - q_min, q_max - q, v - v_min, v_max - v)  # Returns residuals >= 0 when valid.

    def control_limit_residual_ca(self, u):  # Builds symbolic control-limit residuals for inequality constraints.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        u_min = ca.DM(self.limits.u_min)  # Converts control lower limits to CasADi DM.
        u_max = ca.DM(self.limits.u_max)  # Converts control upper limits to CasADi DM.

        return ca.vertcat(u - u_min, u_max - u)  # Returns residuals >= 0 when valid.
    
    def joint_names(self) -> list[str]:  # Returns Pinocchio joint names.
        return list(self.model.names)  # Converts model names to list.

    def print_summary(self) -> None:  # Prints robot summary.
        print("Robot summary")  # Prints title.
        print("-------------")  # Prints separator.
        print(f"model_path = {self.model_path}")  # Prints general model path.
        print(f"model_format = {self.model_format}")  # Prints model format.
        print(f"mesh_dirs = {self.mesh_dirs}")  # Prints mesh dirs.
        print(f"nq = {self.nq}")  # Prints nq.
        print(f"nv = {self.nv}")  # Prints nv.
        print(f"nx = {self.nx}")  # Prints nx.
        print(f"nu = {self.nu}")  # Prints nu.
        print(f"end_effector_name = {self.end_effector_name}")  # Prints end-effector name.
        print(f"end_effector_joint_id = {self.end_effector_joint_id}")  # Prints joint ID.
        print(f"end_effector_frame_id = {self.end_effector_frame_id}")  # Prints frame ID.
        print("joint names:")  # Prints joint-list heading.

        for name in self.model.names:  # Iterates through Pinocchio joint names.
            print(f"  - {name}")  # Prints each joint name.



class RobotKinematics(RobotModelBase):  # Defines kinematics subclass.
    """
    Kinematics subclass.

    Kinematics means motion geometry: position, orientation, Jacobians.
    """

    def forward_kinematics(self, q: ArrayLike) -> pin.SE3:  # Computes end-effector pose.
        q = self.as_vector(q, self.nq, "q")  # Validates configuration.

        try:  # Tries Pinocchio forward kinematics.
            pin.forwardKinematics(self.model, self.data, q)  # Computes joint placements.
            pin.updateFramePlacements(self.model, self.data)  # Updates frame placements.
        except Exception as exc:  # Catches kinematics errors.
            raise RuntimeError("Forward kinematics failed.") from exc  # Raises clearer error.

        if self.end_effector_frame_id is not None:  # Checks valid frame ID.
            return self.data.oMf[self.end_effector_frame_id]  # Returns frame placement.

        if self.end_effector_joint_id is not None:  # Checks valid joint ID.
            return self.data.oMi[self.end_effector_joint_id]  # Returns joint placement.

        raise RuntimeError("No valid end-effector frame or joint ID found.")  # Raises missing EE error.

    def end_effector_position(self, q: ArrayLike) -> np.ndarray:  # Computes end-effector position.
        return np.asarray(self.forward_kinematics(q).translation, dtype=float)  # Returns translation.

    def end_effector_rotation(self, q: ArrayLike) -> np.ndarray:  # Computes end-effector rotation.
        return np.asarray(self.forward_kinematics(q).rotation, dtype=float)  # Returns rotation matrix.

    def end_effector_quaternion_xyzw(self, q: ArrayLike) -> np.ndarray:  # Computes end-effector quaternion.
        R = self.end_effector_rotation(q)  # Gets rotation matrix.
        quat = pin.Quaternion(R).coeffs()  # Converts rotation matrix to quaternion.
        return np.asarray(quat, dtype=float)  # Returns xyzw quaternion.

    def frame_jacobian(  # Computes end-effector frame Jacobian.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned Jacobian by default.
    ) -> np.ndarray:  # Returns frame Jacobian.

        if self.end_effector_frame_id is None:  # Checks frame ID availability.
            raise RuntimeError("Frame Jacobian requires a valid end-effector frame ID.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        try:  # Tries Jacobian computation.
            J = pin.computeFrameJacobian(  # Computes requested frame Jacobian directly.
                self.model,  # Passes Pinocchio model.
                self.data,  # Passes Pinocchio data.
                q,  # Passes robot configuration.
                self.end_effector_frame_id,  # Passes end-effector frame ID.
                reference_frame,  # Passes Jacobian reference frame.
            )
        except Exception as exc:  # Catches Jacobian errors.
            raise RuntimeError("Frame Jacobian computation failed.") from exc  # Raises clearer error.

        return np.asarray(J, dtype=float)  # Returns Jacobian as NumPy array.

    def frame_jacobian_time_variation(  # Computes end-effector frame Jacobian time variation.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned Jacobian by default.
    ) -> np.ndarray:  # Returns dJ/dt for the end-effector frame.

        if self.end_effector_frame_id is None:  # Checks frame ID availability.
            raise RuntimeError("Frame dJ/dt requires a valid end-effector frame ID.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.

        try:  # Tries Jacobian time-variation computation.
            dJ = pin.frameJacobianTimeVariation(  # Computes frame Jacobian time variation.
                self.model,  # Passes Pinocchio model.
                self.data,  # Passes Pinocchio data.
                q,  # Passes robot configuration.
                v,  # Passes robot velocity.
                self.end_effector_frame_id,  # Passes end-effector frame ID.
                reference_frame,  # Passes Jacobian reference frame.
            )
        except Exception as exc:  # Catches dJ/dt errors.
            raise RuntimeError("Frame Jacobian time-variation computation failed.") from exc  # Raises clearer error.

        return np.asarray(dJ, dtype=float)  # Returns dJ/dt as NumPy array.

    def ik_position_cost(  # Computes IK position cost.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        target_position: ArrayLike,  # Receives desired end-effector position.
        q_regularization_reference: Optional[ArrayLike] = None,  # Receives optional regularization reference.
        regularization_weight: float = 1e-4,  # Receives regularization weight.
    ) -> float:  # Returns scalar cost.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        target_position = self.as_vector(target_position, 3, "target_position")  # Validates target position.

        ee_pos = self.end_effector_position(q)  # Computes end-effector position.
        pos_error = ee_pos - target_position  # Computes position error.

        cost = float(pos_error @ pos_error)  # Computes squared position error cost.

        if q_regularization_reference is not None:  # Checks whether regularization is used.
            q_ref = self.as_vector(q_regularization_reference, self.nq, "q_regularization_reference")  # Validates q reference.
            dq = q - q_ref  # Computes deviation from reference.
            cost += float(regularization_weight * (dq @ dq))  # Adds regularization cost.

        return cost  # Returns scalar cost.

    def quadratic_position_cost_ca(  # Builds symbolic squared position-error cost.
        self,  # Refers to current robot object.
        current_position,  # Receives current position as CasADi SX, MX, or DM.
        target_position,  # Receives target position as CasADi SX, MX, DM, or numeric vector.
        regularization_vector=None,  # Receives optional symbolic deviation vector.
        regularization_weight: float = 1e-4,  # Receives regularization weight.
    ):  # Returns CasADi scalar expression.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        if not self.is_casadi_type(current_position):  # Checks current position type.
            raise TypeError("current_position must be a CasADi SX, MX, or DM object.")  # Raises type error.

        if self.is_casadi_type(target_position):  # Checks whether target is already CasADi.
            target = target_position  # Uses symbolic/numeric CasADi target directly.
        else:  # Handles numeric target vector.
            target = ca.DM(self.as_vector(target_position, 3, "target_position"))  # Converts numeric target to CasADi DM.

        error = current_position - target  # Computes symbolic position error.

        cost = ca.dot(error, error)  # Computes symbolic squared position error.

        if regularization_vector is not None:  # Checks whether regularization is used.
            if not self.is_casadi_type(regularization_vector):  # Checks regularization vector type.
                raise TypeError("regularization_vector must be a CasADi SX, MX, or DM object.")  # Raises type error.

            cost += regularization_weight * ca.dot(regularization_vector, regularization_vector)  # Adds symbolic regularization.

        return cost  # Returns symbolic scalar cost.

    def frame_pose(  # Computes the world pose of any frame.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        frame_name: str,  # Receives frame name.
    ) -> pin.SE3:  # Returns frame pose as Pinocchio SE3.

        frame_id = self._get_frame_id_if_exists(frame_name)  # Gets frame ID.

        if frame_id is None:  # Checks whether frame was not found.
            raise ValueError(f"Frame '{frame_name}' was not found.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        pin.framesForwardKinematics(self.model, self.data, q)  # Computes all frame placements directly.

        return self.data.oMf[frame_id]  # Returns requested frame pose.

    def frame_position(  # Computes the world position of any frame.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        frame_name: str,  # Receives frame name.
    ) -> np.ndarray:  # Returns 3D frame position.

        return np.asarray(  # Converts translation to NumPy.
            self.frame_pose(q, frame_name).translation,  # Gets frame translation.
            dtype=float,  # Uses float dtype.
        )

    def frame_velocity(  # Computes world-aligned spatial velocity of a frame.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        frame_name: str,  # Receives frame name.
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned velocity by default.
    ) -> np.ndarray:  # Returns 6D spatial velocity.

        frame_id = self._get_frame_id_if_exists(frame_name)  # Gets frame ID.

        if frame_id is None:  # Checks whether frame was not found.
            raise ValueError(f"Frame '{frame_name}' was not found.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.

        pin.forwardKinematics(self.model, self.data, q, v)  # Updates joint placements, as per latest motion.

        pin.updateFramePlacements(self.model, self.data)  # Updates frame placements, that depend on the joint placements.

        vel = pin.getFrameVelocity(  # Gets frame's spatial velocity.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            frame_id,  # Passes frame ID.
            reference_frame,  # Passes reference frame.
        )

        return np.asarray(vel.vector, dtype=float)  # Returns 6D velocity vector.

    def frame_jacobian_by_name(  # Computes Jacobian for any named frame.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        frame_name: str,  # Receives frame name.
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned Jacobian by default.
    ) -> np.ndarray:  # Returns 6 x nv frame Jacobian.

        frame_id = self._get_frame_id_if_exists(frame_name)  # Gets frame ID.

        if frame_id is None:  # Checks whether frame was not found.
            raise ValueError(f"Frame '{frame_name}' was not found.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        J = pin.computeFrameJacobian(  # Computes requested frame Jacobian directly.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes robot configuration.
            frame_id,  # Passes frame ID.
            reference_frame,  # Passes Jacobian reference frame.
        )

        return np.asarray(J, dtype=float)  # Returns Jacobian.

    def frame_velocity_derivatives(  # Computes partial derivatives of frame spatial velocity.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        frame_name: str,  # Receives frame name.
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned frame by default.
    ) -> tuple[np.ndarray, np.ndarray]:  # Returns partial derivatives of frame velocity.

        frame_id = self._get_frame_id_if_exists(frame_name)  # Gets frame ID.

        if frame_id is None:  # Checks whether frame was not found.
            raise ValueError(f"Frame '{frame_name}' was not found.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        a = np.zeros(self.nv)  # Creates zero acceleration for derivative computation.

        pin.computeForwardKinematicsDerivatives(  # Computes FK derivatives needed by velocity derivatives.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes robot configuration.
            v,  # Passes robot velocity.
            a,  # Passes zero acceleration.
        )

        dv_dq, dv_dv = pin.getFrameVelocityDerivatives(  # Gets frame velocity derivatives.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            frame_id,  # Passes frame ID.
            reference_frame,  # Passes reference frame.
        )

        return np.asarray(dv_dq, dtype=float), np.asarray(dv_dv, dtype=float)  # Returns derivative matrices.

    def center_of_mass_position(  # Computes robot center of mass position.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
    ) -> np.ndarray:  # Returns 3D COM position.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        com = pin.centerOfMass(  # Computes COM.
            self.model,  # Passes model.
            self.data,  # Passes data.
            q,  # Passes configuration.
        )

        return np.asarray(com, dtype=float)  # Returns COM position.

    def center_of_mass_velocity(  # Computes robot center of mass velocity.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
    ) -> np.ndarray:  # Returns 3D COM velocity.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.

        pin.centerOfMass(  # Computes COM position and velocity.
            self.model,  # Passes model.
            self.data,  # Passes data.
            q,  # Passes q.
            v,  # Passes v.
        )

        return np.asarray(self.data.vcom[0], dtype=float)  # Returns total COM velocity.

    def center_of_mass_jacobian(  # Computes robot center-of-mass Jacobian.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
    ) -> np.ndarray:  # Returns 3 x nv COM Jacobian.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        Jcom = pin.jacobianCenterOfMass(  # Computes COM Jacobian.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes robot configuration.
        )

        return np.asarray(Jcom, dtype=float)  # Returns COM Jacobian.


class RobotDynamics(RobotKinematics):  # Defines dynamics subclass.
    """
    Dynamics subclass.

    Dynamics means force/torque-based motion:
    mass matrix, acceleration, gravity, Coriolis/centrifugal effects.
    """

    def state_derivative(self, x: ArrayLike, u: ArrayLike) -> np.ndarray: # In a way, this computes the forward dynamics of the robot
        q, v = self.split_state(x)  # Splits state into q and v.

        u = self.as_vector(u, self.nu, "u")  # Validates control.

        tau = np.zeros(self.nv)  # Creates full generalized force vector.

        tau[self.base_velocity_dofs:] = u  # Inserts actuator torques after unactuated base DOFs.

        try:  # Tries forward dynamics.
            qdd = pin.aba(self.model, self.data, q, v, tau)  # Computes acceleration using ABA.
        except Exception as exc:  # Catches dynamics errors.
            raise RuntimeError("Forward dynamics with pin.aba failed.") from exc  # Raises clearer error.

        return np.concatenate([v, np.asarray(qdd, dtype=float)])  # Returns xdot.

    def mass_matrix(self, q: ArrayLike) -> np.ndarray:  # Computes mass matrix.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        try:  # Tries CRBA.
            M = pin.crba(self.model, self.data, q)  # Computes mass matrix.
            M = np.asarray(M, dtype=float)  # Converts to NumPy.
            M = 0.5 * (M + M.T)  # Symmetrizes mass matrix.
        except Exception as exc:  # Catches mass-matrix errors.
            raise RuntimeError("Mass matrix computation with pin.crba failed.") from exc  # Raises clearer error.

        return M  # Returns mass matrix.

    def minverse(self, q: ArrayLike) -> np.ndarray:  # Computes inverse joint-space inertia matrix.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        try:  # Tries Minv computation.
            Minv = pin.computeMinverse(self.model, self.data, q)  # Computes inverse mass matrix.
        except Exception as exc:  # Catches Minv errors.
            raise RuntimeError("Inverse mass matrix computation failed.") from exc  # Raises clearer error.

        return np.asarray(Minv, dtype=float)  # Returns inverse mass matrix.

    def nonlinear_effects(self, q: ArrayLike, v: ArrayLike) -> np.ndarray:  # Computes nonlinear effects.
        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.

        try:  # Tries nonlinear effects computation.
            nle = pin.nonLinearEffects(self.model, self.data, q, v)  # Computes Coriolis, centrifugal, gravity.
        except Exception as exc:  # Catches nonlinear-effects errors.
            raise RuntimeError("Nonlinear effects computation failed.") from exc  # Raises clearer error.

        return np.asarray(nle, dtype=float)  # Returns nonlinear effects.

    def gravity_torque(self, q: ArrayLike) -> np.ndarray:  # Computes gravity torque.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        try:  # Tries gravity torque computation.
            g = pin.computeGeneralizedGravity(self.model, self.data, q)  # Computes generalized gravity.
        except Exception as exc:  # Catches gravity errors.
            raise RuntimeError("Gravity torque computation failed.") from exc  # Raises clearer error.

        return np.asarray(g, dtype=float)  # Returns gravity vector.

    def inverse_dynamics(self, q: ArrayLike, v: ArrayLike, qdd: ArrayLike) -> np.ndarray:  # Computes inverse dynamics.
        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        qdd = self.as_vector(qdd, self.nv, "qdd")  # Validates qdd.

        try:  # Tries RNEA.
            tau = pin.rnea(self.model, self.data, q, v, qdd)  # Computes required generalized torque.
        except Exception as exc:  # Catches inverse-dynamics errors.
            raise RuntimeError("Inverse dynamics with pin.rnea failed.") from exc  # Raises clearer error.

        return np.asarray(tau, dtype=float)  # Returns generalized torque.

    def rnea_derivatives(  # Computes analytical derivatives of inverse dynamics.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        qdd: ArrayLike,  # Receives robot acceleration.
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # Returns dtau_dq, dtau_dv, dtau_da.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        qdd = self.as_vector(qdd, self.nv, "qdd")  # Validates qdd.

        try:  # Tries RNEA derivative computation.
            dtau_dq, dtau_dv, dtau_da = pin.computeRNEADerivatives(  # Computes analytical RNEA derivatives.
                self.model,  # Passes Pinocchio model.
                self.data,  # Passes Pinocchio data.
                q,  # Passes robot configuration.
                v,  # Passes robot velocity.
                qdd,  # Passes robot acceleration.
            )
        except Exception as exc:  # Catches RNEA derivative errors.
            raise RuntimeError("RNEA derivative computation failed.") from exc  # Raises clearer error.

        return (  # Returns derivative matrices.
            np.asarray(dtau_dq, dtype=float),  # Returns derivative with respect to q.
            np.asarray(dtau_dv, dtype=float),  # Returns derivative with respect to v.
            np.asarray(dtau_da, dtype=float),  # Returns derivative with respect to qdd.
        )

    def centroidal_momentum(  # Computes centroidal momentum.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
    ) -> np.ndarray:  # Returns 6D centroidal momentum.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.

        h = pin.computeCentroidalMomentum(  # Computes centroidal momentum.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes configuration.
            v,  # Passes velocity.
        )

        return np.asarray(h.vector, dtype=float)  # Returns [angular, linear] centroidal momentum.

    def centroidal_momentum_matrix(self, q: ArrayLike) -> np.ndarray:  # Computes centroidal momentum matrix.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        Ag = pin.computeCentroidalMap(  # Computes centroidal momentum matrix.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes configuration.
        )

        return np.asarray(Ag, dtype=float)  # Returns centroidal momentum matrix.

    def centroidal_momentum_time_variation(  # Computes centroidal momentum and its time variation.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        qdd: ArrayLike,  # Receives robot acceleration.
    ) -> tuple[np.ndarray, np.ndarray]:  # Returns centroidal momentum and centroidal momentum rate.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        qdd = self.as_vector(qdd, self.nv, "qdd")  # Validates qdd.

        hdot = pin.computeCentroidalMomentumTimeVariation(  # Computes centroidal momentum time variation.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes robot configuration.
            v,  # Passes robot velocity.
            qdd,  # Passes robot acceleration.
        )

        return np.asarray(self.data.hg.vector, dtype=float), np.asarray(hdot.vector, dtype=float)  # Returns h and hdot.

    def set_actuation_model(  # Updates control dimension based on unactuated base DOFs.
        self,  # Refers to current robot object.
        base_velocity_dofs: int = 0,  # Receives number of unactuated base velocity DOFs.
        torque_limit: float | ArrayLike = 100.0,  # Receives new torque limit for actuated DOFs.
        velocity_limit: Optional[float | ArrayLike] = None,  # Receives optional velocity limit.
    ) -> None:  # Returns nothing.

        self.base_velocity_dofs = int(base_velocity_dofs)  # Stores unactuated base velocity DOFs.

        if self.base_velocity_dofs < 0:  # Checks that base DOF count is nonnegative.
            raise ValueError("base_velocity_dofs must be nonnegative.")  # Raises invalid base DOF error.

        if self.base_velocity_dofs >= self.nv:  # Checks that some actuated DOFs remain.
            raise ValueError("base_velocity_dofs must be smaller than nv.")  # Raises invalid actuation split error.

        self.nu = self.nv - self.base_velocity_dofs  # Computes actuated control dimension.

        self.limits = self._build_limits(  # Rebuilds limits using new control dimension.
            torque_limit=torque_limit,  # Passes torque limit for actuated joints.
            velocity_limit=velocity_limit,  # Passes velocity limit.
        )

    def actuation_selection_matrix(self) -> np.ndarray:  # Builds matrix mapping motor torques into generalized forces.
        S = np.zeros((self.nv, self.nu))  # Creates zero matrix with one row per generalized velocity and one column per actuator.

        S[self.base_velocity_dofs:, :] = np.eye(self.nu)  # Maps actuators to all DOFs after the unactuated base DOFs.

        return S  # Returns actuation selection matrix.

    def actuation_selection_matrix_ca(self):  # Builds CasADi matrix mapping motor torques into generalized forces.
        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        S = ca.DM.zeros(self.nv, self.nu)  # Creates CasADi zero matrix.

        S[self.base_velocity_dofs:, :] = ca.DM.eye(self.nu)  # Maps actuators after unactuated base DOFs.

        return S  # Returns CasADi actuation matrix.

    def finite_difference_acceleration(  # Estimates acceleration trajectory from velocity trajectory.
        self,  # Refers to current robot object.
        v_traj: Sequence[ArrayLike],  # Receives velocity trajectory.
        dt: float,  # Receives timestep.
    ) -> np.ndarray:  # Returns acceleration trajectory.

        v_arr = np.asarray(v_traj, dtype=float)  # Converts velocity trajectory to NumPy array.

        if v_arr.ndim != 2 or v_arr.shape[1] != self.nv:  # Checks expected shape.
            raise ValueError(f"v_traj must have shape (N, {self.nv}).")  # Raises shape error.

        if dt <= 0.0:  # Checks timestep validity.
            raise ValueError("dt must be positive.")  # Raises invalid timestep error.

        qdd = np.zeros_like(v_arr)  # Allocates acceleration array.

        if v_arr.shape[0] == 1:  # Handles single-sample trajectory.
            return qdd  # Returns zero acceleration.

        qdd[0] = (v_arr[1] - v_arr[0]) / dt  # Uses forward difference at first point.

        qdd[-1] = (v_arr[-1] - v_arr[-2]) / dt  # Uses backward difference at last point.

        if v_arr.shape[0] > 2:  # Checks whether interior points exist.
            qdd[1:-1] = (v_arr[2:] - v_arr[:-2]) / (2.0 * dt)  # Uses central difference for interior points.

        return qdd  # Returns acceleration trajectory.


class RobotModelPinocchio(RobotDynamics):  # Defines general full Pinocchio robot class.
    """
    General full Pinocchio model.

    This class exposes robot-agnostic model loading, kinematics,
    dynamics, limits, contact helpers, and centroidal quantities.
    """

    pass  # Keeps final class behavior inherited from parent classes.


@dataclass  # Converts this class into a dataclass.
class FootstepReference(HelperClass):  # Stores desired footstep reference data.
    def foot_position(  # Returns foothold position for one foot at one node.
        self,  # Refers to current FootstepReference object.
        foot_name: str,  # Receives foot name.
        k: int,  # Receives node index.
    ) -> np.ndarray:  # Returns foothold position.

        """
        Returns foothold position for one foot at one node.

        Parameters
        ----------
        foot_name : str
            Foot name.

        k : int
            Horizon node index.

        Returns
        -------
        np.ndarray
            Foot position [x, y, z].
        """

        if foot_name not in self.foot_positions:  # Checks foot existence.
            raise KeyError(  # Raises missing-foot error.
                f"Unknown foot '{foot_name}'."
            )

        trajectory = self.foot_positions[foot_name]  # Retrieves foot trajectory.

        if not (0 <= k < len(trajectory)):  # Checks node bounds.
            raise IndexError(  # Raises invalid-node error.
                f"Node index {k} is out of range."
            )

        return np.asarray(  # Returns foothold position.
            trajectory[k],
            dtype=float,
        )


    def all_foot_positions(  # Returns foothold positions for all feet at one node.
        self,  # Refers to current FootstepReference object.
        k: int,  # Receives node index.
    ) -> dict[str, np.ndarray]:  # Returns foot-position dictionary.

        """
        Returns foothold dictionary for one node.

        Parameters
        ----------
        k : int
            Horizon node index.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping:
                foot_name -> foot position.
        """

        return {  # Builds foothold dictionary.
            foot_name: np.asarray(  # Converts foothold position.
                trajectory[k],
                dtype=float,
            )
            for foot_name, trajectory  # Iterates through feet.
            in self.foot_positions.items()
        }


@dataclass  # Converts this class into a dataclass.
class SwingFootReference(HelperClass):  # Stores swing-foot reference data.
    foot_positions: dict[str, np.ndarray]  # Stores desired swing-foot trajectories for each foot.


@dataclass  # Converts this class into a dataclass.
class ContactPoint(HelperClass):  # Stores one contact point definition.
    name: str  # Stores the contact name, such as "FL_foot".
    frame_name: str  # Stores the Pinocchio frame name used for the contact.
    frame_id: int  # Stores the Pinocchio frame ID.


class QuadrupedKinematics(RobotModelPinocchio):  # Defines quadruped kinematics subclass.

    def foot_position(  # Computes position of one registered foot frame.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives registered foot/contact frame name.
    ) -> np.ndarray:  # Returns 3D foot position.

        if foot_name not in self.contact_points:  # Checks whether foot was registered.
            raise ValueError(f"Foot/contact frame '{foot_name}' is not registered.")  # Raises error.

        return self.frame_position(q, foot_name)  # Returns foot frame position.

    def foot_linear_velocity(  # Computes linear velocity of one registered foot.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        foot_name: str,  # Receives registered foot/contact frame name.
    ) -> np.ndarray:  # Returns 3D linear velocity.

        spatial_velocity = self.frame_velocity(q, v, foot_name)  # Computes 6D spatial velocity.

        return spatial_velocity[:3]  # Returns linear part.

    def foot_linear_jacobian(  # Computes linear Jacobian of one registered foot.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives registered foot/contact frame name.
    ) -> np.ndarray:  # Returns 3 x nv linear Jacobian.

        J6 = self.frame_jacobian_by_name(q, foot_name)  # Computes 6 x nv frame Jacobian.

        return J6[:3, :]  # Returns linear velocity rows.

    def foot_linear_jacobian_time_variation(  # Computes linear Jacobian time variation of one registered foot.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        foot_name: str,  # Receives registered foot/contact frame name.
        reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned Jacobian by default.
    ) -> np.ndarray:  # Returns 3 x nv linear dJ/dt.

        if foot_name not in self.contact_points:  # Checks whether foot was registered.
            raise ValueError(f"Foot/contact frame '{foot_name}' is not registered.")  # Raises error.

        frame_id = self.contact_points[foot_name].frame_id  # Gets registered foot frame ID.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.

        dJ6 = pin.frameJacobianTimeVariation(  # Computes 6 x nv frame Jacobian time variation.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes robot configuration.
            v,  # Passes robot velocity.
            frame_id,  # Passes foot frame ID.
            reference_frame,  # Passes reference frame.
        )

        return np.asarray(dJ6, dtype=float)[:3, :]  # Returns linear rows of dJ/dt.

    def all_foot_positions(  # Computes positions of all registered feet.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
    ) -> dict[str, np.ndarray]:  # Returns dictionary foot_name -> position.

        return {  # Builds dictionary.
            foot_name: self.foot_position(q, foot_name)  # Computes each foot position.
            for foot_name in self.contact_frame_names  # Iterates registered feet in fixed order.
        }
    
    def base_position(  # Returns floating-base world position.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives configuration vector.
    ) -> np.ndarray:  # Returns base position.

        """
        Returns floating-base world position.

        Assumes Pinocchio floating-base convention:

            q[0:3]
                =
            base translation.
        """

        q = self.as_vector(  # Validates configuration.
            q,
            self.nq,
            "q",
        )

        return np.asarray(  # Returns base position.
            q[0:3],
            dtype=float,
        )
    
    def base_orientation_matrix(  # Returns floating-base rotation matrix.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives configuration vector.
    ) -> np.ndarray:  # Returns rotation matrix.

        """
        Returns floating-base rotation matrix.

        Assumes Pinocchio quaternion convention:

            q[3:7]
                =
            [qx, qy, qz, qw]
        """

        q = self.as_vector(  # Validates configuration.
            q,
            self.nq,
            "q",
        )

        quaternion = pin.Quaternion(  # Constructs Pinocchio quaternion.
            float(q[6]),  # Uses qw.
            float(q[3]),  # Uses qx.
            float(q[4]),  # Uses qy.
            float(q[5]),  # Uses qz.
        )

        return np.asarray(  # Returns rotation matrix.
            quaternion.toRotationMatrix(),
            dtype=float,
        )
    
    def base_orientation_rpy(  # Returns floating-base roll-pitch-yaw angles.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives configuration vector.
    ) -> np.ndarray:  # Returns roll-pitch-yaw vector.

        """
        Returns floating-base roll-pitch-yaw angles.

        Uses Pinocchio rotation conversion utilities.
        """

        R = self.base_orientation_matrix(  # Computes base rotation matrix.
            q,
        )

        return np.asarray(  # Converts rotation matrix to RPY.
            pin.rpy.matrixToRpy(R),
            dtype=float,
        )
    
    def base_linear_velocity(  # Returns floating-base linear velocity.
        self,  # Refers to current robot object.
        v: ArrayLike,  # Receives generalized velocity.
    ) -> np.ndarray:  # Returns base linear velocity.

        """
        Returns floating-base linear velocity.

        Assumes floating-base velocity ordering:

            [vx vy vz wx wy wz ...]
        """

        v = self.as_vector(  # Validates velocity.
            v,
            self.nv,
            "v",
        )

        return np.asarray(  # Returns linear velocity.
            v[0:3],
            dtype=float,
        )
    
    def base_angular_velocity(  # Returns floating-base angular velocity.
        self,  # Refers to current robot object.
        v: ArrayLike,  # Receives generalized velocity.
    ) -> np.ndarray:  # Returns angular velocity.

        """
        Returns floating-base angular velocity.

        Assumes floating-base velocity ordering:

            [vx vy vz wx wy wz ...]
        """

        v = self.as_vector(  # Validates velocity.
            v,
            self.nv,
            "v",
        )

        return np.asarray(  # Returns angular velocity.
            v[3:6],
            dtype=float,
        )

class ContactSchedule(QuadrupedKinematics):  # Defines contact timing for quadruped locomotion.
    """
    Fixed trot contact schedule.

    Phase 0:
        FR + RL stance
        FL + RR swing

    Phase 1:
        FL + RR stance
        FR + RL swing
    """

    def __init__(  # Defines the contact-schedule constructor.
        self,  # Refers to current object.
        foot_names: Sequence[str],  # Receives quadruped contact frame names.
        nodes_per_phase: int,  # Receives number of nodes per gait phase.
    ) -> None:  # Indicates this constructor returns nothing.

        self.foot_names = list(foot_names)  # Stores contact frame names as a list.

        self.nodes_per_phase = int(nodes_per_phase)  # Stores nodes per phase.

        if self.nodes_per_phase <= 0:  # Checks for invalid phase duration.
            raise ValueError(  # Raises exception if invalid.
                "nodes_per_phase must be positive."
            )

        required_feet = {  # Defines required contact frame names for the fixed trot.
            "FR_calf",
            "FL_calf",
            "RR_calf",
            "RL_calf",
        }

        if set(self.foot_names) != required_feet:  # Verifies expected contact frames.
            raise ValueError(  # Raises exception if frames do not match.
                "Fixed trot schedule expects "
                "FR_calf, FL_calf, RR_calf, RL_calf."
            )

    def phase_id(  # Defines function to compute current gait phase.
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> int:  # Returns phase index.

        if k < 0:  # Checks for invalid node index.
            raise ValueError(  # Raises exception if invalid.
                "k must be nonnegative."
            )

        return (  # Returns current gait phase.
            k // self.nodes_per_phase  # Computes current phase block.
        ) % 2  # Alternates between phase 0 and phase 1.

    def get_stance_feet(  # Defines function to get stance feet.
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> list[str]:  # Returns stance foot names.

        phase = self.phase_id(k)  # Computes current gait phase.

        if phase == 0:  # Checks whether phase 0 is active.
            return [  # Returns stance feet for phase 0.
                "FR_calf",
                "RL_calf",
            ]

        return [  # Returns stance feet for phase 1.
            "FL_calf",
            "RR_calf",
        ]

    def get_swing_feet(  # Defines function to get swing feet.
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> list[str]:  # Returns swing foot names.

        phase = self.phase_id(k)  # Computes current gait phase.

        if phase == 0:  # Checks whether phase 0 is active.
            return [  # Returns swing feet for phase 0.
                "FL_calf",
                "RR_calf",
            ]

        return [  # Returns swing feet for phase 1.
            "FR_calf",
            "RL_calf",
        ]

    def is_in_contact(  # Defines contact-status checker.
        self,  # Refers to current object.
        foot_name: str,  # Receives foot frame name.
        k: int,  # Receives OCP node index.
    ) -> bool:  # Returns contact status.

        return (  # Returns True if foot is in stance.
            foot_name
            in self.get_stance_feet(k)
        )

    def number_of_stance_feet(  # Defines stance-foot counter.
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> int:  # Returns stance foot count.

        return len(  # Returns count of stance feet.
            self.get_stance_feet(k)
        )

    def number_of_swing_feet(  # Defines swing-foot counter.
        self,  # Refers to current object.
        k: int,  # Receives OCP node index.
    ) -> int:  # Returns swing foot count.

        return len(  # Returns count of swing feet.
            self.get_swing_feet(k)
        )

    def print_schedule(  # Defines schedule printer.
        self,  # Refers to current object.
        start_node: int,  # Receives starting node.
        end_node: int,  # Receives ending node.
    ) -> None:  # Indicates this method returns nothing.

        for k in range(  # Iterates through requested node range.
            start_node,
            end_node + 1,
        ):

            print(  # Prints schedule information.
                f"k={k} "
                f"phase={self.phase_id(k)} "
                f"stance={self.get_stance_feet(k)} "
                f"swing={self.get_swing_feet(k)}"
            )

    def register_contact_frames(  # Registers foot frames for contact constraints.
        self,  # Refers to current robot object.
        contact_frame_names: Sequence[str],  # Receives names of foot/contact frames.
    ) -> None:  # Returns nothing.

        self.contact_points = {}  # Clears old contact point dictionary.
        self.contact_frame_names = []  # Clears old contact frame-name list.
        self.contact_frame_ids = []  # Clears old contact frame-ID list.

        for frame_name in contact_frame_names:  # Iterates through requested contact frames.
            frame_id = self._get_frame_id_if_exists(frame_name)  # Gets Pinocchio frame ID.

            if frame_id is None:  # Checks whether frame was not found.
                raise ValueError(f"Contact frame '{frame_name}' was not found in the model.")  # Raises error.

            contact = ContactPoint(  # Creates contact-point object.
                name=str(frame_name),  # Stores contact name.
                frame_name=str(frame_name),  # Stores frame name.
                frame_id=int(frame_id),  # Stores frame ID.
            )

            self.contact_points[str(frame_name)] = contact  # Stores contact point by name.
            self.contact_frame_names.append(str(frame_name))  # Stores contact frame name in order.
            self.contact_frame_ids.append(int(frame_id))  # Stores contact frame ID in order.

        self.number_of_contacts = len(self.contact_frame_ids)  # Stores number of contact frames.

    def check_foot_contact_kinematics(  # Defines a numeric checker for foot contact kinematics.
        self,  # Refers to the current robot object.
        q_traj: Sequence[ArrayLike],  # Receives the full configuration trajectory.
        v_traj: Sequence[ArrayLike],  # Receives the full velocity trajectory.
        contact_schedule: ContactSchedule,  # Receives object that tells whether each foot is in contact.
        ground_height: float = 0.0,  # Sets the flat-ground height, usually z = 0.
        swing_clearance: float = 0.03,  # Sets the minimum allowed swing-foot height above ground.
    ) -> dict[str, float]:  # Returns validation metrics as a dictionary.

        q_arr = np.asarray(q_traj, dtype=float)  # Converts q trajectory to a NumPy array.

        v_arr = np.asarray(v_traj, dtype=float)  # Converts v trajectory to a NumPy array.

        if q_arr.ndim != 2 or q_arr.shape[1] != self.nq:  # Checks that q trajectory has shape (N, nq).
            raise ValueError(f"q_traj must have shape (N, {self.nq}).")  # Raises error for invalid q trajectory shape.

        if v_arr.ndim != 2 or v_arr.shape[1] != self.nv:  # Checks that v trajectory has shape (N, nv).
            raise ValueError(f"v_traj must have shape (N, {self.nv}).")  # Raises error for invalid v trajectory shape.

        max_stance_height_error = 0.0  # Initializes largest stance-foot height error.

        max_stance_velocity_norm = 0.0  # Initializes largest stance-foot velocity norm.

        max_swing_clearance_violation = 0.0  # Initializes largest swing-foot clearance violation.

        for k in range(q_arr.shape[0]):  # Loops over every time index in the trajectory.

            for foot_name in self.contact_frame_names:  # Loops over all registered foot/contact frames.

                p = self.foot_position(q_arr[k], foot_name)  # Computes the foot position at time index k.

                v_foot = self.foot_linear_velocity(q_arr[k], v_arr[k], foot_name)  # Computes the foot linear velocity at time index k.

                in_contact = contact_schedule.is_in_contact(foot_name, k)  # Checks whether this foot should be in stance at index k.

                if in_contact:  # Handles stance-foot constraints.

                    height_error = abs(float(p[2] - ground_height))  # Computes absolute stance-foot height error from ground.

                    velocity_norm = float(np.linalg.norm(v_foot))  # Computes stance-foot linear velocity magnitude.

                    max_stance_height_error = max(  # Updates maximum stance height error.
                        max_stance_height_error,  # Keeps previous maximum.
                        height_error,  # Compares with current height error.
                    )

                    max_stance_velocity_norm = max(  # Updates maximum stance velocity norm.
                        max_stance_velocity_norm,  # Keeps previous maximum.
                        velocity_norm,  # Compares with current velocity norm.
                    )

                else:  # Handles swing-foot constraints.

                    clearance_violation = max(  # Computes how much swing foot violates clearance.
                        0.0,  # Uses zero if there is no violation.
                        swing_clearance - float(p[2] - ground_height),  # Positive if foot is below required clearance.
                    )

                    max_swing_clearance_violation = max(  # Updates maximum swing clearance violation.
                        max_swing_clearance_violation,  # Keeps previous maximum.
                        clearance_violation,  # Compares with current clearance violation.
                    )

        return {  # Returns all validation metrics.
            "max_stance_height_error": float(max_stance_height_error),  # Returns maximum stance-foot height error.
            "max_stance_velocity_norm": float(max_stance_velocity_norm),  # Returns maximum stance-foot velocity norm.
            "max_swing_clearance_violation": float(max_swing_clearance_violation),  # Returns maximum swing-foot clearance violation.
        }

class QuadrupedDynamics(RobotModelPinocchio, ContactSchedule):  # Defines quadruped dynamics class.
    def contact_generalized_force(  # Maps contact forces into generalized coordinates.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        contact_forces: dict[str, ArrayLike],  # Receives foot_name -> 3D force.
    ) -> np.ndarray:  # Returns generalized force Jc^T lambda.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        tau_contact = np.zeros(self.nv)  # Initializes generalized contact force.

        for foot_name, force in contact_forces.items():  # Iterates over contact forces.
            force = self.as_vector(force, 3, f"lambda_{foot_name}")  # Validates 3D contact force.

            J = self.foot_linear_jacobian(q, foot_name)  # Computes 3 x nv foot Jacobian.

            tau_contact += J.T @ force  # Adds J^T lambda contribution.

        return tau_contact  # Returns generalized contact force.

    def contact_generalized_force_ca(  # Builds symbolic generalized contact force from provided contact Jacobians and forces.
        self,  # Refers to current robot object.
        contact_jacobians: dict[str, object],  # Receives foot_name -> symbolic/numeric 3 x nv Jacobian.
        contact_forces: dict[str, object],  # Receives foot_name -> symbolic/numeric 3D contact force.
    ):  # Returns symbolic generalized contact force.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        tau_contact = ca.DM.zeros(self.nv)  # Initializes symbolic generalized contact force.

        for foot_name, J in contact_jacobians.items():  # Iterates over supplied contact Jacobians.
            if foot_name not in contact_forces:  # Checks matching contact force.
                raise ValueError(f"Missing contact force for foot '{foot_name}'.")  # Raises missing force error.

            lam = contact_forces[foot_name]  # Reads symbolic/numeric contact force.

            tau_contact += J.T @ lam  # Adds symbolic J^T lambda contribution.

        return tau_contact  # Returns symbolic generalized contact force.

    def compute_inverse_dynamics_torques_from_contacts(  # Computes required joint torques given motion and contact forces.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        qdd: ArrayLike,  # Receives robot acceleration.
        contact_forces: dict[str, ArrayLike],  # Receives foot_name -> contact force mapping.
    ) -> np.ndarray:  # Returns actuated joint torques.

        q = self.as_vector(q, self.nq, "q")  # Validates and converts q to a NumPy vector.
        v = self.as_vector(v, self.nv, "v")  # Validates and converts v to a NumPy vector.
        qdd = self.as_vector(qdd, self.nv, "qdd")  # Validates and converts qdd to a NumPy vector.

        tau_id = self.inverse_dynamics(q, v, qdd)  # Computes full inverse dynamics torque M(q)qdd + h(q,v).

        tau_contact = self.contact_generalized_force(q, contact_forces)  # Computes Jc(q)^T lambda.

        tau_required_generalized = tau_id - tau_contact  # Removes contact contribution from required generalized force.

        base_dofs = self.base_velocity_dofs  # Gets number of unactuated floating-base DOFs.

        tau_actuated = tau_required_generalized[base_dofs:]  # Keeps only actuated joint torques.

        return np.asarray(tau_actuated, dtype=float)  # Returns actuated torque vector.

    def inverse_dynamics_contact_residual(  # Computes inverse-dynamics consistency residual.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        v: ArrayLike,  # Receives robot velocity.
        qdd: ArrayLike,  # Receives robot acceleration.
        u: ArrayLike,  # Receives actuator torques.
        contact_forces: dict[str, ArrayLike],  # Receives foot_name -> contact force mapping.
    ) -> np.ndarray:  # Returns residual vector.

        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        qdd = self.as_vector(qdd, self.nv, "qdd")  # Validates qdd.
        u = self.as_vector(u, self.nu, "u")  # Validates actuator torque vector.

        tau_id = self.inverse_dynamics(q, v, qdd)  # Computes M(q)qdd + h(q,v).

        S = self.actuation_selection_matrix()  # Builds actuation selection matrix.

        tau_motor = S @ u  # Maps actuator torques into generalized coordinates.

        tau_contact = self.contact_generalized_force(q, contact_forces)  # Computes Jc(q)^T lambda.

        residual = tau_id - tau_motor - tau_contact  # Computes dynamics residual.

        return np.asarray(residual, dtype=float)  # Returns residual vector.

    def inverse_dynamics_contact_residual_ca(  # Builds symbolic inverse-dynamics contact residual.
        self,  # Refers to current robot object.
        tau_id,  # Receives symbolic/numeric inverse-dynamics generalized torque.
        u,  # Receives symbolic/numeric actuator torque vector.
        contact_jacobians: dict[str, object],  # Receives foot_name -> 3 x nv symbolic/numeric Jacobian.
        contact_forces: dict[str, object],  # Receives foot_name -> 3D symbolic/numeric contact force.
    ):  # Returns symbolic residual tau_id - S u - Jc^T lambda.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        S = self.actuation_selection_matrix_ca()  # Builds symbolic/numeric actuation matrix.

        tau_motor = S @ u  # Maps actuator torques into generalized coordinates.

        tau_contact = self.contact_generalized_force_ca(contact_jacobians, contact_forces)  # Builds symbolic contact torque.

        residual = tau_id - tau_motor - tau_contact  # Builds symbolic residual.

        return residual  # Returns symbolic residual.
    
    def compute_torque_trajectory_from_contacts(  # Computes torque trajectory from motion and contact-force trajectories.
        self,  # Refers to current robot object.
        q_traj: Sequence[ArrayLike],  # Receives configuration trajectory.
        v_traj: Sequence[ArrayLike],  # Receives velocity trajectory.
        contact_force_traj: Sequence[dict[str, ArrayLike]],  # Receives contact-force trajectory.
        dt: float,  # Receives timestep.
    ) -> np.ndarray:  # Returns torque trajectory.

        q_arr = np.asarray(q_traj, dtype=float)  # Converts q trajectory to NumPy array.
        v_arr = np.asarray(v_traj, dtype=float)  # Converts v trajectory to NumPy array.

        if q_arr.ndim != 2 or q_arr.shape[1] != self.nq:  # Checks q trajectory shape.
            raise ValueError(f"q_traj must have shape (N, {self.nq}).")  # Raises shape error.

        if v_arr.ndim != 2 or v_arr.shape[1] != self.nv:  # Checks v trajectory shape.
            raise ValueError(f"v_traj must have shape (N, {self.nv}).")  # Raises shape error.

        if len(contact_force_traj) != q_arr.shape[0]:  # Checks trajectory lengths match.
            raise ValueError("contact_force_traj must have the same length as q_traj.")  # Raises mismatch error.

        qdd_arr = self.finite_difference_acceleration(v_arr, dt)  # Estimates acceleration trajectory.

        tau_list = []  # Creates list for torque vectors.

        for k in range(q_arr.shape[0]):  # Loops over all trajectory nodes.
            tau_k = self.compute_inverse_dynamics_torques_from_contacts(  # Computes torque at node k.
                q=q_arr[k],  # Uses configuration at node k.
                v=v_arr[k],  # Uses velocity at node k.
                qdd=qdd_arr[k],  # Uses estimated acceleration at node k.
                contact_forces=contact_force_traj[k],  # Uses contact forces at node k.
            )

            tau_list.append(tau_k)  # Stores torque vector.

        return np.asarray(tau_list, dtype=float)  # Returns torque trajectory.

    def validate_inverse_dynamics_trajectory(  # Computes inverse-dynamics residual statistics.
        self,  # Refers to current robot object.
        q_traj: Sequence[ArrayLike],  # Receives configuration trajectory.
        v_traj: Sequence[ArrayLike],  # Receives velocity trajectory.
        u_traj: Sequence[ArrayLike],  # Receives actuator torque trajectory.
        contact_force_traj: Sequence[dict[str, ArrayLike]],  # Receives contact-force trajectory.
        dt: float,  # Receives timestep.
    ) -> dict[str, float]:  # Returns residual statistics.

        q_arr = np.asarray(q_traj, dtype=float)  # Converts q trajectory to NumPy array.
        v_arr = np.asarray(v_traj, dtype=float)  # Converts v trajectory to NumPy array.
        u_arr = np.asarray(u_traj, dtype=float)  # Converts control trajectory to NumPy array.

        if q_arr.ndim != 2 or q_arr.shape[1] != self.nq:  # Checks q shape.
            raise ValueError(f"q_traj must have shape (N, {self.nq}).")  # Raises q trajectory shape error.

        if v_arr.ndim != 2 or v_arr.shape[1] != self.nv:  # Checks v shape.
            raise ValueError(f"v_traj must have shape (N, {self.nv}).")  # Raises v trajectory shape error.

        if u_arr.ndim != 2 or u_arr.shape[1] != self.nu:  # Checks u shape.
            raise ValueError(f"u_traj must have shape (N, {self.nu}).")  # Raises u trajectory shape error.

        if len(contact_force_traj) != q_arr.shape[0]:  # Checks trajectory lengths.
            raise ValueError("contact_force_traj must have the same length as q_traj.")  # Raises contact-force length error.

        qdd_arr = self.finite_difference_acceleration(v_arr, dt)  # Estimates acceleration trajectory.

        residual_norms = []  # Creates list for residual norms.

        for k in range(q_arr.shape[0]):  # Loops through trajectory.
            residual = self.inverse_dynamics_contact_residual(  # Computes residual at node k.
                q=q_arr[k],  # Uses q at node k.
                v=v_arr[k],  # Uses v at node k.
                qdd=qdd_arr[k],  # Uses qdd at node k.
                u=u_arr[k],  # Uses actuator torque at node k.
                contact_forces=contact_force_traj[k],  # Uses contact force at node k.
            )

            residual_norms.append(np.linalg.norm(residual))  # Stores residual norm.

        residual_norms = np.asarray(residual_norms, dtype=float)  # Converts norms to NumPy array.

        return {  # Returns statistics.
            "max_residual_norm": float(np.max(residual_norms)),  # Maximum residual.
            "mean_residual_norm": float(np.mean(residual_norms)),  # Mean residual.
            "rms_residual_norm": float(np.sqrt(np.mean(residual_norms**2))),  # RMS residual.
        }

class QuadrupedSRBDynamics(ContactSchedule):  # Defines Single Rigid Body Dynamics on top of RobotDynamics.
    """
    Single Rigid Body Dynamics class.

    Purpose
    -------
    Implements MIT-style SRB dynamics for centroidal trajectory optimization.

    SRB state convention
    --------------------
    x =
    [
        cx, cy, cz,
        vx, vy, vz,
        qx, qy, qz, qw,
        wx, wy, wz
    ]

    Assumption
    ----------
    Mass and inertia are fixed during the OCP.
    Contact forces are the control inputs.
    Foot positions are known parameters from the foothold generator.
    """

    def total_mass(self) -> float:  # Computes total robot mass.
        """Returns total robot mass from the Pinocchio model."""

        return float(pin.computeTotalMass(self.model))  # Sums all link masses from the model.

    def centroidal_inertia(self, q_nominal: ArrayLike) -> np.ndarray:  # Computes nominal SRB inertia.
        """Computes centroidal inertia once at a nominal standing configuration."""

        q_nominal = self.as_vector(q_nominal, self.nq, "q_nominal")  # Validates nominal configuration.

        v_zero = np.zeros(self.nv)  # Creates zero velocity for inertia computation.

        pin.ccrba(self.model, self.data, q_nominal, v_zero)  # Computes centroidal composite rigid-body quantities.

        inertia = np.asarray(self.data.Ig.inertia, dtype=float)  # Extracts rotational centroidal inertia.

        return 0.5 * (inertia + inertia.T)  # Symmetrizes inertia for numerical safety.

    def set_srbd_inertia(self, q_nominal: ArrayLike) -> None:  # Stores fixed SRB mass and inertia.
        """Stores constant mass and inertia for MIT-style SRB dynamics."""

        self.srbd_mass = self.total_mass()  # Stores total robot mass.

        self.srbd_inertia = self.centroidal_inertia(q_nominal)  # Stores fixed nominal inertia.

    def gravity_vector(self) -> np.ndarray:  # Returns gravity acceleration vector.
        """Returns world gravity vector used by SRB dynamics."""

        return np.asarray(self.model.gravity.linear, dtype=float).reshape(3)  # Uses Pinocchio model gravity.

    def split_srbd_state(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # Splits SRB state.
        """Splits SRB state into COM position, COM velocity, quaternion, and angular velocity."""

        x = self.as_vector(x, 13, "x_srbd")  # Validates SRB state size.

        com_position = x[0:3]  # Extracts COM position.

        com_velocity = x[3:6]  # Extracts COM velocity.

        quaternion_xyzw = x[6:10]  # Extracts quaternion in xyzw order.

        omega = x[10:13]  # Extracts angular velocity.

        return com_position, com_velocity, quaternion_xyzw, omega  # Returns split state.

    def contact_moment_arms(self, com_position: ArrayLike, foot_positions: dict[str, ArrayLike]) -> dict[str, np.ndarray]:  # Computes moment arms.
        """Computes r_i = p_i - c for each contact foot."""

        com_position = self.as_vector(com_position, 3, "com_position")  # Validates COM position.

        return {  # Builds foot-name to moment-arm dictionary.
            foot_name: self.as_vector(position, 3, f"{foot_name}_position") - com_position  # Computes p_i - c.
            for foot_name, position in foot_positions.items()  # Iterates through foot positions.
        }

    def net_contact_force(self, contact_forces: dict[str, ArrayLike]) -> np.ndarray:  # Computes net force.
        """Computes Σ f_i."""

        net_force = np.zeros(3)  # Initializes net force.

        for foot_name, force in contact_forces.items():  # Iterates through contact forces.
            net_force += self.as_vector(force, 3, f"lambda_{foot_name}")  # Adds validated force.

        return net_force  # Returns net force.

    def net_contact_moment(self, com_position: ArrayLike, foot_positions: dict[str, ArrayLike], contact_forces: dict[str, ArrayLike]) -> np.ndarray:  # Computes net moment.
        """Computes Σ (r_i × f_i)."""

        moment_arms = self.contact_moment_arms(com_position, foot_positions)  # Computes moment arms.

        net_moment = np.zeros(3)  # Initializes net moment.

        for foot_name, r_i in moment_arms.items():  # Iterates through moment arms.
            if foot_name not in contact_forces:  # Checks matching force exists.
                continue  # Skips feet without force entries.

            f_i = self.as_vector(contact_forces[foot_name], 3, f"lambda_{foot_name}")  # Validates contact force.

            net_moment += np.cross(r_i, f_i)  # Adds r_i cross f_i.

        return net_moment  # Returns net moment.

    def srbd_linear_acceleration(self, contact_forces: dict[str, ArrayLike]) -> np.ndarray:  # Computes COM acceleration.
        """Computes cdd = Σf / m + g."""

        if not hasattr(self, "srbd_mass"):  # Checks whether SRB mass was initialized.
            self.srbd_mass = self.total_mass()  # Initializes mass from Pinocchio if missing.

        return self.net_contact_force(contact_forces) / self.srbd_mass + self.gravity_vector()  # Returns linear acceleration.

    def srbd_angular_acceleration(self, omega: ArrayLike, com_position: ArrayLike, foot_positions: dict[str, ArrayLike], contact_forces: dict[str, ArrayLike]) -> np.ndarray:  # Computes angular acceleration.
        """Computes ωdot = I⁻¹(Σ(r×f) - ω×Iω)."""

        omega = self.as_vector(omega, 3, "omega")  # Validates angular velocity.

        inertia = self.srbd_inertia_matrix()  # Reads fixed inertia.

        net_moment = self.net_contact_moment(com_position, foot_positions, contact_forces)  # Computes net contact moment.

        gyroscopic = np.cross(omega, inertia @ omega)  # Computes ω × Iω.

        return np.linalg.solve(inertia, net_moment - gyroscopic)  # Solves for angular acceleration.

    def quaternion_derivative(self, quaternion_xyzw: ArrayLike, omega: ArrayLike) -> np.ndarray:  # Computes quaternion derivative.
        """Computes qdot = 0.5 * Omega(omega) * q for xyzw quaternion order."""
        # 1. Validate and convert inputs to 1D arrays
        q = self.as_vector(quaternion_xyzw, 4, "quaternion_xyzw")
        w = self.as_vector(omega, 3, "omega")
        
        wx, wy, wz = w[0], w[1], w[2]
        
        # 2. Build the 4x4 matrix mapping body angular velocity to xyzw qdot
        Omega = np.array([
            [  0,  wz, -wy,  wx],
            [-wz,   0,  wx,  wy],
            [ wy, -wx,   0,  wz],
            [-wx, -wy, -wz,   0]
        ], dtype=float)
        
        # 3. Perform a vectorized matrix-vector multiplication
        return 0.5 * (Omega @ q)
    
    def quaternion_derivative_ca(self, quaternion_xyzw: ca.SX, omega: ca.SX) -> ca.SX:
        """Computes symbolic qdot = 0.5 * Omega(omega) * q for xyzw quaternion order."""
        # 1. Ensure inputs are handled as symbolic expressions
        q = ca.as_vector(quaternion_xyzw)
        w = ca.as_vector(omega)
        
        wx, wy, wz = w[0], w[1], w[2]
        
        # 2. Construct the symbolic 4x4 matrix layout block-by-block
        Omega = ca.vertcat(
            ca.horzcat(  0,  wz, -wy,  wx),
            ca.horzcat(-wz,   0,  wx,  wy),
            ca.horzcat( wy, -wx,   0,  wz),
            ca.horzcat(-wx, -wy, -wz,   0)
        )
        
        # 3. Return the symbolic multiplication graph
        return 0.5 * ca.mtimes(Omega, q)

    def srbd_continuous_dynamics(self, x: ArrayLike, lambda_dict: dict[str, ArrayLike], foot_positions: dict[str, ArrayLike]) -> np.ndarray:  # Computes SRB xdot.
        """Computes continuous-time SRB dynamics xdot."""

        com_position, com_velocity, quaternion_xyzw, omega = self.split_srbd_state(x)  # Splits SRB state.

        com_acceleration = self.srbd_linear_acceleration(lambda_dict)  # Computes COM acceleration.

        quaternion_dot = self.quaternion_derivative(quaternion_xyzw, omega)  # Computes quaternion derivative.

        omega_dot = self.srbd_angular_acceleration(omega, com_position, foot_positions, lambda_dict)  # Computes angular acceleration.

        return np.concatenate([com_velocity, com_acceleration, quaternion_dot, omega_dot])  # Returns xdot.

    def _casadi_cross(self, a, b):  # Computes symbolic cross product.
        """Builds CasADi cross product."""

        return ca.vertcat(  # Returns stacked cross-product vector.
            a[1] * b[2] - a[2] * b[1],  # Computes x component.
            a[2] * b[0] - a[0] * b[2],  # Computes y component.
            a[0] * b[1] - a[1] * b[0],  # Computes z component.
        )

    def srbd_continuous_dynamics_ca(self, x, lambda_dict: dict[str, object], foot_positions: dict[str, object]):  # Builds symbolic SRB dynamics.
        """Builds CasADi symbolic SRB continuous dynamics."""

        if ca is None:  # Checks CasADi availability.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        c = x[0:3]  # Extracts symbolic COM position.

        v = x[3:6]  # Extracts symbolic COM velocity.

        q = x[6:10]  # Extracts symbolic quaternion.

        omega = x[10:13]  # Extracts symbolic angular velocity.

        mass = ca.DM(self.srbd_mass if hasattr(self, "srbd_mass") else self.total_mass())  # Uses fixed SRB mass.

        inertia = ca.DM(self.srbd_inertia_matrix())  # Uses fixed SRB inertia.

        gravity = ca.DM(self.gravity_vector())  # Uses gravity vector.

        net_force = ca.DM.zeros(3)  # Initializes symbolic net force.

        net_moment = ca.DM.zeros(3)  # Initializes symbolic net moment.

        for foot_name, force in lambda_dict.items():  # Iterates through symbolic contact forces.
            f_i = force  # Reads symbolic force.

            p_i = foot_positions[foot_name]  # Reads symbolic or numeric foot position.

            r_i = p_i - c  # Computes symbolic moment arm.

            net_force += f_i  # Adds force.

            net_moment += self._casadi_cross(r_i, f_i)  # Adds moment.

        cdd = net_force / mass + gravity  # Computes symbolic COM acceleration.

        qx = q[0]  # Extracts qx.

        qy = q[1]  # Extracts qy.

        qz = q[2]  # Extracts qz.

        qw = q[3]  # Extracts qw.

        wx = omega[0]  # Extracts wx.

        wy = omega[1]  # Extracts wy.

        wz = omega[2]  # Extracts wz.

        qdot = 0.5 * ca.vertcat(  # Builds symbolic quaternion derivative.
            qw * wx + qy * wz - qz * wy,  # Computes qx dot.
            qw * wy + qz * wx - qx * wz,  # Computes qy dot.
            qw * wz + qx * wy - qy * wx,  # Computes qz dot.
            -qx * wx - qy * wy - qz * wz,  # Computes qw dot.
        )

        gyro = self._casadi_cross(omega, inertia @ omega)  # Computes symbolic gyroscopic term.

        omega_dot = ca.solve(inertia, net_moment - gyro)  # Solves symbolic angular acceleration.

        return ca.vertcat(v, cdd, qdot, omega_dot)  # Returns symbolic xdot.

    def srbd_euler_step(self, x: ArrayLike, lambda_dict: dict[str, ArrayLike], foot_positions: dict[str, ArrayLike], dt: float) -> np.ndarray:  # Integrates one Euler step.
        """Performs explicit Euler integration of SRB dynamics."""

        if dt <= 0.0:  # Checks timestep validity.
            raise ValueError("dt must be positive.")  # Raises invalid timestep error.

        x = self.as_vector(x, 13, "x_srbd")  # Validates SRB state.

        x_next = x + dt * self.srbd_continuous_dynamics(x, lambda_dict, foot_positions)  # Applies Euler step.

        quat_norm = np.linalg.norm(x_next[6:10])  # Computes quaternion norm.

        if quat_norm > 0.0:  # Checks quaternion norm validity.
            x_next[6:10] = x_next[6:10] / quat_norm  # Normalizes quaternion.

        return x_next  # Returns next state.

    def make_srbd_dynamics_function(self, backend: Literal["SX", "MX"] = "SX"):  # Creates CasADi SRB dynamics function.
        """Creates CasADi Function f_srbd(x, lambda_flat, foot_flat) = xdot."""

        if ca is None:  # Checks CasADi availability.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        sym = ca.SX if backend == "SX" else ca.MX  # Selects symbolic backend.

        x = sym.sym("x_srbd", 13)  # Creates symbolic SRB state.

        lambda_flat = sym.sym("lambda_flat", 3 * self.number_of_contacts)  # Creates symbolic contact-force vector.

        foot_flat = sym.sym("foot_flat", 3 * self.number_of_contacts)  # Creates symbolic foot-position vector.

        lambda_dict = {}  # Initializes force dictionary.

        foot_positions = {}  # Initializes foot-position dictionary.

        for i, foot_name in enumerate(self.contact_frame_names):  # Iterates through registered feet.
            lambda_dict[foot_name] = lambda_flat[3 * i : 3 * i + 3]  # Maps force slice.

            foot_positions[foot_name] = foot_flat[3 * i : 3 * i + 3]  # Maps position slice.

        xdot = self.srbd_continuous_dynamics_ca(x, lambda_dict, foot_positions)  # Builds symbolic xdot.

        return ca.Function("f_srbd", [x, lambda_flat, foot_flat], [xdot])  # Returns CasADi function.

    def centroidal_force_balance_residual(self, cdd: ArrayLike, contact_forces: dict[str, ArrayLike]) -> np.ndarray:  # Computes force residual.
        """Evaluates m*cdd - Σf - m*g."""

        if not hasattr(self, "srbd_mass"):  # Checks mass setup.
            self.srbd_mass = self.total_mass()  # Initializes mass if missing.

        cdd = self.as_vector(cdd, 3, "cdd")  # Validates COM acceleration.

        return self.srbd_mass * cdd - self.net_contact_force(contact_forces) - self.srbd_mass * self.gravity_vector()  # Returns residual.

    def centroidal_moment_balance_residual(self, omega: ArrayLike, omegadot: ArrayLike, com_position: ArrayLike, foot_positions: dict[str, ArrayLike], contact_forces: dict[str, ArrayLike]) -> np.ndarray:  # Computes moment residual.
        """Evaluates I*ωdot + ω×Iω - Σ(r×f)."""

        omega = self.as_vector(omega, 3, "omega")  # Validates angular velocity.

        omegadot = self.as_vector(omegadot, 3, "omegadot")  # Validates angular acceleration.

        inertia = self.srbd_inertia_matrix()  # Reads fixed inertia.

        gyro = np.cross(omega, inertia @ omega)  # Computes gyroscopic term.

        moment = self.net_contact_moment(com_position, foot_positions, contact_forces)  # Computes net contact moment.

        return inertia @ omegadot + gyro - moment  # Returns moment residual.

    def srbd_dynamics_residual(self, x: ArrayLike, xdot: ArrayLike, lambda_dict: dict[str, ArrayLike], foot_positions: dict[str, ArrayLike]) -> np.ndarray:  # Computes SRB residual.
        """Stacks force and moment balance residuals."""

        com_position, _, _, omega = self.split_srbd_state(x)  # Splits SRB state.

        xdot = self.as_vector(xdot, 13, "xdot_srbd")  # Validates state derivative.

        cdd = xdot[3:6]  # Extracts COM acceleration.

        omegadot = xdot[10:13]  # Extracts angular acceleration.

        force_residual = self.centroidal_force_balance_residual(cdd, lambda_dict)  # Computes force residual.

        moment_residual = self.centroidal_moment_balance_residual(omega, omegadot, com_position, foot_positions, lambda_dict)  # Computes moment residual.

        return np.concatenate([force_residual, moment_residual])  # Returns 6D residual.

    def srbd_dynamics_residual_ca(self, x, xdot, lambda_dict: dict[str, object], foot_positions: dict[str, object]):  # Builds symbolic residual.
        """Builds symbolic SRB dynamics residual."""

        if ca is None:  # Checks CasADi availability.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        c = x[0:3]  # Extracts symbolic COM position.

        omega = x[10:13]  # Extracts symbolic angular velocity.

        cdd = xdot[3:6]  # Extracts symbolic COM acceleration.

        omegadot = xdot[10:13]  # Extracts symbolic angular acceleration.

        mass = ca.DM(self.srbd_mass if hasattr(self, "srbd_mass") else self.total_mass())  # Reads mass.

        inertia = ca.DM(self.srbd_inertia_matrix())  # Reads inertia.

        gravity = ca.DM(self.gravity_vector())  # Reads gravity.

        net_force = ca.DM.zeros(3)  # Initializes net force.

        net_moment = ca.DM.zeros(3)  # Initializes net moment.

        for foot_name, force in lambda_dict.items():  # Iterates through contact forces.
            f_i = force  # Reads symbolic force.

            p_i = foot_positions[foot_name]  # Reads symbolic/numeric foot position.

            r_i = p_i - c  # Computes symbolic moment arm.

            net_force += f_i  # Adds force.

            net_moment += self._casadi_cross(r_i, f_i)  # Adds moment.

        force_residual = mass * cdd - net_force - mass * gravity  # Builds force residual.

        moment_residual = inertia @ omegadot + self._casadi_cross(omega, inertia @ omega) - net_moment  # Builds moment residual.

        return ca.vertcat(force_residual, moment_residual)  # Returns symbolic 6D residual.

    def validate_srbd_dynamics(self, X: Sequence[ArrayLike], Xdot: Sequence[ArrayLike], contact_force_traj: Sequence[dict[str, ArrayLike]], foot_position_traj: Sequence[dict[str, ArrayLike]]) -> dict[str, np.ndarray]:  # Validates SRB trajectory.
        """Evaluates SRB residuals over a trajectory."""

        residuals = []  # Initializes residual list.

        for k in range(len(X)):  # Iterates through nodes.
            residual = self.srbd_dynamics_residual(X[k], Xdot[k], contact_force_traj[k], foot_position_traj[k])  # Computes node residual.

            residuals.append(residual)  # Stores residual.

        residuals = np.asarray(residuals, dtype=float)  # Converts residuals to array.

        return {"residuals": residuals, "norms": np.linalg.norm(residuals, axis=1)}  # Returns residuals and norms.

    def srbd_residual_statistics(self, residuals: np.ndarray) -> dict[str, float]:  # Computes residual statistics.
        """Computes trajectory-level SRB residual metrics."""

        residuals = np.asarray(residuals, dtype=float)  # Converts residuals to array.

        norms = np.linalg.norm(residuals, axis=1)  # Computes residual norms.

        return {  # Returns summary statistics.
            "max_residual_norm": float(np.max(norms)),  # Returns maximum norm.
            "mean_residual_norm": float(np.mean(norms)),  # Returns mean norm.
            "rms_residual_norm": float(np.sqrt(np.mean(norms**2))),  # Returns RMS norm.
        }

class QuadrupedLIPMKinematics(RobotModelPinocchio):  # Defines quadruped LIPM kinematic reference helpers.
    """
    Quadruped LIPM kinematics subclass.

    This class generates quadruped walking references:
    COM reference, footstep reference, and swing-foot reference.
    """

    DEFAULT_QUADRUPED_FOOT_TIP_OFFSETS = {  # Stores default A1 calf-frame to foot-tip offsets.
        "FR_calf": np.array([0.0, 0.0, -0.20]),  # Stores FR calf-to-foot-tip local offset.
        "FL_calf": np.array([0.0, 0.0, -0.20]),  # Stores FL calf-to-foot-tip local offset.
        "RR_calf": np.array([0.0, 0.0, -0.20]),  # Stores RR calf-to-foot-tip local offset.
        "RL_calf": np.array([0.0, 0.0, -0.20]),  # Stores RL calf-to-foot-tip local offset.
    }

    def set_foot_tip_offsets(  # Sets or overrides foot-tip offsets.
        self,  # Refers to current robot object.
        foot_tip_offsets: dict[str, ArrayLike],  # Receives foot-name to local-offset dictionary.
    ) -> None:  # Returns nothing.

        self.foot_tip_offsets = {}  # Creates/clears foot-tip offset dictionary.

        for foot_name, offset in foot_tip_offsets.items():  # Iterates through provided offsets.
            self.foot_tip_offsets[str(foot_name)] = self.as_vector(  # Stores validated local offset.
                offset,  # Passes offset vector.
                3,  # Requires 3D local offset.
                f"{foot_name}_foot_tip_offset",  # Names vector for error messages.
            )

    def foot_tip_position(  # Computes true foot-tip position.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives registered foot/calf frame name.
    ) -> np.ndarray:  # Returns 3D world foot-tip position.

        if not hasattr(self, "foot_tip_offsets"):  # Checks whether offsets were initialized.
            self.set_foot_tip_offsets(  # Initializes default offsets.
                self.DEFAULT_QUADRUPED_FOOT_TIP_OFFSETS
            )

        if foot_name not in self.foot_tip_offsets:  # Checks whether offset exists for this foot.
            raise ValueError(  # Raises missing-offset error.
                f"No foot-tip offset registered for foot '{foot_name}'."
            )

        pose = self.frame_pose(  # Computes world pose of calf/contact frame.
            q,  # Passes robot configuration.
            foot_name,  # Passes frame name.
        )

        offset = self.foot_tip_offsets[foot_name]  # Retrieves local calf-to-foot-tip offset.

        return pose.translation + pose.rotation @ offset  # Transforms local offset into world coordinates.

    def foot_tip_jacobian(  # Computes analytical foot-tip translational Jacobian.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives foot/calf frame name.
    ) -> np.ndarray:  # Returns 3 x nv foot-tip Jacobian.

        if not hasattr(self, "foot_tip_offsets"):  # Checks whether offsets were initialized.
            self.set_foot_tip_offsets(  # Initializes default offsets.
                self.DEFAULT_QUADRUPED_FOOT_TIP_OFFSETS
            )

        if foot_name not in self.foot_tip_offsets:  # Checks whether offset exists for this foot.
            raise ValueError(  # Raises missing-offset error.
                f"No foot-tip offset registered for foot '{foot_name}'."
            )

        q = self.as_vector(q, self.nq, "q")  # Validates robot configuration.

        frame_id = self._get_frame_id_if_exists(foot_name)  # Gets Pinocchio frame ID.

        if frame_id is None:  # Checks whether frame was not found.
            raise ValueError(f"Frame '{foot_name}' was not found.")  # Raises frame error.

        pose = self.frame_pose(q, foot_name)  # Computes world pose of calf/contact frame.

        offset_world = pose.rotation @ self.foot_tip_offsets[foot_name]  # Converts local offset to world offset.

        J6 = pin.computeFrameJacobian(  # Computes 6 x nv Jacobian of the calf/contact frame.
            self.model,  # Passes Pinocchio model.
            self.data,  # Passes Pinocchio data.
            q,  # Passes robot configuration.
            frame_id,  # Passes frame ID.
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,  # Uses world-aligned frame convention.
        )

        J_linear = np.asarray(J6[:3, :], dtype=float)  # Extracts linear velocity rows.

        J_angular = np.asarray(J6[3:, :], dtype=float)  # Extracts angular velocity rows.

        J_tip = J_linear - pin.skew(offset_world) @ J_angular  # Applies point-offset Jacobian correction.

        return np.asarray(J_tip, dtype=float)  # Returns foot-tip translational Jacobian.

    def numerical_foot_tip_jacobian(  # Computes finite-difference foot-tip Jacobian.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
        foot_name: str,  # Receives foot/calf frame name.
        eps: float = 1e-6,  # Receives finite-difference perturbation size.
    ) -> np.ndarray:  # Returns 3 x nv foot-tip Jacobian.

        q = self.as_vector(q, self.nq, "q")  # Validates robot configuration.

        if eps <= 0.0:  # Checks perturbation validity.
            raise ValueError("eps must be positive.")  # Raises invalid perturbation error.

        J = np.zeros((3, self.nv))  # Allocates translational Jacobian.

        p0 = self.foot_tip_position(  # Computes nominal foot-tip position.
            q,  # Passes nominal configuration.
            foot_name,  # Passes foot name.
        )

        for j in range(self.base_velocity_dofs, self.nv):  # Iterates over actuated velocity coordinates.
            q_perturbed = q.copy()  # Copies configuration for finite-difference perturbation.

            q_index = self.nq - self.nv + j  # Maps velocity index to configuration index for floating-base robots.

            q_perturbed[q_index] += eps  # Perturbs one configuration coordinate.

            p1 = self.foot_tip_position(  # Computes perturbed foot-tip position.
                q_perturbed,  # Passes perturbed configuration.
                foot_name,  # Passes foot name.
            )

            J[:, j] = (p1 - p0) / eps  # Stores finite-difference Jacobian column.

        return J  # Returns foot-tip Jacobian.

    def create_contact_schedule(  # Creates fixed trot contact schedule.
        self,  # Refers to current robot object.
        foot_names: Optional[Sequence[str]] = None,  # Receives optional foot names.
        nodes_per_phase: int = 20,  # Receives number of nodes per gait phase.
    ) -> ContactSchedule:  # Returns ContactSchedule object.

        if foot_names is None:  # Checks whether foot names were omitted.
            foot_names = self.contact_frame_names  # Uses registered contact frames.

        return ContactSchedule(  # Creates and returns contact schedule.
            foot_names=foot_names,  # Passes foot names.
            nodes_per_phase=nodes_per_phase,  # Passes phase duration.
        )

    def generate_com_reference(  # Generates constant-height COM reference.
        self,  # Refers to current robot object.
        initial_com_position: ArrayLike,  # Receives initial COM position.
        desired_forward_velocity: float,  # Receives desired forward velocity.
        com_height: float,  # Receives desired constant COM height.
        dt: float,  # Receives timestep.
        horizon_nodes: int,  # Receives horizon length.
    ) -> COMReference:  # Returns COMReference object.

        initial_com_position = self.as_vector(initial_com_position, 3, "initial_com_position")  # Validates initial COM.

        if dt <= 0.0:  # Checks timestep validity.
            raise ValueError("dt must be positive.")  # Raises invalid timestep error.

        if horizon_nodes <= 0:  # Checks horizon validity.
            raise ValueError("horizon_nodes must be positive.")  # Raises invalid horizon error.

        position = np.zeros((horizon_nodes, 3))  # Allocates COM position trajectory.

        velocity = np.zeros((horizon_nodes, 3))  # Allocates COM velocity trajectory.

        acceleration = np.zeros((horizon_nodes, 3))  # Allocates COM acceleration trajectory.

        for k in range(horizon_nodes):  # Iterates through horizon.
            t = k * dt  # Computes current time.

            position[k, 0] = initial_com_position[0] + desired_forward_velocity * t  # Updates x-position.

            position[k, 1] = initial_com_position[1]  # Keeps y-position constant.

            position[k, 2] = com_height  # Keeps COM height constant.

            velocity[k, 0] = desired_forward_velocity  # Sets constant forward velocity.

        return COMReference(  # Returns COM reference.
            position=position,  # Stores position trajectory.
            velocity=velocity,  # Stores velocity trajectory.
            acceleration=acceleration,  # Stores acceleration trajectory.
        )

    def get_initial_foot_positions(  # Computes initial positions of registered feet.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
    ) -> dict[str, np.ndarray]:  # Returns foot-name to position dictionary.

        return {  # Builds dictionary.
            foot_name: self.foot_position(q, foot_name).copy()  # Stores copied foot position.
            for foot_name in self.contact_frame_names  # Iterates registered feet.
        }

    def project_foot_positions_to_ground(  # Projects foot positions to flat ground.
        self,  # Refers to current robot object.
        foot_positions: dict[str, np.ndarray],  # Receives foot position dictionary.
        ground_height: float = 0.0,  # Receives ground height.
    ) -> dict[str, np.ndarray]:  # Returns projected foot-position dictionary.

        projected = {}  # Creates output dictionary.

        for foot_name, position in foot_positions.items():  # Iterates through input foot positions.
            p = self.as_vector(position, 3, f"{foot_name}_position").copy()  # Validates and copies position.

            p[2] = float(ground_height)  # Sets z coordinate to ground height.

            projected[foot_name] = p  # Stores projected foot position.

        return projected  # Returns projected dictionary.

    def generate_footstep_reference(  # Generates desired stance-foot locations.
        self,  # Refers to current robot object.
        contact_schedule: ContactSchedule,  # Receives contact schedule.
        initial_foot_positions: dict[str, np.ndarray],  # Receives initial foot locations.
        step_length: float,  # Receives step length.
        horizon_nodes: int,  # Receives horizon length.
        foot_names: Optional[Sequence[str]] = None,  # Receives optional foot names.
    ) -> FootstepReference:  # Returns FootstepReference object.

        if horizon_nodes <= 0:  # Checks horizon validity.
            raise ValueError("horizon_nodes must be positive.")  # Raises invalid horizon error.

        if foot_names is None:  # Checks whether foot names were omitted.
            foot_names = self.contact_frame_names  # Uses registered contact frames.

        foot_positions = {}  # Allocates footstep dictionary.

        for foot in foot_names:  # Iterates through feet.
            foot_positions[foot] = np.zeros((horizon_nodes, 3))  # Allocates foot trajectory.

            current_position = np.asarray(  # Copies current foot position.
                initial_foot_positions[foot],  # Reads input position.
                dtype=float,  # Uses float dtype.
            ).reshape(3).copy()  # Ensures 3D vector copy.

            previous_contact = contact_schedule.is_in_contact(foot, 0)  # Checks initial contact state.

            foot_positions[foot][0] = current_position  # Stores first foot position.

            for k in range(1, horizon_nodes):  # Iterates through horizon.
                current_contact = contact_schedule.is_in_contact(foot, k)  # Checks current contact state.

                if current_contact and not previous_contact:  # Detects swing-to-stance transition.
                    current_position = current_position.copy()  # Copies current position.

                    current_position[0] += step_length  # Advances foot forward.

                foot_positions[foot][k] = current_position  # Stores foot position.

                previous_contact = current_contact  # Updates contact state.

        return FootstepReference(  # Returns footstep reference.
            foot_positions=foot_positions,  # Stores desired foot locations.
        )
    
    def generate_nominal_footholds(  # Generates nominal standing footholds.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives robot configuration.
    ) -> dict[str, np.ndarray]:  # Returns foothold dictionary.

        """
        Generates nominal standing footholds.

        Purpose
        -------
        Creates a nominal set of footholds directly from the
        current robot configuration.

        This is primarily used as the initial foothold set for
        SRB trajectory optimization.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping:

                foot_name -> [x, y, z]
        """

        return self.get_initial_foot_positions(  # Reuses existing functionality.
            q=q,
        )
    
    def generate_trot_foothold_sequence(  # Generates heuristic trot footholds.
        self,  # Refers to current robot object.
        contact_schedule: ContactSchedule,  # Receives contact schedule.
        initial_foot_positions: dict[str, np.ndarray],  # Receives initial footholds.
        desired_forward_velocity: float,  # Receives desired forward velocity.
        step_time: float,  # Receives trot phase duration.
        horizon_nodes: int,  # Receives number of nodes.
    ) -> FootstepReference:  # Returns foothold reference.

        """
        Generates fixed footholds for SRB trajectory optimization.

        Purpose
        -------
        Produces a sequence of footholds that remain fixed during
        stance phases and advance during swing phases.

        These footholds are NOT optimization variables.

        They are used as known parameters when computing:

            tau = Σ(r × f)

        inside SRB dynamics.

        Returns
        -------
        FootstepReference
        """

        foot_positions = {}  # Allocates foothold storage.

        step_length = (  # Computes nominal step length.
            desired_forward_velocity
            * step_time
        )

        for foot_name in self.contact_frame_names:  # Iterates through feet.

            foot_positions[foot_name] = []  # Allocates trajectory.

            current_position = np.asarray(  # Copies initial foothold.
                initial_foot_positions[foot_name],
                dtype=float,
            )

            previous_contact = contact_schedule.is_in_contact(  # Reads first contact state.
                foot_name,
                0,
            )

            for k in range(horizon_nodes):  # Iterates through nodes.

                current_contact = contact_schedule.is_in_contact(  # Checks contact state.
                    foot_name,
                    k,
                )

                if (  # Detects swing -> stance transition.
                    current_contact
                    and
                    not previous_contact
                ):

                    current_position = current_position.copy()  # Copies foothold.

                    current_position[0] += step_length  # Advances foothold forward.

                foot_positions[foot_name].append(  # Stores foothold.
                    current_position.copy()
                )

                previous_contact = current_contact  # Updates contact state.

            foot_positions[foot_name] = np.asarray(  # Converts trajectory to array.
                foot_positions[foot_name],
                dtype=float,
            )

        return FootstepReference(  # Returns foothold reference.
            foot_positions=foot_positions,
        )
    
    def footholds_at_node(  # Returns footholds for one node.
        self,  # Refers to current robot object.
        footstep_reference: FootstepReference,  # Receives foothold reference.
        k: int,  # Receives node index.
    ) -> dict[str, np.ndarray]:  # Returns foothold dictionary.

        """
        Returns footholds for one node.

        Purpose
        -------
        Convenience helper used by SRB dynamics and constraints.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping:

                foot_name -> [x, y, z]
        """

        return footstep_reference.all_foot_positions(  # Reuses FootstepReference helper.
            k=k,
        )
    
    def stance_foot_positions(  # Returns stance-foot footholds.
        self,  # Refers to current robot object.
        footstep_reference: FootstepReference,  # Receives foothold reference.
        contact_schedule: ContactSchedule,  # Receives contact schedule.
        k: int,  # Receives node index.
    ) -> dict[str, np.ndarray]:  # Returns stance-foot dictionary.

        """
        Returns stance-foot footholds.

        Purpose
        -------
        Extracts only feet that are currently in contact.

        Used by SRB dynamics because swing feet satisfy:

            lambda = 0

        and therefore do not contribute to:

            tau = Σ(r × f)
        """

        stance_feet = contact_schedule.get_stance_feet(  # Retrieves stance feet.
            k,
        )

        all_positions = footstep_reference.all_foot_positions(  # Retrieves all footholds.
            k,
        )

        return {  # Builds stance-foot dictionary.
            foot_name: all_positions[foot_name]
            for foot_name in stance_feet
        }
    



    def swing_height_profile_ca(  # Builds symbolic parabolic swing-height expression.
        self,  # Refers to current robot object.
        phase,  # Receives normalized symbolic or numeric phase in [0, 1].
        swing_height,  # Receives symbolic or numeric swing height.
    ):  # Returns symbolic or numeric swing-height offset.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        return 4.0 * swing_height * phase * (1.0 - phase)  # Returns parabolic swing-height expression.

    def generate_swing_foot_reference(  # Generates swing-foot trajectories.
        self,  # Refers to current robot object.
        contact_schedule: ContactSchedule,  # Receives contact schedule.
        footstep_reference: FootstepReference,  # Receives footstep reference.
        swing_height: float,  # Receives desired swing height.
        horizon_nodes: int,  # Receives horizon length.
        foot_names: Optional[Sequence[str]] = None,  # Receives optional foot names.
    ) -> SwingFootReference:  # Returns SwingFootReference object.

        if horizon_nodes <= 0:  # Checks horizon validity.
            raise ValueError("horizon_nodes must be positive.")  # Raises invalid horizon error.

        if foot_names is None:  # Checks whether foot names were omitted.
            foot_names = self.contact_frame_names  # Uses registered contact frames.

        foot_positions = {}  # Allocates swing trajectory dictionary.

        for foot in foot_names:  # Iterates through feet.
            reference = footstep_reference.foot_positions[foot]  # Retrieves footstep reference.

            swing_reference = reference.copy()  # Copies reference trajectory.

            for k in range(horizon_nodes):  # Iterates through horizon.
                if not contact_schedule.is_in_contact(foot, k):  # Checks swing phase.
                    phase = (  # Computes normalized swing phase.
                        (k % contact_schedule.nodes_per_phase)  # Gets node index inside phase.
                        / contact_schedule.nodes_per_phase  # Normalizes by phase length.
                    )

                    swing_reference[k, 2] += (  # Adds parabolic foot clearance.
                        4.0  # Scales parabola to peak at swing_height.
                        * swing_height  # Uses desired maximum swing height.
                        * phase  # Uses rising phase factor.
                        * (1.0 - phase)  # Uses falling phase factor.
                    )

            foot_positions[foot] = swing_reference  # Stores swing trajectory.

        return SwingFootReference(  # Returns swing-foot reference.
            foot_positions=foot_positions,  # Stores swing-foot trajectories.
        )

    def reconstruct_pinocchio_full_body_reference(  # Reconstructs full-body Pinocchio q trajectory from COM and foot references.
        self,  # Refers to current robot object.
        centroidal_state_trajectory: np.ndarray,  # Receives centroidal trajectory, usually result.X.
        swing_reference: SwingFootReference,  # Receives desired foot-tip trajectories.
        q_initial: ArrayLike,  # Receives initial Pinocchio configuration.
        com_height: float = 0.30,  # Receives fixed base/COM height used for reconstruction.
        max_ik_iterations: int = 30,  # Receives maximum IK iterations per node.
        ik_step_scale: float = 0.5,  # Receives least-squares correction scaling.
        max_joint_update: float = 0.03,  # Receives maximum joint update per IK iteration.
        ik_tolerance: float = 1e-3,  # Receives stopping tolerance for stacked foot error.
    ) -> np.ndarray:  # Returns Pinocchio-format full-body configuration trajectory.

        X_com = np.asarray(centroidal_state_trajectory, dtype=float)  # Converts centroidal trajectory to NumPy array.

        if X_com.ndim != 2 or X_com.shape[1] < 2:  # Checks that trajectory has at least x and y COM columns.
            raise ValueError("centroidal_state_trajectory must have shape (N, at least 2).")  # Raises shape error.

        if max_ik_iterations <= 0:  # Checks IK iteration count.
            raise ValueError("max_ik_iterations must be positive.")  # Raises invalid iteration error.

        if ik_step_scale <= 0.0:  # Checks IK step scale.
            raise ValueError("ik_step_scale must be positive.")  # Raises invalid scale error.

        if max_joint_update <= 0.0:  # Checks joint update limit.
            raise ValueError("max_joint_update must be positive.")  # Raises invalid update-limit error.

        if ik_tolerance <= 0.0:  # Checks IK tolerance.
            raise ValueError("ik_tolerance must be positive.")  # Raises invalid tolerance error.

        N = X_com.shape[0]  # Stores number of trajectory nodes.

        q_ref_pin = np.zeros((N, self.nq))  # Allocates Pinocchio-format full-body reference trajectory.

        q_prev = self.as_vector(q_initial, self.nq, "q_initial").copy()  # Validates and copies initial configuration.

        for k in range(N):  # Iterates over trajectory nodes.

            q = q_prev.copy()  # Uses previous IK solution as current initial guess.

            q[0] = X_com[k, 0]  # Sets floating-base x position from centroidal trajectory.

            q[1] = X_com[k, 1]  # Sets floating-base y position from centroidal trajectory.

            q[2] = float(com_height)  # Sets fixed floating-base height.

            q[3] = 0.0  # Sets quaternion x component for level base orientation.

            q[4] = 0.0  # Sets quaternion y component for level base orientation.

            q[5] = 0.0  # Sets quaternion z component for level base orientation.

            q[6] = 1.0  # Sets quaternion w component for identity orientation in Pinocchio convention.

            for _ in range(max_ik_iterations):  # Runs iterative foot-tip IK at this node.

                J_list = []  # Initializes stacked Jacobian list.

                e_list = []  # Initializes stacked foot-position error list.

                for foot_name in self.contact_frame_names:  # Iterates through registered contact feet.

                    p_current = self.foot_tip_position(  # Computes current true foot-tip position.
                        q,  # Passes current configuration.
                        foot_name,  # Passes foot name.
                    )

                    p_desired = swing_reference.foot_positions[foot_name][k]  # Reads desired foot-tip position at node k.

                    error = p_desired - p_current  # Computes foot-tip position error.

                    J = self.foot_tip_jacobian(  # Computes analytical true foot-tip Jacobian.
                        q,  # Passes current configuration.
                        foot_name,  # Passes foot name.
                    )

                    J_list.append(J[:, self.base_velocity_dofs:])  # Keeps only actuated-joint columns.

                    e_list.append(error)  # Stores current foot error.

                J_all = np.vstack(J_list)  # Stacks all foot Jacobians into one matrix.

                e_all = np.concatenate(e_list)  # Stacks all foot errors into one vector.

                dq_joint = np.linalg.lstsq(  # Solves least-squares IK update.
                    J_all,  # Passes stacked actuated Jacobian.
                    ik_step_scale * e_all,  # Passes scaled foot-position correction.
                    rcond=None,  # Uses NumPy default rank threshold.
                )[0]  # Extracts solution vector.

                dq_joint = np.clip(  # Clips joint update for numerical stability.
                    dq_joint,  # Passes raw IK update.
                    -max_joint_update,  # Passes minimum update.
                    max_joint_update,  # Passes maximum update.
                )

                q[self.nq - self.nu:] += dq_joint  # Applies update to actuated joint configuration entries.

                if hasattr(self, "clip_configuration"):  # Checks whether limits mixin is available.
                    q = self.clip_configuration(q)  # Clips configuration to model limits.

                quat_norm = np.linalg.norm(q[3:7])  # Computes base quaternion norm.

                if quat_norm > 0.0:  # Checks quaternion norm is valid.
                    q[3:7] = q[3:7] / quat_norm  # Renormalizes floating-base quaternion.

                if np.linalg.norm(e_all) < ik_tolerance:  # Checks IK convergence.
                    break  # Stops IK early if foot error is small.

            q_ref_pin[k] = q  # Stores reconstructed full-body configuration.

            q_prev = q.copy()  # Stores current solution as next initial guess.

        return q_ref_pin  # Returns Pinocchio-format reconstructed full-body trajectory.

class QuadrupedLIPMDynamics(QuadrupedLIPMKinematics):  # Defines quadruped LIPM dynamics class.

    """
    Quadruped LIPM dynamics class.

    This class adds reduced-order Linear Inverted Pendulum Model dynamics
    while retaining access to Pinocchio kinematics and dynamics.
    """

    def lipm_natural_frequency(  # Computes LIPM natural frequency.
        self,  # Refers to current robot object.
        com_height: float,  # Receives fixed COM height.
        gravity: float = 9.81,  # Receives gravitational acceleration magnitude.
    ) -> float:  # Returns omega.

        if com_height <= 0.0:  # Checks COM height validity.
            raise ValueError("com_height must be positive.")  # Raises invalid height error.

        if gravity <= 0.0:  # Checks gravity validity.
            raise ValueError("gravity must be positive.")  # Raises invalid gravity error.

        return float(np.sqrt(gravity / com_height))  # Returns omega = sqrt(g / h).

    def lipm_natural_frequency_ca(  # Builds symbolic LIPM natural frequency.
        self,  # Refers to current robot object.
        com_height,  # Receives symbolic or numeric COM height.
        gravity=9.81,  # Receives symbolic or numeric gravity.
    ):  # Returns symbolic omega.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        return ca.sqrt(gravity / com_height)  # Returns symbolic omega = sqrt(g / h).

    def lipm_acceleration(  # Computes LIPM horizontal COM acceleration.
        self,  # Refers to current robot object.
        com_xy: ArrayLike,  # Receives horizontal COM position [cx, cy].
        cop_xy: ArrayLike,  # Receives horizontal CoP position [px, py].
        com_height: float,  # Receives fixed COM height.
        gravity: float = 9.81,  # Receives gravitational acceleration magnitude.
    ) -> np.ndarray:  # Returns horizontal acceleration [ax, ay].

        com_xy = self.as_vector(com_xy, 2, "com_xy")  # Validates COM xy.

        cop_xy = self.as_vector(cop_xy, 2, "cop_xy")  # Validates CoP xy.

        omega = self.lipm_natural_frequency(com_height, gravity)  # Computes natural frequency.

        return (omega**2) * (com_xy - cop_xy)  # Returns cddot_xy = omega^2(c_xy - p_xy).

    def lipm_acceleration_ca(  # Builds symbolic LIPM horizontal COM acceleration.
        self,  # Refers to current robot object.
        com_xy,  # Receives symbolic COM xy position [cx, cy].
        cop_xy,  # Receives symbolic CoP input [px, py].
        com_height,  # Receives symbolic or numeric COM height.
        gravity=9.81,  # Receives symbolic or numeric gravity.
    ):  # Returns symbolic horizontal acceleration.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        omega = self.lipm_natural_frequency_ca(com_height, gravity)  # Builds symbolic natural frequency.

        return (omega**2) * (com_xy - cop_xy)  # Returns symbolic cddot_xy = omega^2(c_xy - p_xy).

    def lipm_continuous_dynamics(  # Computes continuous-time LIPM state derivative.
        self,  # Refers to current robot object.
        x: ArrayLike,  # Receives LIPM state [cx, cy, vx, vy].
        cop_xy: ArrayLike,  # Receives CoP input [px, py].
        com_height: float,  # Receives fixed COM height.
        gravity: float = 9.81,  # Receives gravitational acceleration magnitude.
    ) -> np.ndarray:  # Returns xdot.

        x = self.as_vector(x, 4, "x_lipm")  # Validates LIPM state.

        com_xy = x[0:2]  # Extracts COM xy position.

        vel_xy = x[2:4]  # Extracts COM xy velocity.

        acc_xy = self.lipm_acceleration(  # Computes LIPM acceleration.
            com_xy=com_xy,  # Passes COM position.
            cop_xy=cop_xy,  # Passes CoP position.
            com_height=com_height,  # Passes COM height.
            gravity=gravity,  # Passes gravity.
        )

        return np.concatenate([vel_xy, acc_xy])  # Returns [vx, vy, ax, ay].

    def lipm_continuous_dynamics_ca(  # Builds symbolic continuous-time LIPM state derivative.
        self,  # Refers to current robot object.
        x,  # Receives symbolic LIPM state [cx, cy, vx, vy].
        cop_xy,  # Receives symbolic CoP input [px, py].
        com_height,  # Receives symbolic or numeric COM height.
        gravity=9.81,  # Receives symbolic or numeric gravity.
    ):  # Returns symbolic xdot.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        com_xy = x[0:2]  # Extracts symbolic COM xy position.

        vel_xy = x[2:4]  # Extracts symbolic COM xy velocity.

        acc_xy = self.lipm_acceleration_ca(  # Builds symbolic LIPM acceleration.
            com_xy=com_xy,  # Passes symbolic COM position.
            cop_xy=cop_xy,  # Passes symbolic CoP position.
            com_height=com_height,  # Passes symbolic/numeric COM height.
            gravity=gravity,  # Passes symbolic/numeric gravity.
        )

        return ca.vertcat(vel_xy, acc_xy)  # Returns symbolic [vx, vy, ax, ay].

    def make_lipm_dynamics_function(  # Creates CasADi Function for continuous LIPM dynamics.
        self,  # Refers to current robot object.
        backend: Literal["SX", "MX"] = "SX",  # Selects CasADi symbolic backend.
    ):  # Returns CasADi Function f_lipm(x, cop_xy, com_height, gravity).

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        if backend == "SX":  # Checks SX backend.
            x = ca.SX.sym("x_lipm", 4)  # Creates SX LIPM state.
            cop_xy = ca.SX.sym("cop_xy", 2)  # Creates SX CoP input.
            com_height = ca.SX.sym("com_height")  # Creates SX COM height.
            gravity = ca.SX.sym("gravity")  # Creates SX gravity.
        elif backend == "MX":  # Checks MX backend.
            x = ca.MX.sym("x_lipm", 4)  # Creates MX LIPM state.
            cop_xy = ca.MX.sym("cop_xy", 2)  # Creates MX CoP input.
            com_height = ca.MX.sym("com_height")  # Creates MX COM height.
            gravity = ca.MX.sym("gravity")  # Creates MX gravity.
        else:  # Handles invalid backend.
            raise ValueError("backend must be 'SX' or 'MX'.")  # Raises backend error.

        xdot = self.lipm_continuous_dynamics_ca(  # Builds symbolic LIPM derivative.
            x=x,  # Passes symbolic state.
            cop_xy=cop_xy,  # Passes symbolic CoP.
            com_height=com_height,  # Passes symbolic COM height.
            gravity=gravity,  # Passes symbolic gravity.
        )

        return ca.Function(  # Returns CasADi function.
            "f_lipm",  # Names the function.
            [x, cop_xy, com_height, gravity],  # Defines function inputs.
            [xdot],  # Defines function output.
        )

    def lipm_euler_step(  # Performs one explicit Euler step.
        self,  # Refers to current robot object.
        x: ArrayLike,  # Receives current LIPM state.
        cop_xy: ArrayLike,  # Receives current CoP input.
        dt: float,  # Receives timestep.
        com_height: float,  # Receives fixed COM height.
        gravity: float = 9.81,  # Receives gravitational acceleration magnitude.
    ) -> np.ndarray:  # Returns next LIPM state.

        if dt <= 0.0:  # Checks timestep validity.
            raise ValueError("dt must be positive.")  # Raises invalid timestep error.

        x = self.as_vector(x, 4, "x_lipm")  # Validates current LIPM state.

        xdot = self.lipm_continuous_dynamics(  # Computes continuous-time derivative.
            x=x,  # Passes current state.
            cop_xy=cop_xy,  # Passes CoP input.
            com_height=com_height,  # Passes COM height.
            gravity=gravity,  # Passes gravity.
        )

        return x + dt * xdot  # Applies explicit Euler integration.

    def lipm_euler_step_ca(  # Builds symbolic explicit Euler LIPM step.
        self,  # Refers to current robot object.
        x,  # Receives symbolic current LIPM state.
        cop_xy,  # Receives symbolic current CoP input.
        dt,  # Receives symbolic or numeric timestep.
        com_height,  # Receives symbolic or numeric COM height.
        gravity=9.81,  # Receives symbolic or numeric gravity.
    ):  # Returns symbolic next LIPM state.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        xdot = self.lipm_continuous_dynamics_ca(  # Builds symbolic continuous-time derivative.
            x=x,  # Passes symbolic current state.
            cop_xy=cop_xy,  # Passes symbolic CoP input.
            com_height=com_height,  # Passes symbolic/numeric COM height.
            gravity=gravity,  # Passes symbolic/numeric gravity.
        )

        return x + dt * xdot  # Returns symbolic Euler step.

    def make_lipm_euler_function(  # Creates CasADi Function for discrete LIPM dynamics.
        self,  # Refers to current robot object.
        backend: Literal["SX", "MX"] = "SX",  # Selects CasADi symbolic backend.
    ):  # Returns CasADi Function fd_lipm(x, cop_xy, dt, com_height, gravity).

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        if backend == "SX":  # Checks SX backend.
            x = ca.SX.sym("x_lipm", 4)  # Creates SX LIPM state.
            cop_xy = ca.SX.sym("cop_xy", 2)  # Creates SX CoP input.
            dt = ca.SX.sym("dt")  # Creates SX timestep.
            com_height = ca.SX.sym("com_height")  # Creates SX COM height.
            gravity = ca.SX.sym("gravity")  # Creates SX gravity.
        elif backend == "MX":  # Checks MX backend.
            x = ca.MX.sym("x_lipm", 4)  # Creates MX LIPM state.
            cop_xy = ca.MX.sym("cop_xy", 2)  # Creates MX CoP input.
            dt = ca.MX.sym("dt")  # Creates MX timestep.
            com_height = ca.MX.sym("com_height")  # Creates MX COM height.
            gravity = ca.MX.sym("gravity")  # Creates MX gravity.
        else:  # Handles invalid backend.
            raise ValueError("backend must be 'SX' or 'MX'.")  # Raises backend error.

        x_next = self.lipm_euler_step_ca(  # Builds symbolic Euler step.
            x=x,  # Passes symbolic state.
            cop_xy=cop_xy,  # Passes symbolic CoP.
            dt=dt,  # Passes symbolic timestep.
            com_height=com_height,  # Passes symbolic COM height.
            gravity=gravity,  # Passes symbolic gravity.
        )

        return ca.Function(  # Returns CasADi function.
            "fd_lipm",  # Names the function.
            [x, cop_xy, dt, com_height, gravity],  # Defines function inputs.
            [x_next],  # Defines function output.
        )

    def lipm_rollout(  # Simulates LIPM over a CoP trajectory.
        self,  # Refers to current robot object.
        x0: ArrayLike,  # Receives initial LIPM state.
        cop_traj: Sequence[ArrayLike],  # Receives CoP trajectory.
        dt: float,  # Receives timestep.
        com_height: float,  # Receives fixed COM height.
        gravity: float = 9.81,  # Receives gravitational acceleration magnitude.
    ) -> np.ndarray:  # Returns LIPM state trajectory.

        x = self.as_vector(x0, 4, "x0_lipm")  # Validates initial state.

        cop_arr = np.asarray(cop_traj, dtype=float)  # Converts CoP trajectory to NumPy array.

        if cop_arr.ndim != 2 or cop_arr.shape[1] != 2:  # Checks CoP trajectory shape.
            raise ValueError("cop_traj must have shape (N, 2).")  # Raises shape error.

        X = np.zeros((cop_arr.shape[0] + 1, 4))  # Allocates state trajectory.

        X[0] = x  # Stores initial state.

        for k in range(cop_arr.shape[0]):  # Iterates through CoP trajectory.
            X[k + 1] = self.lipm_euler_step(  # Computes next state.
                x=X[k],  # Uses current state.
                cop_xy=cop_arr[k],  # Uses current CoP.
                dt=dt,  # Uses timestep.
                com_height=com_height,  # Uses fixed COM height.
                gravity=gravity,  # Uses gravity.
            )

        return X  # Returns full LIPM trajectory.

    def lipm_rollout_ca(  # Builds symbolic LIPM rollout over a fixed CoP horizon.
        self,  # Refers to current robot object.
        x0,  # Receives symbolic initial LIPM state.
        cop_traj,  # Receives symbolic CoP trajectory as 2 x N or N x 2.
        dt,  # Receives symbolic or numeric timestep.
        com_height,  # Receives symbolic or numeric COM height.
        gravity=9.81,  # Receives symbolic or numeric gravity.
    ):  # Returns symbolic stacked state trajectory.

        if ca is None:  # Checks whether CasADi is installed.
            raise ImportError("CasADi is not installed.")  # Raises clear error.

        x = x0  # Stores current symbolic state.

        X = [x]  # Initializes symbolic rollout list.

        if cop_traj.shape[0] == 2:  # Checks whether CoP trajectory is shaped 2 x N.
            horizon = cop_traj.shape[1]  # Reads horizon length from columns.

            for k in range(horizon):  # Iterates over CoP columns.
                cop_k = cop_traj[:, k]  # Extracts current CoP input.
                x = self.lipm_euler_step_ca(x, cop_k, dt, com_height, gravity)  # Advances symbolic state.
                X.append(x)  # Stores symbolic state.

        elif cop_traj.shape[1] == 2:  # Checks whether CoP trajectory is shaped N x 2.
            horizon = cop_traj.shape[0]  # Reads horizon length from rows.

            for k in range(horizon):  # Iterates over CoP rows.
                cop_k = cop_traj[k, :].T  # Extracts current CoP input as column.
                x = self.lipm_euler_step_ca(x, cop_k, dt, com_height, gravity)  # Advances symbolic state.
                X.append(x)  # Stores symbolic state.

        else:  # Handles invalid CoP trajectory shape.
            raise ValueError("cop_traj must have shape (2, N) or (N, 2).")  # Raises shape error.

        return ca.horzcat(*X)  # Returns symbolic state trajectory as 4 x (N+1).