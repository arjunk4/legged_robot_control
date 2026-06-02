from __future__ import annotations  # Enables modern type hints inside this file.

from dataclasses import dataclass  # Imports dataclass for structured result containers.
from pathlib import Path  # Imports Path for robust path handling.
from typing import Optional, Sequence, Tuple, Literal  # Imports typing utilities.
import time  # Imports time for real-time playback pauses.

import numpy as np  # Imports NumPy for vector and matrix operations.

try:  # Tries to import Pinocchio and its RobotWrapper.
    import pinocchio as pin  # Imports Pinocchio as pin.
    from pinocchio.robot_wrapper import RobotWrapper  # Imports Pinocchio RobotWrapper.
except ImportError as exc:  # Catches missing Pinocchio installation errors.
    raise ImportError(  # Raises a clearer error message.
        "Could not import Pinocchio. Check your PYTHONPATH, e.g. "
        "/opt/openrobots/lib/python3.10/site-packages."
    ) from exc  # Keeps the original import error context.

try:  # Tries to import MuJoCo.
    import mujoco  # Imports MuJoCo Python bindings.
except ImportError:  # Allows this file to still work without MuJoCo.
    mujoco = None  # Stores None if MuJoCo is not installed.

try:  # Tries to import MuJoCo viewer separately.
    import mujoco.viewer  # Imports MuJoCo viewer module.
except Exception:  # Allows headless systems to still import this file.
    pass  # Does nothing if viewer import is unavailable.


ArrayLike = Sequence[float] | np.ndarray  # Defines accepted array-like numerical inputs.
ModelFileType = Literal["urdf", "mjcf"]  # Defines supported robot model file formats.
RenderMode = Literal["none", "viewer"]  # Defines supported MuJoCo rendering modes.


@dataclass  # Converts this class into a dataclass.
class RobotLimits:  # Stores robot limits.
    q_min: np.ndarray  # Stores minimum joint positions.
    q_max: np.ndarray  # Stores maximum joint positions.
    v_min: np.ndarray  # Stores minimum joint velocities.
    v_max: np.ndarray  # Stores maximum joint velocities.
    u_min: np.ndarray  # Stores minimum controls or torques.
    u_max: np.ndarray  # Stores maximum controls or torques.


@dataclass  # Converts this class into a dataclass.
class MujocoValidationResult:  # Stores results from MuJoCo validation.
    q_sim: np.ndarray  # Stores simulated MuJoCo qpos trajectory.
    v_sim: np.ndarray  # Stores simulated MuJoCo qvel trajectory.
    q_ref: Optional[np.ndarray]  # Stores reference q trajectory if provided.
    v_ref: Optional[np.ndarray]  # Stores reference v trajectory if provided.
    tracking_error_rms: Optional[float]  # Stores RMS tracking error if reference is provided.
    final_q_error_norm: Optional[float]  # Stores final configuration error if reference is provided.
    fell_below_height: Optional[bool]  # Stores whether base height dropped below threshold.
    final_time: float  # Stores final simulated time.


class RobotModelBase:
    """
    Base superclass.

    This class owns the robot model file, Pinocchio robot object,
    model, data, dimensions, type wrappers, and helper methods.

    It is model-file agnostic:
    - .urdf files are loaded using Pinocchio's URDF loader.
    - .xml files are treated as MuJoCo MJCF files and loaded using
      Pinocchio's MJCF loader.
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
        )  # Ends RobotWrapper construction.

        self.model = self.robot.model  # Stores Pinocchio model.

        self.data = self.model.createData()  # Creates Pinocchio data object.

        self.visual_model = self.robot.visual_model if load_visual_model else None  # Stores visual model.

        self.collision_model = self.robot.collision_model if load_collision_model else None  # Stores collision model.

        self.nq = int(self.model.nq)  # Stores configuration dimension.

        self.nv = int(self.model.nv)  # Stores velocity dimension.

        self.nx = self.nq + self.nv  # Stores state dimension.

        self.nu = self.nv  # Stores default control dimension.

        if ignore_gravity:  # Checks if gravity should be disabled.
            self.model.gravity.linear[:] = 0.0  # Sets Pinocchio gravity vector to zero.

        self.ignore_gravity = bool(ignore_gravity)  # Stores gravity flag.

        self.end_effector_name = self._resolve_end_effector_name(end_effector_name)  # Resolves end-effector name.

        self.end_effector_joint_id = self._get_joint_id_if_exists(self.end_effector_name)  # Gets joint ID if valid.

        self.end_effector_frame_id = self._get_frame_id_if_exists(self.end_effector_name)  # Gets frame ID if valid.

        self.limits = self._build_limits(  # Builds position, velocity, and torque limits.
            torque_limit=torque_limit,  # Passes torque limit.
            velocity_limit=velocity_limit,  # Passes velocity limit.
        )  # Ends limit construction.

        self.viewer_initialized = False  # Tracks Gepetto viewer status.

        self.mujoco_model = None  # Stores MuJoCo model after initialization.

        self.mujoco_data = None  # Stores MuJoCo data after initialization.

        self.mujoco_viewer = None  # Stores MuJoCo viewer handle after initialization.

        self.mujoco_initialized = False  # Tracks MuJoCo initialization status.

        self.mujoco_source_path: Optional[Path] = None  # Stores MuJoCo XML/URDF source path.

    def _detect_model_format(self, model_path: Path) -> str:  # Detects model format from file extension.
        suffix = model_path.suffix.lower()  # Reads lowercase file extension.

        if suffix == ".urdf":  # Checks for URDF.
            return "urdf"  # Returns URDF format.

        if suffix == ".xml":  # Checks for XML.
            return "mjcf"  # Treats XML as MuJoCo MJCF.

        raise ValueError(  # Raises unsupported format error.
            f"Unsupported robot model format '{suffix}'. Use .urdf or .xml."
        )  # Ends error message.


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
                )  # Ends URDF build.

            if model_format == "mjcf":  # Checks MJCF case.
                if not hasattr(RobotWrapper, "BuildFromMJCF"):  # Checks Pinocchio version support.
                    raise RuntimeError(  # Raises clear version error.
                        "This Pinocchio installation does not provide "
                        "RobotWrapper.BuildFromMJCF. Install Pinocchio >= 3.2.0."
                    )  # Ends error.

                return RobotWrapper.BuildFromMJCF(  # Builds from MuJoCo MJCF.
                    str(model_path),  # Passes MJCF path.
                )  # Ends MJCF build.

        except Exception as exc:  # Catches loading errors.
            raise RuntimeError(  # Raises clearer error.
                f"Failed to load {model_format.upper()} robot model from: {model_path}"
            ) from exc  # Keeps original exception.

        raise ValueError(f"Unsupported model format: {model_format}")  # Raises fallback error.

    def _detect_model_file_type(self, model_path: Path) -> ModelFileType:
        """
        Detects whether the model file is URDF or MJCF.
        """

        suffix = model_path.suffix.lower()  # Reads lowercase file extension.

        if suffix == ".urdf":  # Checks URDF extension.
            return "urdf"  # Returns URDF type.

        if suffix == ".xml":  # Checks XML extension.
            text_head = model_path.read_text(encoding="utf-8", errors="ignore")[:5000]  # Reads first part of XML file.

            if "<mujoco" in text_head:  # Checks for MJCF root tag.
                return "mjcf"  # Returns MJCF type.

            if "<robot" in text_head:  # Checks for URDF root tag in XML file.
                return "urdf"  # Allows XML-named URDF files.

            return "mjcf"  # Defaults .xml to MJCF because MuJoCo files usually use .xml.

        raise ValueError(  # Raises unsupported format error.
            f"Unsupported robot model file extension '{suffix}'. Use .urdf or .xml."
        )

    def _build_pinocchio_robot(
        self,
        model_path: Path,
        model_file_type: ModelFileType,
        mesh_dirs: Sequence[str],
    ) -> RobotWrapper:
        """
        Builds a Pinocchio RobotWrapper from either URDF or MJCF.
        """

        if model_file_type == "urdf":  # Checks if model is URDF.
            return RobotWrapper.BuildFromURDF(  # Loads URDF into Pinocchio.
                str(model_path),  # Passes URDF path.
                list(mesh_dirs),  # Passes mesh directories.
            )

        if model_file_type == "mjcf":  # Checks if model is MJCF.
            if not hasattr(RobotWrapper, "BuildFromMJCF"):  # Checks Pinocchio MJCF wrapper availability.
                raise RuntimeError(  # Raises clear version error.
                    "This Pinocchio Python installation does not expose "
                    "RobotWrapper.BuildFromMJCF. Update Pinocchio or use "
                    "pinocchio.mjcf.buildModel manually."
                )

            return RobotWrapper.BuildFromMJCF(  # Loads MJCF into Pinocchio.
                str(model_path),  # Passes MJCF path.
            )

        raise ValueError(f"Unsupported model file type: {model_file_type}")  # Raises impossible type error.

    def as_vector(self, value: ArrayLike, expected_size: int, name: str) -> np.ndarray:  # Converts input to vector.
        arr = np.asarray(value, dtype=float).reshape(-1)  # Converts input to flat float array.

        if arr.shape[0] != expected_size:  # Checks expected vector size.
            raise ValueError(  # Raises size error.
                f"{name} must have size {expected_size}, "
                f"but got size {arr.shape[0]}."
            )  # Ends error message.

        if not np.all(np.isfinite(arr)):  # Checks for NaN or infinity.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric validity error.

        return arr  # Returns validated vector.

    def split_state(self, x: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:  # Splits state into q and v.
        x = self.as_vector(x, self.nx, "x")  # Validates state vector.
        q = x[: self.nq]  # Extracts configuration.
        v = x[self.nq :]  # Extracts velocity.
        return q, v  # Returns q and v.

    def make_state(self, q: ArrayLike, v: ArrayLike) -> np.ndarray:  # Builds state from q and v.
        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        return np.concatenate([q, v])  # Returns concatenated state.

    def zero_configuration(self) -> np.ndarray:  # Creates zero configuration.
        return np.zeros(self.nq)  # Returns zero q.

    def zero_velocity(self) -> np.ndarray:  # Creates zero velocity.
        return np.zeros(self.nv)  # Returns zero v.

    def zero_state(self) -> np.ndarray:  # Creates zero state.
        return np.zeros(self.nx)  # Returns zero x.

    def zero_control(self) -> np.ndarray:  # Creates zero control.
        return np.zeros(self.nu)  # Returns zero u.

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
        )  # Ends error message.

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
            )  # Ends error message.

        if not np.all(np.isfinite(arr)):  # Checks finite values.
            raise ValueError(f"{name} contains NaN or infinity.")  # Raises numeric error.

        if np.any(arr <= 0.0):  # Checks positive values.
            raise ValueError(f"{name} must contain positive values.")  # Raises positivity error.

        return arr  # Returns limit vector.

    def _build_limits(self, torque_limit: float | ArrayLike, velocity_limit: Optional[float | ArrayLike]) -> RobotLimits:  # Builds robot limits.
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
        )  # Ends RobotLimits construction.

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

    def frame_jacobian(self, q: ArrayLike, reference_frame: pin.ReferenceFrame = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED) -> np.ndarray:  # Computes frame Jacobian.
        if self.end_effector_frame_id is None:  # Checks frame ID availability.
            raise RuntimeError("Frame Jacobian requires a valid end-effector frame ID.")  # Raises error.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        try:  # Tries Jacobian computation.
            pin.computeJointJacobians(self.model, self.data, q)  # Computes joint Jacobians.
            pin.updateFramePlacements(self.model, self.data)  # Updates frame placements.
            J = pin.getFrameJacobian(self.model, self.data, self.end_effector_frame_id, reference_frame)  # Gets frame Jacobian.
        except Exception as exc:  # Catches Jacobian errors.
            raise RuntimeError("Frame Jacobian computation failed.") from exc  # Raises clearer error.

        return np.asarray(J, dtype=float)  # Returns Jacobian as NumPy array.

    def ik_position_cost(self, q: ArrayLike, target_position: ArrayLike, q_regularization_reference: Optional[ArrayLike] = None, regularization_weight: float = 1e-4) -> float:  # Computes IK position cost.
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


class RobotDynamics(RobotKinematics):  # Defines dynamics subclass.
    """
    Dynamics subclass.

    Dynamics means force/torque-based motion:
    mass matrix, acceleration, gravity, Coriolis/centrifugal effects.
    """

    def dynamics(self, x: ArrayLike, u: ArrayLike) -> np.ndarray:  # Computes state derivative.
        q, v = self.split_state(x)  # Splits state into q and v.
        u = self.as_vector(u, self.nu, "u")  # Validates control.

        try:  # Tries forward dynamics.
            qdd = pin.aba(self.model, self.data, q, v, u)  # Computes acceleration using ABA.
        except Exception as exc:  # Catches dynamics errors.
            raise RuntimeError("Forward dynamics with pin.aba failed.") from exc  # Raises clearer error.

        return np.concatenate([v, np.asarray(qdd, dtype=float)])  # Returns xdot.

    def acceleration(self, q: ArrayLike, v: ArrayLike, u: ArrayLike) -> np.ndarray:  # Computes acceleration.
        q = self.as_vector(q, self.nq, "q")  # Validates q.
        v = self.as_vector(v, self.nv, "v")  # Validates v.
        u = self.as_vector(u, self.nu, "u")  # Validates u.

        try:  # Tries forward dynamics.
            qdd = pin.aba(self.model, self.data, q, v, u)  # Computes qdd.
        except Exception as exc:  # Catches acceleration errors.
            raise RuntimeError("Acceleration computation failed.") from exc  # Raises clearer error.

        return np.asarray(qdd, dtype=float)  # Returns acceleration.

    def mass_matrix(self, q: ArrayLike) -> np.ndarray:  # Computes mass matrix.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        try:  # Tries CRBA.
            M = pin.crba(self.model, self.data, q)  # Computes mass matrix.
            M = np.asarray(M, dtype=float)  # Converts to NumPy.
            M = 0.5 * (M + M.T)  # Symmetrizes mass matrix.
        except Exception as exc:  # Catches mass-matrix errors.
            raise RuntimeError("Mass matrix computation with pin.crba failed.") from exc  # Raises clearer error.

        return M  # Returns mass matrix.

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
            tau = pin.rnea(self.model, self.data, q, v, qdd)  # Computes required torque.
        except Exception as exc:  # Catches inverse-dynamics errors.
            raise RuntimeError("Inverse dynamics with pin.rnea failed.") from exc  # Raises clearer error.

        return np.asarray(tau, dtype=float)  # Returns torque.


class RobotLimitsMixin(RobotDynamics):  # Defines limits subclass.
    """
    Limits subclass.

    Contains joint-position, joint-velocity, and motor-torque limits.
    """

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
        )  # Ends boolean expression.

    def is_control_within_limits(self, u: ArrayLike) -> bool:  # Checks control limits.
        u = self.as_vector(u, self.nu, "u")  # Validates u.

        return bool(  # Converts result to Python bool.
            np.all(u >= self.limits.u_min)  # Checks lower torque/control limit.
            and np.all(u <= self.limits.u_max)  # Checks upper torque/control limit.
        )  # Ends boolean expression.


class RobotVisualization(RobotLimitsMixin):  # Defines visualization and simulation subclass.
    """
    Visualization and simulation subclass.

    Contains Gepetto display methods and MuJoCo validation/playback methods.
    """

    def init_viewer(self, load_model: bool = True) -> None:  # Initializes Gepetto viewer.
        try:  # Tries Gepetto initialization.
            self.robot.initViewer(loadModel=load_model)  # Initializes Gepetto viewer through Pinocchio.
            self.viewer_initialized = True  # Marks Gepetto viewer as initialized.
        except Exception as exc:  # Catches Gepetto errors.
            raise RuntimeError(  # Raises clearer viewer error.
                "Failed to initialize Gepetto Viewer. Check that gepetto-gui "
                "is running and gepetto.corbaserver is installed."
            ) from exc  # Keeps original exception context.

    def display(self, q: ArrayLike) -> None:  # Displays q in Gepetto.
        q = self.as_vector(q, self.nq, "q")  # Validates q.

        if not self.viewer_initialized:  # Checks Gepetto status.
            raise RuntimeError("Viewer is not initialized. Call init_viewer() first.")  # Raises missing viewer error.

        try:  # Tries Gepetto display.
            self.robot.display(q)  # Displays robot in Gepetto.
        except Exception as exc:  # Catches display errors.
            raise RuntimeError("Robot display failed.") from exc  # Raises clearer error.

    def require_mujoco(self) -> None:  # Ensures MuJoCo is installed.
        if mujoco is None:  # Checks whether MuJoCo import failed.
            raise ImportError(  # Raises clear installation error.
                "MuJoCo is not installed. Install it with: pip3 install mujoco"
            )  # Ends error message.

    def convert_urdf_to_mjcf(self, output_path: str | Path) -> Path:
        """
        Converts the robot's URDF into MJCF.

        This function first creates a MuJoCo-safe URDF with resolved mesh paths,
        then loads it into MuJoCo and saves the resulting MJCF.
        """

        self.require_mujoco()  # Ensures MuJoCo is installed and available.

        safe_urdf_path = self.create_mujoco_safe_urdf(  # Creates a temporary MuJoCo-compatible URDF.
            "mujoco_safe_robot.urdf"
        )

        return self.convert_urdf_to_mjcf_from_path(  # Converts the safe URDF into MJCF.
            input_urdf_path=safe_urdf_path,
            output_mjcf_path=output_path,
        )
    
    def create_mujoco_safe_urdf(self, output_path: str | Path,) -> Path:
        """
        Creates a copy of the URDF where package:// mesh paths are replaced
        with absolute filesystem paths that MuJoCo can understand.
        """

        output_path = Path(output_path).expanduser().resolve()  # Resolves output path.

        output_path.parent.mkdir(  # Creates output directory if necessary.
            parents=True,
            exist_ok=True,
        )

        urdf_text = self.urdf_path.read_text(  # Reads original URDF.
            encoding="utf-8"
        )

        for mesh_dir in self.mesh_dirs:  # Iterates through all configured mesh directories.

            mesh_dir = Path(mesh_dir).expanduser().resolve()  # Converts to absolute path.

            example_robot_data_root = mesh_dir / "example-robot-data"  # Constructs candidate example-robot-data path.

            if example_robot_data_root.exists():  # Checks whether example-robot-data exists.

                urdf_text = urdf_text.replace(  # Replaces example-robot-data package URI.
                    "package://example-robot-data/",
                    str(example_robot_data_root) + "/",
                )

        urdf_text = urdf_text.replace(  # Handles generic package:// URIs as a fallback.
            "package://",
            str(Path(self.mesh_dirs[0]).resolve()) + "/",
        )

        output_path.write_text(  # Writes modified URDF to disk.
            urdf_text,
            encoding="utf-8",
        )

        return output_path  # Returns path to generated URDF.
    
    def convert_urdf_to_mjcf_from_path(self,input_urdf_path: str | Path,output_mjcf_path: str | Path,) -> Path:
        """
        Converts any URDF file into MJCF using MuJoCo.
        """

        self.require_mujoco()  # Ensures MuJoCo is available.

        input_urdf_path = Path(input_urdf_path).expanduser().resolve()  # Resolves URDF path.

        output_mjcf_path = Path(output_mjcf_path).expanduser().resolve()  # Resolves MJCF output path.

        if not input_urdf_path.exists():  # Verifies URDF exists.
            raise FileNotFoundError(
                f"Input URDF file not found: {input_urdf_path}"
            )

        output_mjcf_path.parent.mkdir(  # Creates output directory if necessary.
            parents=True,
            exist_ok=True,
        )

        model = mujoco.MjModel.from_xml_path(  # Loads URDF into MuJoCo.
            str(input_urdf_path)
        )

        mujoco.mj_saveLastXML(  # Saves MuJoCo model as MJCF.
            str(output_mjcf_path),
            model,
        )

        return output_mjcf_path  # Returns generated MJCF path.

    def init_mujoco(  # Initializes MuJoCo.
        self,  # Refers to current object.
        model_path: Optional[str | Path] = None,  # Receives optional MuJoCo model path.
        render_mode: RenderMode = "none",  # Receives rendering mode.
    ) -> None:  # Returns nothing.

        self.require_mujoco()  # Ensures MuJoCo is installed.

        if model_path is None:  # Checks whether model path was omitted.
            model_path = self.model_path  # Uses same model file used by Pinocchio.

        self.mujoco_source_path = Path(model_path).expanduser().resolve()  # Stores resolved MuJoCo source path.

        if not self.mujoco_source_path.exists():  # Checks source file exists.
            raise FileNotFoundError(f"MuJoCo model file not found: {self.mujoco_source_path}")  # Raises file error.

        self.mujoco_model = mujoco.MjModel.from_xml_path(  # Loads URDF or MJCF into MuJoCo.
            str(self.mujoco_source_path)
        )  # Ends MuJoCo model loading.

        self.mujoco_data = mujoco.MjData(self.mujoco_model)  # Creates MuJoCo data object.

        self.mujoco_initialized = True  # Marks MuJoCo as initialized.

        if render_mode == "viewer":  # Checks whether viewer should be opened.
            self.mujoco_viewer = mujoco.viewer.launch_passive(  # Opens passive MuJoCo viewer.
                self.mujoco_model,  # Passes MuJoCo model.
                self.mujoco_data,  # Passes MuJoCo data.
            )  # Ends viewer launch.

    def close_mujoco_viewer(self) -> None:  # Closes MuJoCo viewer if open.
        if self.mujoco_viewer is not None:  # Checks viewer handle exists.
            self.mujoco_viewer.close()  # Closes viewer.
            self.mujoco_viewer = None  # Clears viewer handle.

    def _require_mujoco_initialized(self) -> None:  # Ensures MuJoCo model/data exists.
        if not self.mujoco_initialized or self.mujoco_model is None or self.mujoco_data is None:  # Checks status.
            raise RuntimeError("MuJoCo is not initialized. Call init_mujoco() first.")  # Raises error.

    def assert_mujoco_pinocchio_dimensions(self) -> None:  # Checks basic Pinocchio-MuJoCo dimension compatibility.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.

        if self.mujoco_model.nq != self.nq:  # Checks configuration dimensions.
            raise ValueError(f"Dimension mismatch: Pinocchio nq={self.nq}, MuJoCo nq={self.mujoco_model.nq}")  # Raises nq mismatch.

        if self.mujoco_model.nv != self.nv:  # Checks velocity dimensions.
            raise ValueError(f"Dimension mismatch: Pinocchio nv={self.nv}, MuJoCo nv={self.mujoco_model.nv}")  # Raises nv mismatch.

    def mujoco_set_state(self, q: ArrayLike, v: Optional[ArrayLike] = None) -> None:  # Sets MuJoCo qpos and qvel.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.
        self.assert_mujoco_pinocchio_dimensions()  # Ensures dimensions match.

        q = self.as_vector(q, self.nq, "q")  # Validates q.

        if v is None:  # Checks whether velocity was omitted.
            v = np.zeros(self.nv)  # Uses zero velocity.
        else:  # Handles provided velocity.
            v = self.as_vector(v, self.nv, "v")  # Validates v.

        self.mujoco_data.qpos[:] = q  # Writes q into MuJoCo qpos.
        self.mujoco_data.qvel[:] = v  # Writes v into MuJoCo qvel.
        mujoco.mj_forward(self.mujoco_model, self.mujoco_data)  # Updates MuJoCo derived quantities.

    def mujoco_get_state(self) -> Tuple[np.ndarray, np.ndarray]:  # Gets MuJoCo qpos and qvel.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.
        q = np.asarray(self.mujoco_data.qpos, dtype=float).copy()  # Copies MuJoCo qpos.
        v = np.asarray(self.mujoco_data.qvel, dtype=float).copy()  # Copies MuJoCo qvel.
        return q, v  # Returns q and v.

    def mujoco_forward(self) -> None:  # Runs MuJoCo forward computation without time stepping.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.
        mujoco.mj_forward(self.mujoco_model, self.mujoco_data)  # Computes derived quantities.

    def mujoco_step(self, u: Optional[ArrayLike] = None, n_steps: int = 1) -> None:  # Steps MuJoCo simulation.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.

        if u is not None:  # Checks whether control is provided.
            u = np.asarray(u, dtype=float).reshape(-1)  # Converts control to flat array.
            if u.shape[0] != self.mujoco_model.nu:  # Checks MuJoCo control size.
                raise ValueError(f"u must have size {self.mujoco_model.nu}, but got {u.shape[0]}.")  # Raises size error.
            self.mujoco_data.ctrl[:] = u  # Writes control into MuJoCo.

        for _ in range(int(n_steps)):  # Loops over simulation steps.
            mujoco.mj_step(self.mujoco_model, self.mujoco_data)  # Advances MuJoCo physics.

        if self.mujoco_viewer is not None:  # Checks whether viewer exists.
            self.mujoco_viewer.sync()  # Synchronizes viewer.

    def mujoco_display(self, q: ArrayLike, v: Optional[ArrayLike] = None) -> None:  # Displays one configuration in MuJoCo.
        self.mujoco_set_state(q, v)  # Sets MuJoCo state.
        if self.mujoco_viewer is not None:  # Checks whether viewer exists.
            self.mujoco_viewer.sync()  # Updates viewer.

    def mujoco_play_trajectory(self, q_traj: Sequence[ArrayLike], v_traj: Optional[Sequence[ArrayLike]] = None, dt: float = 0.02, realtime: bool = True) -> None:  # Plays trajectory in MuJoCo.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.

        for k, q in enumerate(q_traj):  # Iterates over trajectory configurations.
            v = None if v_traj is None else v_traj[k]  # Selects matching velocity if available.
            self.mujoco_display(q, v)  # Displays current state.
            if realtime:  # Checks whether playback should sleep.
                time.sleep(float(dt))  # Sleeps to approximate real-time playback.

    def mujoco_rollout(self, q0: ArrayLike, v0: ArrayLike, u_traj: Sequence[ArrayLike], n_substeps: int = 1) -> Tuple[np.ndarray, np.ndarray]:  # Runs MuJoCo rollout.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.
        self.mujoco_set_state(q0, v0)  # Sets initial state.

        q_hist = []  # Creates list for q history.
        v_hist = []  # Creates list for v history.

        q, v = self.mujoco_get_state()  # Reads initial state.
        q_hist.append(q)  # Stores initial q.
        v_hist.append(v)  # Stores initial v.

        for u in u_traj:  # Iterates over control trajectory.
            self.mujoco_step(u=u, n_steps=n_substeps)  # Applies control and steps simulation.
            q, v = self.mujoco_get_state()  # Reads new state.
            q_hist.append(q)  # Stores q.
            v_hist.append(v)  # Stores v.

        return np.asarray(q_hist), np.asarray(v_hist)  # Returns rollout trajectories.

    def mujoco_validate_trajectory(self, q_ref: Sequence[ArrayLike], v_ref: Optional[Sequence[ArrayLike]] = None, u_traj: Optional[Sequence[ArrayLike]] = None, n_substeps: int = 1, base_height_index: Optional[int] = None, fall_height_threshold: Optional[float] = None) -> MujocoValidationResult:  # Validates trajectory in MuJoCo.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.

        q_ref_arr = np.asarray(q_ref, dtype=float)  # Converts q reference trajectory to array.

        if q_ref_arr.ndim != 2 or q_ref_arr.shape[1] != self.nq:  # Checks q trajectory shape.
            raise ValueError(f"q_ref must have shape (N, {self.nq}).")  # Raises q shape error.

        if v_ref is None:  # Checks whether velocity reference is omitted.
            v_ref_arr = np.zeros((q_ref_arr.shape[0], self.nv))  # Uses zero velocity reference.
        else:  # Handles provided velocity reference.
            v_ref_arr = np.asarray(v_ref, dtype=float)  # Converts velocity reference to array.
            if v_ref_arr.ndim != 2 or v_ref_arr.shape[1] != self.nv:  # Checks velocity trajectory shape.
                raise ValueError(f"v_ref must have shape (N, {self.nv}).")  # Raises velocity shape error.

        if u_traj is None:  # Checks whether controls are omitted.
            self.mujoco_play_trajectory(q_ref_arr, v_ref_arr, realtime=False)  # Performs playback-only validation.
            q_sim = q_ref_arr.copy()  # Stores reference as simulated q for playback-only mode.
            v_sim = v_ref_arr.copy()  # Stores reference as simulated v for playback-only mode.
        else:  # Handles true MuJoCo physics rollout.
            q0 = q_ref_arr[0]  # Gets initial reference q.
            v0 = v_ref_arr[0]  # Gets initial reference v.
            q_sim, v_sim = self.mujoco_rollout(q0, v0, u_traj, n_substeps=n_substeps)  # Runs rollout.

        min_len = min(q_sim.shape[0], q_ref_arr.shape[0])  # Gets common trajectory length.
        q_error = q_sim[:min_len] - q_ref_arr[:min_len]  # Computes q tracking error.
        tracking_error_rms = float(np.sqrt(np.mean(q_error * q_error)))  # Computes RMS q error.
        final_q_error_norm = float(np.linalg.norm(q_error[min_len - 1]))  # Computes final q error norm.

        fell_below_height = None  # Initializes fall flag.

        if base_height_index is not None and fall_height_threshold is not None:  # Checks whether fall test is requested.
            heights = q_sim[:, int(base_height_index)]  # Extracts base-height coordinate.
            fell_below_height = bool(np.any(heights < float(fall_height_threshold)))  # Checks fall threshold.

        final_time = float(self.mujoco_data.time)  # Reads final MuJoCo simulation time.

        return MujocoValidationResult(  # Returns validation result object.
            q_sim=q_sim,  # Stores simulated q.
            v_sim=v_sim,  # Stores simulated v.
            q_ref=q_ref_arr,  # Stores reference q.
            v_ref=v_ref_arr,  # Stores reference v.
            tracking_error_rms=tracking_error_rms,  # Stores RMS tracking error.
            final_q_error_norm=final_q_error_norm,  # Stores final q error.
            fell_below_height=fell_below_height,  # Stores fall flag.
            final_time=final_time,  # Stores final time.
        )  # Ends result construction.


class RobotModelPinocchio(RobotVisualization):  # Defines final robot class.
    """
    Final superclass used by the rest of the trajectory-optimization code.

    It inherits Pinocchio model loading, kinematics, dynamics, limits,
    Gepetto visualization, and MuJoCo validation/playback functionality.
    """

    pass  # Keeps final class behavior inherited from parent classes.
