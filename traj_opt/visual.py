from __future__ import annotations  # Enables modern type hints inside this file.

from dataclasses import dataclass  # Imports dataclass for structured result containers.
from pathlib import Path  # Imports Path for robust path handling.
from typing import Optional, Sequence, Tuple, Literal  # Imports typing utilities.
import time  # Imports time for real-time playback pauses.

import numpy as np  # Imports NumPy for vector and matrix operations.


try:  # Tries to import MuJoCo.
    import mujoco  # Imports MuJoCo Python bindings.
except ImportError:  # Allows this file to still work without MuJoCo.
    mujoco = None  # Stores None if MuJoCo is not installed.

try:  # Tries to import MuJoCo viewer separately.
    import mujoco.viewer  # Imports MuJoCo viewer module.
except Exception:  # Allows headless systems to still import this file.
    pass  # Does nothing if viewer import is unavailable.


ArrayLike = Sequence[float] | np.ndarray  # Defines type-alias for arrays. Lets your functions accept either lists or NumPy arrays.
ModelFileType = Literal["urdf", "mjcf"]  # Defines supported robot model file formats.
RenderMode = Literal["none", "viewer"]  # Defines supported rendering modes for simulation playback.


class GepettoViewer:  # Defines Gepetto Viewer visualization functions.
    """
    Gepetto Viewer subclass.

    Contains only Gepetto display methods.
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


class MujocoSuper:
    """
    MuJoCo superclass.

    Contains common MuJoCo setup, model loading, state, quaternion-conversion,
    URDF/MJCF conversion, contact-force packing, and contact-geometry utilities.
    """

    def __init__(self, *args, **kwargs) -> None:  # Initializes shared MuJoCo state variables.
        super().__init__(*args, **kwargs)
        '''
        RobotVisualization will eventually be part of a larger class chain like:
            RobotModelPinocchio
            ├── RobotModelBase
            ├── RobotKinematics
            ├── RobotDynamics
            ├── RobotLimitsMixin
            └── RobotVisualization
        '''
        self.mujoco_model = None  # Stores MuJoCo model after init_mujoco().
        self.mujoco_data = None  # Stores MuJoCo simulation data after init_mujoco().
        self.mujoco_viewer = None  # Stores MuJoCo viewer handle if viewer mode is used.
        self.mujoco_initialized = False  # Tracks whether MuJoCo has been initialized.
        self.mujoco_source_path = None  # Stores the resolved MuJoCo model path.

    def require_mujoco(self) -> None:  # Ensures MuJoCo is installed.
        if mujoco is None:  # Checks whether MuJoCo import failed.
            raise ImportError(  # Raises clear installation error.
                "MuJoCo is not installed. Install it with: pip3 install mujoco"
            )  # Ends error message.

    def init_mujoco(
        self,
        model_path: Optional[str | Path] = None,
        render_mode: RenderMode = "none",
    ) -> None:
        '''
        You may not want to open MuJoCo every time the robot object is created, so this function is separate from __init__.
        Call this when you want to load the model into MuJoCo and optionally open the viewer.
        '''
        self.require_mujoco()  # Ensures MuJoCo is installed.

        if model_path is None:  # Checks whether model path was omitted.
            model_path = self.model_path  # Uses same model file used by Pinocchio.

        self.mujoco_source_path = Path(model_path).expanduser().resolve()  # Stores resolved MuJoCo source path.

        if not self.mujoco_source_path.exists():  # Checks source file exists.
            raise FileNotFoundError(f"MuJoCo model file not found: {self.mujoco_source_path}")  # Raises file error.

        self.mujoco_model = mujoco.MjModel.from_xml_path(  # Loads URDF or MJCF into MuJoCo.
            str(self.mujoco_source_path)
        )

        self.mujoco_data = mujoco.MjData(self.mujoco_model)  # Creates MuJoCo data object.

        self.mujoco_initialized = True  # Marks MuJoCo as initialized.

        if render_mode == "viewer":  # Checks whether viewer should be opened.
            self.mujoco_viewer = mujoco.viewer.launch_passive(  # Opens passive MuJoCo viewer.
                self.mujoco_model,  # Passes MuJoCo model.
                self.mujoco_data,  # Passes MuJoCo data.
            )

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

    def mujoco_qpos_to_pinocchio_q(self, q_mj: np.ndarray) -> np.ndarray:  # Converts MuJoCo qpos to Pinocchio q.
        q_pin = q_mj.copy()  # Creates a copy for quaternion convention conversion.

        q_pin[3] = q_mj[4]  # Maps MuJoCo qx into Pinocchio qx.
        q_pin[4] = q_mj[5]  # Maps MuJoCo qy into Pinocchio qy.
        q_pin[5] = q_mj[6]  # Maps MuJoCo qz into Pinocchio qz.
        q_pin[6] = q_mj[3]  # Maps MuJoCo qw into Pinocchio qw.

        return q_pin  # Returns configuration in Pinocchio convention.

    def pinocchio_q_to_mujoco_qpos(self, q_pin: np.ndarray) -> np.ndarray:  # Converts Pinocchio q to MuJoCo qpos.
        q_mj = q_pin.copy()  # Creates a copy for quaternion convention conversion.

        q_mj[3] = q_pin[6]  # Maps Pinocchio qw into MuJoCo qw.
        q_mj[4] = q_pin[3]  # Maps Pinocchio qx into MuJoCo qx.
        q_mj[5] = q_pin[4]  # Maps Pinocchio qy into MuJoCo qy.
        q_mj[6] = q_pin[5]  # Maps Pinocchio qz into MuJoCo qz.

        return q_mj  # Returns configuration in MuJoCo convention.

    def get_mujoco_home_qpos(self, model_path: Optional[str | Path] = None) -> np.ndarray:  # Gets MuJoCo home qpos.
        self.require_mujoco()  # Ensures MuJoCo is installed.

        if model_path is None:  # Checks whether model path was omitted.
            model_path = self.model_path  # Uses same model file used by Pinocchio.

        model = mujoco.MjModel.from_xml_path(  # Loads the MuJoCo model from the MJCF/URDF file.
            str(Path(model_path).expanduser().resolve())  # Resolves model path before loading.
        )  # This provides access to nq, nv, actuators, keyframes, bodies, joints, contacts, etc.

        if model.nkey > 0:  # Checks whether the MJCF contains at least one keyframe.
            return model.key_qpos[0].copy()  # Returns the first stored keyframe configuration.

        q = np.zeros(model.nq)  # Allocates a default configuration vector.
        q[2] = 0.30  # Sets base height above the ground.
        q[3] = 1.0  # Creates an identity MuJoCo quaternion [qw, qx, qy, qz].
        return q  # Returns the MuJoCo home configuration.

    def get_pinocchio_home_q(self, model_path: Optional[str | Path] = None) -> np.ndarray:  # Gets home q in Pinocchio convention.
        q_mj = self.get_mujoco_home_qpos(model_path=model_path)  # Obtains the MuJoCo-format home configuration.

        return self.mujoco_qpos_to_pinocchio_q(q_mj)  # Converts MuJoCo ordering into Pinocchio ordering.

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

    def convert_urdf_to_mjcf(self, output_path: str | Path) -> Path:  # Converts current URDF to MJCF.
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

    def create_mujoco_safe_urdf(self, output_path: str | Path) -> Path:  # Creates URDF with MuJoCo-safe mesh paths.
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

    def convert_urdf_to_mjcf_from_path(  # Converts any given URDF into MJCF.
        self,  # Refers to current object.
        input_urdf_path: str | Path,  # Receives input URDF path.
        output_mjcf_path: str | Path,  # Receives output MJCF path.
    ) -> Path:  # Returns generated MJCF path.
        """
        Converts any URDF file into MJCF using MuJoCo.
        """

        self.require_mujoco()  # Ensures MuJoCo is available.

        input_urdf_path = Path(input_urdf_path).expanduser().resolve()  # Resolves URDF path.

        output_mjcf_path = Path(output_mjcf_path).expanduser().resolve()  # Resolves MJCF output path.

        if not input_urdf_path.exists():  # Verifies URDF exists.
            raise FileNotFoundError(  # Raises file-not-found error.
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

    def unpack_contact_forces(  # Converts flat lambda vector into foot-force dictionary.
        self,  # Refers to current robot object.
        lambda_flat: ArrayLike,  # Receives flat contact force vector.
    ) -> dict[str, np.ndarray]:  # Returns foot_name -> 3D force.

        expected_size = 3 * self.number_of_contacts  # Computes expected lambda size.

        lambda_flat = self.as_vector(lambda_flat, expected_size, "lambda_flat")  # Validates lambda vector.

        contact_forces = {}  # Creates output dictionary.

        for i, foot_name in enumerate(self.contact_frame_names):  # Iterates through feet.

            start = 3 * i  # Computes start index.

            stop = start + 3  # Computes stop index.

            contact_forces[foot_name] = lambda_flat[start:stop]  # Stores 3D foot force.

        return contact_forces  # Returns force dictionary.

    def pack_contact_forces(  # Converts foot-force dictionary into flat lambda vector.
        self,  # Refers to current robot object.
        contact_forces: dict[str, ArrayLike],  # Receives foot_name -> 3D force.
    ) -> np.ndarray:  # Returns flat lambda vector.

        lambda_list = []  # Creates list of force vectors.

        for foot_name in self.contact_frame_names:  # Uses fixed registered foot order.

            force = contact_forces.get(foot_name, np.zeros(3))  # Uses zero if foot missing.

            lambda_list.append(self.as_vector(force, 3, f"lambda_{foot_name}"))  # Adds validated force.

        return np.concatenate(lambda_list)  # Returns flat vector.

    def foot_height(  # Computes foot height above flat ground.
        self,  # Refers to current robot object.
        q: ArrayLike,  # Receives configuration.
        foot_name: str,  # Receives foot name.
        ground_height: float = 0.0,  # Receives flat ground z height.
    ) -> float:  # Returns scalar foot height.

        p = self.foot_position(q, foot_name)  # Computes foot position.

        return float(p[2] - ground_height)  # Returns z height relative to ground.


class MujocoPlayback(MujocoSuper):  # Defines MuJoCo playback-only functionality.
    """
    MuJoCo playback subclass.

    Contains functions where MuJoCo only displays/animates the robot
    without feeding simulation physics back into the robot trajectory.
    """

    def __init__(self, *args, **kwargs) -> None:  # Initializes MuJoCo playback functionality.
        super().__init__(*args, **kwargs)  # Calls MujocoSuper.__init__ through Python MRO.

    def mujoco_display(self, q: ArrayLike, v: Optional[ArrayLike] = None) -> None:  # Displays one configuration in MuJoCo.
        self.mujoco_set_state(q, v)  # Sets MuJoCo state.
        if self.mujoco_viewer is not None:  # Checks whether viewer exists.
            self.mujoco_viewer.sync()  # Updates viewer.

    def mujoco_play_trajectory(  # Plays trajectory in MuJoCo.
        self,  # Refers to current object.
        q_traj: Sequence[ArrayLike],  # Receives configuration trajectory.
        v_traj: Optional[Sequence[ArrayLike]] = None,  # Receives optional velocity trajectory.
        dt: float = 0.02,  # Receives playback timestep.
        realtime: bool = True,  # Receives whether to sleep between frames.
    ) -> None:  # Returns nothing.
        self._require_mujoco_initialized()  # Ensures MuJoCo is initialized.

        for k, q in enumerate(q_traj):  # Iterates over trajectory configurations.
            v = None if v_traj is None else v_traj[k]  # Selects matching velocity if available.
            self.mujoco_display(q, v)  # Displays current state.
            if realtime:  # Checks whether playback should sleep.
                time.sleep(float(dt))  # Sleeps to approximate real-time playback.

    def playback_in_mujoco(  # Plays a planned trajectory in MuJoCo viewer.
        self,  # Refers to current robot object.
        q_ref: np.ndarray,  # Receives reference configuration trajectory.
        v_ref: np.ndarray,  # Receives reference velocity trajectory.
        dt: float,  # Receives playback timestep.
        model_path: Optional[str | Path] = None,  # Receives optional model path.
    ) -> None:  # Returns nothing.
        self.init_mujoco(  # Initializes MuJoCo.
            model_path=model_path,  # Uses provided model path or self.model_path.
            render_mode="viewer",  # Opens MuJoCo viewer.
        )

        self.assert_mujoco_pinocchio_dimensions()  # Checks Pinocchio and MuJoCo dimensions.

        self.mujoco_play_trajectory(  # Plays reference trajectory.
            q_traj=q_ref,  # Passes reference configurations.
            v_traj=v_ref,  # Passes reference velocities.
            dt=dt,  # Passes timestep.
            realtime=True,  # Plays in approximate real time.
        )

        input("Playback complete. Press Enter to close viewer...")  # Pauses execution so the user can inspect the viewer.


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
'''
Instead of writing this manually:
class MujocoValidationResult:
    def __init__(self, q_sim, v_sim, q_ref, v_ref, tracking_error_rms, final_q_error_norm, fell_below_height, final_time):
        self.q_sim = q_sim
        self.v_sim = v_sim
        self.q_ref = q_ref
        self.v_ref = v_ref
        self.tracking_error_rms = tracking_error_rms
        self.final_q_error_norm = final_q_error_norm
        self.fell_below_height = fell_below_height
        self.final_time = final_time

So that instead of returning a loose tuple like: return q_sim, v_sim, q_ref, v_ref, error, fell, final_time
you return one structured object: return MujocoValidationResult(...) in functions
'''


class MujocoPhysics(MujocoPlayback):  # Defines MuJoCo physics, rollout, and validation functionality.
    """
    MuJoCo physics subclass.

    Contains functions that actually step MuJoCo physics, apply controls,
    simulate the robot, and validate references against simulated motion.
    """

    def __init__(self, *args, **kwargs) -> None:  # Initializes MuJoCo physics functionality.
        super().__init__(*args, **kwargs)  # Calls MujocoPlayback.__init__ through Python MRO.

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

    def mujoco_rollout(  # Runs MuJoCo rollout under a control sequence.
        self,  # Refers to current object.
        q0: ArrayLike,  # Receives initial configuration.
        v0: ArrayLike,  # Receives initial velocity.
        u_traj: Sequence[ArrayLike],  # Receives control trajectory.
        n_substeps: int = 1,  # Receives number of MuJoCo steps per control node.
    ) -> Tuple[np.ndarray, np.ndarray]:  # Returns q and v simulation histories.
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

    def mujoco_validate_trajectory(  # Validates trajectory in MuJoCo.
        self,  # Refers to current object.
        q_ref: Sequence[ArrayLike],  # Receives reference configuration trajectory.
        v_ref: Optional[Sequence[ArrayLike]] = None,  # Receives optional reference velocity trajectory.
        u_traj: Optional[Sequence[ArrayLike]] = None,  # Receives optional control trajectory.
        n_substeps: int = 1,  # Receives number of MuJoCo physics steps per control node.
        base_height_index: Optional[int] = None,  # Receives index for base height check.
        fall_height_threshold: Optional[float] = None,  # Receives fall threshold height.
    ) -> MujocoValidationResult:  # Returns validation result.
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
        )
    

class RobotVisualization(
    MujocoPhysics,
    GepettoViewer,
):
    """
    Visualization superclass.

    Combines:

    ├── GepettoViewer
    │     ├── init_viewer()
    │     └── display()
    │
    └── MujocoPhysics
          ├── MujocoPlayback
          │     ├── mujoco_display()
          │     ├── mujoco_play_trajectory()
          │     └── playback_in_mujoco()
          │
          └── MujocoSuper
                ├── init_mujoco()
                ├── mujoco_set_state()
                ├── mujoco_get_state()
                ├── mujoco_forward()
                ├── quaternion conversions
                ├── URDF → MJCF conversion
                ├── contact-force utilities
                └── foot-height utilities

    This class exists purely as an organizational layer.

    RobotModelPinocchio can inherit from RobotVisualization
    and automatically obtain all Gepetto and MuJoCo
    visualization functionality.
    """

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        """
        Initializes all visualization-related parent classes.

        Initialization order follows Python's
        Method Resolution Order (MRO):

            RobotVisualization
                    ↓
            MujocoPhysics
                    ↓
            MujocoPlayback
                    ↓
            MujocoSuper
                    ↓
            GepettoViewer
                    ↓
            object
        """

        super().__init__(
            *args,
            **kwargs,
        )