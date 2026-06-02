from pathlib import Path  # Imports Path for file handling.
import tempfile  # Imports tempfile for temporary test directories.
import numpy as np  # Imports NumPy for vectors and arrays.

from traj_opt.robot_model_pinocchio import RobotModelPinocchio  # Imports updated model-agnostic robot class.


def write_test_mjcf(path: Path) -> None:  # Defines helper to write a minimal MJCF robot.
    path.write_text(  # Writes MJCF text to disk.
        """<mujoco model="one_joint_mjcf_robot">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom name="base_geom" type="box" size="0.05 0.05 0.05" mass="1.0"/>
      <body name="link1" pos="0 0 0">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-3.14 3.14" limited="true"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 1 0 0" size="0.03" mass="1.0"/>
        <site name="ee_site" pos="1 0 0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="joint1_motor" joint="joint1" gear="1" ctrlrange="-10 10" ctrllimited="true"/>
  </actuator>
</mujoco>
""",  # Ends MJCF string.
        encoding="utf-8",  # Uses UTF-8 encoding.
    )  # Ends file write.


def main() -> None:  # Defines main verification routine.
    with tempfile.TemporaryDirectory() as tmp_dir:  # Creates temporary directory.
        tmp_path = Path(tmp_dir)  # Converts temporary directory to Path.
        mjcf_path = tmp_path / "one_joint_robot.xml"  # Defines test MJCF path.

        write_test_mjcf(mjcf_path)  # Writes minimal MJCF robot.

        robot = RobotModelPinocchio(  # Creates robot from MJCF.
            model_path=mjcf_path,  # Uses MJCF as the master model file.
            mesh_dirs=[tmp_path],  # Gives local mesh path, though this test has no meshes.
            end_effector_name="ee_site",  # Uses MJCF site parsed as end-effector frame if available.
            torque_limit=10.0,  # Sets torque limit.
        )  # Ends robot construction.

        print("Pinocchio MJCF import and robot construction: OK")  # Prints Pinocchio success.

        robot.print_summary()  # Prints model summary.

        q = np.array([0.2])  # Defines test configuration.

        v = np.array([0.0])  # Defines test velocity.

        u = np.array([0.0])  # Defines test control.

        ee_pos = robot.end_effector_position(q)  # Computes Pinocchio end-effector position.

        print("Pinocchio forward kinematics from MJCF: OK")  # Prints FK success.

        print("End-effector position:", ee_pos)  # Prints end-effector position.

        qdd = robot.acceleration(q, v, u)  # Computes Pinocchio forward dynamics.

        print("Pinocchio dynamics from MJCF: OK")  # Prints dynamics success.

        print("Acceleration:", qdd)  # Prints acceleration.

        robot.init_mujoco(  # Initializes MuJoCo from same MJCF.
            model_path=mjcf_path,  # Uses same MJCF file.
            render_mode="none",  # Runs headless inside Docker.
        )  # Ends MuJoCo initialization.

        print("MuJoCo initialization from same MJCF: OK")  # Prints MuJoCo success.

        robot.assert_mujoco_pinocchio_dimensions()  # Checks nq/nv compatibility.

        print("Pinocchio-MuJoCo dimension check: OK")  # Prints dimension success.

        robot.mujoco_set_state(q, v)  # Sets MuJoCo state.

        q_mj, v_mj = robot.mujoco_get_state()  # Reads MuJoCo state.

        print("MuJoCo state set/get: OK")  # Prints state success.

        print("MuJoCo q:", q_mj)  # Prints MuJoCo q.

        print("MuJoCo v:", v_mj)  # Prints MuJoCo v.

        q_traj = np.linspace(0.0, 0.5, 20).reshape(-1, 1)  # Creates simple q trajectory.

        v_traj = np.zeros_like(q_traj)  # Creates zero velocity trajectory.

        result = robot.mujoco_validate_trajectory(  # Runs playback-only validation.
            q_ref=q_traj,  # Passes reference q trajectory.
            v_ref=v_traj,  # Passes reference v trajectory.
            u_traj=None,  # Uses playback-only mode.
        )  # Ends validation call.

        print("MuJoCo playback validation using MJCF: OK")  # Prints validation success.

        print("Tracking RMS error:", result.tracking_error_rms)  # Prints RMS tracking error.

        u_traj = np.zeros((10, robot.mujoco_model.nu))  # Creates zero-control trajectory.

        q_sim, v_sim = robot.mujoco_rollout(  # Runs MuJoCo physics rollout.
            q0=q,  # Passes initial q.
            v0=v,  # Passes initial v.
            u_traj=u_traj,  # Passes zero controls.
        )  # Ends rollout.

        print("MuJoCo rollout using MJCF: OK")  # Prints rollout success.

        print("Rollout q shape:", q_sim.shape)  # Prints rollout q shape.

        print("Rollout v shape:", v_sim.shape)  # Prints rollout v shape.

        robot.close_mujoco_viewer()  # Closes viewer if opened.

        print("All MJCF verification checks passed.")  # Prints final success.


if __name__ == "__main__":  # Runs only when executed as a script.
    main()  # Calls main function.