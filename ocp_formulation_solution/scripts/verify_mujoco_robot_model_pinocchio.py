from pathlib import Path  # Imports Path for file handling.
import tempfile  # Imports tempfile for creating temporary test folders.
import numpy as np  # Imports NumPy for vectors and arrays.

from robot_model_pinocchio import RobotModelPinocchio  # Imports your updated robot class.


def write_test_urdf(path: Path) -> None:  # Defines a helper function to create a minimal URDF.
    path.write_text(  # Writes URDF text to disk.
        """<?xml version="1.0"?>
<robot name="one_joint_robot">
  <link name="base">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="link1">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <visual>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="1.0 0.05 0.05"/>
      </geometry>
    </visual>
    <collision>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="1.0 0.05 0.05"/>
      </geometry>
    </collision>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10.0" velocity="5.0"/>
  </joint>
</robot>
""",  # Ends URDF string.
        encoding="utf-8",  # Uses UTF-8 encoding.
    )  # Ends file write.


def main() -> None:  # Defines main verification routine.
    with tempfile.TemporaryDirectory() as tmp_dir:  # Creates temporary folder.
        tmp_path = Path(tmp_dir)  # Converts temp folder to Path.
        urdf_path = tmp_path / "one_joint_robot.urdf"  # Defines test URDF path.
        mjcf_path = tmp_path / "one_joint_robot_mujoco.xml"  # Defines generated MJCF path.

        write_test_urdf(urdf_path)  # Writes test URDF.

        robot = RobotModelPinocchio(  # Creates robot object.
            urdf_path=urdf_path,  # Passes URDF path.
            mesh_dirs=[tmp_path],  # Passes temporary mesh directory.
            end_effector_name="link1",  # Uses link1 as end-effector frame.
            torque_limit=10.0,  # Sets torque limit.
        )  # Ends robot construction.

        print("Pinocchio import and robot construction: OK")  # Prints Pinocchio success.
        robot.print_summary()  # Prints robot summary.

        q = np.array([0.2])  # Defines test configuration.
        v = np.array([0.0])  # Defines test velocity.
        u = np.array([0.0])  # Defines test control.

        ee_pos = robot.end_effector_position(q)  # Computes end-effector position.
        print("Pinocchio forward kinematics: OK")  # Prints kinematics success.
        print("End-effector position:", ee_pos)  # Prints end-effector position.

        qdd = robot.acceleration(q, v, u)  # Computes Pinocchio acceleration.
        print("Pinocchio dynamics: OK")  # Prints dynamics success.
        print("Acceleration:", qdd)  # Prints acceleration.

        generated_path = robot.convert_urdf_to_mjcf(mjcf_path)  # Converts URDF to MJCF.
        print("URDF to MJCF conversion: OK")  # Prints conversion success.
        print("Generated MJCF:", generated_path)  # Prints generated path.

        robot.init_mujoco(model_path=generated_path, render_mode="none")  # Initializes MuJoCo headlessly.
        print("MuJoCo initialization: OK")  # Prints MuJoCo init success.

        robot.assert_mujoco_pinocchio_dimensions()  # Checks dimension compatibility.
        print("Pinocchio-MuJoCo dimension check: OK")  # Prints dimension-check success.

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

        print("MuJoCo playback validation: OK")  # Prints playback validation success.
        print("Tracking RMS error:", result.tracking_error_rms)  # Prints RMS tracking error.

        if robot.mujoco_model.nu > 0:  # Checks whether MuJoCo model has actuators.
            u_traj = np.zeros((10, robot.mujoco_model.nu))  # Creates zero-control trajectory.
            q_sim, v_sim = robot.mujoco_rollout(q, v, u_traj)  # Runs MuJoCo rollout.
            print("MuJoCo rollout: OK")  # Prints rollout success.
            print("Rollout q shape:", q_sim.shape)  # Prints q rollout shape.
            print("Rollout v shape:", v_sim.shape)  # Prints v rollout shape.
        else:  # Handles URDF model without actuators.
            print("MuJoCo rollout skipped: model has no actuators.")  # Prints skip message.

        robot.close_mujoco_viewer()  # Closes viewer if opened.
        print("All verification checks passed.")  # Prints final success.


if __name__ == "__main__":  # Runs main only when script is executed directly.
    main()  # Calls main function.