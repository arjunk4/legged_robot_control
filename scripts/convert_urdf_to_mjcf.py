from pathlib import Path
import argparse
import mujoco


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--urdf",
        required=True,
        help="Path to input URDF file.",
    )

    parser.add_argument(
        "--xml",
        required=True,
        help="Path to output MJCF XML file.",
    )

    args = parser.parse_args()

    urdf_path = Path(args.urdf).expanduser().resolve()

    xml_path = Path(args.xml).expanduser().resolve()

    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    xml_path.parent.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(urdf_path))

    mujoco.mj_saveLastXML(str(xml_path), model)

    print(f"Converted URDF to MJCF:")
    print(f"  URDF: {urdf_path}")
    print(f"  MJCF: {xml_path}")


if __name__ == "__main__":
    main()