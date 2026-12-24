"""Height of the pelvis above the motion-capture rigid body, from a standing run's tick record.

``--mocap-mount X Y Z`` needs the pelvis origin in the rigid body's frame. X and Y come from a tape
measure; this prints Z from a run in which the robot stood still on flat feet (the hold of
``stand_home``: reference frames 200 to 600), two ways:

  * from the robot's joint angles: the pelvis height that the leg kinematics give with the lowest
    point of the feet on the floor, minus the rigid body's height. Use this one.
  * from the reference: the reference pelvis height minus the rigid body's height. It assumes the
    robot stands exactly as the reference; on the first session the robot stood 9 mm lower.

The rigid body's height is the recorded pelvis height without the mount Z the run was started with,
so the record of any run works, whatever ``--mocap-mount`` it used.

    python tools/mocap_mount_height.py outputs/robot_logs/<run>
"""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mimic2real.deploy.tick_recorder import load_record

G1_MODEL = ROOT / "third_party/RoboJuDo-Plus/assets/robots/g1/g1_29dof_rev_1_0.xml"
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
ODOM_TRACKED = 6  # the tick had a tracked pose within the timeout


class PelvisAboveFeet:
    """Pelvis height above the lowest point of the feet, from joint angles and the pelvis tilt."""

    def __init__(self, joint_names, model_path=G1_MODEL):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.qpos_address = [int(self.model.joint(name).qposadr[0]) for name in joint_names]
        feet = {self.model.body(name).id for name in FOOT_BODIES}
        self.foot_meshes = []
        for geom in range(self.model.ngeom):
            if self.model.geom_bodyid[geom] in feet and self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[geom]
                first = self.model.mesh_vertadr[mesh]
                self.foot_meshes.append((geom, self.model.mesh_vert[first:first + self.model.mesh_vertnum[mesh]]))

    def height(self, joint_pos, quat_wxyz):
        roll, pitch, _ = Rotation.from_quat(np.asarray(quat_wxyz)[[1, 2, 3, 0]]).as_euler("xyz")
        x, y, z, w = Rotation.from_euler("xyz", [roll, pitch, 0.0]).as_quat()
        self.data.qpos[:3] = 0.0
        self.data.qpos[3:7] = [w, x, y, z]
        self.data.qpos[self.qpos_address] = joint_pos
        mujoco.mj_kinematics(self.model, self.data)
        lowest = min(float((vertices @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom])[:, 2].min())
                     for geom, vertices in self.foot_meshes)
        return -lowest


def mount_height(folder, first_frame=200, last_frame=600, reference_height=0.773, every=5):
    folder = Path(folder)
    record = load_record(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    started_with = float(manifest["mocap"]["settings"]["mount_offset"][2])
    ref = np.asarray(record["ref_frame"])
    used = np.flatnonzero((np.asarray(record["odom_source"]) == ODOM_TRACKED) & (ref >= first_frame) & (ref < last_frame))
    if used.size == 0:
        raise SystemExit(f"{folder}: no tick with a tracked pose in reference frames {first_frame} to {last_frame}")
    body_height = np.asarray(record["mocap_pos"])[used, 2] - started_with
    kinematics = PelvisAboveFeet(manifest["joint_names"])
    pelvis = np.array([kinematics.height(record["dof_pos"][k], record["imu_quat_wxyz"][k]) for k in used[::every]])
    return {
        "ticks_used": int(used.size),
        "rigid_body_height_m": round(float(np.median(body_height)), 4),
        "rigid_body_height_spread_m": round(float(body_height.max() - body_height.min()), 4),
        "pelvis_height_from_joints_m": round(float(np.median(pelvis)), 4),
        "mount_z_from_joints_m": round(float(np.median(pelvis) - np.median(body_height)), 3),
        "mount_z_from_reference_m": round(float(reference_height - np.median(body_height)), 3),
        "run_started_with_mount_z_m": started_with,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("record", help="a tick record folder of a run that used --mocap-body")
    parser.add_argument("--frames", type=int, nargs=2, default=(200, 600), metavar=("FIRST", "LAST"),
                        help="reference frames in which the robot stands still (default: the hold of stand_home)")
    parser.add_argument("--reference-height", type=float, default=0.773,
                        help="reference pelvis height in those frames, m (default: stand_home)")
    args = parser.parse_args()
    print(json.dumps(mount_height(args.record, args.frames[0], args.frames[1], args.reference_height), indent=2))


if __name__ == "__main__":
    main()
