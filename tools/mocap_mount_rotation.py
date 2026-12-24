"""How the motion-capture rigid body is turned on the pelvis, from the tick records of robot runs.

Motive gives a rigid body the world's axes when it is made. Unless the robot then stood upright
and faced the world's +x exactly, the rigid body's axes are not the pelvis's, and a policy that
reads the pelvis pose from motion capture sees every position error turned by the difference: on
the first robot session the rigid body was 46 degrees off and such policies walked away from
their reference. This prints the turn and what to pass to ``tools/run_robot.py`` to take it out:

    python tools/mocap_mount_rotation.py outputs/robot_logs/<run> [more runs]

It compares the tilt the pelvis IMU measured with the tilt of the captured pose, tick by tick
(``mimic2real.mocap.mount``). The heading part needs the pelvis to have tilted in more than one
direction: a run of a motion with steps or a duck, or a run in which the hanging robot was
tilted by hand forward, back and to both sides (the program records in every mode; no policy
is needed). With several records, the ticks of all of them are used together.

Check the result with a second run: started with the printed ``--mocap-mount-rotation``, its
record should give a turn of about a degree or less.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mimic2real.deploy.tick_recorder import load_record
from mimic2real.mocap.mount import correction_from_gravity
from mimic2real.mocap.rotations import multiply, normalize

ODOM_TRACKED = 6
SMALLEST_SPREAD_DEG = 1.5  # of the pelvis's tilt along its steadier axis, for the heading to be measured


def fresh_ticks(record, max_capture_age=0.06):
    fresh = (np.asarray(record["odom_source"]) == ODOM_TRACKED) & (np.asarray(record["mocap_age_ns"]) < max_capture_age * 1e9)
    return np.asarray(record["mocap_quat_wxyz"])[fresh], np.asarray(record["imu_quat_wxyz"])[fresh]


def mount_rotation(folders):
    captures, imus, started_with, each = [], [], None, {}
    for folder in folders:
        record = load_record(folder)
        used = record.manifest["mocap"]["settings"].get("mount_rotation", [1.0, 0.0, 0.0, 0.0])
        if started_with is not None and not np.allclose(used, started_with, atol=1e-6):
            raise SystemExit(f"{folder}: started with another --mocap-mount-rotation than the records before it")
        started_with = used
        capture, imu = fresh_ticks(record)
        if len(capture) < 50:
            raise SystemExit(f"{folder}: only {len(capture)} ticks with a new motion-capture pose")
        captures.append(capture)
        imus.append(imu)
        each[Path(folder).name] = correction_from_gravity(capture, imu)[1]
    correction, report = correction_from_gravity(np.concatenate(captures), np.concatenate(imus))
    rotation = normalize(multiply(np.asarray(started_with, np.float64), correction))
    out = {
        "rigid_body_turn_left_uncorrected": report,
        "runs_started_with_mount_rotation_wxyz": [round(float(v), 6) for v in started_with],
        "mount_rotation_wxyz": [round(float(v), 6) for v in rotation],
        "run_robot_argument": "--mocap-mount-rotation " + " ".join(f"{v:.5f}" for v in rotation),
    }
    if len(each) > 1:
        out["each_record"] = each
    if min(report["tilt_spread_deg"]) < SMALLEST_SPREAD_DEG:
        out["warning"] = (
            f"the pelvis tilted only {min(report['tilt_spread_deg'])} deg along its steadier axis: the tilt of the "
            "mount is measured, its heading is not. Use a run with steps or a duck, or tilt the hanging robot by hand."
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="+", help="tick record folders of runs that used --mocap-body")
    args = parser.parse_args()
    print(json.dumps(mount_rotation(args.records), indent=2))


if __name__ == "__main__":
    main()
