"""How the motion-capture rigid body is turned on the pelvis, from the tick records of robot runs.

Motive gives a rigid body the world's axes when it is made. Unless the robot then stood upright
and faced the world's +x exactly, the rigid body's axes are not the pelvis's, and a policy that
reads the pelvis pose from motion capture sees every position error turned by the difference: on
the first robot session the rigid body was 46 degrees off and such policies walked away from
their reference. This prints the turn and what to pass to ``tools/run_robot.py`` to take it out:

    python tools/mocap_mount_rotation.py outputs/robot_logs/<run> [more runs]

It compares the tilt the pelvis IMU measured with the tilt of the captured pose, tick by tick
(``mimic2real.mocap.mount``). The heading part needs the pelvis to have tilted, the more the
better: a run of a motion with steps or a duck, or a run in which the hanging robot was
tilted by hand forward, back and to both sides (the program records in every mode; no policy
is needed). With several records, the ticks of all of them are used together. ``run_robot.py``
prints the same measurement for its own run when it ends (``mount.json`` in the record).

Check the result with a second run: started with the printed ``--mocap-mount-rotation``, its
record should give a turn of about a degree or less.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mimic2real.deploy.tick_recorder import load_record
from mimic2real.mocap.mount import mount_report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="+", help="tick record folders of runs that used --mocap-body")
    args = parser.parse_args()
    try:
        report = mount_report({Path(folder).name: load_record(folder) for folder in args.records})
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
