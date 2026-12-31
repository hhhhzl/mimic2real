#!/usr/bin/env python3
"""Where the markers sit in the G1's rigid body, for ``run_robot.py --mocap-markers``.

    python tools/mocap_marker_model.py outputs/robot_logs/<run>/natnet.raw --body 84 --output data/g1_markers.json

Reads a run's ``natnet.raw`` (or ``tools/watch_mocap.py --raw``) in which Motive tracked the rigid
body and streamed its labeled markers. Measure again whenever the rigid body was made again or a
marker moved; the robot program also compares the file with Motive all the time and does not use one
that does not fit.
"""

import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mimic2real.mocap import natnet
from mimic2real.mocap.markers import model_from_frames


def frames(path):
    for _, packet in natnet.RawLog.read(path):
        try:
            frame = natnet.parse(packet)
        except (natnet.NatNetError, struct.error):
            continue
        if frame is not None:
            yield frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", type=Path, nargs="+", help="one or several, all since the rigid body was made")
    parser.add_argument("--body", type=int, required=True, help="Streaming ID of the G1's rigid body")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = model_from_frames((frame for path in args.raw for frame in frames(path)), args.body)
    model.save(args.output)
    print(f"{len(model.points)} markers in {args.output}. Spots near the rigid body, mm in its axes:")
    for spot in model.report["spots"]:
        print("  " + " ".join(f"{v:7.1f}" for v in spot["at_mm"]) + f"   seen in {spot['seen']:4.0%} of the frames, "
              f"{spot['steady']:4.0%} steady" + ("" if spot["marker"] else ": not a marker, left out"))


if __name__ == "__main__":
    main()
