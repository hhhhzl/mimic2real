"""Watch the G1's rigid body in OptiTrack Motive's stream, without the robot: the check
before a run with ``tools/run_robot.py --mocap-body``.

Once a second it prints the frame rate, frames Motive skipped, the latency Motive reports,
and the pelvis estimate (position in Motive's frame, yaw, speed) from the same code the
robot run uses, here without the IMU. Below it, one line for each other rigid body in the
stream (the balls): frames per second that carried it and how many had it tracked, its
position, its speed between its last two tracked frames, and its peak speed in that second.
At the end (``--seconds``, or Ctrl-C) it prints the counts and what to check, and with
``--raw`` keeps every packet for an offline look (``natnet.raw_log_bodies`` reads it).

Usage (deployment environment, or any Python with numpy):
  .venv-deploy/bin/python tools/watch_mocap.py --body 1 --server <Motive's address> [--seconds 30]
  .venv-deploy/bin/python tools/watch_mocap.py --body 1 --relayed        # behind tools/natnet_relay.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mimic2real.mocap import natnet  # noqa: E402
from mimic2real.mocap.odometry import MocapOdometry, MocapSettings  # noqa: E402
from mimic2real.mocap.rotations import yaw  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--body", type=int, required=True, help="Streaming ID of the G1's rigid body")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--server", help="Motive's address (this host is on Motive's network)")
    where.add_argument("--relayed", action="store_true", help="only listen for tools/natnet_relay.py")
    parser.add_argument("--multicast", nargs="?", const=natnet.MULTICAST, help="join Motive's multicast group")
    parser.add_argument("--local-ip", default="0.0.0.0", help="this host's address on Motive's network")
    parser.add_argument("--port", type=int, default=natnet.DATA_PORT, help="data port")
    parser.add_argument("--mount", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                        help="the pelvis origin in the rigid body's frame, m")
    parser.add_argument("--seconds", type=float, default=0.0, help="0: until Ctrl-C")
    parser.add_argument("--raw", type=Path, help="write every packet here (natnet raw log)")
    return parser.parse_args()


def main():
    args = parse_args()
    settings = MocapSettings(body_id=args.body, server=args.server, local_ip=args.local_ip,
                             multicast=args.multicast, data_port=args.port, mount_offset=tuple(args.mount))
    raw = natnet.RawLog(args.raw) if args.raw else None
    source = natnet.NatNetSource(settings.local_ip, settings.server, multicast=settings.multicast,
                                 data_port=settings.data_port, command_port=settings.command_port,
                                 tap=None if raw is None else raw.write)
    odometry = MocapOdometry(settings, source=source)
    start = time.monotonic()
    last_frames, last_print = 0, start
    last_other = {}  # id -> (frames, tracked) at the previous line
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            time.sleep(0.05)
            now = time.monotonic()
            if now - last_print < 1.0:
                continue
            odometry.update(now)
            counts = odometry.counts
            rate = (counts["frames"] - last_frames) / (now - last_print)
            last_frames, last_print = counts["frames"], now
            line = f"{now - start:6.1f} s  {rate:5.1f} fps  skipped {counts['skipped']}"
            if odometry.is_valid:
                p, q = odometry.world_position, odometry.world_quaternion
                speed = float(np.linalg.norm(odometry.lin_vel))
                line += (f"  pelvis {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f} m  yaw {np.degrees(yaw(q)):+6.1f} deg"
                         f"  speed {speed:.2f} m/s  age {odometry.capture_age * 1e3:.1f} ms")
            else:
                line += f"  rigid body {args.body}: no tracked pose"
                if odometry.other_bodies:
                    line += f" (other rigid bodies: {sorted(odometry.other_bodies)})"
            print(line, flush=True)
            for id_, other in sorted(odometry.others.items()):
                frames, tracked = last_other.get(id_, (0, 0))
                last_other[id_] = (other.frames, other.tracked)
                p = other.position
                print(f"         body {id_:>3}: {other.frames - frames:4d} fps, {other.tracked - tracked:4d} tracked"
                      f"  at {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f} m  speed {other.speed:5.2f} m/s"
                      f"  peak {other.take_peak():5.2f} m/s", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        odometry.close()
        if raw is not None:
            raw.close()
    report = odometry.describe()
    report["seconds"] = round(time.monotonic() - start, 1)
    report["problems"] = odometry.problems()
    print(json.dumps(report, indent=2, default=str), flush=True)
    sys.exit(1 if report["problems"] else 0)


if __name__ == "__main__":
    main()
