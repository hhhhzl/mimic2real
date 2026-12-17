"""Replay recorded actions open loop in C MuJoCo and report drift from supermimic_mjlab's simulator.

Each recording from ``tools/record_parity_baseline.py`` starts at ``state[0]``; this
tool resets the exported model to that state, applies the recorded actions one
control step at a time and compares the result with the recorded ``next_state``.
The original simulator runs MuJoCo Warp in float32, so agreement is limited to
about 1e-7 per step and contacts amplify it; the useful signal is the drift over
the first second (50 control steps).

Usage: python tools/check_open_loop_parity.py [--steps 50] [--tolerance 1e-3] [clip ...]
Exits non-zero if any clip exceeds the joint-position tolerance within --steps.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

from mimic2real.backends.mujoco_cpu.robot_model import RobotModel
from mimic2real.upstream import DATA

REPORT_STEPS = (1, 10, 25, 50, 100, 200)


def drift(robot: RobotModel, recording, steps: int) -> list[dict]:
    J = robot.num_joints
    data = mujoco.MjData(robot.model)
    robot.write_state(data, recording["state"][0])
    rows = []
    for t, action in enumerate(recording["action"][:steps]):
        robot.write_targets(data, robot.joint_targets(action))
        mujoco.mj_step(robot.model, data, robot.decimation)
        error = np.abs(robot.read_state(data) - recording["next_state"][t])
        rows.append({
            "step": t + 1,
            "root_pos": float(error[:3].max()),
            "joint_pos": float(error[7 : 7 + J].max()),
            "joint_vel": float(error[13 + J :].max()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--robot", default="g1_29dof")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-3, help="max joint position error [rad]")
    parser.add_argument("--recordings", default=str(DATA / "parity"))
    args = parser.parse_args()

    robot = RobotModel.load(args.robot)
    folder = Path(args.recordings)
    clips = args.clips or sorted(p.stem for p in folder.glob("*.npz"))
    if not clips:
        sys.exit(f"no recordings in {folder}; run tools/record_parity_baseline.py first")
    failed = []
    horizon = max(args.steps, max(REPORT_STEPS))
    for clip in clips:
        rows = drift(robot, np.load(folder / f"{clip}.npz"), horizon)
        worst = max(row["joint_pos"] for row in rows[: args.steps])
        print(f"{clip}: max joint pos error over {args.steps} steps {worst:.2e} rad")
        for row in rows:
            if row["step"] in REPORT_STEPS:
                print(f"  step {row['step']:3d}  root pos {row['root_pos']:.2e}  "
                      f"joint pos {row['joint_pos']:.2e}  joint vel {row['joint_vel']:.2e}")
        if worst > args.tolerance:
            failed.append(clip)
    if failed:
        sys.exit(f"exceeded {args.tolerance} rad: {', '.join(failed)}")


if __name__ == "__main__":
    main()
