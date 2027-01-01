"""One line per robot run: did it stay with its reference, and was anything wrong. For use between runs.

    python tools/summarize_run.py                      # the newest record in outputs/robot_logs
    python tools/summarize_run.py --last 5
    python tools/summarize_run.py outputs/robot_logs/<run> [more runs] --motions <folder>

Over the ticks in which the policy had control:

  apart     horizontal distance of the pelvis from the reference's, both from the pose at which the
            policy took over (m): the largest, and at the last tick; "-" without motion capture
  tilt      largest angle between the pelvis's vertical and the reference's (deg), by the IMU
  ankles    share of the ticks in which the joint-limit rule took torque from an ankle, how much on average
            in those (N m), and the largest torque an ankle motor reported (N m)
  waist     the largest torque a waist roll or pitch motor reported (N m; the limit is 50)
  lost      the longest time without a tracked pose (s)
  turn      the rigid body's remaining turn about the vertical (deg), "-" where the pelvis tilted too little
  late      control ticks that came late

The motion files are looked up where the run had them, else by name below ``--motions``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from compare_replay import MODE_RL, ODOM_TRACKED, Reference, real_track

from mimic2real.deploy.motion_switch import library_files, quat_apply, quat_conjugate
from mimic2real.deploy.tick_recorder import load_record

CUT = 0.5  # N m: less is not counted as torque taken away


def options(manifest):
    """run_robot.py's ``--motion`` and ``--motion-library`` of a run."""
    line = [str(word) for word in manifest["command_line"]]

    def values(name):
        if name not in line:
            return []
        rest = line[line.index(name) + 1:]
        return rest[: next((k for k, word in enumerate(rest) if word.startswith("-")), len(rest))]

    return values("--motion"), values("--motion-library")


def found(path, motions):
    path = Path(path)
    for candidate in (path, ROOT / path):
        if candidate.exists():
            return candidate
    for folder in motions:
        for candidate in sorted(folder.rglob(path.name)):
            return candidate
    raise SystemExit(f"{path} is not here: give the folder it is in with --motions")


def longest(flags):
    """The longest stretch of true ``flags``, in ticks."""
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def summary(folder, motions):
    record = load_record(folder)
    own, library = options(record.manifest)
    if not own:
        raise SystemExit(f"{folder}: the run was started without --motion")
    real, shown, report = real_track(Path(folder), 0.0)
    ran = np.asarray(record["pipeline_mode"]) == MODE_RL
    first, last = np.flatnonzero(ran)[[0, -1]]
    ticks = slice(int(first), int(last) + 1)
    reference = Reference(found(own[0], motions))
    names = [reference.name]
    if shown[:, 0].any():
        clips = [Reference(f) for path in library for f in library_files(found(path, motions))]
        starts = np.flatnonzero((np.diff(shown[:, 0], prepend=0) != 0) | (np.diff(shown[:, 1], prepend=0) < 0))
        names += [clips[shown[k, 0] - 1].name for k in starts if shown[k, 0]]
        reference = reference.switched(clips, shown)
        frames = np.arange(len(shown))
    else:
        frames = shown[:, 1]
    reference = reference.track(frames)
    real.placed(reference.pos[0], reference.quat[0])

    captured = np.asarray(record["odom_source"])[ticks] == ODOM_TRACKED
    apart = np.linalg.norm(real.pos[:, :2] - reference.pos[:, :2], axis=1)
    up = np.array([0.0, 0.0, 1.0])
    vertical = [quat_apply(quat_conjugate(t.quat), np.broadcast_to(up, t.pos.shape)) for t in (real, reference)]
    tilt = np.degrees(np.arccos(np.clip((vertical[0] * vertical[1]).sum(-1), -1, 1)))
    ankles = [k for k, name in enumerate(record.manifest["joint_names"]) if "ankle" in name]
    waist = [k for k, name in enumerate(record.manifest["joint_names"]) if "waist_roll" in name or "waist_pitch" in name]
    taken = np.abs(np.asarray(record["cmd_kp"]) * (np.asarray(record["pd_target"]) - np.asarray(record["cmd_q"])))
    taken = np.nan_to_num(taken[ticks][:, ankles]).max(axis=1)
    turn = report.get("rigid_body_turn_measured") or {}
    return {
        "run": Path(folder).name[:16],
        "motions": " ".join(names),
        "seconds": (ticks.stop - ticks.start) / 50,
        "apart max": float(apart.max()) if captured.any() else None,
        "apart end": float(apart[-1]) if captured.any() else None,
        "tilt": float(tilt.max()),
        "ankles cut %": 100 * float((taken > CUT).mean()),
        "by N m": float(taken[taken > CUT].mean()) if (taken > CUT).any() else 0.0,
        "ankle N m": float(np.abs(np.asarray(record["tau_est"])[ticks][:, ankles]).max()),
        "waist N m": float(np.abs(np.asarray(record["tau_est"])[ticks][:, waist]).max()),
        "lost s": longest(~captured) / 50 if captured.any() else None,
        "turn deg": turn.get("yaw_deg"),
        "late": int(np.asarray(record["frame_drop"])[ticks].clip(0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", type=Path, nargs="*", help="record folders (default: the newest)")
    parser.add_argument("--last", type=int, default=1, help="without records: this many of the newest")
    parser.add_argument("--motions", type=Path, nargs="+", default=[], help="folders to look motion files up in")
    args = parser.parse_args()
    folders = args.records or sorted(p for p in (ROOT / "outputs/robot_logs").iterdir() if p.is_dir())[-args.last:]
    rows = []
    for folder in folders:
        try:
            rows.append(summary(folder, args.motions))
        except SystemExit as reason:  # a run without the policy, or without its motion file
            print(reason)
    if not rows:
        return
    digits = {"seconds": 1, "apart max": 2, "apart end": 2, "tilt": 1, "ankles cut %": 0, "by N m": 1, "ankle N m": 0,
              "waist N m": 0,
              "lost s": 2, "turn deg": 1}
    text = [[f"{v:.{digits[k]}f}" if k in digits and v is not None else "-" if v is None else str(v)
             for k, v in row.items()] for row in rows]
    table = [list(rows[0]), *text]
    widths = [max(len(line[k]) for line in table) for k in range(len(table[0]))]
    for line in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip())


if __name__ == "__main__":
    main()
