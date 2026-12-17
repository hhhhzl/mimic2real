"""Cut a SuperMimic reference clip at a standing moment and hold that pose afterwards.

A motion-tracking policy needs a reference at every step, and RoboJuDo-Plus blends to
the clip's first frame under plain PD when a clip ends. To stop a robot partway through
a clip, keep frames [0, --end] and repeat the frame at --end for --hold seconds with zero
velocities: the policy then tracks a standing reference until the operator stops it.
Pick --end where the reference stands still with both feet down.

Usage:
  .venv/bin/python tools/make_hold_clip.py walk1_subject1 --end 12.0 [--hold 48] [--output x.npz]
Writes data/motions/<clip>_<end>s_hold.npz by default and prints the pelvis speed and foot
heights at the cut, so a moving cut point shows up.
"""

import argparse
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
LAFAN = WORKSPACE / "third_party/supermimic_mjlab/src/assets/motions/g1/lafan1_npz"
FRAME_FIELDS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
VELOCITY_FIELDS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clip", help="LAFAN1 clip name or .npz path")
    parser.add_argument("--end", type=float, required=True, help="cut time [s]; this frame is held")
    parser.add_argument("--hold", type=float, default=48.0, help="seconds to hold the cut frame")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = Path(args.clip)
    if source.suffix != ".npz":
        source = LAFAN / f"{args.clip}.npz"
    with np.load(source, allow_pickle=False) as data:
        clip = {key: data[key] for key in data.files}
    fps = float(clip["fps"].item())
    end = round(args.end * fps)
    frames = clip["joint_pos"].shape[0]
    if not 0 < end < frames:
        raise SystemExit(f"--end must lie inside the clip (0 to {frames / fps:.2f} s)")
    hold = round(args.hold * fps)

    for key in FRAME_FIELDS:
        kept = clip[key][: end + 1]
        held = np.repeat(kept[-1:], hold, axis=0)
        if key in VELOCITY_FIELDS:
            held = np.zeros_like(held)
        clip[key] = np.concatenate([kept, held]).astype(clip[key].dtype)

    output = args.output or WORKSPACE / "data/motions" / f"{source.stem}_{args.end:g}s_hold.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **clip)

    bodies = clip["body_names"].tolist()
    pelvis = bodies.index("pelvis")
    feet = [bodies.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    speed = np.linalg.norm(clip["body_lin_vel_w"][end, pelvis, :2])
    foot_z = clip["body_pos_w"][end, feet, 2]
    foot_speed = np.linalg.norm(clip["body_lin_vel_w"][end, feet], axis=-1)
    print(f"wrote {output}")
    print(f"{end + 1} frames of {source.stem} + {hold} held = {(end + 1 + hold) / fps:.1f} s")
    print(f"at the cut: pelvis speed {speed:.2f} m/s, foot heights {foot_z.astype(float).round(3).tolist()} m, "
          f"foot speeds {foot_speed.astype(float).round(2).tolist()} m/s")


if __name__ == "__main__":
    main()
