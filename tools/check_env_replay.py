"""Kinematic replay check of the CPU MuJoCo SuperMimic environment against the motion library.

Writes reference frames (root state, joint positions and velocities) into the
simulator without stepping, then compares the tracked bodies the environment
reports with the library's bodies. supermimic_mjlab computed those with MuJoCo
kinematics when it converted the motions, so the two agree up to float32 storage.
This checks the state write path, body selection, quaternion order and the
velocity definitions (world frame, at each body's origin).

Usage: python tools/check_env_replay.py [--frames 256] [--tolerance 1e-4] [clip ...]
Exits non-zero if any error exceeds the tolerance.
"""

import argparse
import json
import sys

import torch

from mimic2real.backends.mujoco_cpu.supermimic_env import (
    FoundationConfig,
    MujocoCpuSuperMimicEnv,
)
from mimic2real.upstream import LAFAN_NPZ_DIR

FIELDS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def errors(bodies: dict, reference: dict) -> dict:
    out = {}
    for key in FIELDS:
        a, b = bodies[key].double(), reference[key].double()
        if key == "body_quat_w":  # q and -q are the same rotation
            error = torch.minimum((a - b).abs().amax(-1), (a + b).abs().amax(-1))
        else:
            error = (a - b).abs().amax(-1)
        out[key] = float(error.max())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--frames", type=int, default=256, help="evenly spaced frames per clip")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = FoundationConfig(
        manifest=LAFAN_NPZ_DIR / "manifest.json", clips=tuple(args.clips), num_envs=args.frames, episode_length_s=1e9
    )
    env = MujocoCpuSuperMimicEnv(config, device=args.device)
    library, worlds = env.library, torch.arange(args.frames, device=args.device)
    worst = dict.fromkeys(FIELDS, 0.0)
    report = {}
    for clip, name in enumerate(library.names):
        length = int(library.lengths[clip])
        frames = torch.linspace(0, length - 1, args.frames, device=args.device).round().long()
        motions = torch.full_like(frames, clip)
        reference = library.get_frame(motions, frames)
        env.write_state(worlds, library.root_state(motions, frames), reference["joint_pos"], reference["joint_vel"])
        report[name] = errors(env.read_bodies(), reference)
        worst = {key: max(worst[key], report[name][key]) for key in FIELDS}
    # The public single-frame preview must agree with the batched write.
    preview = env.replay_frame(0, int(library.lengths[0]) // 2)
    middle = library.get_frame(torch.zeros(1, dtype=torch.long), library.lengths[:1] // 2)
    preview_error = errors({k: v[:1] for k, v in preview.items()}, middle)
    env.close()
    print(json.dumps({"clips": len(report), "frames_per_clip": args.frames, "max_error": worst,
                      "replay_frame_error": preview_error}, indent=1))
    failed = [key for key in FIELDS if max(worst[key], preview_error[key]) > args.tolerance]
    if failed:
        sys.exit(f"replay error above {args.tolerance}: {', '.join(failed)}")


if __name__ == "__main__":
    main()
