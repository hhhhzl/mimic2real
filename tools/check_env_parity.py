"""Open-loop parity of the CPU MuJoCo SuperMimic environment with supermimic_mjlab's simulator.

Uses the recordings of ``tools/record_parity_baseline.py`` (released policy, closed
loop in the original SuperMimicEnv on MuJoCo Warp). Each recording gets one world:
the environment resets it to ``state[0]``, then applies the recorded actions through
its own action path (JointPositionAction mapping, decimation, state read-back) and
compares the state with the recorded ``next_state``. Warp runs float32 and this
backend float64, so per-step agreement is about 1e-7 and contacts amplify it; the
useful signal is the drift over the first second (50 control steps).

Usage: python tools/check_env_parity.py [--steps 50] [--tolerance 1e-3]
Exits non-zero if a recording's joint-position error exceeds the tolerance within --steps.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mimic2real.backends.mujoco_cpu.supermimic_env import (
    FoundationConfig,
    MujocoCpuSuperMimicEnv,
)
from mimic2real.upstream import DATA, LAFAN_NPZ_DIR

REPORT_STEPS = (1, 10, 25, 50, 100, 200)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-3, help="max joint position error [rad]")
    parser.add_argument("--recordings", type=Path, default=DATA / "parity")
    args = parser.parse_args()

    paths = sorted(args.recordings.glob("*.npz"))
    if not paths:
        sys.exit(f"no recordings in {args.recordings}; run tools/record_parity_baseline.py first")
    recordings = [np.load(path) for path in paths]
    names = [str(r["clip"]) for r in recordings]
    config = FoundationConfig(
        manifest=LAFAN_NPZ_DIR / "manifest.json", clips=tuple(names), num_envs=len(paths), episode_length_s=1e9
    )
    env = MujocoCpuSuperMimicEnv(config, device="cpu")
    J = env.layout.num_joints
    first = torch.tensor(np.stack([r["state"][0] for r in recordings]))
    worlds = torch.arange(len(paths))
    env.write_state(worlds, torch.cat((first[:, :7], first[:, 7 + J : 13 + J]), -1),
                    first[:, 7 : 7 + J], first[:, 13 + J :], reset=True)
    horizon = min(max(args.steps, max(REPORT_STEPS)), min(len(r["action"]) for r in recordings))
    rows = {name: [] for name in names}
    for t in range(horizon):
        action = torch.tensor(np.stack([r["action"][t] for r in recordings]))
        state = env._step_physics(action).double().numpy()
        for name, recording, row in zip(names, recordings, state, strict=True):
            error = np.abs(row - recording["next_state"][t])
            rows[name].append({"step": t + 1, "root_pos": float(error[:3].max()),
                               "joint_pos": float(error[7 : 7 + J].max()),
                               "joint_vel": float(error[13 + J :].max())})
    env.close()
    failed, summary = [], {}
    for name in names:
        worst = max(row["joint_pos"] for row in rows[name][: args.steps])
        summary[name] = {"max_joint_pos_error": worst,
                         "at_steps": {row["step"]: row for row in rows[name] if row["step"] in REPORT_STEPS}}
        if worst > args.tolerance:
            failed.append(name)
    print(json.dumps({"steps": args.steps, "tolerance": args.tolerance, "clips": summary}, indent=1))
    if failed:
        sys.exit(f"exceeded {args.tolerance} rad: {', '.join(failed)}")


if __name__ == "__main__":
    main()
