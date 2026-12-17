"""Record reference trajectories from supermimic_mjlab's own simulator, for backend parity checks.

Runs the released policy closed-loop in the original SuperMimicEnv (MuJoCo Warp
on CPU) under evaluation settings: no randomization, no sensor or reset noise,
episodes start at frame 0 of each clip. Per step it saves the simulator state
before and after, the tracked bodies, the policy observation, the action, the
reward and the termination flags.

A new simulator backend is checked against these files in two ways:
  * open loop: reset to ``state[0]``, apply the recorded ``action`` sequence and
    compare ``next_state`` (pure physics agreement, no policy feedback);
  * closed loop: run the same checkpoint and compare completion and return.

Usage: python tools/record_parity_baseline.py [--steps 500] [--clips walk1_subject1 ...]
Writes <output>/<clip>.npz and <output>/summary.json (default data/parity)
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch

from macmimic_sim.upstream import (
    ASSETS,
    DATA,
    LAFAN_NPZ_DIR,
    RELEASED_POLICY,
    SUPERMIMIC_ROOT,
    git_commit,
    use_supermimic,
)

DEFAULT_CLIPS = ("walk1_subject1", "run1_subject2", "dance1_subject1", "fallAndGetUp1_subject1")
OUTPUT = DATA / "parity"


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()[0].copy()


def record_clip(env, policy, clip_index: int, name: str, max_steps: int) -> dict:
    from src.tasks.supermimic.rl.evaluation import ERROR_METRICS

    inputs, _ = env.reset(seed=env.foundation_config.seed, options={"motion_id": clip_index, "frame_id": 0})
    horizon = min(int(env.library.lengths[clip_index]) - 1, max_steps)
    rows = {key: [] for key in (
        "state", "next_state", "action", "observation", "context", "frame_id", "reward",
        "terminated", "time_out", "motion_end", "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w", *ERROR_METRICS,
    )}
    first_history = _numpy(inputs["history"])
    for _ in range(horizon):
        bodies = env.read_bodies()
        action = policy(inputs["history"], inputs["future_reference"])
        inputs, reward, terminated, truncated, extras = env.step(action)
        transition = extras["transition"]
        for key in ("state", "next_state", "action", "observation", "context", "frame_id",
                    "reward", "terminated", "time_out", "motion_end"):
            rows[key].append(_numpy(transition[key]))
        for key, value in bodies.items():
            rows[key].append(_numpy(value))
        for key in ERROR_METRICS:
            rows[key].append(_numpy(extras["metrics"][key]))
        # step() resets finished episodes in place; stop on the pre-reset successor.
        if bool(terminated[0]) or bool(truncated[0]):
            break
    arrays = {key: np.stack(values) for key, values in rows.items()}
    arrays["first_history"] = first_history
    arrays["clip"] = np.array(name)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--checkpoint", default=str(RELEASED_POLICY))
    parser.add_argument("--robot", default="g1_29dof")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    use_supermimic()
    from src.tasks.supermimic.config.task_cfg import FoundationConfig
    from src.tasks.supermimic.env import SuperMimicEnv
    from src.tasks.supermimic.rl.inference import load_actor, validate_environment

    torch.manual_seed(0)
    policy, saved, _ = load_actor(args.checkpoint, LAFAN_NPZ_DIR / "manifest.json", "cpu")
    config = FoundationConfig(
        robot=args.robot,
        manifest=LAFAN_NPZ_DIR / "manifest.json",
        clips=tuple(args.clips),
        num_envs=1,
        episode_length_s=1e9,
        relative_orientation=bool(saved["config"].get("relative_orientation", False)),
        motion_anchor_ori_b=bool(saved["config"].get("motion_anchor_ori_b", False)),
    )
    env = SuperMimicEnv(config, device="cpu")
    validate_environment(env, saved)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    model_meta = ASSETS / f"{config.robot}_supermimic.json"
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "model_mjb_sha256": json.loads(model_meta.read_text())["mjb_sha256"] if model_meta.exists() else None,
        "versions": {
            "mujoco": version("mujoco"),
            "mjlab": version("mjlab"),
            "mujoco_warp": version("mujoco-warp"),
            "torch": version("torch"),
            "supermimic_mjlab": git_commit(SUPERMIMIC_ROOT),
        },
        "config": {
            "robot": config.robot,
            "observation_dim": config.observation_dim,
            "motion_anchor_ori_b": config.motion_anchor_ori_b,
            "relative_orientation": config.relative_orientation,
            "terminate_on_failure": config.terminate_on_failure,
            "step_dt": env.step_dt,
            "physics_dt": env.physics_dt,
            "max_steps": args.steps,
        },
        "state_layout": "root_pos(3) root_quat_wxyz(4) joint_pos(J) root_lin_vel_w(3) root_ang_vel_w(3) joint_vel(J)",
        "clips": {},
    }
    with torch.no_grad():
        for index, name in enumerate(env.library.names):
            start = time.perf_counter()
            arrays = record_clip(env, policy, index, name, args.steps)
            np.savez_compressed(output / f"{name}.npz", **arrays)
            steps = len(arrays["action"])
            summary["clips"][name] = {
                "steps": steps,
                "return": float(arrays["reward"].sum()),
                "terminated": bool(arrays["terminated"][-1]),
                "mean_body_position_error": float(arrays["body_position_error"].mean()),
                "seconds": round(time.perf_counter() - start, 2),
            }
            print(f"{name}: {steps} steps, return {arrays['reward'].sum():.2f}, "
                  f"terminated {bool(arrays['terminated'][-1])}, "
                  f"body err {arrays['body_position_error'].mean():.4f} m", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    env.close()
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
