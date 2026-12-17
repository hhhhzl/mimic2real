"""Control steps per second of the CPU MuJoCo SuperMimic environment, task math included.

Builds MujocoCpuSuperMimicEnv with training settings (randomization, reset and sensor
noise, return-weighted resets, torso anchor observation) and steps it with random
normalized actions, so robots fall and reset as in early training. Reports
environment steps per second and how a step splits between physics (the thread
pool) and everything else (observations, rewards, resets, device transfers).

Usage: python tools/bench_env_throughput.py [--num-envs 1024] [--device mps] [--threads N] [--steps 100]
"""

import argparse
import json
import time

import torch

from mimic2real.backends.mujoco_cpu.supermimic_env import FoundationConfig, MujocoCpuSuperMimicEnv, default_threads
from mimic2real.upstream import LAFAN_NPZ_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--threads", type=int, default=default_threads())
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--action-std", type=float, default=0.5)
    args = parser.parse_args()

    config = FoundationConfig.training(
        manifest=LAFAN_NPZ_DIR / "manifest.json", num_envs=args.num_envs, motion_anchor_ori_b=True
    )
    env = MujocoCpuSuperMimicEnv(config, device=args.device, threads=args.threads)
    physics = [0.0]
    step = env.sim.step

    def timed_step(ctrl, nstep):
        started = time.perf_counter()
        step(ctrl, nstep)
        physics[0] += time.perf_counter() - started

    env.sim.step = timed_step
    generator = torch.Generator(device=args.device).manual_seed(0)

    def run(steps):
        resets = 0
        for _ in range(steps):
            action = args.action_std * torch.randn(
                args.num_envs, env.layout.num_joints, device=args.device, generator=generator
            )
            _, _, terminated, truncated, _ = env.step(action)
            resets += int((terminated | truncated).sum())
        if args.device.startswith("mps"):
            torch.mps.synchronize()
        return resets

    run(10)
    physics[0] = 0.0
    started = time.perf_counter()
    resets = run(args.steps)
    elapsed = time.perf_counter() - started
    contacts = env.sim.contacts()
    env.close()
    print(json.dumps({
        "num_envs": args.num_envs,
        "device": args.device,
        "threads": args.threads,
        "env_steps_per_s": round(args.num_envs * args.steps / elapsed),
        "step_ms": round(1000 * elapsed / args.steps, 2),
        "physics_ms": round(1000 * physics[0] / args.steps, 2),
        "other_ms": round(1000 * (elapsed - physics[0]) / args.steps, 2),
        "episode_ends_per_step": round(resets / args.steps, 1),
        "contacts_mean_max": [round(float(contacts.mean()), 1), int(contacts.max())],
    }))


if __name__ == "__main__":
    main()
