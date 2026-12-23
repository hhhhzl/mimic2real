"""Time the exported official SuperMimic actor on this machine, as run_robot.py calls it.

Loads the export (which checks it against the trainer's recorded actions), then times single
calls with one ONNX Runtime thread, the setting of g1_official_supermimic_motion_real. The
control loop runs at 50 Hz: the call should stay far below 20 ms, also at the 99th percentile.

Usage: .venv-deploy/bin/python tools/time_official_actor.py policies/official_supermimic_100k [--calls 2000]
"""

import argparse
import os
import platform
import time

if platform.machine().startswith("aarch64"):
    os.environ["OMP_NUM_THREADS"] = "1"  # as run_robot.py sets it

import numpy as np

from mimic2real.deploy.official_supermimic import HISTORY_LENGTH, PortableActor


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policy_dir")
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    actor = PortableActor(args.policy_dir, threads=args.threads)
    print(f"{platform.machine()}: loaded {args.policy_dir}, differs from the trainer's actions by "
          f"{actor.check_error:.1e}")
    rng = np.random.default_rng(0)
    goal = rng.standard_normal(actor.goal_dimension).astype(np.float32)
    history = rng.standard_normal((HISTORY_LENGTH, actor.observation_dimension)).astype(np.float32)
    for _ in range(50):
        actor(goal, history)
    times = np.empty(args.calls)
    for i in range(args.calls):
        start = time.perf_counter()
        actor(goal, history)
        times[i] = time.perf_counter() - start
    ms = times * 1e3
    print(f"{args.calls} calls: median {np.median(ms):.2f} ms, 90 % {np.percentile(ms, 90):.2f}, "
          f"99 % {np.percentile(ms, 99):.2f}, max {ms.max():.2f}")


if __name__ == "__main__":
    main()
