"""Batched CPU MuJoCo throughput on the exported SuperMimic training model.

Steps `--worlds` independent G1 worlds per control step (decimation substeps each,
PD targets from random normalized actions) over a thread pool, with the same
model, solver options and actuator mapping that the training scene uses.
Fallen worlds are reset so the batch keeps a mix of standing and falling robots.

Usage: python tools/bench_sim_throughput.py [--worlds 1024] [--threads 8] [--steps 50]
Requires assets/<robot>_supermimic.mjb from `python -m mimic2real.backends.mujoco_cpu.export_model`.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from mimic2real.upstream import ASSETS


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default="g1_29dof")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--action-std", type=float, default=0.5)
    args = parser.parse_args()

    meta = json.loads((ASSETS / f"{args.robot}_supermimic.json").read_text())
    model = mujoco.MjModel.from_binary_path(str(ASSETS / f"{args.robot}_supermimic.mjb"))
    qpos_adr = np.asarray(meta["joint_qpos_adr"])
    actuator_of_joint = np.asarray(meta["actuator_of_joint"])
    default_q = np.asarray(meta["default_q"])
    scale = np.asarray(meta["action_scale"])
    decimation = meta["simulation"]["decimation"]

    def reset(data):
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.78
        data.qpos[3:7] = (1, 0, 0, 0)
        data.qpos[qpos_adr] = default_q
        mujoco.mj_forward(model, data)

    datas = [mujoco.MjData(model) for _ in range(args.worlds)]
    for data in datas:
        reset(data)
    chunks = np.array_split(np.arange(args.worlds), args.threads)
    rng = np.random.default_rng(0)
    resets = 0

    def work(indices, targets):
        nonlocal resets
        for i in indices:
            data = datas[i]
            data.ctrl[actuator_of_joint] = targets[i]
            mujoco.mj_step(model, data, decimation)  # releases the GIL
            if data.qpos[2] < 0.3:
                reset(data)
                resets += 1

    with ThreadPoolExecutor(args.threads) as pool:
        def step_all():
            targets = default_q + scale * args.action_std * rng.standard_normal((args.worlds, len(default_q)))
            list(pool.map(work, chunks, [targets] * len(chunks)))

        for _ in range(5):
            step_all()
        start = time.perf_counter()
        for _ in range(args.steps):
            step_all()
        elapsed = time.perf_counter() - start
    print(json.dumps({
        "worlds": args.worlds,
        "threads": args.threads,
        "control_steps_per_s": round(args.worlds * args.steps / elapsed),
        "batch_step_ms": round(1000 * elapsed / args.steps, 2),
        "mean_contacts": round(float(np.mean([d.ncon for d in datas])), 1),
        "resets": resets,
    }))


if __name__ == "__main__":
    main()
