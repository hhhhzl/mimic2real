"""Synthetic timing of supermimic_mjlab-shaped learner updates on torch (MPS by default).

Random tensors with the training shapes (G1 29DoF, full_body_268 reference,
motion_anchor_ori_b observation), so the cost of one update is measured without
a simulator or data:
  world model  130 -> world_dims -> 70, trained on `wm_window`-step rollouts
  actor enc    2680 -> actor_dims -> 32 (tanh)
  actor dec    32 + 10*99 -> actor_dims -> 29
One policy update is BPTT through `horizon` imagined world-model steps.
A training iteration of the reference config is 10 world-model batches plus one
policy update.

Usage: python tools/bench_learner.py [--batch 1024] [--world 2048 2048 2048] [--actor 2048 1024 512 256]
Set PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 and PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 to fail
fast instead of swapping when a configuration exceeds unified memory.
"""

import argparse
import json
import time
from itertools import pairwise

import torch
from torch import nn


def mlp(i, hidden, o):
    layers = []
    for a, b in pairwise((i, *hidden)):
        layers += [nn.Linear(a, b), nn.ELU()]
    layers.append(nn.Linear(hidden[-1], o))
    return nn.Sequential(*layers)


p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--wm_batch", type=int, default=2048)
p.add_argument("--horizon", type=int, default=32)
p.add_argument("--wm_window", type=int, default=8)
p.add_argument("--world", type=int, nargs="+", default=[2048, 2048, 2048])
p.add_argument("--actor", type=int, nargs="+", default=[2048, 1024, 512, 256])
p.add_argument("--reps", type=int, default=5)
p.add_argument("--device", default="mps")
args = p.parse_args()
dev = torch.device(args.device)
J, OBS, REF, H = 29, 99, 2680, 10

wm = mlp(4 * J + 14, args.world, 70).to(dev)
enc = mlp(REF, args.actor, 32).to(dev)
dec = mlp(32 + H * OBS, args.actor, J).to(dev)
opt_pi = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=2e-4)
opt_wm = torch.optim.Adam(wm.parameters(), lr=2e-4)


def sync():
    if dev.type == "mps":
        torch.mps.synchronize()


def policy_update(B):
    state = torch.randn(B, 4 * J + 14 - J, device=dev)
    hist = torch.randn(B, H, OBS, device=dev)
    goals = torch.randn(args.horizon, B, REF, device=dev)
    target = torch.randn(B, 70, device=dev)
    for q in wm.parameters():
        q.requires_grad_(False)
    loss = 0.0
    for t in range(args.horizon):
        z = torch.tanh(enc(goals[t]))
        a = dec(torch.cat((z, hist.flatten(1)), -1))
        x = torch.cat((state[:, : 4 * J + 14 - J], a), -1)
        delta = wm(x)
        nxt = state[:, :70] + 0.01 * delta
        state = torch.cat((nxt, state[:, 70:]), -1)
        obs = torch.cat((state[:, : 2 * J + 6], torch.zeros(B, 6, device=dev), a), -1)
        hist = torch.cat((hist[:, 1:], obs[:, None]), 1)
        loss = loss + (nxt - target).square().mean()
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    opt_pi.step()
    for q in wm.parameters():
        q.requires_grad_(True)


def wm_update(B):
    s = torch.randn(B, 4 * J + 14 - J, device=dev)
    acts = torch.randn(args.wm_window, B, J, device=dev)
    tgt = torch.randn(args.wm_window, B, 70, device=dev)
    loss = 0.0
    for t in range(args.wm_window):
        d = wm(torch.cat((s, acts[t]), -1))
        s = torch.cat((s[:, :70] + 0.01 * d, s[:, 70:]), -1)
        loss = loss + (d - tgt[t]).square().mean()
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    opt_wm.step()


def timed(fn, B):
    fn(B)
    sync()
    ts = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        fn(B)
        sync()
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


res = {"cfg": vars(args)}
try:
    res["policy_update_s"] = timed(policy_update, args.batch)
    res["wm_batch_s"] = timed(wm_update, args.wm_batch)
    res["iteration_s_estimate"] = res["policy_update_s"] + 10 * res["wm_batch_s"]
    if dev.type == "mps":
        res["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 2**30
    res["ok"] = True
except RuntimeError as e:
    res["ok"] = False
    res["error"] = str(e)[:300]
print(json.dumps(res))
