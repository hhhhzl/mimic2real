"""supermimic_mjlab trained by several processes (torchrun) matches one process with the combined batch.

Runs on the CPU with gloo; CUDA processes use the same code through NCCL.
"""

import json
import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.multiprocessing as mp

from mimic2real.upstream import LAFAN_NPZ_DIR, WORKSPACE, use_supermimic

use_supermimic()
from src.tasks.supermimic.models.normalization import RunningNorm  # noqa: E402
from src.tasks.supermimic.rl.online_training import checked_step  # noqa: E402

TRAIN = WORKSPACE / "third_party/supermimic_mjlab/scripts/train_supermimic.py"
PROCESSES, BATCH, STEPS = 2, 8, 3
NORM_ROWS = (5, 7)  # unequal sample counts per process


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def make_model() -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.ELU(), torch.nn.Linear(16, 3))


def batch():
    generator = torch.Generator().manual_seed(0)
    # Large targets keep the gradient norm above 1, so clipping acts on the averaged gradient.
    return torch.randn(BATCH, 5, generator=generator), 10 * torch.randn(BATCH, 3, generator=generator)


def norm_samples(process: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(100 + process)
    return [3 + 2 * torch.randn(NORM_ROWS[process], 4, generator=generator) for _ in range(2)]


def train(model, rows):
    """STEPS clipped Adam steps on the given batch rows; returns the gradient norms."""
    x, y = batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    norms = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x[rows]) - y[rows]).square().mean()
        norms.append(checked_step(loss, model, optimizer, element_clip=0.1))
    return norms


def worker(process: int, port: int, output: str) -> None:
    import torch.distributed as dist

    use_supermimic()
    from src.tasks.supermimic import distributed

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=process, world_size=PROCESSES)
    torch.manual_seed(process)  # different initial parameters in each process
    model = make_model()
    distributed.broadcast_modules(model)
    half = BATCH // PROCESSES
    norms = train(model, slice(process * half, (process + 1) * half))
    norm = RunningNorm(4)
    for samples in norm_samples(process):
        norm.update(samples)
    record = {
        "iteration": 3,
        "learning_rate": 1e-4,
        "physical_failures": process + 1,
        "real_reward_per_step": float(process),
        "seconds": 1.0 + process,
        "collection_transitions_per_second": 10.0,
        "training_phase": "joint",
        "collected_this_iteration": True,
    }
    torch.save(
        {
            "model": model.state_dict(),
            "norms": norms,
            "running_norm": norm.state_dict(),
            "metrics": distributed.gather_metrics(record, "cpu"),
            "same": (distributed.same_everywhere(7, "cpu"), distributed.same_everywhere(process, "cpu")),
        },
        f"{output}/process{process}.pt",
    )
    dist.destroy_process_group()


def test_processes_take_the_single_process_update(tmp_path):
    mp.spawn(worker, args=(free_port(), str(tmp_path)), nprocs=PROCESSES)
    results = [torch.load(tmp_path / f"process{p}.pt", weights_only=False) for p in range(PROCESSES)]

    torch.manual_seed(0)  # process 0's initial parameters, which every process starts from
    reference = make_model()
    reference_norms = train(reference, slice(None))
    for result in results:
        for name, value in reference.state_dict().items():
            assert torch.allclose(result["model"][name], value, rtol=1e-5, atol=1e-6), name
        assert result["norms"] == pytest.approx(reference_norms, rel=1e-5)
        assert min(reference_norms) > 1  # the clipping was exercised

    combined = RunningNorm(4)
    for chunks in zip(*(norm_samples(p) for p in range(PROCESSES)), strict=True):
        combined.update(torch.cat(chunks))
    for result in results:
        for name, value in combined.state_dict().items():
            assert torch.allclose(result["running_norm"][name], value, rtol=1e-12, atol=0), name

    for result in results:
        metrics = result["metrics"]
        assert metrics["physical_failures"] == 3 and isinstance(metrics["physical_failures"], int)
        assert metrics["real_reward_per_step"] == 0.5
        assert metrics["seconds"] == 2.0
        assert metrics["collection_transitions_per_second"] == 20.0
        assert metrics["iteration"] == 3 and isinstance(metrics["iteration"], int)
        assert metrics["learning_rate"] == 1e-4
        assert metrics["training_phase"] == "joint" and metrics["collected_this_iteration"] is True
        assert result["same"] == (True, False)


TINY_RUN = [
    "--manifest", str(LAFAN_NPZ_DIR / "manifest.json"), "--device", "cpu", "--env-backend", "mujoco-cpu",
    "--sim-threads", "1", "--cpu-threads", "1", "--clips", "walk1_subject1", "--num-envs", "8",
    "--capacity", "64", "--warmup-steps", "16", "--collect-steps", "2", "--wm-batches", "1",
    "--wm-batch-size", "4", "--policy-batch-size", "8", "--horizon", "4", "--critic-epochs", "1",
    "--critic-minibatches", "2", "--world-dims", "32", "--actor-dims", "32", "--critic-dims", "16",
    "--no-compile", "--amp", "none", "--reference-dim", "2680", "--motion-anchor-ori-b",
    "--actor-input-normalization", "--critic-input-normalization", "--world-model-normalization",
    "--skip-initial-evaluation", "--evaluation-limit", "20", "--eval-num-envs", "1",
    "--checkpoint-interval", "2",
]  # fmt: skip


def torchrun(*args):
    # An explicit local address: torchrun --standalone can hang resolving a Mac's .local host name.
    command = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc-per-node", str(PROCESSES),
               "--master-addr", "127.0.0.1", "--master-port", str(free_port()), str(TRAIN), *args]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


def same(left, right) -> bool:
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def check_processes(output, iteration):
    states = [torch.load(output / name, map_location="cpu", weights_only=False) for name in ("last.pt", "last.rank1.pt")]
    for state in states:
        assert state["iteration"] == iteration and state["processes"] == PROCESSES
        # Every collected step of every process counts once.
        assert state["environment_steps"] == PROCESSES * 8 * state["replay"]["steps"]
    for name in ("world", "actor", "critic", "world_optimizer", "actor_optimizer", "critic_optimizer"):
        assert same(states[0][name], states[1][name]), name
    assert not same(states[0]["replay"], states[1]["replay"])  # each process collects its own data


def test_two_process_training_and_resume(tmp_path):
    output = tmp_path / "run"
    torchrun(*TINY_RUN, "--iterations", "3", "--output", str(output))
    check_processes(output, 3)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["iteration"] for row in rows] == [1, 2, 3]  # written once, by process 0
    assert json.loads((output / "config.json").read_text())["processes"] == PROCESSES
    assert (output / "simulator.rank1.log").is_file() and (output / "policy_best.pt").is_file()

    torchrun("--manifest", str(LAFAN_NPZ_DIR / "manifest.json"), "--device", "cpu", "--env-backend", "mujoco-cpu",
             "--sim-threads", "1", "--resume", str(output / "last.pt"), "--iterations", "4")  # fmt: skip
    check_processes(output, 4)

    single = subprocess.run(
        [sys.executable, str(TRAIN), "--manifest", str(LAFAN_NPZ_DIR / "manifest.json"), "--device", "cpu",
         "--env-backend", "mujoco-cpu", "--resume", str(output / "last.pt"), "--iterations", "5"],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert single.returncode == 2 and "saved by 2 process(es)" in single.stderr
