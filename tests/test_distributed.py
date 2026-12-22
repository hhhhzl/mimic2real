"""mimic2real.distributed on its own, without a trainer: two CPU processes (gloo) for the
collectives, the environment for narrow_to_local_gpu."""

import os
import socket

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from mimic2real import distributed


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _by_value(item):
    """Tensors as numpy copies: a queued tensor travels as a shared-memory handle,
    which is gone once the worker has exited."""
    if isinstance(item, torch.Tensor):
        return item.detach().cpu().numpy().copy()
    if isinstance(item, (list, tuple)):
        return type(item)(_by_value(x) for x in item)
    return item


def _as_tensors(item):
    if isinstance(item, np.ndarray):
        return torch.from_numpy(item)
    if isinstance(item, (list, tuple)):
        return type(item)(_as_tensors(x) for x in item)
    return item


def _worker(process: int, port: int, results) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(process),
        WORLD_SIZE="2",
        LOCAL_RANK=str(process),
        LOCAL_WORLD_SIZE="2",
    )
    distributed.initialize("cpu", timeout_minutes=1)
    try:
        torch.manual_seed(100 + process)  # different weights in each process
        first, second = torch.nn.Linear(3, 4), torch.nn.Linear(4, 2)
        distributed.broadcast_modules(first, second)
        same = [p.detach().clone() for p in (*first.parameters(), *second.parameters())]
        inputs = torch.full((5, 3), float(process + 1))
        second(first(inputs)).square().sum().backward()
        local = [p.grad.clone() for p in (*first.parameters(), *second.parameters())]
        # one module and a list of parameters with a repeat: each gradient averaged once
        distributed.average_gradients(first, [*second.parameters(), second.weight])
        averaged = [p.grad.clone() for p in (*first.parameters(), *second.parameters())]
        count, mean, variance = distributed.moments(torch.full((process + 1, 2), float(process)))
        row = {
            "process": process,
            "seed": distributed.process_seed(7),
            "weights": same,
            "local": local,
            "averaged": averaged,
            "moments": (count, mean, variance),
        }
        results.put({key: _by_value(value) for key, value in row.items()})
    finally:
        distributed.finalize()


def test_collectives_over_two_processes():
    context = mp.get_context("spawn")
    results = context.Queue()
    port = _free_port()
    processes = [
        context.Process(target=_worker, args=(process, port, results)) for process in range(2)
    ]
    for process in processes:
        process.start()
    rows = [{key: _as_tensors(value) for key, value in results.get(timeout=60).items()} for _ in processes]
    rows.sort(key=lambda row: row["process"])
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    zero, one = rows
    assert (zero["seed"], one["seed"]) == (7, 7 + distributed.SEED_STRIDE)
    for a, b in zip(zero["weights"], one["weights"], strict=True):
        assert torch.equal(a, b)  # process 0's weights everywhere
    for a, b, mean_a, mean_b in zip(
        zero["local"], one["local"], zero["averaged"], one["averaged"], strict=True
    ):
        assert not torch.equal(a, b)
        torch.testing.assert_close(mean_a, (a + b) / 2)
        assert torch.equal(mean_a, mean_b)
    count, mean, variance = zero["moments"]
    rows_together = torch.tensor([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    assert count == 3
    torch.testing.assert_close(mean, rows_together.mean(0))
    torch.testing.assert_close(variance, rows_together.var(0, unbiased=False))


def _torchrun_environment(monkeypatch, local_rank, size=2, visible=None):
    monkeypatch.setenv("WORLD_SIZE", str(size))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(size))
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.delenv(distributed.NARROWED, raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)


def test_narrow_keeps_the_local_ranks_gpu(monkeypatch):
    _torchrun_environment(monkeypatch, local_rank=2, size=4, visible="2,4,5,6")
    assert distributed.narrow_to_local_gpu() == "5"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    assert os.environ[distributed.NARROWED] == "5"


def test_narrow_without_a_list_uses_the_local_rank(monkeypatch):
    _torchrun_environment(monkeypatch, local_rank=1)
    assert distributed.narrow_to_local_gpu() == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_narrow_does_nothing_for_one_process(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert distributed.narrow_to_local_gpu() is None
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


@pytest.mark.parametrize("visible", ["3", "3,4"])
def test_narrow_needs_one_gpu_per_process(monkeypatch, visible):
    _torchrun_environment(monkeypatch, local_rank=0, size=4, visible=visible)
    with pytest.raises(ValueError):
        distributed.narrow_to_local_gpu()


def test_narrow_refuses_after_cuda_started(monkeypatch):
    _torchrun_environment(monkeypatch, local_rank=0, visible="0,1")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError):
        distributed.narrow_to_local_gpu()
