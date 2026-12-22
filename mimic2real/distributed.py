"""Data-parallel training on the GPUs of one machine: one process per GPU, launched by torchrun.

    torchrun --standalone --nproc_per_node 4 scripts/train_supermimic.py --device cuda ...

The functions here do not depend on a trainer. supermimic_mjlab's patched trainer uses them
(its ``src/tasks/supermimic/distributed.py`` re-exports this module), and so can another
trainer that imports mimic2real, such as the official SuperMimic trainer driven from another
repository.

Each process runs its own simulator, replay buffer and reset sampler with its own seed. The
networks stay identical in every process:

- they start from process 0's parameters (broadcast_modules);
- every optimizer step first averages the gradients over the processes (average_gradients).
  The losses are means over equal per-process batches, so N processes with batch B/N take the
  update one process takes with batch B. The averaging is plain tensor work plus one
  all-reduce, so it can be recorded inside a CUDA graph together with the update;
- running input statistics count the samples of every process (moments).

Process 0 writes the logs, evaluations and inference weights. Each process saves its own
resumable state (rank_path), so a run resumes with the same number of processes.

**One GPU per process.** MuJoCo Warp has been seen to place work on the first visible GPU in
every process. Call narrow_to_local_gpu() before anything touches CUDA: each process then sees
only its own GPU, as cuda:0, and initialize() accepts that. A process that sees every GPU gets
cuda:<local rank> instead, as before.

Without torchrun, or with a single process, every function here does nothing and training is
unchanged. CUDA processes communicate through NCCL; CPU processes through gloo, which is how the
multi-process code is tested on machines without NVIDIA GPUs.
"""

import os
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn

# Per-process seeds stay apart from the offsets the trainer adds to the base seed (+10 to +13).
SEED_STRIDE = 1000
# Combined over processes by summing (counts, sums, rates) or by the largest value (times,
# memory); every other number is averaged.
SUMMED_METRICS = {
    "physical_failures",
    "episodes_ended",
    "collected_transitions",
    "episode_steps_sum",
    "episode_returns_sum",
    "normal_timeouts",
    "normal_motion_ends",
    "replay_transitions",
}
LARGEST_METRICS = {"seconds", "peak_gpu_memory_gib"}
# Set by narrow_to_local_gpu(): the GPU this process kept, as the parent listed it.
NARROWED = "MIMIC2REAL_PROCESS_GPU"


def requested() -> bool:
    """True when torchrun started more than one process."""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def narrow_to_local_gpu() -> str | None:
    """Make this process see only the GPU of its local rank; return that GPU's id as the
    parent process listed it (None with a single process).

    Must run before the process makes any CUDA call, torch.cuda.is_available() and
    device_count() included: the CUDA driver reads CUDA_VISIBLE_DEVICES once, when it starts.
    Only torch's own lazy initialization can be detected here. The GPUs are the ones in
    CUDA_VISIBLE_DEVICES (all of the machine's when it is unset); there must be one per local
    process. Afterwards torch, Warp and MuJoCo Warp see that GPU as cuda:0.
    """
    if not requested():
        return None
    if torch.cuda.is_initialized():
        raise RuntimeError("narrow_to_local_gpu() must run before CUDA is initialized")
    local_rank = int(os.environ["LOCAL_RANK"])
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ["WORLD_SIZE"]))
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if listed is None:
        gpus = [str(index) for index in range(local_size)]
    else:
        gpus = [gpu.strip() for gpu in listed.split(",") if gpu.strip()]
    if len(gpus) == 1 and local_size > 1:
        raise ValueError(
            "CUDA_VISIBLE_DEVICES lists one GPU for several processes; narrow_to_local_gpu() "
            "expects the parent's full list"
        )
    if len(gpus) < local_size:
        raise ValueError(f"{local_size} processes but {len(gpus)} GPUs listed: {gpus}")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[local_rank]
    os.environ[NARROWED] = gpus[local_rank]
    return gpus[local_rank]


def initialize(device: str, timeout_minutes: float) -> str:
    """Join the process group and return this process's device.

    --device cuda gives each process the GPU of its local rank: cuda:0 after
    narrow_to_local_gpu(), else cuda:<local rank> of the GPUs it sees (choose them with
    CUDA_VISIBLE_DEVICES). The timeout bounds how long the other processes wait while process
    0 evaluates or writes checkpoints.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    if device.startswith("cuda"):
        if device not in ("cuda", "cuda:0"):
            raise ValueError(
                "With several processes use --device cuda; pick the GPUs with CUDA_VISIBLE_DEVICES"
            )
        visible = torch.cuda.device_count()
        if os.environ.get(NARROWED) is not None:
            if visible != 1:
                raise RuntimeError(f"Narrowed to one GPU but {visible} are visible")
            index = 0
        elif local_rank < visible:
            index = local_rank
        else:
            raise ValueError(f"Process {local_rank} has no GPU: {visible} visible")
        device, backend = f"cuda:{index}", "nccl"
        torch.cuda.set_device(device)
        try:
            import warp

            # mjlab scopes its MuJoCo Warp calls to the environment's device; this also moves
            # Warp's default device off GPU 0 for anything created outside those scopes.
            warp.set_device(device)
        except ImportError:
            pass
    elif device == "cpu":
        backend = "gloo"
    else:
        raise ValueError("Several processes need --device cuda (NCCL) or cpu (gloo)")
    dist.init_process_group(backend, timeout=timedelta(minutes=timeout_minutes))
    return device


def finalize() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if world_size() > 1:
        dist.barrier()


def process_seed(seed: int) -> int:
    return seed + SEED_STRIDE * rank()


def rank_path(path: Path, process: int | None = None) -> Path:
    """This process's copy of a per-process file: the path itself for process 0, name.rankN.ext otherwise."""
    process = rank() if process is None else process
    return path if process == 0 else path.with_name(f"{path.stem}.rank{process}{path.suffix}")


@torch.no_grad()
def broadcast_modules(*modules: nn.Module) -> None:
    """Copy process 0's parameters and buffers (including running statistics) to every process."""
    if world_size() == 1:
        return
    for module in modules:
        for tensor in (*module.parameters(), *module.buffers()):
            dist.broadcast(tensor.data, src=0)


def _parameters(items: Iterable[nn.Module | Tensor | Iterable[Tensor]]) -> list[Tensor]:
    """The parameters of modules, single tensors and iterables of tensors, each once."""
    parameters: list[Tensor] = []
    seen: set[int] = set()
    for item in items:
        if isinstance(item, nn.Module):
            tensors = item.parameters()
        elif isinstance(item, Tensor):
            tensors = (item,)
        else:
            tensors = item
        for tensor in tensors:
            if id(tensor) not in seen:
                seen.add(id(tensor))
                parameters.append(tensor)
    return parameters


@torch.no_grad()
def average_gradients(*items: nn.Module | Tensor | Iterable[Tensor]) -> None:
    """Replace every gradient of the given modules, parameters or lists of parameters by its
    mean over the processes, in one flat all-reduce.

    Every process runs the same code path, so the same parameters hold gradients everywhere.
    Nothing here reads a value back to the host, so the call can be captured in a CUDA graph.
    """
    if world_size() == 1:
        return
    gradients = [p.grad for p in _parameters(items) if p.grad is not None]
    if not gradients:
        return
    flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
    dist.all_reduce(flat)  # gloo has no AVG reduction
    flat /= world_size()
    offset = 0
    for gradient in gradients:
        count = gradient.numel()
        gradient.copy_(flat[offset : offset + count].view_as(gradient))
        offset += count


@torch.no_grad()
def moments(samples: Tensor) -> tuple[int, Tensor, Tensor]:
    """Row count, mean and population variance of every process's samples taken together.

    Two passes, as torch.var_mean computes them on the concatenated rows.
    """
    totals = torch.cat((samples.new_tensor([len(samples)]), samples.sum(0)))
    dist.all_reduce(totals)
    count, mean = totals[0], totals[1:] / totals[0]
    squares = (samples - mean).square().sum(0)
    dist.all_reduce(squares)
    return int(count.item()), mean, squares / count


def same_everywhere(value: int, device: str) -> bool:
    """True when every process holds the same integer."""
    if world_size() == 1:
        return True
    local = torch.tensor([value, -value], dtype=torch.long, device=device)
    dist.all_reduce(local, op=dist.ReduceOp.MAX)
    return int(local[0]) == value and int(local[1]) == -value


def gather_metrics(record: dict, device: str) -> dict:
    """Combine one iteration's numeric metrics over the processes.

    Counts and rates are summed, iteration and stage times and memory peaks take the largest
    value, other numbers are averaged. Values equal in every process keep their type.
    """
    if world_size() == 1:
        return record
    keys = [
        key
        for key, value in record.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    local = torch.tensor([float(record[key]) for key in keys], dtype=torch.float64, device=device)
    gathered = [torch.empty_like(local) for _ in range(world_size())]
    dist.all_gather(gathered, local)
    table = torch.stack(gathered).cpu()
    combined = dict(record)
    for key, column in zip(keys, table.T, strict=True):
        if key in SUMMED_METRICS or key.endswith("_per_second"):
            value = float(column.sum())
        elif key in LARGEST_METRICS or key.endswith("_seconds"):
            value = float(column.max())
        elif bool((column == column[0]).all()):
            continue
        else:
            value = float(column.mean())
        combined[key] = int(value) if isinstance(record[key], int) else value
    return combined
