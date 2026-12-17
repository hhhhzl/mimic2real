"""supermimic_mjlab learner on Apple MPS: results must match the CPU/CUDA code paths."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from mimic2real.upstream import LAFAN_NPZ_DIR, SUPERMIMIC_ROOT, use_supermimic

use_supermimic()
from src.tasks.supermimic.models.normalization import RunningNorm  # noqa: E402
from src.tasks.supermimic.rl.evaluation import evaluate  # noqa: E402
from src.tasks.supermimic.rl.imagination import critic_loss  # noqa: E402
from src.tasks.supermimic.rl.online_training import checked_step, restore_rng, rng_state  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def test_running_norm_statistics_are_identical_and_checkpoints_unchanged():
    torch.manual_seed(0)
    cpu, mps = RunningNorm(9), RunningNorm(9).to("mps")
    for _ in range(4):
        samples = 3 * torch.randn(257, 9) + 1
        cpu.update(samples)
        mps.update(samples.to("mps"))
    saved_cpu, saved_mps = cpu.state_dict(), mps.state_dict()
    assert list(saved_cpu) == list(saved_mps)
    for key in saved_cpu:
        assert saved_mps[key].dtype == saved_cpu[key].dtype, key
        assert torch.equal(saved_mps[key].cpu(), saved_cpu[key]), key
    inputs = torch.randn(5, 9)
    assert torch.equal(mps(inputs.to("mps")).cpu(), cpu(inputs))
    assert torch.equal(mps.denormalize(inputs.to("mps")).cpu(), cpu.denormalize(inputs))
    restored = RunningNorm(9).to("mps")
    restored.load_state_dict(saved_cpu)
    assert torch.equal(restored(inputs.to("mps")).cpu(), cpu(inputs))


def test_critic_loss_matches_fp64_and_still_overflows_when_unrepresentable():
    values = torch.randn(32, 17, requires_grad=True)
    targets, mask = torch.randn(32, 17), torch.rand(32, 17) > 0.3
    reference = critic_loss(values, targets, mask)
    reference.backward()
    on_mps = values.detach().to("mps").requires_grad_(True)
    loss = critic_loss(on_mps, targets.to("mps"), mask.to("mps"))
    loss.backward()
    assert torch.allclose(loss.cpu(), reference, rtol=1e-6)
    assert torch.allclose(on_mps.grad.cpu(), values.grad, atol=1e-7)
    big = torch.full((2, 32), 1e18, device="mps")
    assert torch.isfinite(critic_loss(big, torch.zeros_like(big), torch.ones_like(big, dtype=torch.bool)))
    huge = torch.full((2, 32), 1e20, device="mps")
    assert torch.isinf(critic_loss(huge, torch.zeros_like(huge), torch.ones_like(huge, dtype=torch.bool)))


def test_overflowing_gradient_norm_path_runs_on_mps():
    module = torch.nn.Linear(64, 64).to("mps")
    optimizer = torch.optim.SGD(module.parameters(), lr=0.0)
    loss = (module.weight * 1e19).sum()  # every gradient 1e19: the FP32 norm overflows
    norm = checked_step(loss, module, optimizer)
    assert norm == pytest.approx(1e19 * 64, rel=1e-5)
    assert torch.isfinite(module.weight.grad).all()
    assert module.weight.grad.abs().max().item() == pytest.approx(1 / 64, rel=1e-4)


def test_rng_state_round_trips_mps_generator():
    state = rng_state()
    first = torch.rand(4, device="mps").cpu()
    restore_rng(state)
    assert torch.equal(torch.rand(4, device="mps").cpu(), first)


def test_parallel_evaluation_on_mps_matches_cpu():
    from mimic2real.backends.mujoco_cpu.supermimic_env import (
        FoundationConfig,
        MujocoCpuSuperMimicEnv,
    )

    reports = []
    for device in ("cpu", "mps"):
        config = FoundationConfig(manifest=LAFAN_NPZ_DIR / "manifest.json",
                                  clips=("walk1_subject1", "dance1_subject1"), num_envs=2, episode_length_s=1e9)
        env = MujocoCpuSuperMimicEnv(config, device=device, threads=2)
        reports.append(evaluate(env, max_steps_per_clip=30))
        env.close()
    for cpu_row, mps_row in zip(reports[0]["motions"], reports[1]["motions"], strict=True):
        assert cpu_row["steps"] == mps_row["steps"]
        assert mps_row["return"] == pytest.approx(cpu_row["return"], rel=1e-5)


def test_training_cli_runs_and_resumes_on_mps_with_cpu_mujoco():
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "training"
        common = [
            sys.executable, "scripts/train_supermimic.py", "--manifest", str(LAFAN_NPZ_DIR / "manifest.json"),
            "--clips", "walk1_subject1", "--device", "mps", "--env-backend", "mujoco-cpu", "--sim-threads", "2",
            "--num-envs", "4", "--reference-dim", "2680", "--motion-anchor-ori-b", "--amp", "none", "--no-compile",
            "--actor-input-normalization", "--critic-input-normalization", "--world-model-normalization",
            "--capacity", "32", "--warmup-steps", "8", "--wm-only-iters", "1", "--collect-steps", "2",
            "--world-dims", "32", "--actor-dims", "32", "--critic-dims", "16", "--wm-batches", "1",
            "--wm-batch-size", "4", "--policy-batch-size", "4", "--horizon", "4", "--critic-epochs", "1",
            "--critic-minibatches", "1", "--diagnostics-batch-size", "2", "--evaluation-limit", "5",
            "--eval-num-envs", "1", "--output", str(output), "--log-interval", "1", "--checkpoint-interval", "1",
        ]
        env = os.environ | {"MPLCONFIGDIR": str(Path(folder) / "mpl")}
        for iterations, extra in ((2, []), (3, ["--resume", str(output / "last.pt")])):
            command = common + ["--iterations", str(iterations)] + extra
            if extra:
                command = [part for part in command if part not in (
                    "--actor-input-normalization", "--critic-input-normalization", "--world-model-normalization")]
                offset = command.index("--reference-dim")
                del command[offset : offset + 2]
            result = subprocess.run(command, cwd=SUPERMIMIC_ROOT, env=env, capture_output=True, text=True,
                                    timeout=600, check=False)
            assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
            saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            assert saved["iteration"] == iterations
        config = (output / "config.json").read_text()
        assert '"physics_backend": "mujoco_cpu"' in config
        policy = torch.load(output / "policy_last.pt", map_location="cpu", weights_only=True)
        norm_keys = [key for key in policy["actor"] if key.endswith(".mean")]
        assert norm_keys and all(policy["actor"][key].dtype == torch.float64 for key in norm_keys)
