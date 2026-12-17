"""The actor update imagined in slices (--policy-microbatch-size) equals the full-batch update."""

import functools

import pytest
import torch

from mimic2real.upstream import LAFAN_NPZ_DIR, use_supermimic

use_supermimic()
from src.tasks.supermimic.config.rl_cfg import OnlineConfig  # noqa: E402
from src.tasks.supermimic.models.kinematics import robot_metadata  # noqa: E402
from src.tasks.supermimic.rl import online_training  # noqa: E402
from src.tasks.supermimic.rl.imagination import frozen_parameters, imagine  # noqa: E402

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
BATCH, HORIZON, SLICE = 8, 4, 3  # slices of 3, 3 and 2 trajectories


def make_trainer(device):
    from mimic2real.backends.mujoco_cpu.supermimic_env import (
        FoundationConfig,
        MujocoCpuSuperMimicEnv,
    )

    clips = ("walk1_subject1",)
    env = MujocoCpuSuperMimicEnv(
        FoundationConfig.training(
            manifest=LAFAN_NPZ_DIR / "manifest.json", num_envs=BATCH, clips=clips, motion_anchor_ori_b=True
        ),
        device=device,
        threads=2,
    )
    config = OnlineConfig(
        num_envs=BATCH, capacity=64, warmup_steps=16, collect_steps=2, wm_batches=1, wm_batch_size=4,
        policy_batch_size=BATCH, horizon=HORIZON, critic_epochs=1, critic_minibatches=2,
        world_dims=(32,), actor_dims=(32,), critic_dims=(16,), clips=clips, compile=False, amp="none",
        reference_dim=2680, motion_anchor_ori_b=True, actor_input_normalization=True,
        critic_input_normalization=True, world_model_normalization=True,
    )
    trainer = online_training.OnlineTrainer(env, robot_metadata("g1_29dof"), config, total_iterations=4)
    trainer.bootstrap()
    return env, trainer


@pytest.mark.parametrize("device", DEVICES)
def test_sliced_actor_gradient_equals_full_batch(device, monkeypatch):
    env, trainer = make_trainer(device)
    # Sensor noise is the only draw that slicing assigns differently; switch it off to compare.
    noiseless = functools.partial(imagine, sensor_noise=False)
    monkeypatch.setattr(online_training, "imagine", noiseless)
    starts = trainer.replay.sample_starts(BATCH, 10, horizon=HORIZON, clip_lengths=env.library.lengths)
    actor = trainer.actor
    with frozen_parameters(trainer.world, trainer.critic):
        actor.zero_grad(set_to_none=True)
        full = noiseless(actor, trainer.world, trainer.critic, env.library, starts, horizon=HORIZON,
                         kernels=trainer.kernels)
        (-full["objective"]).backward()
        full_grads = [p.grad.clone() for p in actor.parameters()]
        actor.zero_grad(set_to_none=True)
        trainer.policy_microbatch_size = SLICE
        sliced = trainer._imagine_in_slices(starts)
        sliced_grads = [p.grad.clone() for p in actor.parameters()]
    env.close()
    for full_grad, sliced_grad in zip(full_grads, sliced_grads, strict=True):
        assert torch.allclose(sliced_grad, full_grad, rtol=1e-4, atol=1e-6)
    for key in ("objective", "reward_objective", "bootstrap_objective"):
        assert sliced[key] == pytest.approx(float(full[key].detach()), rel=1e-5, abs=1e-6)
    for key in ("rewards", "continuation", "values", "survival", "critic_features"):
        assert torch.allclose(sliced[key], full[key].detach(), rtol=1e-5, atol=1e-6), key
    assert torch.equal(sliced["mask"], full["mask"])
    assert float(sliced["critic_raw_value_max"]) == pytest.approx(float(full["critic_raw_value_max"]), rel=1e-6)
    assert float(sliced["critic_value_above_cap_fraction"]) == pytest.approx(
        float(full["critic_value_above_cap_fraction"]))


def test_training_iteration_with_policy_slices_runs():
    env, trainer = make_trainer("cpu")
    trainer.policy_microbatch_size = SLICE
    record = trainer.train_iteration()
    env.close()
    assert record["actor_updates"] == 1 and record["critic_updates"] == 2
    for key in ("actor_objective", "actor_gradient_norm", "critic_loss", "imagined_reward"):
        assert torch.isfinite(torch.tensor(record[key])), key
