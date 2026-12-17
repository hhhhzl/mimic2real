"""CPU MuJoCo SuperMimic environment: interface, physics parity and randomization."""

import hashlib

import numpy as np
import pytest
import torch

from mimic2real.backends.mujoco_cpu.supermimic_env import (
    ENCODER_BIAS_RANGE,
    FOOT_FRICTION_RANGE,
    UPSTREAM_SOURCES,
    FoundationConfig,
    MujocoCpuSuperMimicEnv,
)
from mimic2real.upstream import DATA, LAFAN_NPZ_DIR, SUPERMIMIC_ROOT

MANIFEST = LAFAN_NPZ_DIR / "manifest.json"
CLIPS = ("walk1_subject1", "run1_subject2")
# Keys and widths of env.py's transition for G1 29DoF with motion_anchor_ori_b.
TRANSITION = {
    "state": (71,), "action": (29,), "previous_action": (29,), "observation": (99,),
    "clean_observation": (99,), "context": (33,), "motion_id": (), "frame_id": (), "episode_id": (),
    "episode_step": (), "next_state": (71,), "next_observation": (99,), "next_clean_observation": (99,),
    "reward": (), "terminated": (), "time_out": (), "motion_end": (),
}


def make_env(num_envs=4, training=False, device="cpu", seed=0, **overrides):
    factory = FoundationConfig.training if training else FoundationConfig
    config = factory(manifest=MANIFEST, clips=CLIPS, num_envs=num_envs, seed=seed, motion_anchor_ori_b=True,
                     **overrides)
    return MujocoCpuSuperMimicEnv(config, device=device, threads=2)


@pytest.fixture(scope="module")
def training_env():
    env = make_env(training=True)
    yield env
    env.close()


def test_mirrored_upstream_files_are_unchanged():
    for path, digest in UPSTREAM_SOURCES.items():
        actual = hashlib.sha256((SUPERMIMIC_ROOT / path).read_bytes()).hexdigest()
        assert actual == digest, f"{path} changed upstream: re-synchronize mimic2real/backends/mujoco_cpu/supermimic_env.py"


def test_transition_has_upstream_layout(training_env):
    env = training_env
    _, reward, terminated, truncated, extras = env.step(torch.zeros(env.num_envs, 29))
    transition = extras["transition"]
    assert set(transition) == set(TRANSITION)
    for key, width in TRANSITION.items():
        assert tuple(transition[key].shape) == (env.num_envs, *width), key
    assert transition["state"].dtype == torch.float32
    assert transition["terminated"].dtype == torch.bool
    assert set(extras["episodes"]) == {"steps", "return", "terminated", "time_out", "motion_end"}
    inputs = env.policy_input()
    assert tuple(inputs["history"].shape) == (env.num_envs, 10, 99)
    assert tuple(inputs["future_reference"]["body_pos_w"].shape) == (env.num_envs, 10, 14, 3)


def test_kinematic_replay_reproduces_library_bodies():
    env = make_env(num_envs=32)
    try:
        library, worlds = env.library, torch.arange(32)
        for clip in range(len(library)):
            frames = torch.linspace(0, int(library.lengths[clip]) - 1, 32).round().long()
            motions = torch.full_like(frames, clip)
            reference = library.get_frame(motions, frames)
            env.write_state(worlds, library.root_state(motions, frames), reference["joint_pos"],
                            reference["joint_vel"])
            bodies = env.read_bodies()
            for key in ("body_pos_w", "body_lin_vel_w", "body_ang_vel_w"):
                assert (bodies[key] - reference[key]).abs().max() < 1e-4, key
            quat_error = torch.minimum((bodies["body_quat_w"] - reference["body_quat_w"]).abs(),
                                       (bodies["body_quat_w"] + reference["body_quat_w"]).abs())
            assert quat_error.max() < 1e-4
    finally:
        env.close()


@pytest.mark.skipif(not (DATA / "parity/walk1_subject1.npz").exists(), reason="no Warp recording")
def test_open_loop_physics_matches_warp_recording():
    recording = np.load(DATA / "parity/walk1_subject1.npz")
    env = make_env(num_envs=1)
    try:
        J = 29
        first = torch.tensor(recording["state"][:1])
        env.write_state(torch.arange(1), torch.cat((first[:, :7], first[:, 7 + J : 13 + J]), -1),
                        first[:, 7 : 7 + J], first[:, 13 + J :], reset=True)
        for t in range(25):
            state = env._step_physics(torch.tensor(recording["action"][t : t + 1])).double().numpy()[0]
            assert np.abs(state[7 : 7 + J] - recording["next_state"][t][7 : 7 + J]).max() < 1e-4, t
    finally:
        env.close()


def test_randomization_reaches_model_and_context(training_env):
    env = training_env
    fields = {field.name: field for field in env.sim.fields}
    friction = fields["geom_friction"].values[:, 0]
    low, high = FOOT_FRICTION_RANGE
    assert ((friction >= low) & (friction <= high)).all() and np.unique(friction).size == env.num_envs
    np.testing.assert_allclose(env.context[:, 0].numpy(), friction, atol=1e-7)
    nominal = np.asarray(env.meta["nominal_torso_ipos"])
    np.testing.assert_allclose(fields["body_ipos"].values - nominal, env.context[:, -3:].numpy(), atol=1e-7)
    # mj_setConst ran per world: the contact regularization differs between worlds.
    invweight = fields["body_invweight0"].values
    assert not np.allclose(invweight[0], invweight[1])
    bias = env.context[:, 1:30]
    assert torch.equal(bias, env.encoder_bias)
    assert bias.abs().max() <= ENCODER_BIAS_RANGE[1] and bias.abs().max() > 0


def test_actuator_targets_subtract_encoder_bias(training_env):
    env = training_env
    action = torch.linspace(-1, 1, 29).expand(env.num_envs, 29).clone()
    bias = env.encoder_bias.clone()
    env.step(action)
    expected = env.action_offset + env.action_scale * action - bias
    ctrl = torch.from_numpy(env.sim.ctrl[:, env._actuator_of_joint]).float()
    assert torch.allclose(ctrl, expected, atol=1e-6)


def test_reset_resamples_encoder_bias_only_for_reset_worlds(training_env):
    env = training_env
    before = env.encoder_bias.clone()
    env.reset(env_ids=torch.tensor([1]))
    assert torch.equal(env.encoder_bias[[0, 2, 3]], before[[0, 2, 3]])
    assert not torch.equal(env.encoder_bias[1], before[1])
    assert torch.equal(env.context[:, 1:30], env.encoder_bias)


def test_seeded_environments_repeat_exactly():
    runs = []
    for _ in range(2):
        env = make_env(training=True, seed=3)
        actions = torch.Generator().manual_seed(1)
        states = []
        for _ in range(20):
            _, reward, _, _, extras = env.step(0.3 * torch.randn(4, 29, generator=actions))
            states.append(torch.cat((extras["transition"]["next_observation"], reward[:, None]), -1))
        runs.append(torch.stack(states))
        env.close()
    assert torch.equal(runs[0], runs[1])


def test_diverged_physics_raises_like_warp():
    env = make_env(num_envs=2)
    try:
        env.sim.datas[0].qvel[:] = np.nan
        with pytest.raises(FloatingPointError):
            env.step(torch.zeros(2, 29))
    finally:
        env.close()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_device_matches_cpu():
    results = []
    for device in ("cpu", "mps"):
        env = make_env(device=device)
        # Random starts come from per-device generators; fix them to compare physics.
        env.reset(options={"motion_id": torch.tensor([0, 1, 0, 1]), "frame_id": torch.tensor([0, 0, 100, 100])})
        for _ in range(10):
            _, reward, _, _, extras = env.step(torch.full((4, 29), 0.2, device=device))
        results.append((extras["transition"]["next_state"].cpu(), reward.cpu()))
        env.close()
    assert torch.allclose(results[0][0], results[1][0], atol=1e-5)
    assert torch.allclose(results[0][1], results[1][1], atol=1e-6)
