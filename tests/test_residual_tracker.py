"""MimicNow, PartyMimic, BlinkMimic and XMimic policies: reading their files, their inputs, playing them.

Small random networks in each trainer's file format stand in for trained ones. The action is checked against
the formula written out in numpy, the mirror image against a mirrored robot and motion. The comparison with the
authors' own code and weights is tools/check_residual_tracker.py.
"""

import json
import math
import sys

import numpy as np
import pytest

pytest.importorskip("robojudo")
pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from test_motion_switch import motion_file, yaw  # noqa: E402
from test_official_supermimic import _env_data  # noqa: E402

import mimic2real.deploy.g1_supermimic_cfg as configs  # noqa: E402
from mimic2real.deploy import motion_switch  # noqa: E402
from mimic2real.deploy import official_supermimic as om  # noqa: E402
from mimic2real.deploy import residual_tracker as rt  # noqa: E402
from mimic2real.deploy.joint_limits import AHEAD, APPROACH, cap_torque, limit_targets  # noqa: E402
from mimic2real.deploy.residual_tracker_policy import ResidualTrackerMotionPolicy  # noqa: E402
from mimic2real.upstream import WORKSPACE  # noqa: E402

sys.path.insert(0, str(WORKSPACE / "tools"))
import download_trackers  # noqa: E402

DOF = configs.G1SuperMimicDoF()
NAMES = list(DOF.joint_names)
DEFAULT = np.asarray(DOF.default_pos, np.float32)
SCALE = np.asarray(configs.G1ResidualTrackerPolicyCfg.model_fields["action_scales"].default, np.float32)
KD_OVER_KP = np.asarray(DOF.damping) / np.asarray(DOF.stiffness)
ROBOT = (NAMES, DEFAULT, SCALE, KD_OVER_KP)


def random_weights(*, keypoints=False, skip=0, seed=0):
    rng = np.random.default_rng(seed)
    row = 99 + 27 * keypoints
    weights = {}
    for name, sizes in (("enc", (730, 12, 4)), ("dec", (4 + 73 * skip + 990 + 27 * keypoints, 16, 8, 29))):
        for layer, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            weights[f"{name}.{2 * layer}.weight"] = rng.normal(0, 1 / math.sqrt(a), (b, a))
            weights[f"{name}.{2 * layer}.bias"] = rng.normal(0, 0.1, b)
    for name, width in (("obs_norm", row), ("goal_norm", 730)):
        weights[f"{name}.mean"], weights[f"{name}.var"] = rng.normal(0, 0.3, width), rng.uniform(0.3, 2, width)
        weights[f"{name}.count"] = np.array(100.0)
    return {k: torch.tensor(np.asarray(v, np.float32)) for k, v in weights.items()}


def save(path, method, *, weights=None, **changes):
    """A checkpoint file as ``method``'s trainer writes it."""
    skip = changes.get("pi_skip", 0)
    weights = weights or random_weights(keypoints=method == "partymimic", skip=skip)
    args = {"hist": 10, "goal_frames": 10}
    if method == "mimicnow":
        weights = {**weights, "symmetric_policy": torch.tensor(True), "prior.default_q": torch.tensor(DEFAULT),
                   "prior.alpha": torch.tensor(SCALE), "prior.kd_over_kp": torch.tensor(KD_OVER_KP, dtype=torch.float32)}
        torch.save({"pi": weights, "args": args,
                    "architecture": {"action_prior": "reference_pd", "action_prior_rho": 0.25, **changes}}, path)
    elif method == "xmimic":
        arrays = {}
        for name, value in weights.items():
            network, _, rest = name.partition(".")
            if network in ("enc", "dec"):
                index, leaf = rest.split(".")
                name = f"{network}.{int(index) // 2}.{leaf[0]}"
                value = value.T if leaf == "weight" else value
            arrays[name] = value.numpy()
        test = changes.pop("test", {})
        np.savez(path, **arrays, **test, meta=json.dumps({"args": {**args, "pi_act": "elu", **changes}}))
    else:
        weights = {**weights, "ref_q0": torch.tensor(DEFAULT), "ref_alpha": torch.tensor(SCALE)}
        extra = {"obs_err": "kp"} if method == "partymimic" else {}
        torch.save({"pi": weights, "args": {**args, **extra, **changes}}, path)
    return path


def by_hand(weights, history, goal, *, rho=0.0, errors=None, skip=0):
    """The policy written out for one robot."""
    w = {k: v.numpy().astype(np.float64) for k, v in weights.items()}

    def network(name, x):
        layers = sum(k.startswith(name) and k.endswith("weight") for k in w)
        for k in range(layers):
            x = w[f"{name}.{2 * k}.weight"] @ x + w[f"{name}.{2 * k}.bias"]
            x = np.where(x > 0, x, np.expm1(x)) if k < layers - 1 else x
        return x

    def normal(name, x, part=slice(None)):
        return (x - w[f"{name}.mean"][part]) / np.sqrt(w[f"{name}.var"][part] + 1e-4)

    parts = [np.tanh(network("enc", normal("goal_norm", goal))), normal("goal_norm", goal)[: 73 * skip],
             np.concatenate([normal("obs_norm", row, slice(99)) for row in history])]
    if errors is not None:
        parts.append(normal("obs_norm", errors, slice(99, None)))
    hold = (goal[15:44] - DEFAULT + rho * KD_OVER_KP * 10 * goal[44:73]) / SCALE
    return network("dec", np.concatenate(parts)) + hold


def act(tracker, history, goal, errors=None):
    condition = tracker.reference_condition(torch.tensor(goal[None], dtype=torch.float32))
    if errors is not None:
        condition = torch.cat((condition, torch.tensor(errors[None], dtype=torch.float32)), -1)
    return tracker(torch.tensor(history[None], dtype=torch.float32), condition)[0].numpy()


@pytest.mark.parametrize("method, settings", [
    ("blinkmimic", {}), ("partymimic", {}), ("xmimic", {"action_prior_rho": 0.25}), ("xmimic", {"pi_skip": 3})])
def test_the_action_is_the_references_target_plus_the_networks_correction(tmp_path, method, settings):
    weights = random_weights(keypoints=method == "partymimic", skip=settings.get("pi_skip", 0))
    path = save(tmp_path / ("policy.npz" if method == "xmimic" else "policy.pt"), method, weights=weights, **settings)
    tracker = rt.ResidualTracker.load(path, *ROBOT)
    assert tracker.method.lower() == method
    rng = np.random.default_rng(1)
    history, goal = rng.normal(0, 0.5, (10, 99)), rng.normal(0, 0.5, 730)
    errors = rng.normal(0, 0.1, 27) if method == "partymimic" else None
    expected = by_hand(weights, history, goal, rho=settings.get("action_prior_rho", 0.0), errors=errors,
                       skip=settings.get("pi_skip", 0))
    np.testing.assert_allclose(act(tracker, history, goal, errors), expected, atol=2e-5)


def poses(seed, frames=30):
    """A smooth random motion: pelvis positions, orientations, joints."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, frames)[:, None]

    def wave(size, scale):
        return scale * np.sin(2 * np.pi * (t * rng.uniform(0.2, 1, size) + rng.uniform(0, 1, size)))

    angles = wave(3, 0.6)
    half = np.linalg.norm(angles, axis=1, keepdims=True) / 2
    quat = np.concatenate((np.cos(half), angles / (2 * half) * np.sin(half)), axis=1)
    return wave(3, 0.4) + [0, 0, 0.78], quat, DEFAULT + wave(29, 0.4)


def mirrored_joints(q):
    """What a robot seen in a mirror does: left and right change places, roll and yaw turn over."""
    out = np.empty_like(q)
    for k, name in enumerate(NAMES):
        other = name.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_")
        out[..., NAMES.index(other)] = q[..., k] * (-1 if "roll" in name or "yaw" in name else 1)
    return out


def mirrored(pos, quat, joints):
    return pos * [1, -1, 1], quat * [1, -1, 1, -1], mirrored_joints(joints)


def test_mimicnow_acts_in_mirror_image_on_a_mirrored_robot(tmp_path):
    weights = random_weights()
    tracker = rt.ResidualTracker.load(save(tmp_path / "policy.pt", "mimicnow", weights=weights), *ROBOT)
    assert tracker.method == "MimicNow" and tracker.mirrored and tracker.rho == 0.25
    motion, robot = poses(0), poses(1)
    last = np.random.default_rng(2).normal(0, 1, (30, 29))
    turn = np.random.default_rng(3).normal(0, 1, (30, 3))

    def inputs(motion, robot, last, turn):
        speed = np.gradient(robot[2], axis=0) * 50
        rows = [rt.observation(robot[1][k], turn[k], robot[2][k] - DEFAULT, speed[k], last[k], motion[1][k])
                for k in range(10)]
        return np.array(rows), rt.goals(*motion)[9]

    seen, image = inputs(motion, robot, last, turn), inputs(
        mirrored(*motion), mirrored(*robot), mirrored_joints(last), turn * [-1, 1, -1])
    action = act(tracker, *seen)
    np.testing.assert_allclose(act(tracker, *image), mirrored_joints(action), atol=2e-5)
    # The mean of the network's answer and its mirror image's.
    expected = (by_hand(weights, *seen, rho=0.25) + mirrored_joints(by_hand(weights, *image, rho=0.25))) / 2
    np.testing.assert_allclose(action, expected, atol=2e-5)


def test_goals_do_not_depend_on_where_the_motion_was_recorded():
    pos, quat, joints = poses(4)
    moved = rt.goals(om.quat_apply(yaw(1.2), pos) + [3, -2, 0], om.quat_multiply(yaw(1.2), quat), joints)
    np.testing.assert_allclose(moved, rt.goals(pos, quat, joints), atol=1e-4)
    walk = np.stack((0.02 * np.arange(20), np.zeros(20), np.full(20, 0.78)), -1)  # 1 m/s along +x, facing +y
    goal = rt.goals(walk, np.tile(yaw(np.pi / 2), (20, 1)), np.tile(DEFAULT, (20, 1))).reshape(20, 10, 73)
    np.testing.assert_allclose(goal[0, :, :3], [[0, -0.02 * k, 0] for k in range(1, 11)], atol=1e-6)
    np.testing.assert_allclose(goal[0, :, 9:15], [[0, -1, 0, 0, 0, 0]] * 10, atol=1e-5)
    np.testing.assert_allclose(goal[-1, :, :3], 0, atol=1e-6)  # past the end the last frame stays


def test_keypoint_errors_are_the_limbs_own():
    keypoints = rt.Keypoints(configs.G1_MODEL, NAMES)
    raised = DEFAULT.astype(float).copy()
    raised[NAMES.index("left_shoulder_pitch_joint")] -= 0.5
    reference = keypoints(yaw(0.0), DEFAULT)
    np.testing.assert_allclose(rt.keypoint_errors(keypoints(yaw(2.0), DEFAULT), reference), 0, atol=1e-6)
    errors = rt.keypoint_errors(keypoints(yaw(2.0), raised), reference)
    assert np.linalg.norm(errors[:3]) > 0.1  # the left wrist; then the right one and the ankles
    np.testing.assert_allclose(errors[3:12], 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(errors[12:15]), 0.5, atol=1e-6)
    np.testing.assert_allclose(errors[15:], 0, atol=1e-6)


def test_files_the_loader_would_misread_are_refused(tmp_path):
    def load(name, method, **changes):
        return rt.ResidualTracker.load(save(tmp_path / name, method, **changes), *ROBOT)

    with pytest.raises(ValueError, match="pi_body"):
        load("a.npz", "xmimic", pi_body=3)
    with pytest.raises(ValueError, match="pi_body"):
        load("a.pt", "mimicnow", pi_body=3)
    with pytest.raises(ValueError, match="interface"):
        load("b.pt", "blinkmimic", interface="keypoint")
    with pytest.raises(ValueError, match="ten ticks"):
        load("c.pt", "blinkmimic", hist=5)
    with pytest.raises(ValueError, match="does not know"):
        load("d.pt", "blinkmimic", weights={**random_weights(), "gate.weight": torch.zeros(2, 2)})
    with pytest.raises(ValueError, match="sizes"):
        load("e.pt", "blinkmimic", weights=random_weights(skip=1))
    broken = random_weights()
    broken["dec.0.bias"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        load("f.pt", "blinkmimic", weights=broken)
    path = save(tmp_path / "g.pt", "mimicnow")
    with pytest.raises(ValueError, match="differs from the robot's"):
        rt.ResidualTracker.load(path, NAMES, DEFAULT + 0.1, SCALE, KD_OVER_KP)


def test_an_xmimic_file_is_checked_with_its_own_example(tmp_path):
    weights = random_weights()
    rng = np.random.default_rng(5)
    history, goal = rng.normal(0, 0.5, (3, 10, 99)).astype(np.float32), rng.normal(0, 0.5, (3, 730)).astype(np.float32)
    action = np.array([by_hand(weights, h, g) for h, g in zip(history, goal, strict=True)], np.float32)
    test = {"test_oh": history, "test_g": goal, "test_a": action}
    assert rt.ResidualTracker.load(save(tmp_path / "a.npz", "xmimic", weights=weights, test=test), *ROBOT).tilt_only is False
    with pytest.raises(ValueError, match="differ from XMimic's own"):
        rt.ResidualTracker.load(
            save(tmp_path / "b.npz", "xmimic", weights=weights, test={**test, "test_a": action[:, ::-1]}), *ROBOT)


@pytest.fixture
def motions(tmp_path):
    folder = tmp_path / "library"
    folder.mkdir()
    motion_file(folder / "step_left.npz", 41, start=(5.0, -2.0), heading=2.0, side=0.6, bend=0.5)
    return motion_file(tmp_path / "stand.npz", 20), motion_switch.library_files(folder)


@pytest.mark.parametrize("method, settings", [
    ("mimicnow", {}), ("partymimic", {}), ("blinkmimic", {}), ("xmimic", {"obs_mode": "tilt"})])
def test_the_policy_plays_a_motion_and_switches(tmp_path, motions, method, settings):
    stand, library = motions
    path = save(tmp_path / ("policy.npz" if method == "xmimic" else "policy.pt"), method, **settings)
    cfg = configs.G1ResidualTrackerPolicyCfg(checkpoint=path, motion_file=stand)
    tracker = rt.ResidualTracker.load(path, *ROBOT)
    joints = DEFAULT + 0.05

    def run(facing, drift=0.0):
        policy = ResidualTrackerMotionPolicy(configs.with_motion_library(cfg, library))
        out = []
        for k in range(40):
            if k == 25:
                policy.request_motion("step_left", 1)
            data = _env_data(joints, quat_xyzw=yaw(facing + drift * k)[[1, 2, 3, 0]])
            obs, extras = policy.get_observation(data, {})
            target = policy.get_action(obs)
            policy.post_step_callback([])
            out.append((extras["motion_index"], extras["frame"], obs, target))
        assert policy.last_request["accepted"]
        # The ONNX call is the network that was read.
        history, condition = obs[:990].reshape(1, 10, 99), obs[None, 990:]
        action = tracker(torch.tensor(history), torch.tensor(condition))[0].numpy()
        np.testing.assert_allclose(target, np.clip(action, -20, 20) * SCALE, atol=1e-4)
        return out

    ahead, turned = run(0.0), run(2.0)
    assert [o[:2] for o in ahead[24:28]] == [(0, 19), (1, 0), (1, 1), (1, 2)]
    for a, b in zip(ahead, turned, strict=True):  # the robot's facing at the start does not matter
        np.testing.assert_allclose(a[2], b[2], atol=2e-5)
    # Turning away from the reference shows, unless the policy was trained to see the tilt only.
    shown = run(0.0, drift=0.01)[-1][2][:990].reshape(10, 99)[-1, -6:]
    # First row, second column of the reference's orientation in the robot's axes, 0.39 rad to its right.
    np.testing.assert_allclose(shown[1], 0.0 if method == "xmimic" else math.sin(0.39), atol=1e-4)


def test_targets_beyond_a_joints_limit():
    limits = np.tile([-1.0, 1.0], (4, 1))
    targets = np.array([3.0, 3.0, 3.0, -9.0])
    joints, still = np.array([0.0, 0.9, 1.05, 0.0]), np.zeros(4)
    np.testing.assert_array_equal(limit_targets("clamp", targets, limits, joints, still), [1, 1, 1, -1])
    np.testing.assert_array_equal(limit_targets("free", targets, limits, joints, still), targets)
    # Let through with room left, less when close, nothing beyond the limit at or past it.
    np.testing.assert_allclose(
        limit_targets("approach", targets, limits, joints, still), [3, 1 + 0.1 * APPROACH, 1, -1 - APPROACH])
    fast = limit_targets("approach", targets, limits, joints, np.array([0, 2.5, 0, 0]))
    np.testing.assert_allclose(fast[1], 1 + (0.1 - 2.5 * AHEAD) * APPROACH)  # what is left after the next tick
    inside = np.array([0.5, -0.5, 0.0, 0.9])
    np.testing.assert_array_equal(limit_targets("approach", inside, limits, joints, still), inside)
    with pytest.raises(ValueError, match="unknown rule"):
        limit_targets("other", targets, limits, joints, still)


def test_targets_that_ask_for_more_than_the_effort():
    effort, kp, kd = np.full(5, 50.0), np.array([28.5, 28.5, 28.5, 28.5, 0.0]), np.full(5, 1.8)
    joints, speed = np.array([0.1, 0.1, -0.2, 0.0, 0.0]), np.array([0.0, 4.0, -4.0, 0.0, 0.0])
    targets = np.array([3.0, -2.5, 2.5, 1.0, 9.0])
    capped = cap_torque(targets, effort, kp, kd, joints, speed)
    asked = kp * (capped - joints) - kd * speed
    np.testing.assert_allclose(asked, [50, -50, 50, 28.5, 0], atol=1e-9)
    np.testing.assert_array_equal(capped[3:], targets[3:])  # within the effort, and a joint without stiffness


def test_downloaded_weights_must_be_the_ones_checked(tmp_path, monkeypatch):
    source = tmp_path / "weights.pt"
    source.write_bytes(b"weights")
    good = download_trackers.sha256(source)
    monkeypatch.setitem(download_trackers.WEIGHTS, "mimicnow", (source.as_uri(), good))
    path, new = download_trackers.download("mimicnow", tmp_path / "policies")
    assert new and path.read_bytes() == b"weights" and not download_trackers.download("mimicnow", tmp_path / "policies")[1]
    source.write_bytes(b"something else")
    path.unlink()
    with pytest.raises(ValueError, match="SHA-256"):
        download_trackers.download("mimicnow", tmp_path / "policies")
    assert list(path.parent.iterdir()) == []
