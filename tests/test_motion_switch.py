"""Motions put in while a policy plays its own: the policies, the command port, the replayed reference."""

import json
import math
import socket
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("robojudo")
pytest.importorskip("onnxruntime")

from test_official_supermimic import _env_data, write_export  # noqa: E402

import mimic2real.deploy.g1_supermimic_cfg as configs  # noqa: E402
from mimic2real.deploy import motion_switch  # noqa: E402
from mimic2real.deploy import official_supermimic as om  # noqa: E402
from mimic2real.upstream import RELEASED_POLICY  # noqa: E402

DOF = configs.G1SuperMimicDoF()
BODIES = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
          "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
          "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]


def yaw(angle):
    return np.array([math.cos(angle / 2), 0, 0, math.sin(angle / 2)])


def motion_file(path, frames, *, start=(0.0, 0.0), heading=0.0, side=0.0, bend=0.0, turn=0.0):
    """A stand at the default pose that goes ``side`` m to the left, bends the knees and turns, and,
    unless ``turn`` is given, comes back: from and to rest."""
    s = np.linspace(0, 1, frames)
    there = 0.5 - 0.5 * np.cos((1 if turn else 2) * np.pi * s)
    joints = np.tile(np.asarray(DOF.default_pos, float), (frames, 1))
    joints[:, DOF.joint_names.index("left_knee_joint")] += bend * there
    quat = np.array([yaw(heading + turn * h) for h in there])
    pos = np.array([*start, 0.78]) + om.quat_apply(yaw(heading), np.stack((0 * there, side * there, 0 * there), -1))
    n = len(BODIES)
    np.savez(path, fps=50.0, quaternion_order="wxyz", joint_names=DOF.joint_names, body_names=BODIES,
             joint_pos=joints.astype(np.float32), joint_vel=np.gradient(joints, axis=0).astype(np.float32) * 50,
             body_pos_w=np.repeat(pos[:, None], n, 1).astype(np.float32),
             body_quat_w=np.repeat(quat[:, None], n, 1).astype(np.float32),
             body_lin_vel_w=np.zeros((frames, n, 3), np.float32), body_ang_vel_w=np.zeros((frames, n, 3), np.float32))
    return path


@pytest.fixture
def motions(tmp_path):
    """A stand, and a step to the left and a turn made elsewhere, facing elsewhere."""
    folder = tmp_path / "library"
    folder.mkdir()
    motion_file(folder / "step_left.npz", 41, start=(5.0, -2.0), heading=2.0, side=0.6, bend=0.5)
    motion_file(folder / "turn_left.npz", 31, start=(1.0, 1.0), heading=-1.0, turn=0.8)
    return motion_file(tmp_path / "stand.npz", 20), motion_switch.library_files(folder)


def official(tmp_path, stand, library):
    from mimic2real.deploy.official_supermimic_policy import OfficialSuperMimicMotionPolicy

    folder, _ = write_export(tmp_path / "policy", joints=DOF.joint_names, default=DOF.default_pos,
                             scale=configs.G1OfficialSuperMimicPolicyCfg.model_fields["action_scales"].default)
    cfg = configs.G1OfficialSuperMimicPolicyCfg(policy_dir=folder, motion_file=stand)
    return OfficialSuperMimicMotionPolicy(configs.with_motion_library(cfg, library))


def test_a_library_motion_takes_over_where_the_reference_is(tmp_path, motions):
    policy = official(tmp_path, *motions)
    robot = np.array([0.3, 0.4, 0.78])  # facing 0.5 rad; the stand is put on it at the first tick
    facing = yaw(0.5)
    shown = []

    def tick(request=None):
        if request:
            policy.request_motion(request, 1)
        obs, extras = policy.get_observation(
            _env_data(policy.default_dof_pos, position=robot, odom=facing[[1, 2, 3, 0]]), {})
        policy.post_step_callback([])
        shown.append((extras["motion_index"], extras["frame"]))
        assert extras["CALLBACK"] == []
        return obs[930 + 580:930 + 583]  # the reference's pelvis as the robot sees it

    for _ in range(30):  # beyond the stand's last frame: held
        np.testing.assert_allclose(tick(), 0, atol=1e-5)
    assert shown[-1] == (0, 19) and set(policy.ready_motions()) == {"step_left", "turn_left"}

    seen = [tick("step_left")] + [tick() for _ in range(5)]
    assert shown[30:33] == [(1, 0), (1, 1), (1, 2)] and policy.last_request["accepted"]
    np.testing.assert_allclose(seen[0], 0, atol=1e-5)  # it starts where the stand was, facing the same way

    # Mid-motion the reference moves and nothing else continues it: refused, and the motion goes on.
    for _ in range(9):
        tick()
    assert policy.ready_motions() == []
    left = tick("turn_left")
    assert not policy.last_request["accepted"] and "left_knee_joint" in policy.last_request["reason"]
    assert shown[-1] == (1, 15) and left[1] > 0.3 and abs(left[0]) < 1e-5  # to the robot's left
    tick("no_such_motion")
    assert "no motion" in policy.last_request["reason"]

    for _ in range(30):
        tick()
    assert policy.ready_motions() == ["step_left", "turn_left"]
    np.testing.assert_allclose(tick("turn_left"), 0, atol=1e-5)
    for _ in range(35):
        tick()
    # The next one starts from the heading the turn ended with.
    tick("step_left")
    for _ in range(20):
        peak = tick()
    side = om.quat_apply(yaw(0.8), np.array([0, 0.6, 0]))
    np.testing.assert_allclose(peak, side, atol=1e-4)

    # The reference put together from the record is the one the policy tracked.
    order = [om.ReferenceMotion(f, DOF.joint_names) for f in policy.motion_files]
    index, frame = np.array(shown).T
    pos, quat, joints = motion_switch.reference_poses([(m.root_pos, m.root_quat, m.joint_pos) for m in order], index, frame)
    placed_pos, placed_quat = policy.goal.pelvis([frame[-1]])
    start = om.quat_multiply(facing, om.quat_conjugate(yaw(0.0)))
    np.testing.assert_allclose(om.quat_apply(start, pos[-1] - pos[0])[:2], placed_pos[0][:2] - robot[:2], atol=1e-6)
    np.testing.assert_allclose(om.quat_matrix(om.quat_multiply(start, quat[-1])), om.quat_matrix(placed_quat[0]), atol=1e-6)
    np.testing.assert_allclose(joints[-1], policy.motion.joint_pos[frame[-1]])
    assert np.linalg.norm(np.diff(pos, axis=0), axis=1).max() < 0.05  # the step's own speed, no jumps

    policy.reset()  # X pressed again
    tick()
    assert shown[-1] == (0, 0)


@pytest.mark.skipif(not RELEASED_POLICY.is_file(), reason="needs the released checkpoint")
def test_the_released_policy_switches_too(tmp_path, motions):
    import torch
    from robojudo.policy.supermimic_policy import SuperMimicMotionPolicy

    from mimic2real.deploy.switching_supermimic_policy import SwitchingSuperMimicMotionPolicy

    stand, library = motions
    cfg = configs.G1SuperMimicMotionPolicyCfg(checkpoint=RELEASED_POLICY, motion_file=stand)
    policy = SwitchingSuperMimicMotionPolicy(configs.with_motion_library(cfg, library))
    alone = SuperMimicMotionPolicy(cfg.model_copy(update={"motion_file": library[0]}))

    def data(heading):
        out = _env_data(policy.default_dof_pos, quat_xyzw=yaw(heading)[[1, 2, 3, 0]])
        out["torso_quat"] = out["base_quat"]
        return out

    for _ in range(25):
        policy.get_observation(data(0.5), {})
        policy.post_step_callback([])
    policy.request_motion("step_left", 3)
    for k in range(5):
        obs, extras = policy.get_observation(data(0.5), {})
        expected, _ = alone.get_observation(data(0.5), {})
        assert (extras["motion_index"], extras["frame"]) == (1, k)
        np.testing.assert_allclose(obs[-32:], expected[-32:], atol=1e-6)  # the motion's latent
        row = slice(9 * 99, 10 * 99)
        np.testing.assert_allclose(obs[row], expected[row], atol=1e-5)  # with the heading offset in it
        policy.post_step_callback([])
        alone.post_step_callback([])
    assert torch.allclose(policy.heading_offset, alone.heading_offset, atol=1e-5)
    policy.reset()
    assert policy.motion_index == 0 and policy.latent_cache.shape[0] == 20


def test_requests_come_in_and_the_state_goes_out_over_the_port():
    listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    listener.bind(("127.0.0.1", 0))
    listener.settimeout(1.0)
    port = motion_switch.CommandPort(0, f"127.0.0.1:{listener.getsockname()[1]}")
    asked = []
    policy = SimpleNamespace(request_motion=lambda *a: asked.append(a), motion=SimpleNamespace(name="stand", length=20),
                             _present_frame=lambda: 19, ready_motions=lambda: ["step_left"], last_request=None)

    def ask(name, number, age=0.0, running=True):
        listener.sendto(json.dumps({"play": name, "id": number, "time": time.monotonic() - age}).encode(),
                        ("127.0.0.1", port.port))
        time.sleep(0.01)
        port.poll(policy, running)

    port.poll(policy, True)  # nothing there
    ask("step_left", 1)
    assert asked == [("step_left", 1)]
    ask("step_left", 2, age=0.5)
    assert "s old" in port.last_refused["reason"] and len(asked) == 1
    ask("step_left", 3, running=False)
    assert "not running" in port.last_refused["reason"] and len(asked) == 1
    listener.sendto(b"not json", ("127.0.0.1", port.port))
    ask("step_left", 4)
    assert asked[-1] == ("step_left", 4) and port.last_refused is None

    odometry = SimpleNamespace(world_position=np.arange(3.0), world_quaternion=np.array([1.0, 0, 0, 0]),
                               world_velocity=np.zeros(3), estimate_time=5.0, is_valid=True)
    port.publish(SimpleNamespace(dof_pos=np.zeros(29), mocap_odometry=odometry), policy, "RL_DEFAULT", True)
    state = json.loads(listener.recv(65536))
    assert state["motion"] == "stand" and state["ready"] == ["step_left"] and state["pelvis"]["position"] == [0, 1, 2]
    port.publish(SimpleNamespace(dof_pos=np.zeros(29)), policy, "DAMPING_DEFAULT", False)
    state = json.loads(listener.recv(65536))
    assert state["ready"] == [] and state["pelvis"] is None and not state["running"]
    listener.close()
    for _ in range(3):  # nobody listens: the robot goes on
        port.publish(SimpleNamespace(dof_pos=np.zeros(29)), policy, "RL_DEFAULT", True)
        port.poll(policy, True)
    port.close()


def test_a_library_needs_a_policy_that_can_switch(motions):
    stand, library = motions
    cfg = configs.G1SuperMimicMotionPolicyCfg(checkpoint=RELEASED_POLICY, motion_file=stand)
    switching = configs.with_motion_library(cfg, library)
    assert switching.policy_type == "SwitchingSuperMimicMotionPolicy" and len(switching.motion_library) == 2
    assert switching.checkpoint == cfg.checkpoint and switching.motion_anchor_ori_b is True
    with pytest.raises(ValueError, match="looping"):
        configs.with_motion_library(cfg.model_copy(update={"loop_motion": True}), library)
    with pytest.raises(FileNotFoundError):
        motion_switch.library_files(stand.parent / "nothing")
