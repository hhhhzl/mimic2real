"""The official SuperMimic actor with a root-position goal: network, observation, goal, RoboJuDo policy.

A small random export in the real file format stands in for a trained policy. The network
(ONNX Runtime, and its torch reference) is checked against an independent numpy
implementation; the goal against hand-computed cases. The network tests need onnx and
onnxruntime, the RoboJuDo policy tests robojudo; each is skipped without them.
"""

import hashlib
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mimic2real.deploy import official_supermimic as om  # noqa: E402

JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
DEFAULT = [-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
           0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0]
# SuperMimic's motor presets (kp, effort): action scale = 0.25 effort / kp.
_PRESETS = [
    (r"_(elbow|shoulder_pitch|shoulder_roll|shoulder_yaw|wrist_roll)_joint", 14.25062309787429, 25.0),
    (r"(hip_pitch|hip_yaw|waist_yaw)_joint", 40.17923863450712, 88.0),
    (r"(hip_roll|knee)_joint", 99.09842777666111, 139.0),
    (r"wrist_(pitch|yaw)_joint", 16.77832748089279, 5.0),
    (r"(waist_pitch|waist_roll|ankle_pitch|ankle_roll)_joint", 28.50124619574858, 50.0),
]


def _scale(name):
    import re

    (kp, effort), = [(kp, e) for pattern, kp, e in _PRESETS if re.search(pattern, name)]
    return 0.25 * effort / kp


# What the export of a policy says that reads motion capture as a sensor.
CAPTURED = {
    "observation_mode": "proprio_with_captured_pelvis",
    "observation_dimension": 98,
    "captured_pelvis": {
        "columns": ["height", "velocity_x", "velocity_y", "velocity_z", "age"],
        "maximum_age_s": 1.0, "release_s": 0.1, "resume_s": 0.2, "trained_with_errors": True,
    },
    "goal_position_limit_m": 1.0,
}


def write_export(folder, hidden=(16, 8), latent=4, seed=0, joints=None, default=None, scale=None, contract=None):
    """A random policy export in the real format (small layers); ``contract``: manifest entries."""
    contract = contract or {}
    width = contract.get("observation_dimension", 93)
    joints = JOINTS if joints is None else list(joints)
    default = DEFAULT if default is None else [float(x) for x in default]
    scale = [_scale(n) for n in joints] if scale is None else [float(x) for x in scale]
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}

    def mlp(prefix, sizes):
        for layer, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            arrays[f"{prefix}.{3 * layer}.weight"] = rng.normal(0, 1 / math.sqrt(a), (b, a)).astype(np.float32)
            arrays[f"{prefix}.{3 * layer}.bias"] = rng.normal(0, 0.1, b).astype(np.float32)
            if layer < len(sizes) - 2:
                arrays[f"{prefix}.{3 * layer + 1}.weight"] = rng.uniform(0.5, 1.5, b).astype(np.float32)
                arrays[f"{prefix}.{3 * layer + 1}.bias"] = rng.normal(0, 0.1, b).astype(np.float32)

    def normalizer(prefix, width, fixed=None):
        mean = rng.normal(0, 0.3, (1, width)).astype(np.float32)
        std = rng.uniform(0.5, 2.0, (1, width)).astype(np.float32)
        if fixed is not None:
            mean[:, fixed], std[:, fixed] = 0, 1
        arrays[prefix + "._mean"], arrays[prefix + "._std"] = mean, std
        arrays[prefix + "._var"] = std**2
        arrays[prefix + ".count"] = np.array(100, dtype=np.int64)

    normalizer("obs_normalizer", width)
    normalizer("goal_normalizers.motion", 670, fixed=slice(580, 610))
    normalizer("goal_normalizers.velocity", 3)
    mlp("encoders.motion", (670, *hidden, latent))
    mlp("encoders.velocity", (3, *hidden, latent))
    mlp("decoder", (latent + 10 * width, *hidden, 29))
    weights = folder / "policy_weights.npz"
    np.savez(weights, **arrays)
    manifest = {
        "schema": "test.official_supermimic_policy.v1",
        "origin": "test",
        "observation_mode": "proprio",
        "observation_dimension": 93,
        "history_length": 10,
        "task_goal_dimensions": {"motion": 670, "velocity": 3},
        "trained_task_slots": {"motion": 1.0},
        "hidden_dimensions": list(hidden),
        "latent_dimension": latent,
        "action_dimension": 29,
        "normalization_epsilon": 0.01,
        "layer_norm_epsilon": 1e-5,
        "joint_names": joints,
        "action_scale": scale,
        "action_offset": default,
        "goal_frames": 10,
        "goal_frame_stride": 5,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "parameter_shapes": {k: list(v.shape) for k, v in arrays.items()},
        **contract,
    }
    (folder / "policy_manifest.json").write_text(json.dumps(manifest))
    return folder, arrays


def reference_forward(arrays, goal, history, hidden):
    """An independent numpy forward pass of the exported actor."""

    def mlp(x, prefix):
        layers = len(hidden)
        for index in range(0, 3 * layers + 1, 3):
            x = x @ arrays[f"{prefix}.{index}.weight"].astype(np.float64).T + arrays[f"{prefix}.{index}.bias"]
            if index == 3 * layers:
                return x
            mean, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
            x = (x - mean) / np.sqrt(var + 1e-5) * arrays[f"{prefix}.{index + 1}.weight"] + arrays[
                f"{prefix}.{index + 1}.bias"]
            x = x * 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
        return x

    def norm(x, prefix):
        return (x - arrays[prefix + "._mean"][0]) / (arrays[prefix + "._std"][0] + 0.01)

    latent = np.tanh(mlp(norm(goal, "goal_normalizers.motion"), "encoders.motion"))
    obs = norm(history, "obs_normalizer").reshape(-1)
    return mlp(np.concatenate((latent, obs)), "decoder")


def write_motion(path, frames=60, layout="trainer", joint_order=None, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / 50.0
    joints = joint_order or JOINTS
    joint_pos = np.asarray(DEFAULT) + 0.1 * np.sin(t[:, None] + np.arange(29))
    root_pos = np.stack((0.5 * t + 1.0, 0.2 * t - 2.0, 0.78 + 0.01 * np.sin(t)), axis=-1)
    yaw = 0.3 + 0.2 * t
    root_quat = np.stack((np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)), axis=-1)
    order = [JOINTS.index(n) for n in joints]
    data = {
        "fps": np.array([50.0]),
        "joint_names": np.array(joints),
        "joint_pos": joint_pos[:, order].astype(np.float32),
        "joint_vel": rng.normal(size=(frames, 29))[:, order].astype(np.float32),
    }
    if layout == "trainer":
        data.update(root_pos_w=root_pos.astype(np.float32), root_quat_w=root_quat.astype(np.float32))
    else:
        bodies = np.stack((root_pos, root_pos + 0.1), axis=1)
        quats = np.stack((root_quat, root_quat), axis=1)
        data.update(body_pos_w=bodies.astype(np.float32), body_quat_w=quats.astype(np.float32),
                    body_names=np.array(["pelvis", "torso_link"]), quaternion_order=np.array("wxyz"))
    np.savez(path, **data)
    return path


@pytest.fixture
def export(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    return write_export(tmp_path / "policy")


def test_actor_matches_an_independent_forward_pass(export):
    folder, arrays = export
    actor = om.PortableActor(folder)
    rng = np.random.default_rng(3)
    goal, history = rng.normal(size=670), rng.normal(size=(10, 93))
    expected = reference_forward(arrays, goal, history, (16, 8))
    np.testing.assert_allclose(actor(goal, history), expected, atol=2e-5)
    np.testing.assert_allclose(actor.reference(goal, history), expected, atol=2e-5)
    batch = actor(np.stack((goal, goal)), np.stack((history, history)))
    assert batch.shape == (2, 29)
    assert actor.check_error <= om.ORACLE_TOLERANCE  # checked against torch: no oracle file here


def test_actor_is_checked_against_the_trainers_actions(export):
    folder, arrays = export
    rng = np.random.default_rng(4)
    goal, history = rng.normal(size=(4, 670)), rng.normal(size=(4, 10, 93))
    actions = np.stack([reference_forward(arrays, g, h, (16, 8)) for g, h in zip(goal, history)])
    oracle = {"goal": goal.astype(np.float32), "history": history.astype(np.float32)}
    np.savez(folder / "native_policy_oracle.npz", **oracle, action=actions.astype(np.float32))
    assert om.PortableActor(folder).check_error < 2e-5
    np.savez(folder / "native_policy_oracle.npz", **oracle, action=(actions + 0.01).astype(np.float32))
    with pytest.raises(ValueError, match="differs from the trainer's actions"):
        om.PortableActor(folder)


def test_actor_refuses_altered_weights_and_scaled_positions(export, tmp_path):
    folder, arrays = export
    manifest = json.loads((folder / "policy_manifest.json").read_text())
    altered = dict(arrays)
    altered["goal_normalizers.motion._std"] = arrays["goal_normalizers.motion._std"].copy()
    altered["goal_normalizers.motion._std"][0, 590] = 2.0
    np.savez(folder / "policy_weights.npz", **altered)
    with pytest.raises(ValueError, match="SHA-256"):
        om.PortableActor(folder)
    manifest["weights_sha256"] = hashlib.sha256((folder / "policy_weights.npz").read_bytes()).hexdigest()
    (folder / "policy_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metric scale"):
        om.PortableActor(folder)


def test_actor_that_reads_motion_capture_as_a_sensor(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    folder, arrays = write_export(tmp_path / "policy", contract=CAPTURED)
    actor = om.PortableActor(folder)
    assert actor.reads_captured_pelvis and actor.goal_position_limit == 1.0
    rng = np.random.default_rng(5)
    goal, history = rng.normal(size=670), rng.normal(size=(10, 98))
    np.testing.assert_allclose(actor(goal, history), reference_forward(arrays, goal, history, (16, 8)), atol=2e-5)
    with pytest.raises(ValueError, match="shape"):
        actor(goal, history[:, :93])
    narrow, _ = write_export(tmp_path / "narrow", contract={**CAPTURED, "observation_dimension": 93})
    with pytest.raises(ValueError, match="98 numbers"):
        om.PortableActor(narrow)
    columns = {**CAPTURED["captured_pelvis"], "columns": ["age", "height"]}
    other, _ = write_export(tmp_path / "other", contract={**CAPTURED, "captured_pelvis": columns})
    with pytest.raises(ValueError, match="motion-capture inputs"):
        om.PortableActor(other)


def test_sensor_row_and_history():
    tilt = np.array([math.cos(0.1), math.sin(0.1), 0, 0])  # 0.2 rad about x
    row = om.sensor_observation(tilt, np.ones(3), np.zeros(29), np.zeros(29), np.full(29, 2.0))
    assert row.shape == (93,)
    np.testing.assert_allclose(row[:3], [0, -math.sin(0.2), -math.cos(0.2)], atol=1e-6)
    history = om.SensorHistory()
    first = history.push(np.arange(93))
    assert (first == np.arange(93)).all()
    second = history.push(np.full(93, -1.0))
    assert (second[:9] == np.arange(93)).all() and (second[9] == -1).all()


@pytest.mark.parametrize("layout", ["trainer", "tracking"])
def test_reference_reads_both_layouts_in_the_policy_joint_order(tmp_path, layout):
    shuffled = JOINTS[::-1]
    path = write_motion(tmp_path / "m.npz", layout=layout, joint_order=shuffled)
    plain = om.ReferenceMotion(write_motion(tmp_path / "p.npz"), JOINTS)
    motion = om.ReferenceMotion(path, JOINTS)
    np.testing.assert_allclose(motion.joint_pos, plain.joint_pos, atol=1e-6)
    np.testing.assert_allclose(motion.root_pos, plain.root_pos, atol=1e-6)
    assert list(motion.window(55)) == [55, 59, 59, 59, 59, 59, 59, 59, 59, 59]
    assert list(motion.window(0)) == list(range(0, 50, 5))


def test_goal_layout_and_relative_pose(tmp_path):
    motion = om.ReferenceMotion(write_motion(tmp_path / "m.npz"), JOINTS)
    goal = om.MotionGoal(motion)  # not aligned: the reference's own world
    frames = motion.window(3)
    at_reference = goal(3, motion.root_pos[3], motion.root_quat[3])
    np.testing.assert_allclose(at_reference[:580].reshape(10, 58)[:, :29], motion.joint_pos[frames], atol=1e-6)
    np.testing.assert_allclose(at_reference[:580].reshape(10, 58)[:, 29:], motion.joint_vel[frames], atol=1e-5)
    relative = at_reference[580:610].reshape(10, 3)
    np.testing.assert_allclose(relative[0], 0, atol=1e-6)
    np.testing.assert_allclose(at_reference[610:616], [1, 0, 0, 1, 0, 0], atol=1e-6)
    # A robot 0.1 m behind the reference along its own heading sees it 0.1 m ahead.
    heading = motion.root_quat[3]
    behind = motion.root_pos[3] - om.quat_apply(heading, np.array([0.1, 0, 0]))
    np.testing.assert_allclose(goal(3, behind, heading)[580:583], [0.1, 0, 0], atol=1e-6)
    # Turned 90 deg left: the reference is on its right.
    left = om.quat_multiply(heading, [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])
    np.testing.assert_allclose(goal(3, behind, left)[580:583], [0, -0.1, 0], atol=1e-6)
    np.testing.assert_allclose(goal(3, behind, left)[610:616], [0, 1, -1, 0, 0, 0], atol=1e-6)


def test_alignment_moves_the_reference_onto_the_robot(tmp_path):
    motion = om.ReferenceMotion(write_motion(tmp_path / "m.npz"), JOINTS)
    goal = om.MotionGoal(motion)
    robot_pos = np.array([0.0, 0.0, 0.75])
    robot_quat = np.array([math.cos(1.0), 0, 0, math.sin(1.0)])  # yaw 2 rad
    goal.align(robot_pos, robot_quat, 0)
    first = goal(0, robot_pos, robot_quat)
    np.testing.assert_allclose(first[580:582], 0, atol=1e-6)  # same floor position
    assert first[582] == pytest.approx(motion.root_pos[0, 2] - 0.75, abs=1e-6)  # heights as recorded
    np.testing.assert_allclose(first[610:616], [1, 0, 0, 1, 0, 0], atol=1e-6)  # same heading
    # Later frames keep the reference's own displacement, turned with it.
    later = goal(10, robot_pos, robot_quat)[580:583]
    step = om.quat_apply(om.quat_conjugate(motion.root_quat[0]), motion.root_pos[10] - motion.root_pos[0])
    np.testing.assert_allclose(later[:2], step[:2], atol=1e-6)


def test_the_references_ankles_go_where_the_robots_are(tmp_path):
    configs = pytest.importorskip("mimic2real.deploy.g1_supermimic_cfg")
    motion = om.ReferenceMotion(write_motion(tmp_path / "m.npz"), JOINTS)
    ankles = om.AnkleMidpoint(configs.G1_MODEL, JOINTS)
    goal = om.MotionGoal(motion, ankles)
    # Held leaning forward by 0.1 rad: the ankles stay behind the pelvis.
    robot_pos = np.array([0.4, -0.3, 0.75])
    robot_quat = om.quat_multiply(_quat((0, 0, 1), 2.0), _quat((0, 1, 0), 0.1))
    joints = np.asarray(DEFAULT) + 0.05
    robot = robot_pos + ankles(robot_quat, joints)
    assert np.linalg.norm((robot - robot_pos)[:2]) > 0.05

    def reference_ankles(frame):
        position, quat = goal.pelvis([frame])
        return position[0] + ankles(quat[0], goal.motion.joint_pos[frame])

    goal.align(robot_pos, robot_quat, 0, joints)
    np.testing.assert_allclose(reference_ankles(0)[:2], robot[:2], atol=1e-6)
    position, quat = goal.pelvis([0])
    np.testing.assert_allclose(om.yaw_quat(quat[0]), om.yaw_quat(robot_quat), atol=1e-6)
    assert position[0, 2] == pytest.approx(motion.root_pos[0, 2])  # heights as recorded
    # The next motion goes on from the pelvis of this one, wherever the robot's feet are.
    before = goal.pelvis([10])[0][0]
    goal.continue_with(om.ReferenceMotion(write_motion(tmp_path / "n.npz", seed=2), JOINTS), 10)
    np.testing.assert_allclose(goal.pelvis([0])[0][0][:2], before[:2], atol=1e-6)
    # Without the joints it is the pelvis on the pelvis.
    goal.align(robot_pos, robot_quat, 0)
    np.testing.assert_allclose(goal.pelvis([0])[0][0][:2], robot_pos[:2], atol=1e-6)


def _quat(axis, angle):
    return np.concatenate(([math.cos(angle / 2)], math.sin(angle / 2) * np.asarray(axis, dtype=float)))


def test_the_goals_pelvis_takes_tilt_from_the_imu_and_heading_from_capture():
    pelvis = om.CapturedPelvis()
    tilt = om.quat_multiply(_quat([0, 1, 0], 0.2), _quat([1, 0, 0], -0.1))
    true = om.quat_multiply(_quat([0, 0, 1], 1.3), tilt)
    imu = om.quat_multiply(_quat([0, 0, 1], -0.7), true)  # the IMU's heading has its own origin
    np.testing.assert_allclose(om.quat_matrix(pelvis.orientation(imu, true, True)), om.quat_matrix(true), atol=1e-9)
    # A rigid body tilted on the pelvis: the tilt stays the IMU's, the heading is the captured one.
    captured = om.quat_multiply(true, _quat([1, 0, 0], 0.07))
    mixed = pelvis.orientation(imu, captured, True)
    up = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(om.quat_apply(om.quat_conjugate(mixed), up),
                               om.quat_apply(om.quat_conjugate(true), up), atol=1e-9)
    assert abs(float(mixed @ true)) > math.cos(0.01)
    # Lost: the captured orientation is stale and the IMU carries the heading on.
    pelvis.orientation(imu, true, True)
    step = _quat([0, 0, 1], 0.4)
    np.testing.assert_allclose(
        om.quat_matrix(pelvis.orientation(om.quat_multiply(step, imu), true, False)),
        om.quat_matrix(om.quat_multiply(step, true)), atol=1e-9)


def test_the_position_error_is_let_go_while_capture_is_lost():
    pelvis = om.CapturedPelvis(release=0.1, resume=0.2, dt=0.02)
    robot, reference = np.array([1.0, 2.0, 0.75]), np.array([1.2, 2.0, 0.78])
    np.testing.assert_allclose(pelvis.position(robot, reference, True), robot, atol=1e-12)
    errors = []
    for k in range(8):  # the reference walks on, the captured position is stale
        moving = reference + np.array([0.05 * k, 0, 0])
        errors.append(moving - pelvis.position(robot, moving, False))
    np.testing.assert_allclose([e[0] for e in errors], [0.16, 0.12, 0.08, 0.04, 0, 0, 0, 0], atol=1e-9)
    # Back, 0.5 m off: the error comes in over 0.2 s, then the position is the captured one.
    back = [reference - pelvis.position(reference - [0.5, 0, 0], reference, True) for _ in range(12)]
    np.testing.assert_allclose([e[0] for e in back], np.minimum(np.arange(1, 13) * 0.05, 0.5), atol=1e-9)


def test_the_goals_position_error_is_bounded_on_the_floor():
    pelvis = om.CapturedPelvis(limit=1.0)
    reference = np.array([5.0, 0.0, 0.8])
    near = np.array([4.4, 0.8, 0.7])  # exactly 1 m away on the floor
    np.testing.assert_allclose(pelvis.position(near, reference, True), near, atol=1e-12)
    far = reference + 3 * (near - reference)
    np.testing.assert_allclose(pelvis.position(far, reference, True), [4.4, 0.8, 0.5], atol=1e-12)
    np.testing.assert_allclose(om.CapturedPelvis().position(far, reference, True), far, atol=1e-12)


def test_the_motion_capture_columns_of_a_sensor_row():
    pelvis = om.CapturedPelvis(release=0.1, resume=0.2, dt=0.02, maximum_age=0.1)
    robot, reference, velocity = np.array([1.0, 2.0, 0.70]), np.array([1.2, 2.0, 0.80]), [0.5, -0.1, 0.02]

    def columns(valid):
        return pelvis.columns(pelvis.position(robot, reference, valid), velocity, valid)

    np.testing.assert_allclose(columns(True), [0.70, 0.5, -0.1, 0.02, 0], atol=1e-6)
    lost = np.array([columns(False) for _ in range(7)])
    np.testing.assert_allclose(lost[:, 0], [0.72, 0.74, 0.76, 0.78, 0.80, 0.80, 0.80], atol=1e-6)  # to the reference's
    assert (lost[:, 1:4] == 0).all()
    np.testing.assert_allclose(lost[:, 4], [0.02, 0.04, 0.06, 0.08, 0.1, 0.1, 0.1], atol=1e-6)
    np.testing.assert_allclose(columns(True), [0.79, 0.5, -0.1, 0.02, 0], atol=1e-6)
    pelvis.position(robot, reference, False)
    pelvis.reset()
    assert pelvis.age == 0
    with pytest.raises(ValueError, match="finite"):
        pelvis.columns(robot, [np.nan, 0, 0], True)


# -- the RoboJuDo policy -------------------------------------------------------------------
@pytest.fixture(params=[None])
def policy_setup(tmp_path, request):
    """The policy class, its configs and an export in the configured joint order and gains."""
    pytest.importorskip("robojudo")
    pytest.importorskip("onnxruntime")
    import mimic2real.deploy.g1_supermimic_cfg as configs
    from mimic2real.deploy.official_supermimic_policy import OfficialSuperMimicMotionPolicy

    dof = configs.G1SuperMimicDoF()
    scales = configs.G1OfficialSuperMimicPolicyCfg.model_fields["action_scales"].default
    folder, arrays = write_export(tmp_path / "configured", joints=dof.joint_names, default=dof.default_pos,
                                  scale=scales, contract=request.param)
    return configs, OfficialSuperMimicMotionPolicy, folder, arrays


def _env_data(default, position=(0.0, 0.0, 0.78), quat_xyzw=(0, 0, 0, 1), odom=None, valid=None, velocity=None):
    from box import Box

    data = {
        "dof_pos": np.asarray(default, dtype=np.float32),
        "dof_vel": np.zeros(29, dtype=np.float32),
        "base_quat": np.asarray(quat_xyzw, dtype=np.float32),
        "base_ang_vel": np.zeros(3, dtype=np.float32),
        "base_pos": np.asarray(position, dtype=np.float32),
        "base_lin_vel": None if velocity is None else np.asarray(velocity, dtype=np.float32),
    }
    if odom is not None:
        data["odom_quat"] = np.asarray(odom, dtype=np.float32)
    if valid is not None:
        data["odom_valid"] = valid
    return Box(data)


def test_policy_puts_the_references_ankles_on_the_robots(policy_setup, tmp_path):
    configs, cls, folder, _ = policy_setup
    policy = cls(configs.G1OfficialSuperMimicPolicyCfg(policy_dir=folder, motion_file=write_motion(tmp_path / "m.npz")))
    joints = policy.default_dof_pos + 0.05
    lean = np.array([0.0, math.sin(0.05), 0.0, math.cos(0.05)])  # xyzw, 0.1 rad forward

    def gap(position, valid):
        """From the robot's ankles' midpoint to the reference's at the frame shown, on the floor."""
        data = _env_data(joints, position=position, quat_xyzw=lean, odom=lean, valid=valid)
        frame = policy.get_observation(data, {})[1]["frame"]
        policy.post_step_callback([])
        pelvis, quat = policy.goal.pelvis([frame])
        reference = pelvis[0] + policy.goal.ankles(quat[0], policy.motion.joint_pos[frame])
        return (reference - np.asarray(position) - policy.goal.ankles(lean[[3, 0, 1, 2]], joints))[:2]

    np.testing.assert_allclose(gap((0.2, 0.0, 0.76), False), 0, atol=1e-5)  # motion capture lost at the start
    np.testing.assert_allclose(gap((0.5, 0.1, 0.76), True), 0, atol=1e-5)  # once more at the first captured pose
    assert np.linalg.norm(gap((0.9, 0.1, 0.76), True)) > 0.3  # and not again


def test_policy_observation_action_and_frame(policy_setup, tmp_path):
    configs, cls, folder, arrays = policy_setup
    cfg = configs.G1OfficialSuperMimicPolicyCfg(policy_dir=folder, motion_file=write_motion(tmp_path / "m.npz"),
                                                place_by="pelvis")
    policy = cls(cfg)
    default = policy.default_dof_pos
    obs, extras = policy.get_observation(_env_data(default), {})
    assert obs.shape == (930 + 670,) and extras["frame"] == 0
    np.testing.assert_allclose(obs[930 + 580:930 + 582], 0, atol=1e-5)  # aligned at the first tick
    action = policy.get_action(obs)
    raw = reference_forward(arrays, obs[930:].astype(np.float64), obs[:930].reshape(10, 93).astype(np.float64),
                            (16, 8))
    np.testing.assert_allclose(action, raw * policy.actor.action_scale, atol=1e-4)
    assert np.abs(obs[9 * 93 + 6:9 * 93 + 35]).max() < 1e-6  # standing at the default pose
    policy.post_step_callback([])
    obs, extras = policy.get_observation(_env_data(default), {})
    assert extras["frame"] == 1
    np.testing.assert_allclose(obs[9 * 93 + 64:9 * 93 + 93], policy.last_action, atol=1e-6)


def test_policy_on_the_robot_needs_the_motion_capture_pose(policy_setup, tmp_path):
    configs, cls, folder, _ = policy_setup
    cfg = configs.G1OfficialSuperMimicPolicyCfg(policy_dir=folder, motion_file=write_motion(tmp_path / "m.npz"),
                                                require_odometry=True)
    policy = cls(cfg)
    with pytest.raises(RuntimeError, match="motion capture"):
        policy.get_observation(_env_data(policy.default_dof_pos), {})
    obs, _ = policy.get_observation(_env_data(policy.default_dof_pos, odom=(0, 0, 0, 1)), {})
    assert np.isfinite(obs).all()
    real = configs.g1_official_supermimic_motion_real
    assert real.model_fields["mocap_required"].default is True
    assert real.model_fields["policy"].default.require_odometry is True


def test_policy_tracks_on_without_position_feedback_while_capture_is_lost(policy_setup, tmp_path):
    configs, cls, folder, _ = policy_setup
    motion = write_motion(tmp_path / "m.npz")
    cfg = configs.G1OfficialSuperMimicPolicyCfg(policy_dir=folder, motion_file=motion, require_odometry=True,
                                                capture_release_s=0.1, capture_resume_s=0.1, place_by="pelvis")
    policy = cls(cfg)

    def error(position, valid):
        """The goal's position error at the current frame, and the reference's next one relative to it."""
        obs, _ = policy.get_observation(
            _env_data(policy.default_dof_pos, position=position, odom=(0, 0, 0, 1), valid=valid), {})
        policy.post_step_callback([])
        return obs[930 + 580:930 + 583]

    height = policy.motion.root_pos[0, 2]
    # Capture lost at the start: the reference goes to the last position, and moves to the robot when it is back.
    np.testing.assert_allclose(error((3.0, 0.0, height), False), 0, atol=1e-5)
    np.testing.assert_allclose(error((3.4, 0.1, height), True)[:2], 0, atol=1e-5)
    start = policy.motion.root_pos[1]
    turn = policy.goal.heading
    for k in range(2, 12):  # tracked, 0.1 m to the side of the reference
        path = om.quat_apply(turn, policy.motion.root_pos[k] - start) + [3.4, 0.1, height]
        seen = error(path - [0.0, 0.1, 0.0], True)
    assert seen[1] == pytest.approx(0.1, abs=1e-4)
    stale = path - [0.0, 0.1, 0.0]
    lost = [error(stale, False) for _ in range(8)]
    np.testing.assert_allclose(lost[-1], 0, atol=1e-5)  # not the growing distance to the stale position
    assert max(np.abs(e).max() for e in lost) <= 0.11


@pytest.mark.parametrize("policy_setup", [CAPTURED], indirect=True)
def test_policy_reads_motion_capture_as_a_sensor(policy_setup, tmp_path):
    configs, cls, folder, arrays = policy_setup
    cfg = configs.G1OfficialSuperMimicPolicyCfg(policy_dir=folder, motion_file=write_motion(tmp_path / "m.npz"),
                                                place_by="pelvis")
    policy = cls(cfg)
    assert (policy.pelvis.release, policy.pelvis.resume) == (0.1, 0.2)  # as trained, not the config's
    velocity = (0.3, -0.2, 0.05)

    def tick(position, valid=True, velocity=velocity):
        obs, _ = policy.get_observation(
            _env_data(policy.default_dof_pos, position=position, odom=(0, 0, 0, 1), valid=valid, velocity=velocity), {})
        policy.post_step_callback([])
        assert obs.shape == (980 + 670,)
        return obs, obs[:980].reshape(10, 98)[-1, 93:], obs[980 + 580:980 + 583]

    obs, columns, error = tick((3.0, 1.0, 0.75))
    np.testing.assert_allclose(columns, [0.75, *velocity, 0], atol=1e-6)
    np.testing.assert_allclose(error[:2], 0, atol=1e-5)
    raw = reference_forward(arrays, obs[980:].astype(np.float64), obs[:980].reshape(10, 98).astype(np.float64),
                            (16, 8))
    np.testing.assert_allclose(policy.get_action(obs), raw * policy.actor.action_scale, atol=1e-4)
    _, _, error = tick((3.0, 6.0, 0.75))  # 5 m off: the goal shows one
    assert math.hypot(*error[:2]) == pytest.approx(1.0, abs=1e-5)
    for k in range(6):
        _, columns, error = tick((3.0, 6.0, 0.75), valid=False)
        assert columns[4] == pytest.approx(0.02 * (k + 1), abs=1e-6)
        assert (columns[1:4] == 0).all()
    np.testing.assert_allclose(error, 0, atol=1e-5)
    assert columns[0] == pytest.approx(policy.motion.root_pos[7, 2], abs=1e-5)
    _, columns, _ = tick((3.0, 1.0, 0.75))
    np.testing.assert_allclose(columns[1:], [*velocity, 0], atol=1e-6)
    with pytest.raises(RuntimeError, match="linear velocity"):
        tick((3.0, 1.0, 0.75), velocity=None)
