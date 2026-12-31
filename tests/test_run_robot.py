"""tools/run_robot.py's checks of the motion-capture rigid body before and after a run."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("robojudo")

from mimic2real.mocap.rotations import from_rotation_vector, multiply  # noqa: E402
from mimic2real.upstream import WORKSPACE  # noqa: E402

sys.path.insert(0, str(WORKSPACE / "tools"))
import run_robot  # noqa: E402


class FakeOdometry:
    def __init__(self, quaternion, valid=True):
        self.world_quaternion, self.is_valid = quaternion, valid

    def update(self):
        pass


def env(tilt_deg, valid=True):
    imu = multiply(from_rotation_vector([0, 0, 2.0]), from_rotation_vector([0.02, -0.05, 0]))  # its own heading
    pelvis = from_rotation_vector([0.02, -0.05, 0])
    captured = multiply(pelvis, from_rotation_vector([np.radians(tilt_deg), 0, 0]))
    return SimpleNamespace(mocap_odometry=FakeOdometry(captured, valid),
                           low_state=SimpleNamespace(imu_state=SimpleNamespace(quaternion=list(imu))))


def test_a_tilted_rigid_body_keeps_a_policy_that_reads_it_from_starting():
    assert run_robot.rigid_body_tilt_off(env(4.5), seconds=0.05) == pytest.approx(4.5, abs=0.05)
    run_robot.check_rigid_body_tilt(env(1.0), needs_pose=True)
    with pytest.raises(SystemExit, match="tilted 4.5 deg"):
        run_robot.check_rigid_body_tilt(env(4.5), needs_pose=True)
    run_robot.check_rigid_body_tilt(env(4.5), needs_pose=False)  # a warning only
    with pytest.raises(SystemExit, match="no tracked pose"):
        run_robot.check_rigid_body_tilt(env(0.0, valid=False), needs_pose=True)
    run_robot.check_rigid_body_tilt(SimpleNamespace(), needs_pose=True)  # an environment without motion capture


def test_the_run_ends_with_the_rigid_bodys_turn(tmp_path, monkeypatch):
    pelvis = [from_rotation_vector([0, 0.12 * np.sin(k / 9), 0]) for k in range(300)]
    turn = from_rotation_vector([0, 0, np.radians(-46.0)])

    class Record(dict):
        manifest = {"mocap": {"settings": {}}}

    record = Record(odom_source=np.full(300, 6), mocap_age_ns=np.full(300, 40e6), imu_quat_wxyz=np.array(pelvis),
                    mocap_quat_wxyz=np.array([multiply(q, turn) for q in pelvis]))
    monkeypatch.setattr(run_robot, "load_record", lambda folder: record)
    errors = []
    monkeypatch.setattr(run_robot.logger, "error", errors.append)
    report = run_robot.report_mount(tmp_path)
    assert json.loads((tmp_path / "mount.json").read_text()) == report and not report["within_limit"]
    assert "46.0 deg" in errors[0] and "--mocap-mount-rotation" in errors[0]
    monkeypatch.setattr(run_robot, "load_record", lambda folder: Record())
    assert run_robot.report_mount(tmp_path) is None  # never raises


def test_the_loss_limit_is_optional_and_in_seconds(monkeypatch):
    def limit(*extra):
        monkeypatch.setattr(sys, "argv", ["run_robot.py", "-c", "x", "--mocap-body", "1", "--mocap-relayed", *extra])
        return run_robot.mocap_settings(run_robot.parse_args()).stop_on_loss

    assert limit() is None and limit("--mocap-stop-on-loss") == 0.2 and limit("--mocap-stop-on-loss", "5") == 5.0


def test_the_check_against_the_imu_is_on_unless_turned_off(monkeypatch):
    def limits(*extra):
        monkeypatch.setattr(sys, "argv", ["run_robot.py", "-c", "x", "--mocap-body", "1", "--mocap-relayed", *extra])
        settings = run_robot.mocap_settings(run_robot.parse_args())
        return settings.imu_tilt_limit, settings.imu_heading_limit

    assert limits() == (15.0, 20.0) and limits("--mocap-imu-limit", "10") == (10.0, 20.0)
    assert limits("--mocap-imu-limit", "0") == (None, None)


def test_another_checkpoint_and_rule_for_the_joint_targets(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401

    def load(*options):
        monkeypatch.setattr(sys, "argv", ["run_robot.py", *options])
        return run_robot.load_config(run_robot.parse_args())

    weights = tmp_path / "policy.pt"
    with pytest.raises(SystemExit, match="no checkpoint"):
        load("-c", "g1_mimicnow_motion_real", "--checkpoint", str(weights))
    weights.touch()
    cfg = load("-c", "g1_mimicnow_motion_real", "--checkpoint", str(weights))
    assert cfg.policy.checkpoint == weights and cfg.env.joint_targets == "clamp"
    assert load("-c", "g1_supermimic_motion_real", "--joint-targets", "approach").env.joint_targets == "approach"
    with pytest.raises(SystemExit, match="does not apply"):
        load("-c", "g1_official_supermimic_motion_real", "--checkpoint", str(weights))
    with pytest.raises(SystemExit, match="real-robot configs"):
        load("-c", "g1_mimicnow_motion", "--joint-targets", "approach")
    official = ("-c", "g1_official_supermimic_motion_real", "--mocap-body", "1", "--mocap-relayed")
    assert load(*official).policy.place_by == "feet"
    assert load(*official, "--place-by", "pelvis").policy.place_by == "pelvis"
    with pytest.raises(SystemExit, match="places no reference"):
        load("-c", "g1_supermimic_motion_real", "--place-by", "pelvis")
