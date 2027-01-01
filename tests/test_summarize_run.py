"""tools/summarize_run.py on a made-up record: a robot that drifts from a standing reference and loses capture."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
G1 = ROOT / "third_party/RoboJuDo-Plus/assets/robots/g1/g1_29dof_rev_1_0.xml"
if not G1.exists():
    pytest.skip("RoboJuDo-Plus is not checked out", allow_module_level=True)

import mujoco  # noqa: E402
import summarize_run  # noqa: E402

TICKS = 120


def joint_names():
    model = mujoco.MjModel.from_xml_path(str(G1))
    return [model.joint(k).name for k in range(model.njnt) if model.jnt_type[k] == mujoco.mjtJoint.mjJNT_HINGE]


@pytest.fixture
def run(tmp_path):
    names = joint_names()
    quat = np.tile([1.0, 0, 0, 0], (TICKS, 1))
    pos = np.tile([1.0, 2.0, 0.75], (TICKS, 1))
    np.savez(tmp_path / "stand.npz", joint_names=names, joint_pos=np.zeros((TICKS, 29)), root_pos_w=pos,
             root_quat_w=quat)
    record = tmp_path / "20260101T000000Z_test"
    record.mkdir()
    mode = np.full(TICKS, 3)
    mode[:10] = 2
    mocap = np.tile([5.0, 5.0, 0.75], (TICKS, 1))
    mocap[60:80, 0] += 0.4  # away and back to 0.1 m
    mocap[80:, 0] += 0.1
    source = np.full(TICKS, 6)
    source[90:105] = 5
    ankle = names.index("left_ankle_pitch_joint")
    target, sent = np.zeros((TICKS, 29)), np.zeros((TICKS, 29))
    target[65:76, ankle] = 1.0
    sent[65:76, ankle] = 0.5
    tilted = quat.copy()
    tilted[70] = [np.cos(np.radians(4)), np.sin(np.radians(4)), 0, 0]  # 8 degrees
    torque = np.zeros((TICKS, 29))
    torque[70, ankle] = -31
    torque[70, names.index("waist_pitch_joint")] = 42
    torque[70, names.index("waist_yaw_joint")] = 60
    late = np.zeros(TICKS, int)
    late[100] = 1
    np.savez(record / "ticks_00000.npz", tick=np.arange(TICKS), pipeline_mode=mode, dof_pos=np.zeros((TICKS, 29)),
             imu_quat_wxyz=tilted, odom_source=source, mocap_age_ns=np.full(TICKS, 10**7),
             mocap_quat_wxyz=quat, mocap_pos=mocap,
             ref_frame=np.clip(np.arange(TICKS) - 10, 0, None), ref_motion=np.zeros(TICKS, int), pd_target=target,
             cmd_q=sent, cmd_kp=np.full((TICKS, 29), 20.0), tau_est=torque, frame_drop=late)
    (record / "manifest.json").write_text(json.dumps({
        "joint_names": names,
        "command_line": ["run_robot.py", "--motion", "data/motions/stand.npz", "--mocap-body", "1"]}))
    return record


def test_a_run_in_one_line(run, tmp_path):
    row = summarize_run.summary(run, [tmp_path])
    assert row["motions"] == "stand" and row["seconds"] == pytest.approx(2.2)
    assert row["apart max"] == pytest.approx(0.4, abs=0.02) and row["apart end"] == pytest.approx(0.1, abs=0.02)
    assert row["tilt"] == pytest.approx(8, abs=0.5)
    assert row["ankles cut %"] == pytest.approx(10) and row["by N m"] == pytest.approx(10)
    assert row["ankle N m"] == pytest.approx(31)
    assert row["waist N m"] == pytest.approx(42)
    assert row["lost s"] == pytest.approx(0.3) and row["late"] == 1


def test_a_missing_motion_is_named(run):
    with pytest.raises(SystemExit, match="stand.npz is not here"):
        summarize_run.summary(run, [])


def test_the_options_of_a_run():
    line = ["run_robot.py", "-c", "x", "--motion", "a.npz", "--motion-library", "b", "c.npz", "--mocap-relayed"]
    assert summarize_run.options({"command_line": line}) == (["a.npz"], ["b", "c.npz"])
