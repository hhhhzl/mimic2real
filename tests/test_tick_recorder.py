"""Per-tick recorder of tools/run_robot.py, with fake env / pipeline objects (no robot, no DDS)."""

import dataclasses
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from mimic2real.deploy import tick_recorder
from mimic2real.deploy.tick_recorder import FIELD_NAMES, TickRecorder, load_record
from mimic2real.mocap.odometry import MocapSettings
from mimic2real.upstream import WORKSPACE

REAL_SLEEP = time.sleep
MOCAP_FIELDS = ("mocap_pos", "mocap_quat_wxyz", "mocap_time_mono_ns", "mocap_age_ns", "mocap_frame")
N_DOF, N_MOTOR = 6, 8
DOF_IDX = np.array([7, 0, 3, 2, 5, 1])  # logical joint j sits in motor slot DOF_IDX[j]
POLICY_JOINTS = [f"j{j}" for j in (5, 4, 3, 2, 1, 0)]  # policy order differs from the env's


# -- fakes of UnitreeSdkEnv, RoboJuDo's PolicyWrapper / SuperMimic policy and the four-mode pipeline --
class CommandMode(Enum):
    PASSIVE = "passive"
    DAMPING = "damping"
    POSITION = "position"


class ControlMode(str, Enum):
    PASSIVE_DEFAULT = "PASSIVE_DEFAULT"
    DAMPING_DEFAULT = "DAMPING_DEFAULT"
    JOINT_DEFAULT = "JOINT_DEFAULT"
    RL_DEFAULT = "RL_DEFAULT"


def motor_q(n, m):
    return 0.01 * n + 0.1 * m


def motor_tau(n, m):
    return 100.0 + n + 0.5 * m


def make_low_state(n):
    motors = [types.SimpleNamespace(q=motor_q(n, m), dq=-motor_q(n, m), tau_est=motor_tau(n, m))
              for m in range(N_MOTOR + 2)]  # LowState carries more slots than the robot uses
    imu = types.SimpleNamespace(quaternion=[1.0, 0.001 * n, 0.0, 0.0], gyroscope=[0.1, 0.2, 0.3 + n],
                                accelerometer=[0.0, 0.0, 9.81], rpy=[0.002 * n, 0.0, 0.0])
    return types.SimpleNamespace(motor_state=motors, imu_state=imu, tick=1000 + 2 * n)


class FakeEnv:
    def __init__(self):
        self.joint_names = [f"j{j}" for j in range(N_DOF)]
        self.num_dofs = N_DOF
        self.cfg_env = types.SimpleNamespace(is_sim=False, act=True,
                                             unitree=types.SimpleNamespace(net_if="lo0", msg_type="hg",
                                                                           control_dt=0.02))
        self._dof_idx = DOF_IDX.copy()
        self._motor_dof_count = N_MOTOR
        self._odometry_type = "DUMMY"
        self.enabled = True
        self.default_pos = np.zeros(N_DOF)
        self.position_limits = np.tile([-1.0, 1.0], (N_DOF, 1))
        self.stiffness = np.full(N_DOF, 40.0)
        self.damping = np.full(N_DOF, 2.0)
        self._command_lock = threading.Lock()
        self._last_command_time = 0.0
        self._crc_errors = 0
        self._update_low_state = None
        self._update_count = 0
        self._step_count = 0
        self._last_pd_target = None
        self._torso_pos = self._torso_quat = self._torso_ang_vel = None
        self.n = 0
        self.set_command(CommandMode.PASSIVE)
        self.update()
        self.shutdown_calls = 0

    def update(self):
        msg = make_low_state(self.n)
        self._update_low_state = msg
        self._last_state_time = time.monotonic() - 0.003
        self._dof_pos = np.array([msg.motor_state[m].q for m in DOF_IDX], dtype=np.float32)
        self._dof_vel = np.array([msg.motor_state[m].dq for m in DOF_IDX], dtype=np.float32)
        self._base_quat = np.array([0.001 * self.n, 0.0, 0.0, 1.0], dtype=np.float32)
        self._base_ang_vel = np.array(msg.imu_state.gyroscope, dtype=np.float32)
        self._base_rpy = np.array(msg.imu_state.rpy, dtype=np.float32)
        self._base_pos = np.array([0.0, 0.0, 0.8])
        self._base_lin_vel = np.zeros(3)
        self._torso_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._update_count += 1

    def set_command(self, mode, q=None, kp=None, kd=None):
        zeros = np.zeros(N_MOTOR)
        with self._command_lock:
            self._command_mode = mode
            self._command_q = zeros if q is None else q
            self._command_dq = zeros
            self._command_tau = zeros
            self._command_kp = zeros if kp is None else kp
            self._command_kd = zeros if kd is None else kd
            if mode == CommandMode.POSITION:
                self._last_command_time = time.monotonic()

    def to_motor(self, values):
        motor = np.zeros(N_MOTOR)
        motor[DOF_IDX] = values
        return motor

    def step(self, pd_target):
        positions = np.asarray(pd_target, dtype=np.float64)
        self._last_pd_target = positions
        self._step_count += 1
        clipped = np.clip(positions, self.position_limits[:, 0], self.position_limits[:, 1])
        self.set_command(CommandMode.POSITION, q=self.to_motor(clipped), kp=self.to_motor(self.stiffness),
                         kd=self.to_motor(self.damping))

    def command_passive(self):
        self.set_command(CommandMode.PASSIVE)

    def shutdown(self):
        self.shutdown_calls += 1
        self.set_command(CommandMode.DAMPING, kd=np.full(N_MOTOR, 5.0))


class FakePolicy:
    def __init__(self, motion_file):
        self.cfg_policy = types.SimpleNamespace(motion_file=motion_file, checkpoint=motion_file, loop_motion=False)
        self.cfg_action_dof = types.SimpleNamespace(joint_names=POLICY_JOINTS)
        self.num_actions = N_DOF
        self.freq = 50
        self.action_scales = np.full(N_DOF, 0.5)
        self.action_clip = None
        self.default_pos = np.zeros(N_DOF)
        self.motion = types.SimpleNamespace(length=40)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(N_DOF, dtype=np.float32)
        self.timestep = 0

    def get_observation(self, env_data, ctrl_data):
        return np.zeros(3), {"frame": self.timestep, "motion_name": "fake"}

    def get_action(self, obs):
        self.last_action = np.arange(N_DOF, dtype=np.float32) + self.timestep
        return self.last_action * self.action_scales

    def post_step_callback(self, commands=None):
        self.timestep += 1
        if "[MOTION_RESET]" in (commands or []):
            self.reset()  # as SuperMimicMotionPolicy: last_action replaced after get_action


class FakeWrapper:
    def __init__(self, policy):
        self.policy = policy

    def get_observation(self, env_data, ctrl_data):
        return self.policy.get_observation(env_data, ctrl_data)

    def get_pd_target(self, obs):
        return self.policy.get_action(obs) + self.policy.default_pos

    def __getattr__(self, name):
        return getattr(self.policy, name)


class FakePipeline:
    """Ticks 0-1 passive, then the policy; tick ``reset_at`` sends [MOTION_RESET]."""

    def __init__(self, motion_file, dt=0.02, reset_at=None):
        self.env = FakeEnv()
        self.policy = FakeWrapper(FakePolicy(motion_file))
        self.mode = ControlMode.PASSIVE_DEFAULT
        self.dt = dt
        self.should_exit = False
        self.reset_at = reset_at
        self.ticks = 0

    def step(self):
        env = self.env
        env.n += 1
        env.update()
        if self.ticks == 2:
            self.mode = ControlMode.RL_DEFAULT
        commands = ["[MOTION_RESET]"] if self.ticks == self.reset_at else []
        if self.mode == ControlMode.RL_DEFAULT:
            obs, _extras = self.policy.get_observation(None, None)
            env.step(self.policy.get_pd_target(obs))
        else:
            env.command_passive()
        self.policy.post_step_callback(commands)
        self.ticks += 1


@pytest.fixture
def motion_file(tmp_path):
    path = tmp_path / "clip.npz"
    np.savez(path, fps=np.array(50.0), joint_pos=np.zeros((40, N_DOF)))
    return path


def run_ticks(recorder, pipeline, n, before_step=None):
    for _ in range(n):
        recorder.begin_tick(time.time_ns(), time.monotonic_ns())
        if before_step is not None:
            before_step(pipeline)
        pipeline.step()
        recorder.end_tick(time.time_ns(), time.monotonic_ns())
        recorder.finish_tick(0.001, pipeline.dt - 0.001, frame_drop=False)


# -- recorder ------------------------------------------------------------------------
def test_imports_without_robojudo_sdk_or_torch():
    code = ("import sys; import mimic2real.deploy.tick_recorder; "
            "print(sorted({'torch', 'robojudo', 'unitree_sdk2py', 'scipy'} & set(sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=WORKSPACE,
                            check=True)
    assert result.stdout.strip() == "[]"


def test_every_field_is_recorded_each_tick(tmp_path, motion_file):
    pipeline = FakePipeline(motion_file, reset_at=5)
    recorder = TickRecorder(pipeline, tmp_path / "rec", config_name="fake_cfg", argv=["run_robot.py", "-c", "x"])
    states = []

    def keep(p):
        states.append(p.env.n + 1)  # the state number update() will read in this step

    run_ticks(recorder, pipeline, 8, before_step=keep)
    recorder.close("test")
    record = load_record(tmp_path / "rec")
    manifest = record.manifest

    assert record.n_ticks == 8 and set(record) == set(FIELD_NAMES)
    # Odometry DUMMY: no motion capture; no motion library either.
    assert set(manifest["absent_fields"]) == {*MOCAP_FIELDS, "ref_motion"}
    assert "mocap" not in manifest
    assert manifest["joint_names"] == pipeline.env.joint_names
    assert manifest["policy"]["joint_names"] == POLICY_JOINTS
    assert manifest["motion"]["fps"] == 50.0 and manifest["motion"]["frames"] == 40
    assert len(manifest["motion"]["sha256"]) == 64
    assert "composite" not in manifest["motion"]
    assert manifest["exit_reason"] == "test" and manifest["status"] == "closed"
    np.testing.assert_array_equal(record["tick"], np.arange(8))

    for t, n in enumerate(states):
        msg = make_low_state(n)
        np.testing.assert_allclose(record["dof_pos"][t], [motor_q(n, m) for m in DOF_IDX], rtol=1e-6)
        np.testing.assert_allclose(record["tau_est"][t], [motor_tau(n, m) for m in DOF_IDX], rtol=1e-6)
        np.testing.assert_allclose(record["imu_gyro"][t], msg.imu_state.gyroscope, rtol=1e-6)
        np.testing.assert_allclose(record["imu_quat_wxyz"][t], msg.imu_state.quaternion, rtol=1e-6)
        assert record["low_state_tick"][t] == msg.tick
    assert (record["state_updated"] == 1).all()
    assert ((record["state_age_ns"] > 2_000_000) & (record["state_age_ns"] < 1_000_000_000)).all()
    assert (record["odom_source"] == 1).all()
    np.testing.assert_array_equal(record["step_ns"], record["t_step_end_mono_ns"] - record["t_start_mono_ns"])
    assert (record["capture_ns"] > 0).all() and (record["frame_drop"] == 0).all()
    assert (record["sleep_request_ns"] == 19_000_000).all() and (record["loop_busy_ns"] == 1_000_000).all()
    # torso position is None in the fake env: NaN, but the field still has a source
    assert np.isnan(record["torso_pos"]).all() and not np.isnan(record["torso_quat_xyzw"]).any()

    passive, active = slice(0, 2), slice(2, 8)
    codes = {v: int(k) for k, v in manifest["codes"]["cmd_mode"].items()}
    modes = {v: int(k) for k, v in manifest["codes"]["pipeline_mode"].items()}
    assert (record["cmd_mode"][passive] == codes["PASSIVE"]).all()
    assert (record["cmd_mode"][active] == codes["POSITION"]).all()
    assert (record["pipeline_mode"][active] == modes["RL_DEFAULT"]).all()
    assert (record["policy_ran"][passive] == 0).all() and (record["policy_ran"][active] == 1).all()
    assert np.isnan(record["action_raw"][passive]).all() and np.isnan(record["pd_target"][passive]).all()
    assert (record["ref_frame"][passive] == -1).all()
    # the policy timestep counts every tick; tick 5 resets it afterwards, so tick 6 tracks frame 0
    np.testing.assert_array_equal(record["ref_frame"][active], [2, 3, 4, 5, 0, 1])
    # action_raw is taken right after get_action, before the reset of tick 5 replaced last_action
    np.testing.assert_allclose(record["action_raw"][5], np.arange(N_DOF) + 5)
    scaled = record["action_raw"][active] * 0.5
    np.testing.assert_allclose(record["pd_target"][active], scaled)
    np.testing.assert_allclose(record["cmd_q"][active], np.clip(scaled, -1.0, 1.0))  # logical order
    np.testing.assert_allclose(record["cmd_kp"][active], 40.0)
    np.testing.assert_allclose(record["cmd_kd"][active], 2.0)
    assert (record["cmd_time_mono_ns"][active] >= record["t_start_mono_ns"][active]).all()
    # the wrappers are gone after close
    assert "get_action" not in vars(pipeline.policy.policy) and "get_observation" not in vars(pipeline.policy.policy)


def test_a_composite_motion_names_its_segments_in_the_manifest(tmp_path):
    path = tmp_path / "composite.npz"
    composite = {"name": "stand_side_left", "segments": [{"kind": "program", "first_frame": 10, "frames": 20}]}
    np.savez(path, fps=np.array(50.0), joint_pos=np.zeros((40, N_DOF)), composite=np.asarray(json.dumps(composite)))
    pipeline = FakePipeline(path)
    recorder = TickRecorder(pipeline, tmp_path / "record", config_name="fake_cfg")
    run_ticks(recorder, pipeline, 3)
    recorder.close("done")
    manifest = json.loads((tmp_path / "record" / "manifest.json").read_text())
    assert manifest["motion"]["composite"] == composite


class FakeMocapOdometry:
    """What the recorder reads of mimic2real.mocap.odometry.MocapOdometry."""

    def __init__(self):
        from mimic2real.mocap.odometry import MocapSettings

        self.settings = MocapSettings(body_id=3)
        self.is_valid = False
        self.world_position = self.world_quaternion = self.capture_age = self.estimate_time = None
        self.frame_number = -1

    def track(self, n):
        self.is_valid = n % 4 != 0  # every fourth tick without a tracked pose
        if self.is_valid:
            self.world_position = np.array([0.01 * n, 0.0, 0.78])
            self.world_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
            self.capture_age = 0.008
            self.estimate_time = 100.0 + n
            self.frame_number = 2 * n

    def describe(self):
        return {"body_id": 3, "counts": {"frames": 10}}

    def problems(self):
        return []


def test_motion_capture_is_recorded_with_its_source_code(tmp_path, motion_file):
    pipeline = FakePipeline(motion_file)
    env = pipeline.env
    env._odometry_type = "MOCAP"
    env.mocap_odometry = FakeMocapOdometry()
    states = []

    def track(p):
        n = p.env.n + 1
        p.env.mocap_odometry.track(n)
        states.append(n)

    recorder = TickRecorder(pipeline, tmp_path / "rec", config_name="fake_cfg")
    run_ticks(recorder, pipeline, 8, before_step=track)
    recorder.close("test")
    record = load_record(tmp_path / "rec")
    manifest = record.manifest
    assert set(manifest["absent_fields"]) == {"ref_motion"}
    assert manifest["mocap"]["settings"]["body_id"] == 3 and manifest["mocap"]["counts"] == {"frames": 10}
    assert manifest["codes"]["odom_source"]["6"].startswith("MOCAP")
    valid = np.array([n % 4 != 0 for n in states])
    np.testing.assert_array_equal(record["odom_source"], np.where(valid, 6, 7))
    last = [max(m for m in states[: t + 1] if m % 4 != 0) if any(m % 4 for m in states[: t + 1]) else None
            for t in range(len(states))]
    for t, n in enumerate(last):
        if n is None:
            assert np.isnan(record["mocap_pos"][t]).all() and record["mocap_frame"][t] == -1
        else:
            np.testing.assert_allclose(record["mocap_pos"][t], [0.01 * n, 0.0, 0.78], rtol=1e-6)
            assert record["mocap_frame"][t] == 2 * n and record["mocap_age_ns"][t] == 8_000_000
            assert record["mocap_time_mono_ns"][t] == (100 + n) * 1_000_000_000


def test_chunks_roll_over_in_the_writer_thread(tmp_path, motion_file, monkeypatch):
    pipeline = FakePipeline(motion_file)
    recorder = TickRecorder(pipeline, tmp_path / "rec", config_name="fake_cfg", chunk_ticks=4, pool_chunks=2)
    saved_by = []
    real_savez = np.savez

    def savez(*args, **kwargs):
        saved_by.append(threading.current_thread().name)
        return real_savez(*args, **kwargs)

    monkeypatch.setattr(np, "savez", savez)
    run_ticks(recorder, pipeline, 10)
    deadline = time.monotonic() + 5
    while len(list((tmp_path / "rec").glob("ticks_*.npz"))) < 2 and time.monotonic() < deadline:
        REAL_SLEEP(0.01)
    assert sorted(p.name for p in (tmp_path / "rec").glob("ticks_*.npz")) == ["ticks_00000.npz", "ticks_00001.npz"]
    recorder.close("done")

    assert saved_by == ["tick-recorder-writer"] * 3
    chunks = json.loads((tmp_path / "rec/manifest.json").read_text())["chunks"]
    assert [(c["file"], c["first_tick"], c["ticks"]) for c in chunks] == [
        ("ticks_00000.npz", 0, 4), ("ticks_00001.npz", 4, 4), ("ticks_00002.npz", 8, 2)]
    record = load_record(tmp_path / "rec")
    np.testing.assert_array_equal(record["tick"], np.arange(10))
    np.testing.assert_array_equal(record["low_state_tick"], 1000 + 2 * np.arange(1, 11))
    assert record["dof_pos"].shape == (10, N_DOF) and record["action_raw"].shape == (10, N_DOF)


def test_absent_sources_give_fill_values_and_are_listed(tmp_path, motion_file):
    pipeline = FakePipeline(motion_file)
    env = pipeline.env
    for attr in ("_update_low_state", "_command_mode", "_odometry_type", "_update_count"):
        delattr(env, attr)
    env.update = lambda: None  # update() of an env that keeps no LowState message
    del pipeline.mode
    pipeline.policy = None
    recorder = TickRecorder(pipeline, tmp_path / "rec", config_name="fake_cfg")
    env._dof_vel = None  # a source that turns None in the loop: NaN, no error

    class Exploding:
        def __array__(self, *args, **kwargs):
            raise RuntimeError("boom")

    env._base_rpy = Exploding()  # a source that raises in the loop: fill value, counted
    pipeline.step = lambda: None
    run_ticks(recorder, pipeline, 3)
    recorder.close("done")
    record = load_record(tmp_path / "rec")
    absent = record.manifest["absent_fields"]

    expected = {"tau_est", "imu_quat_wxyz", "imu_gyro", "imu_acc", "imu_rpy", "low_state_tick", "cmd_mode",
                "cmd_q", "cmd_dq", "cmd_kp", "cmd_kd", "cmd_tau", "odom_source", "state_updated",
                "pipeline_mode", "policy_ran", "action_raw", "ref_frame", "ref_motion", *MOCAP_FIELDS}
    assert set(absent) == expected
    assert "_update_low_state" in absent["tau_est"] and "_command_mode" in absent["cmd_q"]
    assert record.n_ticks == 3
    for name in expected:
        values = record[name]
        assert (np.isnan(values) if values.dtype.kind == "f" else values == -1).all(), name
    assert np.isnan(record["dof_vel"]).all() and not np.isnan(record["dof_pos"]).any()
    assert np.isnan(record["base_rpy"]).all()
    assert record.manifest["capture_errors"] == {"base_rpy": 3}
    available = {f["name"] for f in record.manifest["fields"] if f["available"]}
    assert available.isdisjoint(expected) and "dof_pos" in available


def test_close_keeps_a_captured_tick_and_notes_an_unfinished_one(tmp_path, motion_file):
    pipeline = FakePipeline(motion_file)
    recorder = TickRecorder(pipeline, tmp_path / "rec", config_name="fake_cfg")
    run_ticks(recorder, pipeline, 2)
    recorder.begin_tick(time.time_ns(), time.monotonic_ns())
    pipeline.step()
    recorder.end_tick(time.time_ns(), time.monotonic_ns())  # interrupted before finish_tick
    recorder.close("KeyboardInterrupt")
    record = load_record(tmp_path / "rec")
    assert record.n_ticks == 3 and record["frame_drop"][2] == -1 and record["sleep_request_ns"][2] == -1

    recorder = TickRecorder(pipeline, tmp_path / "rec2", config_name="fake_cfg")
    run_ticks(recorder, pipeline, 2)
    recorder.begin_tick(time.time_ns(), time.monotonic_ns())  # step() raised
    recorder.close("exception")
    record = load_record(tmp_path / "rec2")
    assert record.n_ticks == 2 and record.manifest["unfinished_tick"]["tick"] == 2


def test_record_folder_must_be_new_or_empty(tmp_path, motion_file):
    (tmp_path / "used").mkdir()
    (tmp_path / "used/manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        TickRecorder(FakePipeline(motion_file), tmp_path / "used", config_name="fake_cfg")
    folder = tick_recorder.default_record_dir("g1/cfg", root=tmp_path)
    assert folder.parent == tmp_path and folder.name.endswith("Z_g1_cfg")


def test_capture_overhead_is_small(tmp_path, motion_file):
    pipeline = FakePipeline(motion_file)
    recorder = TickRecorder(pipeline, tmp_path / "rec", config_name="fake_cfg", chunk_ticks=500)
    run_ticks(recorder, pipeline, 1500)
    recorder.close("done")
    capture_ms = load_record(tmp_path / "rec")["capture_ns"][100:] / 1e6
    assert np.median(capture_ms) < 0.5, np.median(capture_ms)


# -- tools/run_robot.py with stub robojudo modules ---------------------------------------
class StubPipeline(FakePipeline):
    behaviour = {}

    def __init__(self, cfg):
        super().__init__(cfg.motion_file, dt=0.005)
        mocap = getattr(cfg.env, "mocap", None)
        if mocap is not None and mocap.raw_log:  # as MocapOdometry opens it while the env is built
            Path(mocap.raw_log).parent.mkdir(parents=True, exist_ok=True)
            Path(mocap.raw_log).write_bytes(b"raw")
        self.prepared = False
        self.closed = []
        self.ctrl_manager = types.SimpleNamespace(close=lambda: self.closed.append("ctrl"))

    def prepare(self):
        self.prepared = True

    def close_recording(self):
        self.closed.append("recording")

    def step(self):
        b = self.behaviour
        if self.ticks == b.get("raise_at"):
            raise b["error"]
        if self.ticks == b.get("slow_at"):
            REAL_SLEEP(0.25)
        super().step()
        if self.ticks == b.get("exit_after"):
            self.should_exit = True
        if self.ticks == b.get("signal_after"):
            os.kill(os.getpid(), b["signal"])


@pytest.fixture
def run_robot(monkeypatch, tmp_path, motion_file):
    """tools/run_robot.py imported with stub robojudo modules; returns main(argv) -> pipeline."""
    cfg = types.SimpleNamespace(pipeline_type="StubPipeline", run_fullspeed=False, motion_file=motion_file,
                                env=types.SimpleNamespace(is_sim=False), policy=types.SimpleNamespace())
    built = []

    def pipeline_factory(cfg):
        built.append(StubPipeline(cfg))
        return built[-1]

    stubs = {
        "robojudo": types.ModuleType("robojudo"),
        "robojudo.pipeline": types.SimpleNamespace(StubPipeline=pipeline_factory),
        "robojudo.config": types.ModuleType("robojudo.config"),
        "robojudo.config.config_manager": types.SimpleNamespace(
            ConfigManager=lambda config_name: types.SimpleNamespace(get_cfg=lambda: cfg)),
        "mimic2real.deploy.g1_supermimic_cfg": types.ModuleType("mimic2real.deploy.g1_supermimic_cfg"),
    }
    stubs["robojudo"].pipeline = stubs["robojudo.pipeline"]
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("run_robot_under_test", WORKSPACE / "tools/run_robot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(tick_recorder, "ROBOT_LOG_ROOT", tmp_path / "robot_logs")
    monkeypatch.setattr(time, "sleep", lambda s: REAL_SLEEP(min(s, 0.05)))  # skips the 10 s exit wait

    def main(argv, **behaviour):
        StubPipeline.behaviour = behaviour
        monkeypatch.setattr(sys, "argv", ["tools/run_robot.py", "-c", "stub_cfg", *argv])
        before = len(built)
        try:
            module.main()
        finally:
            if len(built) > before:
                assert built[-1].closed == ["recording", "ctrl"]
        return built[-1]

    main.cfg = cfg
    main.built = built
    return main


@dataclasses.dataclass(frozen=True)
class MocapEnvCfg:
    odometry_type: str
    mocap: MocapSettings
    is_sim: bool = False

    def model_copy(self, update):
        return dataclasses.replace(self, **update)


def test_run_robot_keeps_the_mocap_raw_log_in_the_record_folder(run_robot, tmp_path):
    run_robot.cfg.env = MocapEnvCfg("MOCAP", MocapSettings(body_id=3))
    run_robot([], exit_after=3)
    [folder] = (tmp_path / "robot_logs").iterdir()
    assert run_robot.cfg.env.mocap.raw_log == str(folder / "natnet.raw")
    assert (folder / "natnet.raw").read_bytes() == b"raw" and load_record(folder).n_ticks == 3
    # only the run that wrote the raw log may find it there
    early = tmp_path / "early"
    early.mkdir()
    (early / "natnet.raw").write_bytes(b"raw")
    assert tick_recorder.check_record_dir(early, allowed=("natnet.raw",)) == early
    with pytest.raises(FileExistsError):
        tick_recorder.check_record_dir(early)


def test_run_robot_writes_no_mocap_raw_log_without_motion_capture_or_record(run_robot, tmp_path):
    run_robot.cfg.env = MocapEnvCfg("UNITREE", MocapSettings(body_id=3))
    run_robot([], exit_after=2)
    run_robot.cfg.env = MocapEnvCfg("MOCAP", MocapSettings(body_id=3))
    run_robot(["--no-record"], exit_after=2)
    [folder] = (tmp_path / "robot_logs").iterdir()
    assert not (folder / "natnet.raw").exists() and run_robot.cfg.env.mocap.raw_log is None


def test_run_robot_records_by_default_and_on_normal_exit(run_robot, tmp_path):
    pipeline = run_robot([], exit_after=6)
    [folder] = (tmp_path / "robot_logs").iterdir()
    assert folder.name.endswith("Z_stub_cfg")
    record = load_record(folder)
    assert pipeline.prepared and record.n_ticks == 6
    assert record.manifest["exit_reason"] == "the pipeline asked to exit"
    assert record.manifest["command_line"] == ["tools/run_robot.py", "-c", "stub_cfg"]
    assert record.manifest["config_name"] == "stub_cfg" and [c["ticks"] for c in record.manifest["chunks"]] == [6]
    periods = np.diff(record["t_start_mono_ns"]) / 1e6
    assert (periods > 4.0).all()  # the loop still sleeps to pipeline.dt (5 ms)


@pytest.mark.parametrize(("behaviour", "error", "reason"), [
    ({"raise_at": 4, "error": RuntimeError("lost the robot")}, RuntimeError,
     "exception: RuntimeError: lost the robot"),
    ({"raise_at": 4, "error": KeyboardInterrupt()}, KeyboardInterrupt, "KeyboardInterrupt"),
])
def test_run_robot_writes_partial_chunk_on_errors(run_robot, tmp_path, behaviour, error, reason):
    with pytest.raises(error):
        run_robot(["--record-dir", str(tmp_path / "rec")], **behaviour)
    record = load_record(tmp_path / "rec")
    assert record.n_ticks == 4 and record.manifest["exit_reason"] == reason
    assert record.manifest["unfinished_tick"]["tick"] == 4
    assert (tmp_path / "rec/ticks_00000.npz").is_file()


def test_run_robot_writes_partial_chunk_on_excessive_frame_drop(run_robot, tmp_path):
    pipeline = run_robot(["--record-dir", str(tmp_path / "rec")], slow_at=3, exit_after=50)
    record = load_record(tmp_path / "rec")
    assert record.manifest["exit_reason"] == "excessive frame drop" and pipeline.env.shutdown_calls == 1
    assert record.n_ticks == 4
    assert record["frame_drop"][3] == 1 and record["sleep_request_ns"][3] == 0
    assert record["step_ns"][3] > 200_000_000 and (record["frame_drop"][:3] == 0).all()


def test_run_robot_no_record_and_busy_record_dir(run_robot, tmp_path):
    run_robot(["--no-record"], exit_after=3)
    assert not (tmp_path / "robot_logs").exists()
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy/x").write_text("")
    with pytest.raises(SystemExit, match="not empty"):
        sys.argv = ["tools/run_robot.py", "-c", "stub_cfg", "--record-dir", str(tmp_path / "busy")]
        spec = importlib.util.spec_from_file_location("run_robot_under_test2", WORKSPACE / "tools/run_robot.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main()


def test_run_robot_refuses_position_policies_without_motion_capture(run_robot, tmp_path):
    run_robot.cfg.mocap_required = True
    with pytest.raises(SystemExit, match="motion capture"):
        run_robot([])
    run_robot.cfg.mocap_required = False
    with pytest.raises(SystemExit, match="official SuperMimic configs"):
        run_robot(["--policy-dir", str(tmp_path)])

    class Policy(types.SimpleNamespace):
        def model_copy(self, update):
            return Policy(**{**vars(self), **update})

    run_robot.cfg.policy = Policy(policy_dir=None)
    with pytest.raises(SystemExit, match="no policy_manifest.json"):
        run_robot(["--policy-dir", str(tmp_path)])
    (tmp_path / "policy_manifest.json").write_text("{}")
    run_robot(["--policy-dir", str(tmp_path), "--no-record"], exit_after=2)
    assert run_robot.cfg.policy.policy_dir == tmp_path.resolve()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_run_robot_damps_before_exiting_on_stop_signals(run_robot, tmp_path, sig):
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    pipeline = run_robot(["--record-dir", str(tmp_path / "rec"), "--stop-hold", "0.01"], signal_after=5, signal=sig)
    record = load_record(tmp_path / "rec")
    assert record.manifest["exit_reason"] == f"stopped by {sig.name}"
    assert pipeline.env.shutdown_calls == 1 and record.n_ticks == 5
    assert {s: signal.getsignal(s) for s in before} == before  # handlers put back


def test_run_robot_damps_on_errors_in_the_loop(run_robot, tmp_path):
    with pytest.raises(RuntimeError):
        run_robot(["--record-dir", str(tmp_path / "rec"), "--stop-hold", "0.01"], raise_at=3,
                  error=RuntimeError("lost the robot"))
    record = load_record(tmp_path / "rec")
    assert record.manifest["exit_reason"] == "exception: RuntimeError: lost the robot"
    assert run_robot.built[-1].env.shutdown_calls == 1
