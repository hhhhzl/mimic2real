"""Per-tick record of the control loop in tools/run_robot.py.

Every tick of the main loop is copied into preallocated numpy chunks (3000 ticks, 60 s at
50 Hz). A full chunk goes to a background thread, which saves it as ``ticks_<n>.npz`` and
returns the memory to a pool; at exit the partial chunk and ``manifest.json`` are written.
Nothing in the loop touches the disk or allocates more than a few small temporaries.

The sources are resolved once, when the recorder is built: a field whose source is missing
is recorded as NaN (floats) or -1 (integers) and listed in the manifest. Reading a source
inside the loop never raises; a failed read records the fill value and is counted.

Two pass-through wrappers are put on the policy instance, because the pipeline keeps the
reference frame (``extras["frame"]``) local and can reset ``last_action`` later in the same
tick: one around ``get_observation`` takes the frame, one around ``get_action`` takes
``last_action`` right after the action is computed. Both return what they wrap unchanged
and are removed at close.

This module imports only numpy and the standard library, so it loads and is tested without
robojudo, unitree_sdk2py or torch. ``load_record`` reads a record back as one dictionary.
"""

from __future__ import annotations

import atexit
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import platform
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import warnings
from enum import Enum
from pathlib import Path

import numpy as np

from mimic2real.upstream import WORKSPACE

logger = logging.getLogger(__name__)

ROBOT_LOG_ROOT = WORKSPACE / "outputs" / "robot_logs"
CHUNK_TICKS = 3000  # 60 s at 50 Hz
POOL_CHUNKS = 3  # chunk being filled + chunks the writer may still be saving
MANIFEST_NAME = "manifest.json"
FORMAT = "mimic2real tick record 1"
COMMAND_LOCK_TIMEOUT_S = 0.001  # never wait longer for the env's command lock
WRITER_JOIN_TIMEOUT_S = 60.0

ODOMETRY_SOURCES = {
    0: "no base position this tick (env base_pos is None)",
    1: "DUMMY: the constant placeholder [0, 0, 0.8], not a measurement",
    2: "UNITREE: sport state on rt/odommodestate",
    3: "ZED: odometry valid this tick",
    4: "ZED: odometry not valid this tick, value kept from an earlier tick",
    5: "simulator state (simulation env without odometry_type)",
    6: "MOCAP: motion capture and IMU, a tracked pose within the timeout",
    7: "MOCAP: no tracked pose within the timeout, value kept from an earlier tick",
}

# name, dtype, shape, unit, source, description. Shape "dof" is (number of env joints,) in
# logical joint order (manifest "joint_names"); "action" is (number of policy actions,) in
# the policy's action order (manifest "policy.joint_names").
FIELDS = (
    ("tick", "int64", (), "count", "recorder",
     "tick index from the start of the recording"),
    ("t_start_wall_ns", "int64", (), "ns", "time.time_ns() at loop start",
     "wall clock (Unix epoch, UTC) at the start of the tick"),
    ("t_start_mono_ns", "int64", (), "ns", "time.monotonic_ns() at loop start",
     "monotonic clock at the start of the tick"),
    ("t_step_end_wall_ns", "int64", (), "ns", "time.time_ns() after pipeline.step()",
     "wall clock when pipeline.step() returned"),
    ("t_step_end_mono_ns", "int64", (), "ns", "time.monotonic_ns() after pipeline.step()",
     "monotonic clock when pipeline.step() returned"),
    ("step_ns", "int64", (), "ns", "t_step_end_mono_ns - t_start_mono_ns",
     "duration of pipeline.step()"),
    ("capture_ns", "int64", (), "ns", "recorder",
     "time from the end of pipeline.step() to the end of copying this tick (the recorder's cost)"),
    ("loop_busy_ns", "int64", (), "ns", "run_robot.py: time.time() - time_start",
     "busy time the loop compares with pipeline.dt; -1 if the tick ended before the sleep"),
    ("sleep_request_ns", "int64", (), "ns", "run_robot.py: pipeline.dt - busy",
     "sleep the loop asked for; 0 on a frame drop or at full speed; -1 if the tick ended before the sleep"),
    ("frame_drop", "int8", (), "flag", "run_robot.py",
     "1 if the busy time reached pipeline.dt (the loop's frame drop); -1 if the tick ended before the sleep"),
    ("state_age_ns", "int64", (), "ns", "t_start_mono_ns - env._last_state_time",
     "age of the latest LowState at loop start; -1 before the first message"),
    ("state_updated", "int8", (), "flag", "env._update_count",
     "1 if env.update() completed this tick; 0 if it raised (stale or non-finite state)"),
    ("low_state_tick", "int64", (), "ms", "env._update_low_state.tick",
     "robot tick counter of the LowState message update() read"),
    ("crc_errors", "int64", (), "count", "env._crc_errors",
     "LowState messages dropped for a bad CRC since the env started"),
    ("dof_pos", "float32", "dof", "rad", "env._dof_pos",
     "joint positions read by update()"),
    ("dof_vel", "float32", "dof", "rad/s", "env._dof_vel",
     "joint velocities read by update()"),
    ("tau_est", "float32", "dof", "N*m", "env._update_low_state.motor_state[motor].tau_est",
     "motor estimated torque, mapped to logical order like dof_pos"),
    ("imu_quat_wxyz", "float32", (4,), "1", "env._update_low_state.imu_state.quaternion",
     "raw IMU orientation, w x y z"),
    ("imu_gyro", "float32", (3,), "rad/s", "env._update_low_state.imu_state.gyroscope",
     "raw IMU angular velocity"),
    ("imu_acc", "float32", (3,), "m/s^2", "env._update_low_state.imu_state.accelerometer",
     "raw IMU acceleration"),
    ("imu_rpy", "float32", (3,), "rad", "env._update_low_state.imu_state.rpy",
     "raw IMU roll, pitch, yaw"),
    ("base_quat_xyzw", "float32", (4,), "1", "env._base_quat",
     "base orientation the env derived (after born-place alignment), x y z w"),
    ("base_ang_vel", "float32", (3,), "rad/s", "env._base_ang_vel",
     "base angular velocity the env derived"),
    ("base_rpy", "float32", (3,), "rad", "env._base_rpy",
     "base roll, pitch, yaw the env derived"),
    ("base_pos", "float32", (3,), "m", "env._base_pos",
     "base position the env used; see odom_source"),
    ("base_lin_vel", "float32", (3,), "m/s", "env._base_lin_vel",
     "base linear velocity the env used; see odom_source"),
    ("odom_source", "int8", (), "code", "env._odometry_type",
     "source of base_pos and base_lin_vel; codes in manifest codes.odom_source"),
    ("mocap_pos", "float32", (3,), "m", "env.mocap_odometry.world_position",
     "pelvis position in Motive's frame (motion capture and IMU, before the born-place alignment), "
     "newest valid estimate"),
    ("mocap_quat_wxyz", "float32", (4,), "1", "env.mocap_odometry.world_quaternion",
     "pelvis orientation in Motive's frame, w x y z, newest valid estimate"),
    ("mocap_time_mono_ns", "int64", (), "ns", "env.mocap_odometry.estimate_time",
     "monotonic time the newest valid estimate holds for (when env.update() took it)"),
    ("mocap_age_ns", "int64", (), "ns", "env.mocap_odometry.capture_age",
     "time from the capture of the newest tracked pose to the estimate (latency plus time since)"),
    ("mocap_frame", "int64", (), "frame", "env.mocap_odometry.frame_number",
     "Motive's frame number of the newest tracked pose"),
    ("torso_pos", "float32", (3,), "m", "env._torso_pos",
     "torso position the env derived (forward kinematics)"),
    ("torso_quat_xyzw", "float32", (4,), "1", "env._torso_quat",
     "torso orientation the env derived, x y z w"),
    ("torso_ang_vel", "float32", (3,), "rad/s", "env._torso_ang_vel",
     "torso angular velocity the env derived"),
    ("cmd_mode", "int8", (), "code", "env._command_mode",
     "mode of the motor command; codes in manifest codes.cmd_mode"),
    ("cmd_enabled", "int8", (), "flag", "env.enabled",
     "1 if the env writes commands; 0 when observe-only or after shutdown (then only damping is written)"),
    ("cmd_q", "float32", "dof", "rad", "env._command_q",
     "position target as written to LowCmd (after the joint limits)"),
    ("cmd_dq", "float32", "dof", "rad/s", "env._command_dq",
     "velocity target as written to LowCmd"),
    ("cmd_kp", "float32", "dof", "N*m/rad", "env._command_kp",
     "stiffness as written to LowCmd"),
    ("cmd_kd", "float32", "dof", "N*m*s/rad", "env._command_kd",
     "damping as written to LowCmd"),
    ("cmd_tau", "float32", "dof", "N*m", "env._command_tau",
     "feed-forward torque as written to LowCmd"),
    ("cmd_time_mono_ns", "int64", (), "ns", "env._last_command_time",
     "monotonic time the latest position command was set; -1 before the first"),
    ("pd_target", "float32", "dof", "rad", "env._last_pd_target",
     "PD target passed to env.step() this tick, before the joint limits; NaN if step() was not called"),
    ("pipeline_mode", "int8", (), "code", "pipeline.mode",
     "pipeline mode; codes in manifest codes.pipeline_mode"),
    ("policy_ran", "int8", (), "flag", "policy.get_action()",
     "1 if the policy computed an action this tick"),
    ("action_raw", "float32", "action", "1", "policy.last_action right after policy.get_action()",
     ("raw policy action (SuperMimic: network output after action_clip, before action_scales); "
      "NaN if the policy did not run")),
    ("ref_frame", "int32", (), "frame", "policy.get_observation() extras['frame']",
     "reference frame the policy tracked this tick; -1 if the policy did not run"),
    ("ref_motion", "int16", (), "index", "policy.get_observation() extras['motion_index']",
     "the motion ref_frame belongs to: 0 the run's own, k the k-th of manifest motion_library; -1 if the policy did not run"),
)
FIELD_NAMES = tuple(spec[0] for spec in FIELDS)
_INDEX = {name: k for k, name in enumerate(FIELD_NAMES)}
_TICK, _START_WALL, _START_MONO = _INDEX["tick"], _INDEX["t_start_wall_ns"], _INDEX["t_start_mono_ns"]
_END_WALL, _END_MONO, _STEP = _INDEX["t_step_end_wall_ns"], _INDEX["t_step_end_mono_ns"], _INDEX["step_ns"]
_CAPTURE, _BUSY, _SLEEP = _INDEX["capture_ns"], _INDEX["loop_busy_ns"], _INDEX["sleep_request_ns"]
_DROP, _STATE_AGE = _INDEX["frame_drop"], _INDEX["state_age_ns"]
# Written by begin_tick / end_tick / finish_tick themselves, not by a source getter.
_LOOP_FIELDS = {"tick", "t_start_wall_ns", "t_start_mono_ns", "t_step_end_wall_ns", "t_step_end_mono_ns",
                "step_ns", "capture_ns", "loop_busy_ns", "sleep_request_ns", "frame_drop", "state_age_ns"}

_IDLE, _BEGUN, _CAPTURED = 0, 1, 2


def _fill_value(dtype: np.dtype):
    return np.nan if dtype.kind == "f" else -1


def _seconds_to_ns(seconds: float) -> int:
    return int(seconds * 1_000_000_000) if seconds > 0 else -1


class _Snapshot:
    """Per-tick references taken once, so several fields read the same objects."""

    __slots__ = ("msg", "cmd", "update_count", "step_count")

    def __init__(self):
        self.msg = self.cmd = None
        self.update_count = self.step_count = None


class _PolicyTap:
    """Filled by the policy wrappers during pipeline.step()."""

    __slots__ = ("ran", "action", "frame", "motion")

    def __init__(self):
        self.ran, self.action, self.frame, self.motion = False, None, -1, -1


class TickRecorder:
    """Copies one row per control tick; see the module docstring.

    Call ``begin_tick`` before ``pipeline.step()``, ``end_tick`` right after it,
    ``finish_tick`` once the loop knows its sleep, and ``close`` at exit.
    """

    def __init__(self, pipeline, folder, *, config_name: str, cfg=None, argv=None,
                 chunk_ticks: int = CHUNK_TICKS, pool_chunks: int = POOL_CHUNKS, allowed_files=()):
        if chunk_ticks < 1 or pool_chunks < 2:
            raise ValueError("chunk_ticks must be >= 1 and pool_chunks >= 2")
        self.folder = Path(check_record_dir(folder, allowed=allowed_files))
        self.chunk_ticks = int(chunk_ticks)
        self._pipeline = pipeline
        self._env = getattr(pipeline, "env", None)
        if self._env is None:
            raise ValueError("pipeline has no env to record")
        self._snap = _Snapshot()
        self._tap = _PolicyTap()
        self._hooks: list[tuple[object, str, object]] = []
        self._closed = False
        self._broken: str | None = None
        self._stage = _IDLE
        self._tick = 0
        self._row = 0
        self._seq = 0
        self._chunk_first_tick = 0
        self._extra_chunks = 0
        self._lock_timeouts = 0
        self._unfinished_tick = None
        self._chunks_written: list[dict] = []
        self._write_errors: list[str] = []

        start_wall, start_mono = time.time_ns(), time.monotonic_ns()
        try:
            self._resolve(pipeline)
            self._errors = [0] * len(FIELDS)
            self._free: queue.SimpleQueue = queue.SimpleQueue()
            for _ in range(pool_chunks - 1):
                self._free.put(self._allocate_chunk())
            self._arrays = self._allocate_chunk()
            self.folder.mkdir(parents=True, exist_ok=True)
            self._manifest = self._start_manifest(cfg, config_name, argv, start_wall, start_mono)
            self._write_manifest()
        except BaseException:
            self._remove_hooks()
            raise
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._writer = threading.Thread(target=self._writer_main, name="tick-recorder-writer", daemon=True)
        self._writer.start()
        atexit.register(self._close_at_exit)

    # -- setup ------------------------------------------------------------------
    def _resolve(self, pipeline):
        env, snap, tap = self._env, self._snap, self._tap
        self.joint_names = [str(name) for name in env.joint_names]
        n_dof = len(self.joint_names)
        self._dof_idx = getattr(env, "_dof_idx", None)
        motor_count = getattr(env, "_motor_dof_count", n_dof)
        motor_index = np.arange(n_dof) if self._dof_idx is None else np.asarray(self._dof_idx, dtype=np.int64)
        if motor_index.shape != (n_dof,) or (motor_index < 0).any() or (motor_index >= motor_count).any():
            raise ValueError(f"env motor index {motor_index.tolist()} does not fit {n_dof} joints, "
                             f"{motor_count} motors")
        self._motor_index = motor_index
        motor_list = motor_index.tolist()

        inner = _inner_policy(pipeline)
        self._policy = inner
        n_action = None
        if inner is not None:
            for probe in (lambda: len(inner.cfg_action_dof.joint_names), lambda: int(inner.num_actions),
                          lambda: len(inner.last_action)):
                try:
                    n_action = probe()
                    break
                except Exception:
                    continue
        self._shapes = {"dof": (n_dof,), "action": (n_action or 0,)}

        reasons: dict[str, str] = {}

        def missing(obj, label, *attrs):
            absent = [attr for attr in attrs if not hasattr(obj, attr)]
            return f"{label} {type(obj).__name__} has no {', '.join(absent)}" if absent else None

        def mark(names, reason):
            if reason:
                for name in names:
                    reasons.setdefault(name, reason)

        getters: dict[str, object] = {}

        # env.update() bookkeeping and the LowState message it read (mimic2real UnitreeSdkEnv).
        self._has_state_time = hasattr(env, "_last_state_time")
        mark(["state_age_ns"], missing(env, "env", "_last_state_time"))
        self._has_update_count = hasattr(env, "_update_count")
        mark(["state_updated"], missing(env, "env", "_update_count"))
        getters["state_updated"] = lambda: env._update_count != snap.update_count
        mark(["crc_errors"], missing(env, "env", "_crc_errors"))
        getters["crc_errors"] = lambda: env._crc_errors

        msg_fields = ["low_state_tick", "tau_est", "imu_quat_wxyz", "imu_gyro", "imu_acc", "imu_rpy"]
        self._has_msg = hasattr(env, "_update_low_state")
        reason = missing(env, "env", "_update_low_state")
        if reason is None and env._update_low_state is None:
            reason = "env._update_low_state is None: update() has not read a LowState message"
        mark(msg_fields, reason)

        def tau_est():
            motors = snap.msg.motor_state
            return [motors[m].tau_est for m in motor_list]

        getters.update({
            "low_state_tick": lambda: snap.msg.tick,
            "tau_est": tau_est,
            "imu_quat_wxyz": lambda: snap.msg.imu_state.quaternion,
            "imu_gyro": lambda: snap.msg.imu_state.gyroscope,
            "imu_acc": lambda: snap.msg.imu_state.accelerometer,
            "imu_rpy": lambda: snap.msg.imu_state.rpy,
        })

        # State the env derived; base env attributes, so present in every RoboJuDo env.
        for name, attr in (("dof_pos", "_dof_pos"), ("dof_vel", "_dof_vel"), ("base_quat_xyzw", "_base_quat"),
                           ("base_ang_vel", "_base_ang_vel"), ("base_rpy", "_base_rpy"), ("base_pos", "_base_pos"),
                           ("base_lin_vel", "_base_lin_vel"), ("torso_pos", "_torso_pos"),
                           ("torso_quat_xyzw", "_torso_quat"), ("torso_ang_vel", "_torso_ang_vel")):
            mark([name], missing(env, "env", attr))
            getters[name] = (lambda a: lambda: getattr(env, a))(attr)

        odometry = getattr(env, "_odometry_type", None)
        is_sim = bool(getattr(getattr(env, "cfg_env", None), "is_sim", False))
        self._odometry = odometry
        if odometry == "ZED":
            getters["odom_source"] = lambda: 0 if env._base_pos is None else (3 if env.zed_odometry.is_valid else 4)
        elif odometry in ("UNITREE", "DUMMY"):
            code = 2 if odometry == "UNITREE" else 1
            getters["odom_source"] = lambda: 0 if env._base_pos is None else code
        elif odometry is None and is_sim:
            getters["odom_source"] = lambda: 0 if env._base_pos is None else 5
        elif odometry == "MOCAP":
            getters["odom_source"] = lambda: 0 if env._base_pos is None else (
                6 if env.mocap_odometry.is_valid else 7)
        elif odometry == "NONE":
            getters["odom_source"] = lambda: 0
        else:
            mark(["odom_source"], f"env {type(env).__name__} odometry_type {odometry!r} has no code")
        if "odom_source" in getters:
            mark(["odom_source"], missing(env, "env", "_base_pos"))
        mocap_fields = ["mocap_pos", "mocap_quat_wxyz", "mocap_time_mono_ns", "mocap_age_ns", "mocap_frame"]
        if getattr(env, "mocap_odometry", None) is None:
            mark(mocap_fields, f"env odometry_type {odometry!r} is not 'MOCAP'")
        else:
            getters.update({
                "mocap_pos": lambda: env.mocap_odometry.world_position,
                "mocap_quat_wxyz": lambda: env.mocap_odometry.world_quaternion,
                "mocap_time_mono_ns": lambda: _seconds_to_ns(env.mocap_odometry.estimate_time or 0.0),
                "mocap_age_ns": lambda: _seconds_to_ns(env.mocap_odometry.capture_age or 0.0),
                "mocap_frame": lambda: env.mocap_odometry.frame_number,
            })

        # The motor command, as _write_command() copies it into LowCmd (motor order).
        cmd_fields = ["cmd_mode", "cmd_q", "cmd_dq", "cmd_kp", "cmd_kd", "cmd_tau"]
        cmd_attrs = ("_command_lock", "_command_mode", "_command_q", "_command_dq", "_command_kp", "_command_kd",
                     "_command_tau")
        reason = missing(env, "env", *cmd_attrs)
        self._cmd_lock = None
        self.cmd_mode_codes: dict = {}
        if reason is None:
            self._cmd_lock = env._command_lock
            for attr in cmd_attrs[2:]:
                shape = np.shape(getattr(env, attr))
                if shape != (motor_count,):
                    reason = f"env.{attr} has shape {shape}, expected ({motor_count},)"
                    self._cmd_lock = None
            self.cmd_mode_codes = _enum_codes(env._command_mode)
        mark(cmd_fields, reason)
        cmd_codes = self.cmd_mode_codes
        getters["cmd_mode"] = lambda: cmd_codes.get(snap.cmd[0], -1)
        for slot, name in enumerate(cmd_fields[1:], start=1):
            getters[name] = (lambda s: lambda: snap.cmd[s][motor_index])(slot)
        mark(["cmd_enabled"], missing(env, "env", "enabled"))
        getters["cmd_enabled"] = lambda: env.enabled
        mark(["cmd_time_mono_ns"], missing(env, "env", "_last_command_time"))
        getters["cmd_time_mono_ns"] = lambda: _seconds_to_ns(env._last_command_time)
        self._has_step_count = hasattr(env, "_step_count")
        mark(["pd_target"], missing(env, "env", "_last_pd_target", "_step_count"))
        getters["pd_target"] = lambda: env._last_pd_target if env._step_count != snap.step_count else None

        # Pipeline mode and the policy.
        self.pipeline_mode_codes: dict = {}
        if hasattr(pipeline, "mode"):
            self.pipeline_mode_codes = _enum_codes(pipeline.mode)
            mode_codes = self.pipeline_mode_codes
            getters["pipeline_mode"] = lambda: mode_codes.get(pipeline.mode, -1)
            if not mode_codes:
                mark(["pipeline_mode"], f"pipeline.mode {pipeline.mode!r} is not an Enum")
        else:
            mark(["pipeline_mode"], f"pipeline {type(pipeline).__name__} has no mode")

        policy_fields = ["policy_ran", "action_raw", "ref_frame", "ref_motion"]
        if inner is None:
            mark(policy_fields, f"pipeline {type(pipeline).__name__} has no policy")
        else:
            if self._hook(inner, "get_action", self._wrap_get_action(inner)):
                getters["policy_ran"] = lambda: tap.ran
                getters["action_raw"] = lambda: tap.action if tap.ran else None
                mark(["action_raw"], missing(inner, "policy", "last_action"))
                if not n_action:
                    mark(["action_raw"], "number of policy actions unknown")
            else:
                mark(["policy_ran", "action_raw"], f"policy {type(inner).__name__} has no get_action to wrap")
            if _motion_file(inner) is None:
                mark(["ref_frame", "ref_motion"], f"policy {type(inner).__name__} has no motion_file")
            elif self._hook(inner, "get_observation", self._wrap_get_observation()):
                getters["ref_frame"] = lambda: tap.frame
                if getattr(inner, "library", None):
                    getters["ref_motion"] = lambda: tap.motion
                else:
                    mark(["ref_motion"], "the run has one motion only")
            else:
                mark(["ref_frame", "ref_motion"], f"policy {type(inner).__name__} has no get_observation to wrap")

        # Try each getter once with the current state: shapes must match, errors mean absent.
        self._snapshot()
        snap.update_count = getattr(env, "_update_count", None)
        snap.step_count = getattr(env, "_step_count", None)
        checks = {"pd_target": lambda: env._last_pd_target, "action_raw": lambda: inner.last_action}
        self._live = []
        self.absent: dict[str, str] = {}
        self.none_at_start: list[str] = []
        for k, (name, dtype, shape, *_rest) in enumerate(FIELDS):
            if name in _LOOP_FIELDS:
                if name in reasons:
                    self.absent[name] = reasons[name]
                continue
            if name in reasons or name not in getters:
                self.absent[name] = reasons.get(name, "no source")
                continue
            expected = self._shapes.get(shape, shape) if isinstance(shape, str) else shape
            try:
                value = checks.get(name, getters[name])()
            except Exception as exc:  # resolved once, here; absent from now on
                self.absent[name] = f"reading the source failed at start: {exc!r}"
                continue
            if value is None:
                self.none_at_start.append(name)
            elif np.shape(value) != expected:
                self.absent[name] = f"source has shape {np.shape(value)}, expected {expected}"
                continue
            self._live.append((k, getters[name], _fill_value(np.dtype(dtype))))
        if self.absent.keys() & {"policy_ran", "action_raw"} == {"policy_ran", "action_raw"}:
            self._remove_hooks(["get_action"])
        if "ref_frame" in self.absent:
            self._remove_hooks(["get_observation"])

    def _hook(self, obj, name: str, make) -> bool:
        original = getattr(obj, name, None)
        if not callable(original):
            return False
        wrapper = make(original)
        try:
            setattr(obj, name, wrapper)
        except Exception:
            return False
        self._hooks.append((obj, name, wrapper))
        return True

    def _wrap_get_action(self, policy):
        tap = self._tap

        def make(original):
            def get_action(*args, **kwargs):
                result = original(*args, **kwargs)
                tap.ran = True
                tap.action = getattr(policy, "last_action", None)
                return result

            return get_action

        return make

    def _wrap_get_observation(self):
        tap = self._tap

        def make(original):
            def get_observation(*args, **kwargs):
                result = original(*args, **kwargs)
                try:
                    frame = result[1].get("frame")
                    if frame is not None:
                        tap.frame = int(frame)
                        tap.motion = int(result[1].get("motion_index", 0))
                except Exception:
                    pass
                return result

            return get_observation

        return make

    def _remove_hooks(self, names=None):
        keep = []
        for obj, name, wrapper in self._hooks:
            if names is not None and name not in names:
                keep.append((obj, name, wrapper))
                continue
            try:
                if vars(obj).get(name) is wrapper:
                    delattr(obj, name)
            except Exception:
                logger.exception("could not remove the recorder's %s wrapper", name)
        self._hooks = keep

    def _allocate_chunk(self) -> list[np.ndarray]:
        arrays = []
        for _name, dtype, shape, *_rest in FIELDS:
            dtype = np.dtype(dtype)
            shape = self._shapes[shape] if isinstance(shape, str) else shape
            arrays.append(np.full((self.chunk_ticks, *shape), _fill_value(dtype), dtype=dtype))
        return arrays

    # -- per tick (no disk I/O, never raises) ---------------------------------------
    def begin_tick(self, wall_ns: int, mono_ns: int):
        """Before pipeline.step(): loop-start clocks and the age of the latest LowState."""
        if self._closed or self._broken:
            return
        try:
            if self._stage != _IDLE:  # the previous tick never reached finish_tick
                self._stage = _IDLE
            arrays, i = self._arrays, self._row
            arrays[_TICK][i] = self._tick
            arrays[_START_WALL][i] = wall_ns
            arrays[_START_MONO][i] = mono_ns
            env, snap, tap = self._env, self._snap, self._tap
            if self._has_state_time:
                try:
                    last = env._last_state_time
                    arrays[_STATE_AGE][i] = mono_ns - int(last * 1_000_000_000) if last > 0 else -1
                except Exception:
                    arrays[_STATE_AGE][i] = -1
                    self._errors[_STATE_AGE] += 1
            snap.update_count = env._update_count if self._has_update_count else None
            snap.step_count = env._step_count if self._has_step_count else None
            tap.ran, tap.action, tap.frame = False, None, -1
            self._stage = _BEGUN
        except Exception as exc:
            self._break(exc)

    def end_tick(self, wall_ns: int, mono_ns: int):
        """After pipeline.step(): copy state, command and policy fields into the row."""
        if self._stage != _BEGUN or self._broken:
            return
        try:
            arrays, i = self._arrays, self._row
            arrays[_END_WALL][i] = wall_ns
            arrays[_END_MONO][i] = mono_ns
            arrays[_STEP][i] = mono_ns - arrays[_START_MONO][i]
            self._snapshot()
            errors = self._errors
            for k, get, fill in self._live:
                try:
                    value = get()
                    arrays[k][i] = fill if value is None else value
                except Exception:
                    arrays[k][i] = fill
                    errors[k] += 1
            arrays[_CAPTURE][i] = time.monotonic_ns() - mono_ns
            self._stage = _CAPTURED
        except Exception as exc:
            self._break(exc)

    def finish_tick(self, busy_s: float, sleep_s: float, frame_drop: bool):
        """Once the loop knows its sleep: store it and advance; hand a full chunk to the writer."""
        if self._stage != _CAPTURED or self._broken:
            return
        try:
            arrays, i = self._arrays, self._row
            arrays[_BUSY][i] = int(busy_s * 1_000_000_000)
            arrays[_SLEEP][i] = int(sleep_s * 1_000_000_000)
            arrays[_DROP][i] = frame_drop
            self._advance()
        except Exception as exc:
            self._break(exc)

    def _snapshot(self):
        snap, env = self._snap, self._env
        try:
            if self._has_msg:
                snap.msg = env._update_low_state
            lock = self._cmd_lock
            if lock is not None:
                # _set_motor_command replaces the arrays under this lock and never edits
                # them in place, so the references are enough; copies happen outside it.
                acquired = lock.acquire(timeout=COMMAND_LOCK_TIMEOUT_S)
                try:
                    snap.cmd = (env._command_mode, env._command_q, env._command_dq, env._command_kp,
                                env._command_kd, env._command_tau)
                finally:
                    if acquired:
                        lock.release()
                if not acquired:
                    self._lock_timeouts += 1
        except Exception:
            snap.msg = snap.cmd = None

    def _advance(self):
        self._stage = _IDLE
        self._row += 1
        self._tick += 1
        if self._row == self.chunk_ticks:
            self._hand_off()
            try:
                self._arrays = self._free.get_nowait()
            except queue.Empty:  # the writer is more than a pool behind
                self._arrays = self._allocate_chunk()
                self._extra_chunks += 1

    def _hand_off(self):
        self._queue.put((self._seq, self._chunk_first_tick, self._row, self._arrays))
        self._seq += 1
        self._row = 0
        self._chunk_first_tick = self._tick

    def _break(self, exc: Exception):
        # Only reachable through a recorder bug; stop recording, keep what is recorded.
        self._broken = f"{type(exc).__name__}: {exc}"
        self._stage = _IDLE
        logger.error("tick recorder stopped after an internal error: %s", self._broken)

    # -- writer thread ------------------------------------------------------------
    def _writer_main(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            seq, first_tick, rows, arrays = item
            name = f"ticks_{seq:05d}.npz"
            started = time.monotonic()
            try:
                path = self.folder / name
                partial = path.with_name(name + ".partial")
                with open(partial, "wb") as file:
                    np.savez(file, **{field: array[:rows] for field, array in zip(FIELD_NAMES, arrays, strict=True)})
                os.replace(partial, path)
                self._chunks_written.append({"file": name, "first_tick": first_tick, "ticks": rows,
                                             "write_s": round(time.monotonic() - started, 4)})
            except Exception as exc:
                self._write_errors.append(f"{name}: {exc!r}")
                logger.error("tick recorder could not write %s: %r", name, exc)
            finally:
                self._free.put(arrays)

    # -- exit -----------------------------------------------------------------------
    @property
    def n_ticks(self) -> int:
        return self._tick

    @property
    def absent_fields(self) -> list[str]:
        return list(self.absent)

    def close(self, exit_reason: str = "closed") -> Path:
        """Write the partial chunk and the final manifest; safe to call more than once."""
        if self._closed:
            return self.folder
        self._closed = True
        try:
            end_wall, end_mono = time.time_ns(), time.monotonic_ns()
            if self._stage == _CAPTURED:  # interrupted between end_tick and finish_tick
                arrays, i = self._arrays, self._row
                arrays[_BUSY][i] = arrays[_SLEEP][i] = arrays[_DROP][i] = -1
                self._advance()
            elif self._stage == _BEGUN:  # interrupted inside pipeline.step()
                arrays, i = self._arrays, self._row
                self._unfinished_tick = {"tick": self._tick, "t_start_wall_ns": int(arrays[_START_WALL][i]),
                                         "t_start_mono_ns": int(arrays[_START_MONO][i]),
                                         "note": "pipeline.step() did not return; the tick is not in the record"}
            self._stage = _IDLE
            if self._row:
                self._hand_off()
            self._queue.put(None)
            self._join_writer()
            self._remove_hooks()
            self._finish_manifest(exit_reason, end_wall, end_mono)
            self._write_manifest()
        except Exception:
            logger.exception("tick recorder could not finish %s", self.folder)
        finally:
            atexit.unregister(self._close_at_exit)
        return self.folder

    def _close_at_exit(self):
        self.close("interpreter exit without close()")

    def _join_writer(self):
        deadline = time.monotonic() + WRITER_JOIN_TIMEOUT_S
        while self._writer.is_alive() and time.monotonic() < deadline:
            try:
                self._writer.join(timeout=0.1)
            except KeyboardInterrupt:
                logger.warning("still writing the tick record to %s", self.folder)
        if self._writer.is_alive():
            self._write_errors.append(f"writer still busy after {WRITER_JOIN_TIMEOUT_S:.0f} s; record incomplete")

    # -- manifest -------------------------------------------------------------------
    def _start_manifest(self, cfg, config_name, argv, start_wall, start_mono) -> dict:
        env, pipeline, inner = self._env, self._pipeline, self._policy
        cfg_env = getattr(env, "cfg_env", None)
        unitree = getattr(cfg_env, "unitree", None)

        def attr(obj, name):
            value = getattr(obj, name, None)
            return _jsonable(value)

        fields = []
        for name, dtype, shape, unit, source, description in FIELDS:
            shape = self._shapes[shape] if isinstance(shape, str) else shape
            fields.append({"name": name, "dtype": dtype, "shape": list(shape), "unit": unit, "source": source,
                           "description": description, "available": name not in self.absent,
                           **({"absent_reason": self.absent[name]} if name in self.absent else {})})
        policy = None
        if inner is not None:
            cfg_policy = getattr(inner, "cfg_policy", None)
            checkpoint = getattr(cfg_policy, "checkpoint", None)
            if checkpoint is None:
                try:
                    checkpoint = getattr(cfg_policy, "policy_file", None)
                except Exception:
                    checkpoint = None
            policy = {
                "class": f"{type(inner).__module__}.{type(inner).__name__}",
                "joint_names": _jsonable(getattr(getattr(inner, "cfg_action_dof", None), "joint_names", None)),
                "freq": attr(inner, "freq"),
                "action_scales": attr(inner, "action_scales"),
                "action_clip": attr(inner, "action_clip"),
                "default_pos": attr(inner, "default_pos"),
                "note": "SuperMimic PD target = default_pos + action_scales * action_raw, in this joint order",
                "checkpoint": _file_info(checkpoint),
            }
        motion = _motion_file(inner)
        motion_info = None
        if motion is not None:
            motion_info = _file_info(motion)
            motion_info.update(_motion_meta(motion, inner))
        return {
            "format": FORMAT,
            "status": "recording",
            "config_name": config_name,
            "command_line": list(sys.argv if argv is None else argv),
            "cwd": os.getcwd(),
            "start": _clock_stamp(start_wall, start_mono),
            "host": {"hostname": socket.gethostname(), "platform": platform.platform(),
                     "python": sys.version.split()[0], "numpy": np.__version__, "pid": os.getpid()},
            "git": _git_info(WORKSPACE),
            "chunk_ticks": self.chunk_ticks,
            "chunk_files": "ticks_<n>.npz, n from 00000; one array per field, rows = ticks",
            "joint_names": self.joint_names,
            "env": {
                "class": f"{type(env).__module__}.{type(env).__name__}",
                "is_sim": attr(cfg_env, "is_sim"),
                "act": attr(cfg_env, "act"),
                "odometry_type": self._odometry,
                "born_place_align": attr(env, "born_place_align"),
                "update_with_fk": attr(env, "update_with_fk"),
                "net_if": attr(unitree, "net_if"),
                "msg_type": attr(unitree, "msg_type"),
                "control_dt": attr(unitree, "control_dt"),
                "command_timeout": attr(unitree, "command_timeout"),
                "state_timeout": attr(unitree, "state_timeout"),
                "motor_dof_count": attr(env, "_motor_dof_count"),
                "joint_to_motor": self._motor_index.tolist(),
                "default_pos": attr(env, "default_pos"),
                "position_limits": attr(env, "position_limits"),
                "joint_targets": getattr(cfg_env, "joint_targets", "clamp"),
                "torque_limits": attr(env, "torque_limits"),
                "stiffness_at_start": attr(env, "stiffness"),
                "damping_at_start": attr(env, "damping"),
            },
            "pipeline": {"class": f"{type(pipeline).__module__}.{type(pipeline).__name__}",
                         "dt": attr(pipeline, "dt"), "run_fullspeed": attr(cfg, "run_fullspeed")},
            "policy": policy,
            "motion": motion_info,
            "motion_library": [{"name": path.stem, **(_file_info(path) or {})}
                               for path in getattr(inner, "motion_files", [])[1:]],
            "codes": {
                "cmd_mode": {str(code): getattr(member, "name", str(member))
                             for member, code in self.cmd_mode_codes.items()},
                "pipeline_mode": {str(code): getattr(member, "name", str(member))
                                  for member, code in self.pipeline_mode_codes.items()},
                "odom_source": {str(code): text for code, text in ODOMETRY_SOURCES.items()},
            },
            "fill_values": "NaN for float fields, -1 for integer fields",
            "fields": fields,
            "absent_fields": dict(self.absent),
            "none_at_start": self.none_at_start,
            "config": _config_dump(cfg),
        }

    def _finish_manifest(self, exit_reason, end_wall, end_mono):
        manifest = self._manifest
        manifest["status"] = "closed"
        manifest["exit_reason"] = exit_reason
        manifest["end"] = _clock_stamp(end_wall, end_mono)
        manifest["n_ticks"] = self._tick
        manifest["chunks"] = sorted(self._chunks_written, key=lambda chunk: chunk["file"])
        manifest["write_errors"] = list(self._write_errors)
        manifest["unfinished_tick"] = self._unfinished_tick
        manifest["capture_errors"] = {FIELD_NAMES[k]: n for k, n in enumerate(self._errors) if n}
        manifest["command_lock_timeouts"] = self._lock_timeouts
        manifest["extra_chunks_allocated"] = self._extra_chunks
        manifest["recorder_error"] = self._broken
        odometry = getattr(self._env, "mocap_odometry", None)
        if odometry is not None:
            try:
                manifest["mocap"] = {"settings": dataclasses.asdict(odometry.settings), **odometry.describe(),
                                     "problems": odometry.problems()}
            except Exception as exc:  # the record must close
                manifest["mocap"] = {"error": f"{type(exc).__name__}: {exc}"}

    def _write_manifest(self):
        path = self.folder / MANIFEST_NAME
        partial = path.with_name(MANIFEST_NAME + ".partial")
        partial.write_text(json.dumps(self._manifest, indent=1, default=_json_default) + "\n")
        os.replace(partial, path)


# -- folders and loading -------------------------------------------------------------
def default_record_dir(config_name: str, root=None) -> Path:
    """outputs/robot_logs/<UTC time>_<config>/, with a suffix if that folder exists."""
    root = Path(ROBOT_LOG_ROOT if root is None else root)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}_{re.sub(r'[^A-Za-z0-9_.-]', '_', config_name)}"
    path, n = root / base, 1
    while path.exists():
        path, n = root / f"{base}_{n}", n + 1
    return path


def check_record_dir(folder, allowed=()) -> Path:
    """A record folder must be new or empty, so two runs never mix. ``allowed``: names of files
    the same run may already have written there (the motion-capture raw log)."""
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(p.name not in allowed for p in folder.iterdir())):
        raise FileExistsError(f"record folder {folder} exists and is not empty")
    return folder


class TickRecord(dict):
    """Field name -> array with one row per tick; ``manifest`` holds manifest.json."""

    def __init__(self, arrays: dict, manifest: dict, folder: Path):
        super().__init__(arrays)
        self.manifest = manifest
        self.folder = folder

    @property
    def n_ticks(self) -> int:
        return len(self["tick"]) if "tick" in self else 0


def load_record(folder) -> TickRecord:
    """Read every ticks_<n>.npz of a record, in order, as one concatenated record."""
    folder = Path(folder)
    manifest_path = folder / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    parts = []
    for path in sorted(folder.glob("ticks_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            parts.append({name: data[name] for name in data.files})
    if parts:
        names = list(parts[0])
        for path, part in zip(sorted(folder.glob("ticks_*.npz")), parts, strict=True):
            if list(part) != names:
                raise ValueError(f"{path} has different fields from the first chunk")
        arrays = {name: np.concatenate([part[name] for part in parts]) for name in names}
    else:
        arrays = {field["name"]: np.empty((0, *field["shape"]), dtype=field["dtype"])
                  for field in manifest.get("fields", [])}
    ticks = arrays.get("tick")
    if ticks is not None and len(ticks) and not (np.diff(ticks) == 1).all():
        warnings.warn(f"{folder}: tick indices are not contiguous; a chunk is missing", stacklevel=2)
    if manifest.get("status") == "recording":
        warnings.warn(f"{folder}: the run did not close the record; the last chunk may be missing",
                      stacklevel=2)
    return TickRecord(arrays, manifest, folder)


# -- helpers ---------------------------------------------------------------------------
def _inner_policy(pipeline):
    wrapper = getattr(pipeline, "policy", None)
    if wrapper is None:
        return None
    inner = getattr(wrapper, "policy", None)  # RoboJuDo's PolicyWrapper keeps the policy here
    return wrapper if inner is None else inner


def _motion_file(policy):
    cfg_policy = getattr(policy, "cfg_policy", None)
    motion = getattr(cfg_policy, "motion_file", None)
    return None if motion is None else Path(motion)


def _motion_meta(path: Path, policy) -> dict:
    meta = {"loop_motion": _jsonable(getattr(getattr(policy, "cfg_policy", None), "loop_motion", None)),
            "frames": None, "fps": None, "name": path.stem}
    length = getattr(getattr(policy, "motion", None), "length", None)
    if length is not None:
        meta["frames"] = int(length)
    try:
        with np.load(path, allow_pickle=False) as data:
            if "fps" in data.files:
                meta["fps"] = float(data["fps"].item())
            if meta["frames"] is None and "joint_pos" in data.files:
                meta["frames"] = int(data["joint_pos"].shape[0])
            if "composite" in data.files:
                # Composite motions: segments (program, phase) and events by reference frame
                meta["composite"] = json.loads(str(data["composite"].item()))
    except Exception as exc:
        meta["read_error"] = repr(exc)
    meta["note"] = "reference time of a tick = ref_frame / fps"
    return meta


def _enum_codes(value) -> dict:
    if not isinstance(value, Enum):
        return {}
    return {member: code for code, member in enumerate(type(value))}


def _file_info(path) -> dict | None:
    if path is None:
        return None
    path = Path(path)
    info = {"path": str(path.resolve() if path.exists() else path), "sha256": None, "bytes": None}
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
        info["sha256"] = digest.hexdigest()
        info["bytes"] = path.stat().st_size
    except OSError as exc:
        info["error"] = repr(exc)
    return info


def _git_info(repo: Path) -> dict:
    def git(*args):
        result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20,
                                check=False)
        return result.stdout if result.returncode == 0 else None

    try:
        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain")
        submodules = git("submodule", "status")
    except Exception as exc:
        return {"error": repr(exc)}
    lines = [] if status is None else status.splitlines()
    return {"commit": None if commit is None else commit.strip(),
            "dirty": None if status is None else bool(lines),
            "status": lines[:200],
            "submodules": None if submodules is None else submodules.splitlines()}


def _clock_stamp(wall_ns: int, mono_ns: int) -> dict:
    utc = datetime.datetime.fromtimestamp(wall_ns / 1e9, tz=datetime.UTC)
    return {"utc": utc.isoformat(timespec="milliseconds"), "wall_ns": wall_ns, "mono_ns": mono_ns}


def _config_dump(cfg):
    if cfg is None:
        return None
    for dump in (lambda: cfg.model_dump(mode="json"), lambda: json.loads(cfg.model_dump_json())):
        try:
            return dump()
        except Exception:
            continue
    return {"repr": repr(cfg)[:20000]}


def _jsonable(value):
    try:
        return json.loads(json.dumps(value, default=_json_default))
    except Exception:
        return repr(value)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.name
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
