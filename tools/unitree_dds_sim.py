"""Headless G1 29-DoF simulator that speaks the robot's low-level DDS interface.

It stands in for the real robot on the loopback interface, so deployment code
(tools/run_robot.py, supermimic_deploy) runs unchanged against it:
  * publishes rt/lowstate (unitree_hg LowState_) every physics step, 500 Hz by
    default, with tick, pelvis IMU, motor feedback, wireless-remote buttons and a
    valid CRC;
  * subscribes to rt/lowcmd, drops messages whose CRC is wrong, and applies each
    enabled motor's command as feedforward + PD torque at every physics step, as
    the motor drivers do. The last command stays in force when commands stop;
  * answers the motion_switcher service (CheckMode / ReleaseMode), starting in an
    active sport mode that a client has to release;
  * hangs the torso from a gantry rope until it is released: slack while the robot
    stands, it catches the robot when it sags (e.g. with motors passive);
  * with --natnet-to, stands in for OptiTrack Motive too: sends the pelvis rigid body as
    NatNet 4.1 frames over UDP, with capture noise, latency and dropped frames, as
    tools/natnet_relay.py would forward them (read them with --mocap-relayed). With
    --natnet-paths the frames also carry another rigid body, moved along recorded paths.

The robot model is unitree_mujoco's g1 scene_29dof.xml: a different model from the
training scene, so a run here is also a sim-to-sim check.

A script replaces the operator, the wireless remote and the gantry:
  --events "1:start 5:a 5.5:band_off"
Each event is <seconds>:<action>. Actions: a remote button or a combination joined
with + (R1 L1 start select R2 L2 F1 F2 A B X Y up right down left), held for 0.2 s;
band_off / band_on; freeze_state, which stops publishing LowState for
--freeze-seconds to exercise the controller's stale-state watchdog; mocap_off / mocap_on,
which mark the rigid body untracked (markers hidden) and tracked again; mocap_over, which turns it
upside down with "tracked" still set, as Motive does with markers that lie nearly symmetric, until
mocap_on; mocap_unfit, which marks it untracked with its markers still in view (--natnet-markers), as
Motive does when one of them lies beside a reflection, until mocap_on; move, which starts
the next path of --natnet-paths (until then that body rests at the path's first point).

With --stdin-events, actions are also read from standard input, one per line, and
apply immediately: type them in a terminal like a remote, or drive the simulator from
a test script. "quit" ends the run.

At exit it prints a JSON report: fall time, command rate and gaps, CRC rejects and
what kind of commands arrived (position / damping / passive) before and after each
event.

Usage (deployment environment):
  .venv-deploy/bin/python tools/unitree_dds_sim.py --duration 30 --events "1:Y 3.5:X 4:band_off"
      [--natnet-to 127.0.0.1:1511 --natnet-body-id 1]
"""

import argparse
import collections
import json
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = WORKSPACE / "third_party/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
NUM_MOTORS = 29
BUTTONS = ("R1", "L1", "start", "select", "R2", "L2", "F1", "F2",
           "A", "B", "X", "Y", "up", "right", "down", "left")
BUTTON_BIT = {name.lower(): i for i, name in enumerate(BUTTONS)}
PRESS_SECONDS = 0.2
# Default joint pose of the SuperMimic / mjlab G1 configuration, in motor order.
DEFAULT_Q = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0]
                     + [0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])


def check_action(action: str) -> str:
    action = action.strip().lower()
    if action not in ("band_off", "band_on", "freeze_state", "mocap_off", "mocap_on", "mocap_over", "mocap_unfit", "move", "quit"):
        unknown = [b for b in action.split("+") if b not in BUTTON_BIT]
        if unknown:
            raise ValueError(f"unknown remote button(s) {unknown} in {action!r}")
    return action


def parse_events(text: str) -> list[tuple[float, str]]:
    events = []
    for item in text.split():
        stamp, action = item.split(":", 1)
        events.append((float(stamp), check_action(action)))
    return sorted(events)


def read_stdin_actions(actions: "queue.Queue[str]"):
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            actions.put(check_action(line))
        except ValueError as error:
            print(f"ignored: {error}", flush=True)


def classify(kp: np.ndarray, kd: np.ndarray, enabled: np.ndarray) -> str:
    if not enabled.any():
        return "disabled"
    if np.any(kp[enabled] > 0):
        return "position"
    if np.any(kd[enabled] > 0):
        return "damping"
    return "passive"


def sleep_until(deadline: float, slice_s: float = 0.002):
    # Short slices: macOS lets a timer fire late by a fraction of its duration.
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(slice_s, remaining))


class MotionSwitcherService:
    """Minimal motion_switcher RPC server: one sport mode that ReleaseMode clears."""

    def __init__(self, active_mode: str):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_api import (
            MOTION_SWITCHER_API_ID_CHECK_MODE,
            MOTION_SWITCHER_API_ID_GET_SILENT,
            MOTION_SWITCHER_API_ID_RELEASE_MODE,
            MOTION_SWITCHER_API_ID_SELECT_MODE,
            MOTION_SWITCHER_API_ID_SET_SILENT,
            MOTION_SWITCHER_API_VERSION,
            MOTION_SWITCHER_SERVICE_NAME,
        )
        from unitree_sdk2py.rpc.server import Server

        service = self

        class _Server(Server):
            def Init(self):
                self._SetApiVersion(MOTION_SWITCHER_API_VERSION)
                self._RegistHandler(MOTION_SWITCHER_API_ID_CHECK_MODE, service.check_mode, False)
                self._RegistHandler(MOTION_SWITCHER_API_ID_SELECT_MODE, service.select_mode, False)
                self._RegistHandler(MOTION_SWITCHER_API_ID_RELEASE_MODE, service.release_mode, False)
                self._RegistHandler(MOTION_SWITCHER_API_ID_SET_SILENT, lambda p: (0, ""), False)
                self._RegistHandler(
                    MOTION_SWITCHER_API_ID_GET_SILENT, lambda p: (0, json.dumps({"silent": False})), False
                )

        self.mode = active_mode
        self.calls: list[str] = []
        self.server = _Server(MOTION_SWITCHER_SERVICE_NAME)
        self.server.Init()
        self.server.Start(False)

    def check_mode(self, parameter):
        self.calls.append("check")
        return 0, json.dumps({"form": "0", "name": self.mode})

    def select_mode(self, parameter):
        self.calls.append("select")
        self.mode = json.loads(parameter or "{}").get("name", "")
        return 0, ""

    def release_mode(self, parameter):
        self.calls.append("release")
        self.mode = ""
        return 0, ""


class MotiveStandIn:
    """The pelvis as a Motive rigid body: NatNet 4.1 frames over UDP at ``rate``, each
    position with Gaussian noise, sent ``latency`` after its capture (whole physics steps),
    a fraction ``drop`` of the frames not sent at all (their frame numbers are skipped),
    and the server's description every two seconds.

    ``--natnet-paths``: an .npz with ``body_id`` (a Streaming ID), ``period`` (s), ``position``
    [K, N, 3] and ``tracked`` [K, N]: K paths of one other rigid body in the world, sampled every
    ``period``. ``move`` starts the next one; before it the body rests at the path's first point,
    after it at its last. Its frames get the same noise."""

    CLOCK_HZ = 10_000_000  # Motive's high-resolution clock, as its description states it

    def __init__(self, args):
        from mimic2real.mocap import natnet

        self.natnet = natnet
        host, _, port = args.natnet_to.rpartition(":")
        self.address = (host or "127.0.0.1", int(port or natnet.DATA_PORT))
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.period = 1.0 / args.natnet_rate
        self.body_id, self.offset = args.natnet_body_id, np.asarray(args.natnet_body_offset, float)
        self.noise, self.latency, self.drop = args.natnet_noise, args.natnet_latency, args.natnet_drop
        self.rng = np.random.default_rng(args.natnet_seed)
        self.tracked = True
        self.over = False  # fitted upside down
        self.unfit = False  # untracked although its markers are in view
        self.markers = None
        if args.natnet_markers is not None:
            from mimic2real.mocap.markers import MarkerModel

            self.markers = MarkerModel.load(args.natnet_markers).points
        self.paths = None
        if args.natnet_paths is not None:
            with np.load(args.natnet_paths, allow_pickle=False) as source:
                self.paths = {k: source[k] for k in ("body_id", "period", "position", "tracked")}
        self.path, self.path_start = 0, None  # the path shown, and when it started (s)
        self.path_starts = []  # (path, simulated s, time.monotonic) of every start
        self.next_capture = 0.0
        self.next_info = 0.0
        self.number = 0
        self.pending = collections.deque()  # (due, packet)
        self.stats = {"captured": 0, "sent": 0, "dropped": 0, "untracked": 0}

    def move(self, t):
        """Start the next path."""
        if self.paths is None or len(self.path_starts) == len(self.paths["position"]):
            print("no path left to move along", flush=True)
            return
        self.path, self.path_start = len(self.path_starts), t
        self.path_starts.append((self.path, round(t, 4), time.monotonic()))

    def other_body(self, t):
        """The other rigid body at ``t``."""
        positions, tracked = self.paths["position"][self.path], self.paths["tracked"][self.path]
        at = 0.0 if self.path_start is None else (t - self.path_start) / float(self.paths["period"])
        at = min(max(at, 0.0), len(positions) - 1.0)
        k = min(int(at), len(positions) - 2)
        position = positions[k] + (at - k) * (positions[k + 1] - positions[k])
        return self.natnet.Body(int(self.paths["body_id"]), position + self.rng.normal(0.0, self.noise, 3),
                                np.array([1.0, 0.0, 0.0, 0.0]), tracked=bool(tracked[k]), error=0.0003)

    def step(self, t, position, quaternion):
        """Capture when due, then send what is due; ``position``, ``quaternion`` (wxyz): the
        pelvis in the world at ``t``."""
        if t >= self.next_info:
            self.socket.sendto(self.natnet.server_info_packet(self.CLOCK_HZ), self.address)
            self.next_info = t + 2.0
        if t >= self.next_capture:
            self.next_capture += self.period
            self.number += 1
            self.stats["captured"] += 1
            w, x, y, z = quaternion
            rotation = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ])
            body_position = position + rotation @ self.offset + self.rng.normal(0.0, self.noise, 3)
            if self.drop and self.rng.random() < self.drop:
                self.stats["dropped"] += 1
            else:
                tracked = self.tracked and not self.unfit
                self.stats["untracked"] += not tracked
                body = self.natnet.Body(self.body_id, body_position, np.array([-x, w, z, -y] if self.over else quaternion, float),
                                        tracked=tracked, error=0.0003)
                markers = () if self.markers is None or not self.tracked else (
                    body_position + self.markers @ rotation.T + self.rng.normal(0.0, 0.0003, self.markers.shape))
                exposure = int(round(t * self.CLOCK_HZ))
                transmit = int(round((t + self.latency) * self.CLOCK_HZ))
                bodies = [body] if self.paths is None else [body, self.other_body(t)]
                packet = self.natnet.frame_packet(self.number, bodies, markers, exposure=exposure, transmit=transmit)
                self.pending.append((t + self.latency, packet))
        while self.pending and self.pending[0][0] <= t + 1e-9:
            self.socket.sendto(self.pending.popleft()[1], self.address)
            self.stats["sent"] += 1


class G1DdsSim:
    def __init__(self, args):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.args = args
        self.model = mujoco.MjModel.from_xml_path(str(args.scene))
        self.model.opt.timestep = args.physics_dt
        self.data = mujoco.MjData(self.model)
        m = self.model
        if m.nu != NUM_MOTORS:
            raise ValueError(f"expected {NUM_MOTORS} actuators, scene has {m.nu}")
        joints = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[joints]
        self.vadr = m.jnt_dofadr[joints]
        self.effort = m.actuator_ctrlrange[:, 1].copy()
        self.torso = m.body("torso_link").id
        self.pelvis = m.body("pelvis").id
        self.motive = MotiveStandIn(args) if args.natnet_to else None
        self.truth = [] if args.truth else None  # (monotonic s, pelvis qpos[0:7], world linear velocity, joints)
        self.imu_quat = m.sensor_adr[m.sensor("imu_quat").id]
        self.imu_gyro = m.sensor_adr[m.sensor("imu_gyro").id]
        self.imu_acc = m.sensor_adr[m.sensor("imu_acc").id]

        # Standing on the floor in the default pose, the rope anchored 1 m above the torso.
        self.data.qpos[2] = args.stand_height
        self.data.qpos[3:7] = (1, 0, 0, 0)
        self.data.qpos[self.qadr] = DEFAULT_Q
        mujoco.mj_forward(m, self.data)
        self.band_on = True
        self._hang_rope(self.data.xipos[self.torso])

        self.crc = CRC()
        self.lock = threading.Lock()
        self.command = None  # (q, dq, kp, kd, tau, enabled) in motor order
        self.mode_machine = args.mode_machine
        self.stats = {
            "lowcmd_received": 0, "lowcmd_crc_rejected": 0, "mode_pr_not_pr": 0,
            "mode_machine_mismatch": 0, "command_kinds": {}, "non_finite_commands": 0,
        }
        self.command_times: list[float] = []
        self.command_kinds: list[str] = []
        self.kind_log: list[tuple[float, str]] = []
        self.start_time = None

        ChannelFactoryInitialize(args.domain, args.interface)
        self.state_msg = unitree_hg_msg_dds__LowState_()
        self.state_msg.mode_machine = self.mode_machine
        self.state_pub = ChannelPublisher("rt/lowstate", LowState_)
        self.state_pub.Init()
        self.cmd_sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.cmd_sub.Init(self._on_lowcmd, 10)
        self.switcher = MotionSwitcherService(args.sport_mode) if args.sport_mode else None

    # -- DDS callbacks -------------------------------------------------------
    def _on_lowcmd(self, msg):
        now = time.monotonic()
        if self.crc.Crc(msg) != msg.crc:
            self.stats["lowcmd_crc_rejected"] += 1
            return
        motors = msg.motor_cmd[:NUM_MOTORS]
        q = np.array([c.q for c in motors])
        dq = np.array([c.dq for c in motors])
        kp = np.array([c.kp for c in motors])
        kd = np.array([c.kd for c in motors])
        tau = np.array([c.tau for c in motors])
        enabled = np.array([c.mode == 1 for c in motors])
        if not all(np.isfinite(x).all() for x in (q, dq, kp, kd, tau)):
            self.stats["non_finite_commands"] += 1
            return
        kind = classify(kp, kd, enabled)
        with self.lock:
            self.stats["lowcmd_received"] += 1
            self.stats["command_kinds"][kind] = self.stats["command_kinds"].get(kind, 0) + 1
            if msg.mode_pr != 0:
                self.stats["mode_pr_not_pr"] += 1
            if msg.mode_machine != self.mode_machine:
                self.stats["mode_machine_mismatch"] += 1
            self.command = (q, dq, kp, kd, tau, enabled)
            if self.start_time is not None:
                t = now - self.start_time
                self.command_times.append(t)
                self.command_kinds.append(kind)
                if not self.kind_log or self.kind_log[-1][1] != kind:
                    self.kind_log.append((round(t, 3), kind))

    # -- simulation -----------------------------------------------------------
    def _motor_torque(self) -> np.ndarray:
        with self.lock:
            command = self.command
        if command is None:
            return np.zeros(NUM_MOTORS)
        q_des, dq_des, kp, kd, tau, enabled = command
        q = self.data.qpos[self.qadr]
        dq = self.data.qvel[self.vadr]
        torque = tau + kp * (q_des - q) + kd * (dq_des - dq)
        return np.where(enabled, np.clip(torque, -self.effort, self.effort), 0.0)

    def _hang_rope(self, torso_pos):
        self.band_anchor = torso_pos + np.array([0.0, 0.0, 1.0])
        self.band_length = 1.0 + self.args.band_slack
        self._band_last_pos = torso_pos.copy()

    def _band_force(self):
        """Gantry rope on the torso: pulls toward the anchor only while stretched."""
        self.data.xfrc_applied[self.torso] = 0
        if self.band_on:
            pos = self.data.xipos[self.torso].copy()
            vel = (pos - self._band_last_pos) / self.model.opt.timestep
            self._band_last_pos = pos
            offset = self.band_anchor - pos
            distance = float(np.linalg.norm(offset))
            stretch = distance - self.band_length
            if stretch > 0:
                direction = offset / distance
                tension = self.args.band_stiffness * stretch - self.args.band_damping * float(vel @ direction)
                self.data.xfrc_applied[self.torso, :3] = max(tension, 0.0) * direction

    def _publish_state(self, tick_ms: int, buttons: int):
        d, msg = self.data, self.state_msg
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        torque = d.actuator_force
        for i in range(NUM_MOTORS):
            s = msg.motor_state[i]
            s.mode = 1
            s.q, s.dq, s.tau_est = float(q[i]), float(dq[i]), float(torque[i])
        quat = d.sensordata[self.imu_quat:self.imu_quat + 4]
        msg.imu_state.quaternion = [float(x) for x in quat]
        msg.imu_state.gyroscope = [float(x) for x in d.sensordata[self.imu_gyro:self.imu_gyro + 3]]
        msg.imu_state.accelerometer = [float(x) for x in d.sensordata[self.imu_acc:self.imu_acc + 3]]
        w, x, y, z = quat
        msg.imu_state.rpy = [
            float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))),
            float(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))),
            float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))),
        ]
        remote = bytearray(40)
        remote[2:4] = struct.pack("<H", buttons)
        msg.wireless_remote = list(remote)
        msg.tick = tick_ms & 0xFFFFFFFF
        msg.crc = self.crc.Crc(msg)
        self.state_pub.Write(msg)

    def run(self) -> dict:
        args, m, d = self.args, self.model, self.data
        events = parse_events(args.events)
        pending = list(events)
        typed: "queue.Queue[str]" = queue.Queue()
        if args.stdin_events:
            threading.Thread(target=read_stdin_actions, args=(typed,), daemon=True).start()
        presses: list[tuple[float, int]] = []  # (release time, button mask)
        frozen_until = -1.0
        fell_at = None
        heights, tilts = [], []
        event_log = []
        dt = m.opt.timestep
        steps = int(round(args.duration / dt))
        self.start_time = time.monotonic()
        deadline = self.start_time
        late_steps = 0
        late_at = []
        for step in range(steps):
            t = step * dt
            while not typed.empty():
                pending.insert(0, (t, typed.get_nowait()))
            while pending and pending[0][0] <= t:
                stamp, action = pending.pop(0)
                event_log.append({"t": round(stamp, 3), "action": action})
                if action == "quit":
                    break
                if action == "band_off":
                    self.band_on = False
                elif action == "band_on":
                    self._hang_rope(d.xipos[self.torso].copy())
                    self.band_on = True
                elif action == "freeze_state":
                    frozen_until = t + args.freeze_seconds
                elif action in ("mocap_off", "mocap_on", "mocap_over", "mocap_unfit"):
                    if self.motive is not None:
                        self.motive.tracked = action != "mocap_off"
                        self.motive.over = action == "mocap_over"
                        self.motive.unfit = action == "mocap_unfit"
                elif action == "move":
                    if self.motive is not None:
                        self.motive.move(t)
                else:
                    mask = sum(1 << BUTTON_BIT[b] for b in action.split("+"))
                    presses.append((t + PRESS_SECONDS, mask))
            if event_log and event_log[-1]["action"] == "quit":
                break
            presses = [p for p in presses if p[0] > t]
            buttons = 0
            for _, mask in presses:
                buttons |= mask

            d.ctrl[:] = self._motor_torque()
            self._band_force()
            mujoco.mj_step(m, d)
            if self.truth is not None:
                self.truth.append((time.monotonic(), *d.qpos[:7], *d.qvel[:3], *d.qpos[self.qadr]))

            if t >= frozen_until:
                self._publish_state(int(round(t * 1000)), buttons)
            if self.motive is not None:
                self.motive.step(t + dt, d.xpos[self.pelvis].copy(), d.xquat[self.pelvis].copy())

            if step % int(round(0.02 / dt)) == 0:
                height = float(d.qpos[2])
                w, x, y, z = d.qpos[3:7]
                tilt = float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
                heights.append(height)
                tilts.append(tilt)
                if fell_at is None and not self.band_on and (height < args.fall_height or tilt > args.fall_tilt):
                    fell_at = round(t, 3)
                    if args.stop_on_fall:
                        break

            deadline += dt
            delay = deadline - time.monotonic()
            if delay > 0:
                sleep_until(deadline)
            elif delay < -0.02:
                late_steps += 1
                late_at.append((round(time.monotonic() - self.start_time, 2), round(-delay * 1000, 1)))
                deadline = time.monotonic()

        if self.truth is not None:
            truth = np.array(self.truth)
            np.savez(args.truth, monotonic_s=truth[:, 0], pelvis_pos=truth[:, 1:4], pelvis_quat_wxyz=truth[:, 4:8],
                     pelvis_lin_vel_world=truth[:, 8:11], joint_pos=truth[:, 11:])
        report = self._report(events, event_log, fell_at, heights, tilts, late_steps)
        # (wall time s, lateness ms) of steps > 20 ms late; same clock as the command gaps
        report["sim_late_steps_at"] = late_at[:50]
        return report

    def _report(self, events, event_log, fell_at, heights, tilts, late_steps) -> dict:
        with self.lock:
            times = np.array(self.command_times)
            kinds = list(self.command_kinds)
            stats = dict(self.stats)
            kind_log = list(self.kind_log)
        gaps = np.diff(times) if len(times) > 1 else np.array([0.0])
        gap_by_kind = {}
        for gap, kind, stamp in zip(gaps, kinds[:-1], times[:-1], strict=True):
            if gap > gap_by_kind.get(kind, (0.0, 0.0))[0]:
                gap_by_kind[kind] = (float(gap), float(stamp))
        # Commands are timestamped in this process: a gap that coincides with one of its own
        # late steps (sim_late_steps_at, same clock) may be the simulator's stall, not the sender's.
        largest_gaps = [{"at_s": round(float(times[i]), 2), "gap_ms": round(float(gaps[i]) * 1000, 1),
                         "kind": kinds[i]}
                        for i in np.argsort(gaps)[::-1][:5]] if len(times) > 1 else []
        band_off = next((e["t"] for e in event_log if e["action"] == "band_off"), None)
        after = np.array(heights)[int(band_off / 0.02):] if band_off is not None else np.array([])
        return {
            "scene": str(self.args.scene),
            "duration_s": round(len(heights) * 0.02, 2),
            "events": event_log,
            "fell_at_s": fell_at,
            "standing_after_band_off_s": None if band_off is None else round(
                ((fell_at if fell_at is not None else len(heights) * 0.02) - band_off), 2),
            "pelvis_height_min_after_band_off": round(float(after.min()), 3) if after.size else None,
            "tilt_max_deg": round(float(np.degrees(max(tilts))), 1) if tilts else None,
            "lowcmd": {
                **stats,
                "rate_hz": round(len(times) / max(times[-1] - times[0], 1e-9), 1) if len(times) > 1 else 0.0,
                "max_gap_ms": round(float(gaps.max()) * 1000, 1),
                "max_gap_ms_after_kind": {k: {"gap_ms": round(g * 1000, 1), "at_s": round(t, 2)}
                                          for k, (g, t) in gap_by_kind.items()},
                "largest_gaps": largest_gaps,
                "kind_changes": kind_log,
            },
            "motion_switcher_calls": self.switcher.calls if self.switcher else None,
            "natnet": None if self.motive is None else {
                "to": f"{self.motive.address[0]}:{self.motive.address[1]}", **self.motive.stats,
                "path_starts": [{"path": k, "t": t, "monotonic_s": m} for k, t, m in self.motive.path_starts]},
            "sim_late_steps": late_steps,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--interface", default="lo0")
    parser.add_argument("--domain", type=int, default=0, help="the controllers use domain 0")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--events", default="")
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--stand-height", type=float, default=0.757, help="pelvis height with feet on the floor")
    parser.add_argument("--band-stiffness", type=float, default=5000.0, help="rope stiffness [N/m]")
    parser.add_argument("--band-slack", type=float, default=0.02, help="rope slack while standing [m]")
    parser.add_argument("--band-damping", type=float, default=500.0)
    parser.add_argument("--freeze-seconds", type=float, default=0.5)
    parser.add_argument("--mode-machine", type=int, default=5)
    parser.add_argument("--sport-mode", default="ai", help="active mode reported by motion_switcher; empty disables it")
    parser.add_argument("--fall-height", type=float, default=0.45)
    parser.add_argument("--fall-tilt", type=float, default=1.0, help="rad")
    parser.add_argument("--stop-on-fall", action="store_true")
    parser.add_argument("--stdin-events", action="store_true", help="also read actions from standard input")
    parser.add_argument("--report", type=Path, help="also write the JSON report here")
    parser.add_argument("--truth", type=Path, help="write the pelvis pose and velocity of every physics step here "
                        "(.npz, with time.monotonic(), the clock of the tick record)")
    motive = parser.add_argument_group("a stand-in for OptiTrack Motive (the pelvis as a rigid body)")
    motive.add_argument("--natnet-to", help="HOST:PORT to send NatNet frames to (e.g. 127.0.0.1:1511); off if unset")
    motive.add_argument("--natnet-rate", type=float, default=100.0, help="frames per second")
    motive.add_argument("--natnet-body-id", type=int, default=1, help="the rigid body's Streaming ID")
    motive.add_argument("--natnet-body-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"), help="the rigid body's origin in the pelvis frame, m")
    motive.add_argument("--natnet-noise", type=float, default=0.001, help="position noise per axis, m")
    motive.add_argument("--natnet-latency", type=float, default=0.0067, help="capture to sending, s")
    motive.add_argument("--natnet-drop", type=float, default=0.0, help="fraction of frames not sent")
    motive.add_argument("--natnet-seed", type=int, default=0)
    motive.add_argument("--natnet-markers", type=Path, help="where its single markers sit (tools/mocap_marker_model.py): "
                        "they are sent too, also after mocap_unfit")
    motive.add_argument("--natnet-paths", type=Path, help="another rigid body's paths (.npz, see MotiveStandIn); the "
                        "action move starts the next one")
    args = parser.parse_args()

    sim = G1DdsSim(args)
    print(f"G1 DDS sim on {args.interface} domain {args.domain}: {args.duration:.0f} s, "
          f"events: {args.events or 'none'}", flush=True)
    report = sim.run()
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.report:
        args.report.write_text(text + "\n")


if __name__ == "__main__":
    main()
