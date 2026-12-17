"""Watch a G1's low-level state without commanding it: the first check on a real robot.

Subscribes to rt/lowstate and never publishes rt/lowcmd, so it is safe whatever the
robot is doing, standing in its own sport mode included. The only outgoing message is
the motion switcher's CheckMode query (read-only; --no-check-mode skips it).

Every second it prints the message rate, the longest gap, CRC rejects, mode_machine,
IMU roll/pitch/yaw, the hottest motor, joints at or past their limits, motor error
flags and the remote buttons held, so each remote button can be tried by hand.
At the end it prints a JSON summary. The gaps measure this Mac's receive path; run it
with nothing else on the Mac to see the timing the controller would get.

Usage:
  .venv-deploy/bin/python tools/watch_robot_state.py --interface en7 [--seconds 60]
  (against the DDS simulator: --interface lo0)
Exits 1 if no valid LowState arrives.
"""

import argparse
import json
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
ROBOT_XML = WORKSPACE / "third_party/RoboJuDo-Plus/assets/robots/g1/g1_29dof_rev_1_0.xml"
NUM_MOTORS = 29
JOINT_NAMES = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
] + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                  "wrist_roll", "wrist_pitch", "wrist_yaw")
]
# Bits of the 16-bit key field at wireless_remote[2:4], as Unitree's remote reports them.
BUTTONS = ["R1", "L1", "Start", "Select", "R2", "L2", "F1", "F2",
           "A", "B", "X", "Y", "Up", "Right", "Down", "Left"]


def joint_limits():
    """Joint ranges from the deployment model, in motor order."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    return np.array([model.jnt_range[model.joint(name).id] for name in JOINT_NAMES])


def held_buttons(remote) -> list[str]:
    keys = struct.unpack("<H", bytes(remote[2:4]))[0]
    return [name for bit, name in enumerate(BUTTONS) if keys >> bit & 1]


class StateWatcher:
    def __init__(self):
        from unitree_sdk2py.utils.crc import CRC

        self.crc = CRC()
        self.lock = threading.Lock()
        self.latest = None
        self.times: list[float] = []
        self.crc_rejected = 0
        self.mode_machines: set[int] = set()
        self.buttons_seen: set[str] = set()
        self.buttons_recent: set[str] = set()
        self.ticks: list[int] = []

    def on_state(self, msg):
        now = time.perf_counter()
        if self.crc.Crc(msg) != msg.crc:
            with self.lock:
                self.crc_rejected += 1
            return
        buttons = held_buttons(msg.wireless_remote)
        with self.lock:
            self.times.append(now)
            self.ticks.append(int(msg.tick))
            self.mode_machines.add(int(msg.mode_machine))
            self.buttons_seen.update(buttons)
            self.buttons_recent.update(buttons)
            self.latest = msg


def check_mode() -> str | None:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
    )

    client = MotionSwitcherClient()
    client.SetTimeout(3.0)
    client.Init()
    code, result = client.CheckMode()
    if code != 0 or not isinstance(result, dict):
        return f"unavailable (code {code})"
    return result.get("name") or ""


def tick_steps(ticks) -> dict | None:
    """The usual increment of LowState.tick between messages and how often it differs."""
    if len(ticks) < 2:
        return None
    steps = np.diff(np.asarray(ticks, dtype=np.int64))
    values, counts = np.unique(steps, return_counts=True)
    usual = int(values[np.argmax(counts)])
    return {"usual": usual, "other": int((steps != usual).sum())}


def motor_snapshot(msg, limits):
    motors = msg.motor_state[:NUM_MOTORS]
    q = np.array([m.q for m in motors], dtype=np.float64)
    temperature = np.array([max(m.temperature) for m in motors])
    errors = {JOINT_NAMES[i]: int(m.motorstate) for i, m in enumerate(motors) if m.motorstate}
    margin = 0.02
    at_limit = {
        JOINT_NAMES[i]: round(float(q[i]), 3)
        for i in range(NUM_MOTORS)
        if q[i] < limits[i, 0] + margin or q[i] > limits[i, 1] - margin
    }
    return q, temperature, errors, at_limit


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--interface", required=True, help="robot-facing network interface, e.g. en7")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--no-check-mode", action="store_true", help="skip the motion switcher query")
    args = parser.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    limits = joint_limits()
    ChannelFactoryInitialize(args.domain, args.interface)
    watcher = StateWatcher()
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    subscriber.Init(watcher.on_state, 10)

    deadline = time.perf_counter() + 5.0
    while watcher.latest is None and time.perf_counter() < deadline:
        time.sleep(0.05)
    if watcher.latest is None:
        sys.exit(f"no valid rt/lowstate on {args.interface} within 5 s "
                 f"(CRC rejects: {watcher.crc_rejected}); check the cable, the 192.168.123.x address "
                 "and that the robot is powered on")

    sport_mode = None if args.no_check_mode else check_mode()
    print(f"motion switcher mode: {sport_mode!r} ('' means released)" if sport_mode is not None
          else "motion switcher not queried", flush=True)

    with watcher.lock:
        start = time.perf_counter()
        last_count = len(watcher.times)
        watcher.buttons_recent.clear()
    while time.perf_counter() - start < args.seconds:
        time.sleep(1.0)
        with watcher.lock:
            msg = watcher.latest
            times = watcher.times[last_count:]
            last_count = len(watcher.times)
            crc_rejected = watcher.crc_rejected
            buttons = [b for b in BUTTONS if b in watcher.buttons_recent]
            watcher.buttons_recent.clear()
        gaps = np.diff(times) * 1000 if len(times) > 1 else np.array([0.0])
        q, temperature, errors, at_limit = motor_snapshot(msg, limits)
        rpy = np.degrees(np.array(msg.imu_state.rpy))
        hottest = int(np.argmax(temperature))
        line = (
            f"{time.perf_counter() - start:5.1f}s  {len(times):4d} Hz  gap max {gaps.max():5.1f} ms  "
            f"crc rejects {crc_rejected}  mode_machine {msg.mode_machine}  "
            f"rpy {rpy[0]:+6.1f} {rpy[1]:+6.1f} {rpy[2]:+7.1f} deg  "
            f"hottest {JOINT_NAMES[hottest]} {temperature[hottest]} C"
        )
        if buttons:
            line += f"  buttons {' '.join(buttons)}"
        if at_limit:
            line += f"  at limit {at_limit}"
        if errors:
            line += f"  motor errors {errors}"
        print(line, flush=True)

    with watcher.lock:
        times = np.array(watcher.times)
        ticks = np.array(watcher.ticks)
        msg = watcher.latest
    window = times[times >= start]
    gaps = np.diff(window) * 1000
    q, temperature, errors, at_limit = motor_snapshot(msg, limits)
    summary = {
        "interface": args.interface,
        "seconds": round(float(window[-1] - window[0]), 1) if len(window) > 1 else 0.0,
        "messages": len(window),
        "rate_hz": round(len(window) / max(float(window[-1] - window[0]), 1e-9), 1) if len(window) > 1 else 0.0,
        "gap_ms": {
            "median": round(float(np.median(gaps)), 2),
            "p99": round(float(np.percentile(gaps, 99)), 2),
            "max": round(float(gaps.max()), 1),
            "over_20": int((gaps > 20).sum()),
            "over_50": int((gaps > 50).sum()),
        } if len(gaps) else None,
        "tick_step": tick_steps(ticks),
        "crc_rejected": watcher.crc_rejected,
        "mode_machine": sorted(watcher.mode_machines),
        "motion_switcher_mode": sport_mode,
        "imu_rpy_deg": [round(float(x), 2) for x in np.degrees(np.array(msg.imu_state.rpy))],
        "motor_temperature_max_c": {JOINT_NAMES[i]: int(temperature[i]) for i in np.argsort(temperature)[-3:][::-1]},
        "motor_errors": errors,
        "joints_at_limit": at_limit,
        "buttons_seen": [b for b in BUTTONS if b in watcher.buttons_seen],
        "joint_pos": {name: round(float(v), 3) for name, v in zip(JOINT_NAMES, q)},
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
