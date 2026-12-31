"""Check the safety behaviour of mimic2real's UnitreeSdkEnv against the DDS simulator.

Starts tools/unitree_dds_sim.py on the loopback interface, builds UnitreeSdkEnv from a
hardware config, and watches rt/lowcmd independently to verify what actually goes
out on the wire:
  * the motion-control service is released before commands are sent;
  * command_passive / command_damping / arm_position_control produce the expected
    motor commands, with a valid CRC and the robot's mode_machine;
  * stepping produces position commands; when stepping stops, the command watchdog
    switches to damping within command_timeout;
  * a non-finite PD target raises and switches to damping;
  * when LowState stops (the simulator freezes it), update() raises and damping is sent.

Usage: .venv-deploy/bin/python tools/check_unitree_env_safety.py [-c g1_supermimic_motion_real]
Exits non-zero if any check fails.
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from mimic2real.deploy.joint_limits import APPROACH  # noqa: E402

FREEZE_AT = 8.0
NUM_MOTORS = 29


class CommandMonitor:
    """Independent rt/lowcmd subscriber that records every command."""

    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        self.crc = CRC()
        self.lock = threading.Lock()
        self.records = []
        self.sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.sub.Init(self._on_cmd, 50)

    def _on_cmd(self, msg):
        motors = msg.motor_cmd[:NUM_MOTORS]
        kp = np.array([m.kp for m in motors])
        kd = np.array([m.kd for m in motors])
        record = {
            "t": time.monotonic(),
            "q": np.array([m.q for m in motors]),
            "kp": kp,
            "kd": kd,
            "crc_ok": self.crc.Crc(msg) == msg.crc,
            "mode_machine": msg.mode_machine,
            "kind": "position" if (kp > 0).any() else "damping" if (kd > 0).any() else "passive",
        }
        with self.lock:
            self.records.append(record)

    def first(self, kind: str, after: float, timeout: float = 1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                for record in self.records:
                    if record["t"] >= after and record["kind"] == kind:
                        return record
            time.sleep(0.005)
        return None

    def since(self, after: float):
        with self.lock:
            return [r for r in self.records if r["t"] >= after]


class Checks:
    def __init__(self):
        self.rows = []

    def check(self, name: str, ok: bool, detail: str = ""):
        self.rows.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", default="g1_supermimic_motion_real")
    parser.add_argument("--interface", default="lo0")
    args = parser.parse_args()

    sim = subprocess.Popen(
        [sys.executable, "-u", str(WORKSPACE / "tools/unitree_dds_sim.py"), "--interface", args.interface,
         "--duration", str(FREEZE_AT + 3), "--events", f"{FREEZE_AT}:freeze_state", "--freeze-seconds", "1.0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    checks = Checks()
    try:
        run_checks(args, checks)
    finally:
        output, _ = sim.communicate(timeout=30)
    report = json.loads(output[output.index("{"):])
    checks.check("simulator accepted every command CRC", report["lowcmd"]["lowcmd_crc_rejected"] == 0,
                 f"{report['lowcmd']['lowcmd_received']} received")
    checks.check("commands echo the robot mode_machine", report["lowcmd"]["mode_machine_mismatch"] == 0)
    checks.check("motion switcher released before commands", "release" in (report["motion_switcher_calls"] or []),
                 str(report["motion_switcher_calls"]))
    failed = [name for name, ok, _ in checks.rows if not ok]
    print(f"\n{len(checks.rows) - len(failed)}/{len(checks.rows)} checks passed", flush=True)
    sys.exit(1 if failed else 0)


def run_checks(args, checks: Checks):
    from robojudo.config.config_manager import ConfigManager
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401  (registers the configs)
    from mimic2real.deploy.unitree_env import UnitreeSdkEnv

    cfg = ConfigManager(config_name=args.config).get_cfg()
    cfg.env.unitree.net_if = args.interface
    unitree_cfg = cfg.env.unitree
    ChannelFactoryInitialize(0, args.interface)
    monitor = CommandMonitor()
    time.sleep(0.5)

    env = UnitreeSdkEnv(cfg_env=cfg.env)
    checks.check("connects and reads LowState", env.low_state is not None and env.low_state.tick > 0,
                 f"tick {env.low_state.tick}")
    first = monitor.since(0.0)
    checks.check("first commands are passive (not position)", bool(first) and first[0]["kind"] == "passive",
                 first[0]["kind"] if first else "no command")

    stamp = time.monotonic()
    env.command_passive()
    record = monitor.first("passive", stamp)
    checks.check("command_passive -> kp = kd = 0", record is not None)

    stamp = time.monotonic()
    env.command_damping(5.0)
    record = monitor.first("damping", stamp)
    checks.check("command_damping(5) -> kp = 0, kd = 5", record is not None and np.allclose(record["kd"], 5.0)
                 and not record["kp"].any())

    env.update()
    measured = np.array([m.q for m in env.low_state.motor_state[:NUM_MOTORS]])
    stamp = time.monotonic()
    env.arm_position_control()
    record = monitor.first("position", stamp)
    checks.check("arm_position_control holds the measured pose with the configured gains",
                 record is not None and np.abs(record["q"] - measured).max() < 0.05
                 and np.allclose(record["kp"], env.stiffness),
                 f"max |q - measured| {np.abs(record['q'] - measured).max():.4f} rad" if record else "no command")
    checks.check("commands carry a valid CRC and mode_machine",
                 all(r["crc_ok"] and r["mode_machine"] == env.low_state.mode_machine for r in monitor.since(0.0)))

    target = np.asarray(cfg.env.dof.default_pos, dtype=np.float64)
    out_of_range = target.copy()
    out_of_range[3] = 10.0  # left knee far beyond its limit
    stamp = time.monotonic()
    for _ in range(25):
        env.update()
        env.step(out_of_range)
        time.sleep(0.02)
    last_step = time.monotonic()
    sent = [r for r in monitor.since(stamp) if r["kind"] == "position"]
    checks.check("step() sends position targets clipped to joint limits",
                 bool(sent) and sent[-1]["q"][3] <= env.position_limits[3, 1] + 1e-6,
                 f"knee target sent {sent[-1]['q'][3]:.3f} rad, limit {env.position_limits[3, 1]:.3f}" if sent else "")
    rate = len(sent) / max(last_step - stamp, 1e-6)
    asked = env.stiffness[3] * (sent[0]["q"][3] - measured[3]) if sent else np.nan  # the first, from standing still
    checks.check("step() sends a target that asks for the joint's effort and no more",
                 abs(asked - env.torque_limits[3]) <= 5.0,
                 f"knee {asked:.1f} N m, effort {env.torque_limits[3]:.0f}")
    env._cap_torque = False  # so that the target reaches the rule for the limits
    env._joint_targets = "approach"  # --joint-targets approach: beyond the limit by the room left, never past it
    env.step(out_of_range)
    last_step = time.monotonic()
    time.sleep(0.02)
    approached = [r for r in monitor.since(last_step - 0.01) if r["kind"] == "position"]
    limit, room = env.position_limits[3, 1], env.position_limits[3, 1] - env.dof_pos[3]
    checks.check("with --joint-targets approach the target goes beyond the limit by the room left",
                 bool(approached) and limit < approached[-1]["q"][3] <= limit + APPROACH * room + 1e-3,
                 f"knee target sent {approached[-1]['q'][3]:.3f} rad, room {room:.3f}" if approached else "")
    env._joint_targets = "clamp"
    env._cap_torque = True
    checks.check("position commands at >= 50 Hz while stepping", rate >= 50, f"{rate:.0f} Hz")

    record = monitor.first("damping", last_step, timeout=1.0)
    latency = (record["t"] - last_step) if record else float("inf")
    checks.check("command watchdog: damping within command_timeout + one writer period",
                 latency <= unitree_cfg.command_timeout + 2 * unitree_cfg.control_dt,
                 f"{latency * 1000:.0f} ms after the last step (timeout {unitree_cfg.command_timeout * 1000:.0f} ms)")
    if record is not None:
        checks.check("watchdog damping uses shutdown_damping", np.allclose(record["kd"], unitree_cfg.shutdown_damping))

    env.step(target)
    stamp = time.monotonic()
    bad = target.copy()
    bad[0] = np.nan
    try:
        env.step(bad)
        raised = False
    except FloatingPointError:
        raised = True
    record = monitor.first("damping", stamp, timeout=0.2)
    checks.check("non-finite target raises and sends damping", raised and record is not None)

    # Keep stepping until the simulator freezes LowState; update() must notice.
    while env.low_state.tick < (FREEZE_AT - 1.0) * 1000:
        time.sleep(0.02)
    stamp = None
    error = None
    deadline = time.monotonic() + 20.0  # a busy computer simulates slower than real time
    while time.monotonic() < deadline:
        try:
            env.update()
            env.step(target)
            last_ok = time.monotonic()
        except RuntimeError as exc:
            stamp = time.monotonic()
            error = str(exc)
            break
        time.sleep(0.02)
    checks.check("stale LowState makes update() raise", stamp is not None, error or "no error raised")
    if stamp is not None:
        record = monitor.first("damping", last_ok, timeout=0.5)
        detect = stamp - last_ok
        checks.check("stale LowState sends damping", record is not None,
                     f"detected {detect * 1000:.0f} ms after the last good step")
    env.shutdown()
    time.sleep(0.2)


if __name__ == "__main__":
    main()
