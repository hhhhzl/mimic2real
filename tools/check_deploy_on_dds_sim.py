"""Run a real-robot deployment stack end to end against the DDS simulator.

The simulator (tools/unitree_dds_sim.py) plays the robot, the gantry and the wireless
remote. This script starts it, starts the deployment program unchanged on the loopback
interface, and acts as the operator: each button press waits until the program's log
confirms the previous step, in the order a deployment uses.

  robojudo  tools/run_robot.py -c <config> --net-if lo0  (RoboJuDo-Plus pipeline)
            ready in PASSIVE_DEFAULT -> Y (ramp to default pose) -> ramp complete -> X (policy)
            -> release the band -> --run seconds -> L1+R1+A (shutdown, the program exits)
  kyrie     supermimic_deploy deploy_real.py --interface lo0 --robot g1-29dof --motion <clip>
            --skip-start-pose-check
            DAMPING -> Start (align to the first frame) -> holding first frame -> A (policy)
            -> release the band -> --run seconds -> B (damping) -> Ctrl+C

It reports whether the robot stayed up, what the robot received, and log warnings.

With --mocap (robojudo only) the simulator also stands in for OptiTrack Motive (the pelvis
as a rigid body, 1 mm noise, 6.7 ms latency, the rigid body 10 cm above the pelvis), the
program reads it with --mocap-relayed, the markers are hidden for 0.3 s once during the
run, and the summary compares the recorded pelvis estimate with the simulator's truth.
--other-body adds another rigid body to the stream, moved along recorded paths (unitree_dds_sim.py
--natnet-paths) started --move-at seconds after the band release.

Usage: .venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo [--run 60] [-- <run_robot.py options>]
Logs go to outputs/sim_runs/<stack>-<time>/, and for robojudo the per-tick record to its ticks/.
"""

import argparse
import json
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
MOCAP_BODY = 1
MOCAP_OFFSET = np.array([0.0, 0.0, 0.1])  # the simulated rigid body's origin in the pelvis frame


@dataclass
class Stack:
    cwd: Path
    command: list[str]
    steps: list[tuple[str, float, str]]  # (log text to wait for, timeout s, operator action)
    stop: str  # operator action that ends policy control
    exit_after_stop: bool  # whether the program exits on its own after `stop`
    warnings: tuple[str, ...] = ()  # log text that counts as a failure
    ignore: tuple[str, ...] = field(default_factory=tuple)


def make_stack(args, out: Path) -> Stack:
    python = sys.executable
    if args.stack == "robojudo":
        return Stack(
            cwd=WORKSPACE,
            command=[python, "-u", "tools/run_robot.py", "-c", args.config, "--net-if", args.interface,
                     "--record-dir", str(out / "ticks")]
            + (["--motion", str(Path(args.motion).resolve()) if args.motion.endswith(".npz") else args.motion]
               if args.motion else [])
            + (["--mocap-body", str(MOCAP_BODY), "--mocap-relayed", "--mocap-port", str(args.mocap_port),
                "--mocap-mount", *map(str, -MOCAP_OFFSET)] if args.mocap else [])
            + args.program_args,
            steps=[
                ("ready in PASSIVE_DEFAULT", 180, "Y"),
                ("JOINT_DEFAULT interpolation complete", 10, "X"),
                ("-> RL_DEFAULT", 5, "band_off"),
            ],
            stop="L1+R1+A",
            exit_after_stop=True,
            warnings=("Forcing DAMPING_DEFAULT",),
            ignore=("shutdown requested",),
        )
    return Stack(
        cwd=WORKSPACE / "third_party/supermimic_deploy",
        # Every LAFAN clip starts in a T-pose; under PD the raised arms sag ~0.4 rad, beyond
        # deploy_real's 0.15 rad start check, so the check is skipped (its documented option).
        command=[python, "-u", "deploy_real.py", "--interface", args.interface, "--robot", "g1-29dof",
                 "--motion", args.motion or "walk1_subject1", "--skip-start-pose-check"],
        steps=[
            ("DAMPING. Start", 60, "start"),
            ("holding first frame", 10, "A"),
            ("policy:", 5, "band_off"),
        ],
        stop="B",
        exit_after_stop=False,
        warnings=("watchdog", "stale state", "exceeded", "failed"),
    )


def stream(process: subprocess.Popen, log_path: Path, lines: "queue.Queue[str]"):
    with open(log_path, "w") as log:
        for line in process.stdout:
            log.write(line)
            log.flush()
            lines.put(line)


def wait_for(lines: "queue.Queue[str]", text: str, timeout: float, seen: list[str]) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            line = lines.get(timeout=0.1)
        except queue.Empty:
            continue
        seen.append(line)
        if text in line:
            return True
    return False


def mocap_summary(out: Path, report: dict) -> dict:
    """The recorded pelvis estimate against the simulator's truth, on every tick that had one."""
    sys.path.insert(0, str(WORKSPACE))
    from mimic2real.deploy.tick_recorder import load_record
    from mimic2real.mocap.rotations import conjugate, rotate

    try:
        record = load_record(out / "ticks")
        truth = np.load(out / "truth.npz")
    except (OSError, ValueError, KeyError) as exc:
        return {"ok": False, "problem": f"no record or truth: {exc}"}
    ticks = record  # field name -> one row per tick
    source = ticks["odom_source"]
    policy = ticks["policy_ran"] == 1
    tracked = source == 6
    if not tracked.any():
        return {"ok": False, "problem": "no tick had a motion-capture estimate",
                "odom_source_counts": {int(k): int(n) for k, n in zip(*np.unique(source, return_counts=True))}}
    # each estimate against the truth at the moment it holds for
    t = ticks["mocap_time_mono_ns"][tracked] * 1e-9
    k = np.clip(np.searchsorted(truth["monotonic_s"], t), 0, len(truth["monotonic_s"]) - 1)
    position_error = np.linalg.norm(ticks["mocap_pos"][tracked] - truth["pelvis_pos"][k], axis=1)
    true_body_velocity = np.array([rotate(conjugate(q), v) for q, v in
                                   zip(truth["pelvis_quat_wxyz"][k], truth["pelvis_lin_vel_world"][k], strict=True)])
    velocity_error = np.linalg.norm(ticks["base_lin_vel"][tracked] - true_body_velocity, axis=1)
    speed = np.linalg.norm(true_body_velocity, axis=1)

    def stats(values, scale, digits):
        return {"median": round(float(np.median(values)) * scale, digits),
                "p95": round(float(np.percentile(values, 95)) * scale, digits)}

    summary = {
        "ticks": int(len(source)),
        "ticks_with_estimate": int(tracked.sum()),
        "ticks_held": int((source == 7).sum()),
        "policy_ticks": int(policy.sum()),
        "policy_ticks_with_estimate": int((policy & tracked).sum()),
        "position_error_mm": stats(position_error, 1e3, 2),
        "velocity_error_m_s": stats(velocity_error, 1, 4),
        "true_speed_m_s": stats(speed, 1, 3),
        "simulated_stream": report.get("natnet"),
    }
    # The simulator stamps each frame with its own clock and may send it late on a busy
    # host, which the estimate cannot see: the gates are loose on purpose.
    summary["ok"] = bool(summary["position_error_mm"]["p95"] < 10 and summary["velocity_error_m_s"]["p95"] < 0.15
                         and summary["ticks_with_estimate"] > 0.9 * summary["ticks"])
    if not summary["ok"]:
        summary["problem"] = "estimate too far from the truth or missing on too many ticks"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack", choices=("robojudo", "kyrie"), default="robojudo")
    parser.add_argument("-c", "--config", default="g1_supermimic_motion_real", help="RoboJuDo-Plus config")
    parser.add_argument("--motion", help="reference clip: a name, or for robojudo also a .npz path "
                        "(default: the config's clip; walk1_subject1 for kyrie)")
    parser.add_argument("--run", type=float, default=60.0, help="seconds of policy control after the band release")
    parser.add_argument("--interface", default="lo0")
    parser.add_argument("--mocap", action="store_true", help="also run motion capture as odometry (robojudo)")
    parser.add_argument("--mocap-port", type=int, default=1511, help="UDP port of the simulated Motive stream")
    parser.add_argument("--other-body", type=Path, metavar="PATHS.npz",
                        help="with --mocap: another rigid body in the stream and the paths it moves along")
    parser.add_argument("--move-at", type=float, nargs="+", default=[], metavar="SECONDS",
                        help="when each of its paths starts, after the band release")
    parser.add_argument("program_args", nargs="*", metavar="-- ...",
                        help="after --, options passed on to run_robot.py as they are (robojudo)")
    args = parser.parse_args()
    if args.program_args and args.stack != "robojudo":
        parser.error("options after -- apply to --stack robojudo")
    if args.mocap and args.stack != "robojudo":
        parser.error("--mocap applies to --stack robojudo")
    if (args.other_body or args.move_at) and not (args.mocap and args.other_body):
        parser.error("--move-at needs --other-body, and that needs --mocap")
    out = WORKSPACE / "outputs/sim_runs" / f"{args.stack}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    stack = make_stack(args, out)
    sim = subprocess.Popen(
        [sys.executable, "-u", str(WORKSPACE / "tools/unitree_dds_sim.py"), "--interface", args.interface,
         "--duration", str(args.run + 400), "--stdin-events", "--report", str(out / "sim_report.json")]
        + (["--natnet-to", f"127.0.0.1:{args.mocap_port}", "--natnet-body-id", str(MOCAP_BODY),
            "--natnet-body-offset", *map(str, MOCAP_OFFSET), "--truth", str(out / "truth.npz")]
           if args.mocap else [])
        + (["--natnet-paths", str(args.other_body.resolve())] if args.other_body else []),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    sim_lines: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=stream, args=(sim, out / "sim.log", sim_lines), daemon=True).start()
    time.sleep(1.0)
    program = subprocess.Popen(stack.command, cwd=stack.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    lines: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=stream, args=(program, out / "program.log", lines), daemon=True).start()

    def press(action: str):
        print(f"[{time.strftime('%H:%M:%S')}] operator: {action}", flush=True)
        try:
            sim.stdin.write(action + "\n")
            sim.stdin.flush()
        except BrokenPipeError:
            print("simulator already exited", flush=True)

    seen: list[str] = []
    seen_before_stop = None
    results = []
    try:
        ok = True
        for text, timeout, action in stack.steps:
            ok = wait_for(lines, text, timeout, seen)
            results.append((f"log shows {text!r}", ok))
            if not ok:
                break
            time.sleep(0.5 if action != "band_off" else 0.2)
            press(action)
        if ok:
            end = time.monotonic() + args.run
            moves = sorted(time.monotonic() + at for at in args.move_at)
            hide_at = time.monotonic() + min(5.0, args.run / 2) if args.mocap else None
            while time.monotonic() < end and program.poll() is None:
                wait_for(lines, "\x00", 0.1 if moves else 0.5, seen)
                if moves and time.monotonic() >= moves[0]:
                    press("move")
                    moves.pop(0)
                if hide_at is not None and time.monotonic() >= hide_at:
                    press("mocap_off")
                    time.sleep(0.3)
                    press("mocap_on")
                    hide_at = None
            results.append((f"program alive for {args.run:.0f} s of policy control", program.poll() is None))
            seen_before_stop = len(seen)
            press(stack.stop)
            if stack.exit_after_stop:
                try:
                    program.wait(timeout=20)
                    results.append(("stop button exits the program", True))
                except subprocess.TimeoutExpired:
                    results.append(("stop button exits the program", False))
            else:
                time.sleep(1.0)
                program.send_signal(signal.SIGINT)
                try:
                    program.wait(timeout=10)
                    results.append(("Ctrl+C exits the program", True))
                except subprocess.TimeoutExpired:
                    results.append(("Ctrl+C exits the program", False))
    finally:
        if program.poll() is None:
            program.terminate()
            program.wait(timeout=10)
        press("quit")
        sim.wait(timeout=30)
        time.sleep(0.5)
    while not lines.empty():
        seen.append(lines.get())

    report = json.loads((out / "sim_report.json").read_text())
    # Stopping (damping) lets the robot collapse by design: judge only what happened before it.
    stop_at = next((e["t"] for e in report["events"] if e["action"] == stack.stop.lower()), None)
    fell_under_policy = report["fell_at_s"] is not None and (stop_at is None or report["fell_at_s"] < stop_at)
    band_off = next((e["t"] for e in report["events"] if e["action"] == "band_off"), None)
    if stop_at is not None and band_off is not None and not fell_under_policy:
        standing = round(stop_at - band_off, 2)
    else:
        standing = report["standing_after_band_off_s"]
    warnings = [line.strip() for line in seen[:seen_before_stop]
                if any(w in line for w in stack.warnings) and not any(i in line for i in stack.ignore)]
    # RoboJuDo logs "frame drop -> -0.0123" when a 50 Hz step overruns; small overruns are
    # normal, one past half the 100 ms command timeout is a failure.
    overruns = [-float(m.group(1)) * 1000 for line in seen[:seen_before_stop]
                if (m := re.search(r"frame drop -> (-?[0-9.e-]+)", line))]
    if overruns and max(overruns) > 50:
        warnings.append(f"control step overran by {max(overruns):.0f} ms")
    summary = {
        "stack": args.stack,
        "command": " ".join(stack.command[1:]),
        "steps": results,
        "fell_under_policy": fell_under_policy,
        "fell_at_s": report["fell_at_s"],
        "stop_pressed_at_s": stop_at,
        "standing_after_band_off_s": standing,
        "pelvis_height_min_after_band_off": report["pelvis_height_min_after_band_off"],
        "tilt_max_deg": report["tilt_max_deg"],
        "lowcmd_rate_hz": report["lowcmd"]["rate_hz"],
        "lowcmd_max_gap_after_kind": report["lowcmd"]["max_gap_ms_after_kind"],
        "lowcmd_largest_gaps": report["lowcmd"]["largest_gaps"],
        "sim_late_steps_at": report["sim_late_steps_at"],
        "lowcmd_crc_rejected": report["lowcmd"]["lowcmd_crc_rejected"],
        "command_kind_changes": report["lowcmd"]["kind_changes"],
        "motion_switcher_calls": report["motion_switcher_calls"],
        "frame_drops": {"count": len(overruns), "max_overrun_ms": round(max(overruns), 1) if overruns else 0.0},
        "warnings": warnings[:20],
        "logs": str(out),
    }
    if args.mocap:
        summary["mocap"] = mocap_summary(out, report)
        if not summary["mocap"].get("ok", False):
            warnings.append("motion capture: " + summary["mocap"].get("problem", "check failed"))
            summary["warnings"] = warnings[:20]
    print(json.dumps(summary, indent=2), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    passed = all(ok for _, ok in results) and not fell_under_policy and not warnings
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
