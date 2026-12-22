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

Usage: .venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo [--run 60]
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

WORKSPACE = Path(__file__).resolve().parents[1]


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
               if args.motion else []),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack", choices=("robojudo", "kyrie"), default="robojudo")
    parser.add_argument("-c", "--config", default="g1_supermimic_motion_real", help="RoboJuDo-Plus config")
    parser.add_argument("--motion", help="reference clip: a name, or for robojudo also a .npz path "
                        "(default: the config's clip; walk1_subject1 for kyrie)")
    parser.add_argument("--run", type=float, default=60.0, help="seconds of policy control after the band release")
    parser.add_argument("--interface", default="lo0")
    args = parser.parse_args()
    out = WORKSPACE / "outputs/sim_runs" / f"{args.stack}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    stack = make_stack(args, out)
    sim = subprocess.Popen(
        [sys.executable, "-u", str(WORKSPACE / "tools/unitree_dds_sim.py"), "--interface", args.interface,
         "--duration", str(args.run + 400), "--stdin-events", "--report", str(out / "sim_report.json")],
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
            while time.monotonic() < end and program.poll() is None:
                wait_for(lines, "\x00", 0.5, seen)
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
    print(json.dumps(summary, indent=2), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    passed = all(ok for _, ok in results) and not fell_under_policy and not warnings
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
