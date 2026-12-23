"""Run the robot program on the robot's own computer from another machine, over SSH.

tools/run_robot.py runs on the robot's onboard computer inside a tmux session, so it keeps
running when the network to this machine drops, and the remote control's B button keeps
working. This tool copies the code and files there, starts and stops the program, and pulls
the records back:

  push-code   copy this checkout's files (tracked, and new ones git does not ignore) and the
              robot's share of third_party/
  push        copy a file or folder (a policy, motions) to a path in the robot's checkout
  start       start run_robot.py in the tmux session (asks first, unless --yes)
  stop        ask the program to stop and wait for it: it damps the robot, holds, then exits
  status      whether the program runs, and the end of its console log
  log         the end of the console log (--follow keeps printing)
  attach      open the tmux session (detach with Ctrl+B, then D)
  pull        copy the per-tick records and console logs back into outputs/
  shell       run a command in the robot's checkout

The robot address comes from --robot or MIMIC2REAL_ROBOT (user@host), the checkout's folder on the
robot from --remote-dir or MIMIC2REAL_ROBOT_DIR (relative to the home folder; default mimic2real).

Stopping sends SIGINT, which run_robot.py answers by damping first. This tool never kills the
program: if it does not exit in time, press B on the remote. Remote start and stop are not an
emergency stop; the remote is.

Usage:
  export MIMIC2REAL_ROBOT=unitree@<robot address>
  .venv/bin/python tools/robot_remote.py push-code
  .venv/bin/python tools/robot_remote.py push <local folder>/ policies/official_supermimic_50k
  .venv/bin/python tools/robot_remote.py start --label stand_home -- -c g1_supermimic_motion_real \
      --motion data/motions/first_session/stand_home.npz
  .venv/bin/python tools/robot_remote.py stop
  .venv/bin/python tools/robot_remote.py pull
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = "run_robot"
CURRENT_LOG = "outputs/robot_runs/.current_log"
PYTHON = ".venv-deploy/bin/python"
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
               "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"]

# What the robot needs from each upstream checkout: paths inside it, or None for all its tracked files.
THIRD_PARTY = {
    "third_party/RoboJuDo-Plus": ["robojudo", "assets/robots/g1", "pyproject.toml", "requirements.txt",
                                  "README.md", "LICENSE"],
    "third_party/unitree_sdk2_python": None,  # with patches/unitree_sdk2_python-macos.patch applied
    "third_party/cyclonedds": None,  # source, built on the robot
    "third_party/supermimic_mjlab": ["checkpoints/best/policy_best.pt"],
}


def ssh_program():
    return os.environ.get("MIMIC2REAL_SSH", "ssh")


def ssh(robot, command, *, capture=False, check=True, tty=False, stdin=None):
    cmd = [ssh_program(), *SSH_OPTIONS, *(["-t"] if tty else []), robot, command]
    return subprocess.run(cmd, capture_output=capture, text=True, check=check, input=stdin)


def in_checkout(remote_dir, command):
    return f"cd {shlex.quote(remote_dir)} && {command}"


def rsync(sources, destination, *, files_from=None):
    cmd = ["rsync", "-a", "-e", " ".join([ssh_program(), *SSH_OPTIONS])]
    if files_from is not None:
        cmd += ["--from0", "--files-from=-"]
    cmd += [*sources, destination]
    subprocess.run(cmd, check=True, input=files_from)


def git_files(repo, paths=None, untracked=False):
    """Tracked regular files of a checkout (submodule entries left out), relative to it, and with
    ``untracked`` also the new files git does not ignore."""
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "-s", "--", *(paths or [])],
                         capture_output=True, check=True).stdout.decode()
    files = []
    for entry in filter(None, out.split("\0")):
        meta, path = entry.split("\t", 1)
        if not meta.startswith("160000"):
            files.append(path)
    if untracked:
        out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--others", "--exclude-standard"],
                             capture_output=True, check=True).stdout.decode()
        files += [path for path in out.split("\0") if path]
    return files


def describe(repo):
    return subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty", "--abbrev=12"],
                          capture_output=True, text=True, check=True).stdout.strip()


def code_files():
    files = git_files(ROOT, untracked=True)
    for checkout, paths in THIRD_PARTY.items():
        repo = ROOT / checkout
        if not (repo / ".git").exists():
            sys.exit(f"{checkout} is not checked out: git submodule update --init --checkout {checkout}")
        inside = git_files(repo, paths)
        missing = [p for p in paths or [] if not (repo / p).exists()]
        if missing or not inside:
            sys.exit(f"{checkout} lacks {', '.join(missing) or 'tracked files'}")
        files += [f"{checkout}/{p}" for p in inside]
    return files


def push_code(args):
    files = code_files()
    ssh(args.robot, f"mkdir -p {shlex.quote(args.remote_dir)}")
    rsync([f"{ROOT}/"], f"{args.robot}:{args.remote_dir}/", files_from="\0".join(files).encode())
    new_files = git_files(ROOT, untracked=True)[len(git_files(ROOT)):]
    stamp = "\n".join([f"pushed {datetime.now().astimezone().isoformat(timespec='seconds')}",
                       f"mimic2real {describe(ROOT)}" + (f", {len(new_files)} new files" if new_files else ""),
                       *(f"{c} {describe(ROOT / c)}" for c in THIRD_PARTY)]) + "\n"
    ssh(args.robot, in_checkout(args.remote_dir, "cat > DEPLOYED"), stdin=stamp)
    print(f"copied {len(files)} files to {args.robot}:{args.remote_dir}\n{stamp}", end="")


def push(args):
    source = Path(args.source)
    if not source.exists():
        sys.exit(f"{source} does not exist")
    target = args.target.rstrip("/")
    parent = str(Path(target).parent)
    ssh(args.robot, in_checkout(args.remote_dir, f"mkdir -p {shlex.quote(parent)}"))
    if source.is_dir():
        ssh(args.robot, in_checkout(args.remote_dir, f"mkdir -p {shlex.quote(target)}"))
        rsync([f"{source}/"], f"{args.robot}:{args.remote_dir}/{target}/")
    else:
        rsync([str(source)], f"{args.robot}:{args.remote_dir}/{target}")
    print(f"copied {source} to {args.robot}:{args.remote_dir}/{target}")


# Shell snippets run on the robot. $pid is the run_robot.py process of the tmux session, if any.
FIND_PROGRAM = (f"pane=$(tmux display-message -p -t {SESSION} '#{{pane_pid}}' 2>/dev/null); "
                f"pid=; [ -n \"$pane\" ] && pid=$(pgrep -P \"$pane\" -f tools/run_robot.py | head -1)")


def program_pid(args):
    out = ssh(args.robot, f"{FIND_PROGRAM}; echo \"$pid\"", capture=True).stdout.strip()
    return int(out) if out else None


def start(args):
    run_args = args.run_args[1:] if args.run_args[:1] == ["--"] else args.run_args
    if not run_args:
        sys.exit("give run_robot.py's arguments after --, e.g. -- -c g1_supermimic_motion_real")
    busy = ssh(args.robot, f"command -v tmux >/dev/null || echo no-tmux; tmux has-session -t {SESSION} 2>/dev/null "
               "&& echo busy", capture=True, check=False).stdout.strip()
    if "no-tmux" in busy:
        sys.exit("tmux is not installed on the robot (sudo apt install tmux): without it the program would end "
                 "with the SSH connection")
    if busy:
        sys.exit(f"the tmux session {SESSION} already exists on the robot: stop the program first "
                 "(or look at it with attach)")
    if not args.yes:
        print("Starting run_robot.py releases the robot's own motion service: the joints go limp.\n"
              "The robot must hang on the gantry and the operator must hold the remote (B = damping).")
        if input("Start? [y/N] ").strip().lower() != "y":
            sys.exit("not started")
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.label}" if args.label else "")
    log = f"outputs/robot_runs/{name}.log"
    program = shlex.join([PYTHON, "-u", "tools/run_robot.py", *run_args])
    # The robot's interactive shell may set a ROS DDS configuration; the SDK sets up its own.
    inner = (f"unset CYCLONEDDS_URI RMW_IMPLEMENTATION; {program} 2>&1 | tee -i {shlex.quote(log)}; "
             f"echo \"[robot_remote] run_robot.py exited with code ${{PIPESTATUS[0]}}\" >> {shlex.quote(log)}")
    session_command = "exec bash -c " + shlex.quote(inner)
    ssh(args.robot, in_checkout(args.remote_dir, " && ".join([
        "mkdir -p outputs/robot_runs",
        f"echo {shlex.quote(log)} > {CURRENT_LOG}",
        f"tmux new-session -d -s {SESSION} -x 200 -y 50 {shlex.quote(session_command)}",
    ])))
    time.sleep(args.settle)
    pid = program_pid(args)
    print(f"{'running as pid ' + str(pid) if pid else 'NOT running'}; console log {args.remote_dir}/{log}")
    show_log(args, lines=15)
    if pid is None:
        sys.exit(1)


def stop(args):
    pid = program_pid(args)
    if pid is None:
        print("run_robot.py is not running")
        return
    print(f"SIGINT to run_robot.py (pid {pid}): it damps the robot, holds, then exits")
    ssh(args.robot, f"kill -INT {pid}")
    deadline = time.monotonic() + args.wait
    while time.monotonic() < deadline:
        time.sleep(0.5)
        alive = ssh(args.robot, f"kill -0 {pid} 2>/dev/null && echo alive", capture=True, check=False)
        if not alive.stdout.strip():
            print("run_robot.py exited")
            show_log(args, lines=8)
            return
    show_log(args, lines=8)
    sys.exit(f"run_robot.py (pid {pid}) is still running after {args.wait:g} s. It is not killed: "
             "press B on the remote, then check with status")


def show_log(args, lines, follow=False):
    tail = f"tail -n {lines}{' -F' if follow else ''}"
    ssh(args.robot, in_checkout(args.remote_dir,
                                f"[ -f {CURRENT_LOG} ] && {tail} \"$(cat {CURRENT_LOG})\" || echo 'no console log yet'"),
        check=False, tty=follow)


def status(args):
    out = ssh(args.robot, f"{FIND_PROGRAM}; [ -n \"$pid\" ] && ps -o pid=,etime=,args= -p \"$pid\"",
              capture=True, check=False).stdout.strip()
    print(f"running: {out}" if out else "run_robot.py is not running")
    show_log(args, lines=args.lines)


def log(args):
    show_log(args, lines=args.lines, follow=args.follow)


def attach(args):
    os.execvp(ssh_program(), [ssh_program(), *SSH_OPTIONS, "-t", args.robot, f"tmux attach -t {SESSION}"])


def pull(args):
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for folder in ("robot_logs", "robot_runs"):
        exists = ssh(args.robot, in_checkout(args.remote_dir, f"[ -d outputs/{folder} ] && echo yes"),
                     capture=True, check=False).stdout.strip()
        if exists:
            rsync([f"{args.robot}:{args.remote_dir}/outputs/{folder}"], f"{dest}/")
    print(f"pulled into {dest}/robot_logs and {dest}/robot_runs")


def shell(args):
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        sys.exit("give the command after --")
    result = ssh(args.robot, in_checkout(args.remote_dir, shlex.join(command)), check=False, tty=args.tty)
    sys.exit(result.returncode)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default=os.environ.get("MIMIC2REAL_ROBOT"),
                        help="user@host of the robot's computer (default: $MIMIC2REAL_ROBOT)")
    parser.add_argument("--remote-dir", default=os.environ.get("MIMIC2REAL_ROBOT_DIR", "mimic2real"),
                        help="the checkout on the robot, relative to its home folder "
                        "(default: $MIMIC2REAL_ROBOT_DIR or mimic2real)")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("push-code", help="copy the code").set_defaults(func=push_code)
    p = sub.add_parser("push", help="copy a file or folder into the robot's checkout")
    p.add_argument("source")
    p.add_argument("target", help="path in the robot's checkout, e.g. policies/official_supermimic_50k")
    p.set_defaults(func=push)
    p = sub.add_parser("start", help="start run_robot.py in tmux")
    p.add_argument("--label", help="added to the console log's name")
    p.add_argument("--yes", action="store_true", help="do not ask")
    p.add_argument("--settle", type=float, default=3.0, help="seconds to wait before checking it runs")
    p.add_argument("run_args", nargs=argparse.REMAINDER, help="-- then run_robot.py's arguments")
    p.set_defaults(func=start)
    p = sub.add_parser("stop", help="SIGINT: damp, hold, exit")
    p.add_argument("--wait", type=float, default=20.0, help="seconds to wait for the program to exit")
    p.set_defaults(func=stop)
    p = sub.add_parser("status")
    p.add_argument("--lines", type=int, default=15)
    p.set_defaults(func=status)
    p = sub.add_parser("log")
    p.add_argument("--lines", type=int, default=40)
    p.add_argument("--follow", action="store_true")
    p.set_defaults(func=log)
    sub.add_parser("attach").set_defaults(func=attach)
    p = sub.add_parser("pull")
    p.add_argument("--dest", default=str(ROOT / "outputs"))
    p.set_defaults(func=pull)
    p = sub.add_parser("shell", help="run a command in the robot's checkout")
    p.add_argument("--tty", action="store_true", help="for interactive commands")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=shell)
    args = parser.parse_args(argv)
    if not args.robot:
        parser.error("give --robot user@host or set MIMIC2REAL_ROBOT")
    return args


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):  # keep this tool's lines in order with the robot's output
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)
    try:
        args.func(args)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"failed: {shlex.join(map(str, exc.cmd))} (exit code {exc.returncode})")


if __name__ == "__main__":
    main()
