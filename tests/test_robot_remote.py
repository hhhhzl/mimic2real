"""tools/robot_remote.py against a stand-in robot: a local folder reached through an ssh shim.

The shim runs each command in the stand-in home folder with a private tmux server, so start
and stop go through the same tmux session, pid lookup and SIGINT as on the robot.
"""

import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("tmux") is None or shutil.which("rsync") is None,
                                reason="needs tmux and rsync")

FAKE_PROGRAM = textwrap.dedent("""\
    import signal, sys, time
    stop = []
    signal.signal(signal.SIGINT, lambda *a: stop.append("SIGINT"))
    print("arguments", sys.argv[1:], flush=True)
    while not stop:
        time.sleep(0.05)
    print("Damping the robot: stopped by", stop[0], flush=True)
    time.sleep(0.3)
    print("Tick record: done", flush=True)
""")


def load_tool():
    spec = importlib.util.spec_from_file_location("robot_remote", ROOT / "tools/robot_remote.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def robot(tmp_path, monkeypatch):
    home = tmp_path / "robot_home"
    checkout = home / "mimic2real"
    (checkout / "tools").mkdir(parents=True)
    (checkout / "tools/run_robot.py").write_text(FAKE_PROGRAM)
    (checkout / ".venv-deploy/bin").mkdir(parents=True)
    (checkout / ".venv-deploy/bin/python").symlink_to(sys.executable)
    tmux_dir = tmp_path / "tmux"
    tmux_dir.mkdir()
    shim = tmp_path / "ssh"
    shim.write_text(textwrap.dedent(f"""\
        #!/bin/bash
        while [[ "$1" == -* ]]; do [[ "$1" == -[olpiF] ]] && shift; shift; done
        shift  # the host
        cd {home} && unset TMUX && TMUX_TMPDIR={tmux_dir} exec bash -c "$*"
    """))
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("MIMIC2REAL_SSH", str(shim))
    monkeypatch.setenv("MIMIC2REAL_ROBOT", "unitree@robot")
    tool = load_tool()
    yield tool, checkout
    # End only the test's own session, on the test's private tmux socket.
    socket = tmux_dir / f"tmux-{os.getuid()}" / "default"
    if socket.exists():
        subprocess.run(["tmux", "-S", str(socket), "kill-session", "-t", tool.SESSION],
                       check=False, capture_output=True)


def test_start_then_stop_goes_through_sigint_and_waits(robot, capfd):
    tool, checkout = robot
    tool.main(["start", "--yes", "--settle", "1", "--label", "probe", "--", "-c", "g1 config", "--motion", "a b.npz"])
    out = capfd.readouterr().out
    assert "running as pid" in out
    assert "arguments ['-c', 'g1 config', '--motion', 'a b.npz']" in out

    with pytest.raises(SystemExit, match="already exists"):
        tool.main(["start", "--yes", "--", "-c", "x"])

    tool.main(["status"])
    assert "running:" in capfd.readouterr().out

    tool.main(["stop", "--wait", "10"])
    out = capfd.readouterr().out
    assert "run_robot.py exited" in out
    logs = list((checkout / "outputs/robot_runs").glob("*-probe.log"))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert "Damping the robot: stopped by SIGINT" in text
    assert "exited with code 0" in text

    tool.main(["stop"])
    assert "not running" in capfd.readouterr().out


def test_stop_never_kills_a_program_that_does_not_exit(robot, capfd):
    tool, checkout = robot
    (checkout / "tools/run_robot.py").write_text(
        "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nprint('stuck', flush=True)\n"
        "time.sleep(30)\n")
    tool.main(["start", "--yes", "--settle", "1", "--", "-c", "x"])
    pid = tool.program_pid(tool.parse_args(["status"]))
    with pytest.raises(SystemExit, match="press B on the remote"):
        tool.main(["stop", "--wait", "1.5"])
    os.kill(pid, 0)  # still there; the fixture's kill-session ends it


def test_push_and_pull(robot, tmp_path, capfd):
    tool, checkout = robot
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "policy_manifest.json").write_text("{}")
    tool.main(["push", str(policy), "policies/official_supermimic_50k"])
    assert (checkout / "policies/official_supermimic_50k/policy_manifest.json").exists()

    record = checkout / "outputs/robot_logs/20261223T000000Z_cfg"
    record.mkdir(parents=True)
    (record / "ticks.npz").write_bytes(b"x")
    tool.main(["pull", "--dest", str(tmp_path / "back")])
    assert (tmp_path / "back/robot_logs/20261223T000000Z_cfg/ticks.npz").exists()


def test_shell_runs_in_the_checkout(robot, capfd):
    tool, _ = robot
    with pytest.raises(SystemExit) as exit_:
        tool.main(["shell", "--", "ls", "tools"])
    assert exit_.value.code == 0
