"""Another rigid body in the simulated motion-capture streams, and another program run beside the policy
(tools/sim_check.py, tools/unitree_dds_sim.py)."""

import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mimic2real.mocap import natnet
from mimic2real.upstream import WORKSPACE

STILL = np.array([1.0, 0.0, 0.0, 0.0])


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSPACE / "tools"))


def test_a_companion_program_shares_the_simulated_stream(tools):
    import sim_check

    class Companion:
        def __init__(self):
            self.frames = []

        def bodies(self, t):
            return [natnet.Body(7, np.array([t, 0.0, 1.0]), STILL, tracked=True)]

        def take(self, frame):
            self.frames.append(frame)

    companion = Companion()
    motive = sim_check.SimulatedMotive(
        np.random.default_rng(0), noise=0.0, more_latency=0.0, offset_error=0.0, rotation_error_deg=0.0,
        occlusions=(), pauses=(), duration=1.0, companion=companion)
    given = []
    for step in range(200):
        motive.capture(step * 0.005, np.array([0.0, 0.0, 0.8]), STILL)
        given += motive.poll(step * 0.005)
    assert given == companion.frames and len(given) > 100
    for frame in given:
        robot, ball = frame.bodies
        assert (robot.id, ball.id) == (sim_check.BODY_ID, 7)
        captured = frame.exposure - sim_check.MOTIVE_CLOCK_AHEAD
        assert ball.position[0] == pytest.approx(captured)
        assert frame.received > captured


def test_the_simulated_robots_stream_moves_a_body_along_its_paths(tools, tmp_path):
    pytest.importorskip("mujoco")
    from unitree_dds_sim import MotiveStandIn

    positions = np.zeros((2, 11, 3))
    positions[0, :, 0], positions[1, :, 1] = np.linspace(0, 1, 11), np.linspace(0, 2, 11)
    tracked = np.ones((2, 11), bool)
    tracked[1, 5:] = False
    np.savez(tmp_path / "paths.npz", body_id=7, period=0.1, position=positions, tracked=tracked)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        motive = MotiveStandIn(SimpleNamespace(
            natnet_to=f"127.0.0.1:{receiver.getsockname()[1]}", natnet_rate=100.0, natnet_body_id=1,
            natnet_body_offset=(0.0, 0.0, 0.1), natnet_noise=0.0, natnet_latency=0.0, natnet_drop=0.0,
            natnet_seed=0, natnet_paths=tmp_path / "paths.npz", natnet_markers=None))
        assert motive.other_body(5.0).position == pytest.approx([0, 0, 0])
        motive.move(1.0)
        assert motive.other_body(1.25).position == pytest.approx([0.25, 0, 0])
        assert motive.other_body(9.0).position == pytest.approx([1, 0, 0])
        motive.move(10.0)
        assert motive.other_body(10.45).position == pytest.approx([0, 0.9, 0])
        assert motive.other_body(10.45).tracked and not motive.other_body(10.55).tracked
        motive.move(20.0)  # no third path: the second goes on
        assert [k for k, *_ in motive.path_starts] == [0, 1]
        motive.socket.close()
