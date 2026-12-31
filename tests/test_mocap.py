"""Motion capture as odometry (mimic2real.mocap): NatNet frames round-trip and arrive over UDP,
the pelvis estimate follows a moving pelvis through capture noise and latency, and the
odometry gives it in RoboJuDo's conventions (born-place frame, velocity in pelvis axes)."""

import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from mimic2real.mocap import natnet
from mimic2real.mocap.capture_clock import CaptureClock
from mimic2real.mocap.markers import MarkerModel, model_from_frames
from mimic2real.mocap.mount import correction_from_gravity, mount_report, tilt_difference_deg
from mimic2real.mocap.odometry import MocapOdometry, MocapSettings
from mimic2real.mocap.pelvis import PelvisEstimator, PelvisSettings
from mimic2real.mocap.rotations import conjugate, from_rotation_vector, multiply, normalize, rotate, yaw
from mimic2real.upstream import WORKSPACE

GRAVITY = np.array([0.0, 0.0, -9.81])


def yaw_quaternion(angle):
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def test_imports_without_robojudo_sdk_or_torch():
    code = ("import sys; import mimic2real.mocap.odometry; "
            "print(sorted({'torch', 'robojudo', 'unitree_sdk2py', 'scipy'} & set(sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=WORKSPACE,
                            check=True)
    assert result.stdout.strip() == "[]"


# -- NatNet --------------------------------------------------------------------------
def test_a_frame_round_trips_with_its_latency():
    q = normalize([0.9, 0.1, -0.2, 0.3])
    bodies = [natnet.Body(5, np.array([1.0, 2.0, 0.8]), q, tracked=True, error=0.0004),
              natnet.Body(7, np.zeros(3), np.array([1.0, 0, 0, 0]), tracked=False)]
    packet = natnet.frame_packet(42, bodies, markers=[(3.0, 0.0, 1.5)], exposure=1000, transmit=68000)
    frame = natnet.parse(packet, frequency=10_000_000)
    assert frame.number == 42
    first, second = frame.bodies
    assert first.id == 5 and first.tracked and not second.tracked
    np.testing.assert_allclose(first.position, [1.0, 2.0, 0.8], atol=1e-6)
    np.testing.assert_allclose(first.quaternion, q, atol=1e-6)  # sent xyzw, kept wxyz
    np.testing.assert_allclose(frame.markers, [[3.0, 0.0, 1.5]], atol=1e-6)
    assert frame.latency == pytest.approx(0.0067)
    assert (frame.exposure, frame.transmit) == pytest.approx((0.0001, 0.0068))
    unknown = natnet.parse(packet)  # clock unknown until the server describes itself
    assert unknown.latency == 0.0 and np.isnan(unknown.exposure) and np.isnan(unknown.transmit)

    np.testing.assert_allclose(frame.points, [[3.0, 0.0, 1.5]], atol=1e-6)
    unexposed = natnet.parse(natnet.frame_packet(43, bodies, exposure=0, transmit=68000), frequency=10_000_000)
    assert unexposed.transmit == pytest.approx(0.0068) and np.isnan(unexposed.exposure) and unexposed.latency == 0.0

    info = natnet.parse_server_info(natnet.server_info_packet(10_000_000))
    assert info.frequency == 10_000_000 and info.supported and not info.multicast
    assert natnet.parse_server_info(packet) is None and natnet.parse(natnet.server_info_packet(1)) is None


def test_a_relayed_stream_arrives_over_udp():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    source = natnet.NatNetSource("127.0.0.1", multicast=None, data_port=port)
    source.open()
    try:
        assert source.relayed
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.sendto(natnet.server_info_packet(1_000_000), ("127.0.0.1", port))
            for n in (1, 2, 4):
                body = natnet.Body(3, np.array([0.1 * n, 0.0, 0.8]), np.array([1.0, 0, 0, 0]))
                sender.sendto(natnet.frame_packet(n, [body], exposure=1000, transmit=6000), ("127.0.0.1", port))
        frames = []
        deadline = time.monotonic() + 2.0
        while len(frames) < 3 and time.monotonic() < deadline:
            frames += source.poll(time.monotonic())
            time.sleep(0.01)
    finally:
        source.close()
    assert [f.number for f in frames] == [1, 2, 4]
    assert source.info.frequency == 1_000_000
    assert frames[-1].latency == pytest.approx(0.005)


def test_every_packet_is_stamped_when_it_is_read():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ticks = iter(range(100))
    taps = []
    source = natnet.NatNetSource("127.0.0.1", multicast=None, data_port=port, clock=lambda: float(next(ticks)),
                                 tap=lambda received, packet: taps.append(received))
    source.open()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for n in range(3):
                sender.sendto(natnet.frame_packet(n), ("127.0.0.1", port))
        time.sleep(0.05)
        frames = source.poll(-1.0)  # one poll, begun long before
    finally:
        source.close()
    assert [f.received for f in frames] == taps == [0.0, 1.0, 2.0]


# -- when a frame was captured -------------------------------------------------------
def stamped(number, captured, *, latency=0.027, ahead=5000.0, bodies=()):
    """A frame captured at ``captured`` on the host's clock, stamped by a clock ``ahead`` of it."""
    exposure = captured + ahead
    return natnet.Frame(number, list(bodies), latency=latency, exposure=exposure, transmit=exposure + latency)


def test_a_frame_that_waited_in_the_network_is_known_to_be_old():
    clock = CaptureClock()
    network = 0.004  # shows in no stamp: every capture time is late by it
    for n in range(100):
        captured = n / 120
        assert clock.captured(stamped(n, captured), captured + 0.027 + network) == pytest.approx(captured + network)
    # The network stops for 2 s, then delivers everything at once.
    end = 100 / 120 + 2.0
    for n in range(100, 340):
        captured = n / 120
        assert clock.captured(stamped(n, captured), end + 0.027 + network) == pytest.approx(captured + network, abs=1e-3)
    assert clock.waited < 0.02  # the last one hardly waited
    assert clock.captured(stamped(400, 5.0), 5.0 + 0.5) == pytest.approx(5.0 + network, abs=1e-3)
    assert clock.waited == pytest.approx(0.5 - 0.027 - network, abs=1e-3)


def test_the_capture_clock_follows_drift_and_a_restarted_server():
    clock = CaptureClock()
    for n in range(12000):  # 100 s; Motive's clock runs 50 parts in a million slow
        captured = n / 120
        frame = stamped(n, captured, ahead=5000.0 - 5e-5 * captured)
        estimate = clock.captured(frame, captured + 0.027)
    assert estimate == pytest.approx(captured, abs=1e-3)
    restarted = clock.captured(stamped(0, 101.0, ahead=-90.0), 101.0 + 0.027)
    assert restarted == pytest.approx(101.0, abs=1e-3) and clock.waited == 0.0
    # A source without stamps says how old the frame is, or nothing.
    assert CaptureClock().captured(natnet.Frame(1, latency=0.01), 7.0) == pytest.approx(6.99)


def test_a_frame_without_its_exposure_is_as_old_as_the_others():
    """Motive leaves the exposure out for a second or two at a time; those frames are not hours old."""
    clock = CaptureClock()
    for n in range(300):
        captured = n / 120
        frame = stamped(n, captured)
        if n >= 150:
            frame.exposure, frame.latency = float("nan"), 0.0
        assert clock.captured(frame, captured + 0.027) == pytest.approx(captured, abs=1e-3)
    assert clock.waited < 1e-3


# -- the pelvis estimate -------------------------------------------------------------
class SwayingPelvis:
    """A pelvis walking forward at 0.5 m/s, swaying sideways and bobbing, turning slowly."""

    def position(self, t):
        return np.array([0.5 * t, 0.05 * np.sin(2 * np.pi * t), 0.78 + 0.02 * np.sin(4 * np.pi * t)])

    def velocity(self, t):
        return np.array([0.5, 0.1 * np.pi * np.cos(2 * np.pi * t), 0.08 * np.pi * np.cos(4 * np.pi * t)])

    def acceleration(self, t):
        return np.array([0.0, -0.2 * np.pi**2 * np.sin(2 * np.pi * t), -0.32 * np.pi**2 * np.sin(4 * np.pi * t)])

    def quaternion(self, t):
        return yaw_quaternion(0.2 * t)

    def omega(self, t):
        return np.array([0.0, 0.0, 0.2])  # world axes


def imu_sample(pelvis, t, offset, rotation):
    """What an IMU at ``offset`` (pelvis frame), turned by ``rotation``, reads at ``t``."""
    q = pelvis.quaternion(t)
    omega = pelvis.omega(t)
    lever = rotate(q, offset)
    acceleration = pelvis.acceleration(t) + np.cross(omega, np.cross(omega, lever))
    force_pelvis = rotate(conjugate(q), acceleration - GRAVITY)
    gyro_pelvis = rotate(conjugate(q), omega)
    return rotate(conjugate(rotation), force_pelvis), rotate(conjugate(rotation), gyro_pelvis)


def run_estimator(settings, *, with_imu=True, mount_offset=(0.0, 0.0, 0.0), seconds=4.0, latency=0.0067,
                  noise=0.001, seed=0):
    pelvis = SwayingPelvis()
    estimator = PelvisEstimator(settings)
    rng = np.random.default_rng(seed)
    imu_rotation = np.asarray(settings.imu_rotation)
    position_errors, velocity_errors = [], []
    frame = 0
    for step in range(int(seconds * 500)):
        t = step / 500
        if with_imu:
            force, gyro = imu_sample(pelvis, t, np.asarray(settings.imu_offset), imu_rotation)
            estimator.add_imu(t, force, gyro)
        if step % 5 == 0 and t >= latency:  # 100 Hz capture, arriving ``latency`` later
            captured = t - latency
            q = pelvis.quaternion(captured)
            body_position = pelvis.position(captured) - rotate(q, mount_offset) + rng.normal(0, noise, 3)
            frame += 1
            estimator.add_capture(captured, t, frame, body_position, q)
        if step % 10 == 0 and t > 1.0:  # 50 Hz control ticks, after a second to settle
            estimate = estimator.estimate(t)
            position_errors.append(np.linalg.norm(estimate.position - pelvis.position(t)))
            velocity_errors.append(np.linalg.norm(estimate.linear_velocity - pelvis.velocity(t)))
    return np.sqrt(np.mean(np.square(position_errors))), np.sqrt(np.mean(np.square(velocity_errors)))


def test_the_estimate_follows_a_walking_pelvis_through_noise_and_latency():
    rotation = tuple(normalize(from_rotation_vector([0.0, 0.0, np.pi / 2])))  # IMU turned on its mount
    settings = PelvisSettings(imu_rotation=rotation)
    position, velocity = run_estimator(settings)
    assert position < 0.003 and velocity < 0.05
    # without the IMU, the velocity is several times worse: the IMU is what makes it usable
    _, velocity_without = run_estimator(settings, with_imu=False)
    assert velocity_without > 2 * velocity


def test_the_mount_carries_the_rigid_body_to_the_pelvis():
    mount = (0.0, -0.05, -0.12)  # the pelvis origin in the rigid body's frame
    position, _ = run_estimator(PelvisSettings(mount_offset=mount), mount_offset=mount)
    assert position < 0.003
    position_unmounted, _ = run_estimator(PelvisSettings(), mount_offset=mount)
    assert position_unmounted > 0.1


def test_the_rigid_bodys_turn_on_the_pelvis_is_measured_from_tilts():
    rng = np.random.default_rng(3)
    # A rigid body made while the robot hung 46 degrees off the world's +x, a little tilted.
    turn = multiply(from_rotation_vector([0, 0, np.radians(-46.0)]), from_rotation_vector(np.radians([-1.0, -3.0, 0])))
    pelvis, capture, imu = [], [], []
    for _ in range(400):
        heading = from_rotation_vector([0, 0, rng.uniform(-np.pi, np.pi)])
        q = multiply(heading, from_rotation_vector([rng.normal(0, 0.08), rng.normal(0, 0.15), 0]))
        pelvis.append(q)
        capture.append(multiply(q, turn))  # what motion capture reports
        imu.append(multiply(from_rotation_vector([0, 0, 0.7]), q))  # the IMU's heading is its own
    correction, report = correction_from_gravity(np.array(capture), np.array(imu))
    assert abs(report["yaw_deg"] - 46.0) < 0.5 and report["residual_deg_median"] < 0.01
    assert min(report["tilt_spread_deg"]) > 3.0
    # Given to the estimator as the mount rotation, it turns the captured pose into the pelvis's.
    estimator = PelvisEstimator(PelvisSettings(mount_rotation=tuple(correction)))
    for q, body in zip(pelvis[:20], capture[:20], strict=True):
        _, mounted = estimator.mount(np.zeros(3), body)
        assert abs(abs(float(np.dot(mounted, q))) - 1.0) < 1e-9
    # A robot that only stood still shows no spread: the heading of the turn is not measured.
    still = [multiply(pelvis[0], turn)] * 100
    _, report = correction_from_gravity(np.array(still), np.array([imu[0]] * 100))
    assert max(report["tilt_spread_deg"]) < 1e-6
    # What can be compared before a run: the tilt. On an upright robot that is the mount's own ...
    upright = np.array([[1.0, 0, 0, 0]] * 20)
    assert tilt_difference_deg(np.array([turn] * 20), upright) == pytest.approx(np.hypot(1.0, 3.0), abs=0.01)
    # ... and on a tilted one a turn about the vertical shows too: 2 sin(23 deg) of the tilt.
    tilted = from_rotation_vector([0, np.radians(6.0), 0])
    turned = multiply(tilted, from_rotation_vector([0, 0, np.radians(-46.0)]))
    assert tilt_difference_deg(np.array([turned]), np.array([tilted])) == pytest.approx(4.69, abs=0.02)
    assert tilt_difference_deg(np.array(imu), np.array(pelvis)) < 1e-6  # the IMU's own heading does not


class Record(dict):
    def __init__(self, capture, imu, mount=(1.0, 0.0, 0.0, 0.0)):
        n = len(capture)
        super().__init__(odom_source=np.full(n, 6), mocap_age_ns=np.full(n, 40e6), mocap_quat_wxyz=np.array(capture),
                         imu_quat_wxyz=np.array(imu))
        self.manifest = {"mocap": {"settings": {"mount_rotation": list(mount)}}}


def test_the_mount_report_of_a_run_names_the_correction():
    # Tilts in one direction only are enough for the heading.
    pelvis = [from_rotation_vector([0, 0.12 * np.sin(k / 9), 0]) for k in range(300)]
    turn = from_rotation_vector([0, 0, np.radians(-46.0)])
    report = mount_report({"run": Record([multiply(q, turn) for q in pelvis], pelvis)})
    assert report["heading_measured"] and not report["within_limit"]
    assert report["rigid_body_turn_left_uncorrected"]["yaw_deg"] == pytest.approx(46.0, abs=0.1)
    correction = [float(v) for v in report["run_robot_argument"].split()[1:]]
    np.testing.assert_allclose(correction, from_rotation_vector([0, 0, np.radians(46.0)]), atol=1e-4)
    # The next run, started with it, has nothing left; its argument is the one it was started with.
    after = mount_report({"run": Record(pelvis, pelvis, mount=correction)})
    assert after["within_limit"]
    np.testing.assert_allclose([float(v) for v in after["run_robot_argument"].split()[1:]], correction, atol=1e-4)
    still = mount_report({"run": Record([multiply(pelvis[0], turn)] * 100, [pelvis[0]] * 100)})
    assert not still["heading_measured"] and "heading is not" in still["warning"]
    with pytest.raises(ValueError, match="another --mocap-mount-rotation"):
        mount_report({"a": Record(pelvis, pelvis), "b": Record(pelvis, pelvis, mount=correction)})
    with pytest.raises(ValueError, match="only 10 ticks"):
        mount_report({"a": Record(pelvis[:10], pelvis[:10])})


def test_no_estimate_before_the_first_capture():
    estimator = PelvisEstimator()
    estimator.add_imu(0.0, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
    assert estimator.estimate(0.1) is None


# -- the odometry --------------------------------------------------------------------
class FakeSource:
    def __init__(self):
        self.frames, self.opened, self.closed = [], False, False

    def open(self):
        self.opened = True

    def poll(self, now):
        frames, self.frames = self.frames, []
        return frames

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def feed(odometry, source, clock, *, position, quaternion, velocity, seconds, body_id=4, tracked=True):
    """Captures at 100 Hz of a pelvis moving at ``velocity`` (world), IMU at 500 Hz, no noise."""
    frame = getattr(feed, "frame", 0)
    for step in range(int(seconds * 500)):
        clock.t += 0.002
        force = rotate(conjugate(quaternion), -GRAVITY)
        odometry.add_imu(clock.t, force, np.zeros(3))
        if step % 5 == 0:
            frame += 1
            source.frames.append(natnet.Frame(frame, [natnet.Body(body_id, position.copy(), quaternion,
                                                                  tracked=tracked)]))
            odometry.poll()
        position = position + 0.002 * velocity
    feed.frame = frame
    return position


def test_odometry_gives_the_born_place_frame_and_pelvis_axes():
    source, clock = FakeSource(), Clock()
    settings = MocapSettings(body_id=4, imu_offset=(0.0, 0.0, 0.0))
    odometry = MocapOdometry(settings, source=source, clock=clock, start=False)
    heading = np.pi / 2  # the robot faces Motive's +y
    q = yaw_quaternion(heading)
    velocity = np.array([0.0, 0.4, 0.0])  # walking forward
    position = feed(odometry, source, clock, position=np.array([2.0, 1.0, 0.78]), quaternion=q,
                    velocity=np.zeros(3), seconds=0.5)
    odometry.update()
    assert odometry.is_valid
    np.testing.assert_allclose(odometry.world_position, [2.0, 1.0, 0.78], atol=1e-3)
    odometry.set_zero()
    np.testing.assert_allclose(odometry.pos, [0.0, 0.0, 0.78], atol=1e-3)  # height kept from the floor
    np.testing.assert_allclose(odometry.quat, [0, 0, 0, 1], atol=1e-6)  # xyzw, heading removed

    feed(odometry, source, clock, position=position, quaternion=q, velocity=velocity, seconds=1.0)
    odometry.update()
    # 1 s forward at 0.4 m/s: +x in the born-place frame; velocity along the pelvis's own x
    assert odometry.pos[0] == pytest.approx(0.4, abs=0.02) and abs(odometry.pos[1]) < 0.01
    np.testing.assert_allclose(odometry.lin_vel, [0.4, 0.0, 0.0], atol=0.02)
    assert odometry.frame_number == feed.frame
    assert 0.0 <= odometry.capture_age < 0.011
    assert yaw(odometry.world_quaternion) == pytest.approx(heading)
    assert odometry.counts["frames"] == 150 and odometry.counts["skipped"] == 0


def test_odometry_lapses_after_the_timeout_and_holds_the_last_value():
    source, clock = FakeSource(), Clock()
    odometry = MocapOdometry(MocapSettings(body_id=4, timeout=0.1), source=source, clock=clock, start=False)
    q = np.array([1.0, 0, 0, 0])
    feed(odometry, source, clock, position=np.array([0.0, 0.0, 0.78]), quaternion=q, velocity=np.zeros(3),
         seconds=0.2)
    odometry.update()
    held = odometry.pos
    assert odometry.is_valid
    clock.t += 0.05
    odometry.update()
    assert odometry.is_valid  # a short gap is bridged
    clock.t += 0.1
    odometry.update()
    assert not odometry.is_valid
    np.testing.assert_allclose(odometry.pos, held, atol=1e-3)
    # untracked frames do not count as poses
    feed(odometry, source, clock, position=np.array([0.0, 0.0, 0.78]), quaternion=q, velocity=np.zeros(3),
         seconds=0.2, tracked=False)
    odometry.update()
    assert not odometry.is_valid and odometry.counts["untracked"] == 20


def test_only_a_loss_while_the_policy_runs_counts_towards_the_stop():
    source, clock = FakeSource(), Clock()
    odometry = MocapOdometry(MocapSettings(body_id=4, stop_on_loss=5.0), source=source, clock=clock, start=False)
    q, place = np.array([1.0, 0, 0, 0]), np.array([0.0, 0.0, 0.78])

    def wait(seconds, tracked):
        feed(odometry, source, clock, position=place, quaternion=q, velocity=np.zeros(3), seconds=seconds, tracked=tracked)
        odometry.update()

    wait(0.2, True)
    wait(6.0, False)
    assert odometry.lost_too_long  # nobody said whether the pose is needed: every loss counts
    odometry.needed(False)
    assert not odometry.lost_too_long  # held by hand, markers hidden, no policy
    odometry.needed(True)  # started while they are still hidden: five seconds from here
    wait(4.9, False)
    odometry.needed(True)
    assert not odometry.lost_too_long and not odometry.is_valid
    wait(0.2, False)
    assert odometry.lost_too_long
    wait(0.2, True)
    assert not odometry.lost_too_long and odometry.is_valid
    wait(5.1, False)
    assert odometry.lost_too_long  # and later losses count from the last pose


def test_a_rigid_body_fitted_the_wrong_way_round_takes_the_imus_orientation():
    """Motive may turn a nearly symmetric rigid body over in one frame, "tracked" still set. Its
    centre stays, but the pelvis offset then points the wrong way: the pelvis seems 0.15 m lower."""
    upright = yaw_quaternion(0.3)
    place = np.array([0.0, 0.0, 0.70])

    def odometry_and_feed(**limits):
        source, clock = FakeSource(), Clock()
        settings = MocapSettings(body_id=4, mount_offset=(0.0, 0.0, 0.073), imu_offset=(0.0, 0.0, 0.0), **limits)
        odometry = MocapOdometry(settings, source=source, clock=clock, start=False)

        def run(captured, seconds, imu=upright, position=place):
            for step in range(int(seconds * 500)):
                clock.t += 0.002
                odometry.add_imu(clock.t, rotate(conjugate(imu), -GRAVITY), np.zeros(3), imu)
                if step % 5 == 0:
                    run.frame += 1
                    source.frames.append(natnet.Frame(run.frame, [natnet.Body(4, position, captured, tracked=True)]))
                    odometry.poll()
            odometry.update()

        run.frame = 0
        return odometry, run

    right = yaw_quaternion(1.0)  # the IMU's heading is its own: only its changes count
    over = multiply(right, from_rotation_vector(np.array([np.radians(177.5), 0.0, 0.0])))
    turned = yaw_quaternion(1.0 + np.pi / 2)

    odometry, run = odometry_and_feed()
    run(over, 0.3)
    assert not odometry.is_valid and odometry.counts["against_imu_left_out"] == 30  # no heading to go by yet
    run(right, 0.5)
    assert odometry.is_valid and odometry.world_position[2] == pytest.approx(0.773, abs=1e-3)
    for wrong in (over, turned):
        run(wrong, 1.0)
        assert odometry.is_valid and odometry.world_position[2] == pytest.approx(0.773, abs=2e-3)
        assert yaw(odometry.world_quaternion) == pytest.approx(1.0, abs=1e-3)
        run(right, 0.1)
        assert odometry.is_valid and odometry.world_position[2] == pytest.approx(0.773, abs=2e-3)
    assert odometry.counts["against_imu"] == 230 and odometry.counts["against_imu_left_out"] == 30
    assert any("wrong way round" in line for line in odometry.problems())
    assert odometry.largest_disagreement["tilt"] == pytest.approx(177.5, abs=0.1)
    # turned over and somewhere else: nothing of that pose is right
    run(over, 0.3, position=place + np.array([0.5, 0.0, 0.0]))
    assert not odometry.is_valid and odometry.counts["against_imu_left_out"] == 60
    np.testing.assert_allclose(odometry.world_position, [0.0, 0.0, 0.773], atol=2e-3)
    run(right, 0.6)
    # a real tilt, which the IMU sees as well, is no disagreement
    lean = from_rotation_vector(np.array([0.0, np.radians(40.0), 0.0]))
    run(multiply(right, lean), 0.3, imu=multiply(upright, lean))
    assert odometry.is_valid and odometry.counts["against_imu"] == 260

    unchecked, run = odometry_and_feed(imu_tilt_limit=None, imu_heading_limit=None)
    run(right, 0.5)
    run(over, 0.5)
    assert unchecked.is_valid and unchecked.world_position[2] < 0.65


MARKERS = np.array([[0.091, 0.0, -0.005], [0.077, 0.051, 0.001], [0.078, -0.056, 0.001], [-0.071, 0.050, 0.012],
                    [-0.074, -0.001, 0.0]])


def marker_run(tmp_path, model=MARKERS, **limits):
    """An odometry with the marker fallback and a pelvis that walks, turns and leans: ``run(seconds,
    tracked, seen, pulled)`` shows the markers ``seen``, with ``pulled`` (marker -> metres) moved aside
    by a reflection, and gives the largest errors (m, rad) of the estimate over that time."""
    path = tmp_path / "markers.json"
    MarkerModel(np.asarray(model)).save(path)
    source, clock = FakeSource(), Clock()
    mount = normalize([0.9994, 0.0057, 0.0318, -0.0099])
    odometry = MocapOdometry(MocapSettings(body_id=4, mount_offset=(0.005, -0.001, 0.074), mount_rotation=tuple(mount),
                                           imu_offset=(0.0, 0.0, 0.0), markers=str(path), **limits),
                             source=source, clock=clock, start=False)
    rng, start = np.random.default_rng(0), clock.t
    room = np.array([[3.0, 2.0, 2.7], [-1.0, 4.0, 2.7], [0.5, -2.0, 2.7]])

    def pelvis(t):
        t = t - start
        lean = from_rotation_vector(np.radians([4 * np.sin(5 * t), 8 * np.sin(3 * t), 0.0]))
        return (np.array([0.4 * t, 0.25 * np.sin(2 * t), 0.75 + 0.02 * np.sin(9 * t)]),
                multiply(yaw_quaternion(1.0 + 0.3 * np.sin(t)), lean))

    def run(seconds, tracked=True, seen=range(5), pulled=None):
        worst = [0.0, 0.0]
        for step in range(int(seconds * 500)):
            clock.t += 0.002
            position, quaternion = pelvis(clock.t)
            imu = multiply(yaw_quaternion(-0.7), quaternion)  # its heading is its own
            odometry.add_imu(clock.t, rotate(conjugate(quaternion), -GRAVITY), np.zeros(3), imu)
            if step % 4 == 0:
                run.frame += 1
                turned = multiply(quaternion, conjugate(mount))
                place = position - rotate(turned, (0.005, -0.001, 0.074))
                points = [place + rotate(turned, MARKERS[k] + (pulled or {}).get(k, 0.0)) + rng.normal(0, 3e-4, 3) for k in seen]
                frame = natnet.Frame(run.frame, [natnet.Body(4, place, turned, tracked=tracked)])
                frame.points = np.array([*points, *room])
                source.frames.append(frame)
                odometry.poll()
            if step % 10 == 0:
                odometry.update()
                if odometry.is_valid:
                    q = multiply(odometry.world_quaternion, conjugate(quaternion))
                    worst = [max(worst[0], np.linalg.norm(odometry.world_position - position)), max(worst[1], abs(yaw(q)))]
        return worst

    run.frame = 0
    return odometry, run


def test_the_single_markers_stand_in_when_motive_does_not_track_the_body(tmp_path):
    odometry, run = marker_run(tmp_path)
    run(3.0)
    assert odometry.fallback.ready and odometry.counts["from_markers"] == 0  # Motive's poses are taken while it tracks
    # as on the robot: one marker pulled aside by a reflection, and Motive gives the body up
    worst = run(6.0, tracked=False, pulled={4: np.array([-0.016, -0.003, 0.004])})
    assert odometry.is_valid and worst[0] < 0.015 and worst[1] < np.radians(3.0)
    assert odometry.counts["from_markers"] == odometry.counts["untracked"] == 750
    assert run(3.0, tracked=False, seen=(0, 2, 3))[0] < 0.015 and odometry.is_valid  # hands over two of them
    # with two markers there is nothing to check a pose with
    run(1.0, tracked=False, seen=(0, 2))
    assert not odometry.is_valid
    run(1.0, tracked=False, seen=())
    # in view again, it is found again, without Motive
    run(0.5, tracked=False)
    assert odometry.is_valid and run(1.0, tracked=False)[0] < 0.015
    run(1.0)
    assert odometry.is_valid and any("single markers" in line for line in odometry.problems())
    assert odometry.describe()["markers"]["ready"]


def test_a_marker_model_that_does_not_fit_the_rigid_body_is_not_used(tmp_path):
    odometry, run = marker_run(tmp_path, model=MARKERS + np.array([0.0, 0.03, 0.0]))  # made again, its pivot elsewhere
    run(4.0)
    assert not odometry.fallback.ready
    run(1.0, tracked=False)
    assert not odometry.is_valid and odometry.counts["from_markers"] == 0
    assert any("does not fit" in line for line in odometry.problems())


def test_a_reflection_beside_a_marker_stays_out_of_the_marker_model():
    """The rigid body was made with a reflection in place of its sixth marker, and Motive's label
    jumps between the two; the reflection wanders."""
    rng, frames = np.random.default_rng(1), []
    real, ghost = np.array([-0.075, -0.045, -0.018]), np.array([-0.100, -0.045, -0.006])
    for n in range(1500):
        q = multiply(yaw_quaternion(0.001 * n), from_rotation_vector(np.radians([5 * np.sin(n / 40), 6 * np.sin(n / 60), 0.0])))
        place = np.array([0.001 * n, 0.0, 0.7])
        sixth = real if n % 3 else ghost + rng.normal(0, 0.006, 3)
        inside = np.array([*MARKERS, sixth])
        frame = natnet.Frame(n, [natnet.Body(84, place, q, error=0.002)])
        frame.points = np.array([place + rotate(q, p) + rng.normal(0, 2e-4, 3) for p in inside] + [[3.0, 2.0, 2.7]])
        frame.labels = np.array([(84 << 16) + k + 1 for k in range(6)] + [50001])
        frames.append(frame)
    points = model_from_frames(frames, 84).points
    for marker in MARKERS:
        assert np.linalg.norm(points - marker, axis=1).min() < 1e-3
    assert np.linalg.norm(points - ghost, axis=1).min() > 0.015
    with pytest.raises(ValueError, match="Labeled Markers"):
        model_from_frames(frames, 5)


def test_a_network_pause_is_a_loss_and_its_old_frames_do_not_move_the_estimate():
    source, clock = FakeSource(), Clock()
    odometry = MocapOdometry(MocapSettings(body_id=4, imu_offset=(0.0, 0.0, 0.0)), source=source, clock=clock,
                             start=False)
    q = np.array([1.0, 0, 0, 0])

    def pose(t):  # 0.5 m/s forward
        return np.array([0.5 * (t - 100.0), 0.0, 0.78])

    def advance(seconds, delivered):
        for _ in range(int(seconds * 500)):
            clock.t += 0.002
            odometry.add_imu(clock.t, -GRAVITY, np.zeros(3))
            if round(clock.t * 500) % 4 == 0:
                body = natnet.Body(4, pose(clock.t), q)
                held.append(stamped(len(held), clock.t, latency=0.0, bodies=[body]))
            if delivered:
                source.frames.extend(held[advance.sent:])
                advance.sent = len(held)
                odometry.poll()

    held, advance.sent = [], 0
    advance(1.0, delivered=True)
    odometry.update()
    assert odometry.is_valid and odometry.lost_for < 0.01
    advance(2.0, delivered=False)
    odometry.update()
    assert not odometry.is_valid and odometry.lost_for == pytest.approx(2.0, abs=0.01)
    odometry.set_zero()  # the operator's reset during a loss takes the last pose, not a dead-reckoned one
    before = odometry.world_position
    advance(0.002, delivered=True)  # 2 s of frames at once
    odometry.update()
    assert odometry.is_valid and odometry.counts["too_late"] > 150 and odometry.longest_wait == pytest.approx(2.0, abs=0.01)
    np.testing.assert_allclose(odometry.world_position, pose(clock.t), atol=0.005)
    assert odometry.world_position[0] - before[0] == pytest.approx(1.0, abs=0.02)
    advance(0.1, delivered=True)
    odometry.update()
    np.testing.assert_allclose(odometry.lin_vel, [0.5, 0, 0], atol=0.03)
    assert any("waited up to" in p for p in odometry.problems())


def test_odometry_names_a_missing_rigid_body_and_counts_skipped_frames():
    source, clock = FakeSource(), Clock()
    odometry = MocapOdometry(MocapSettings(body_id=4), source=source, clock=clock, start=False)
    body = natnet.Body(9, np.zeros(3), np.array([1.0, 0, 0, 0]))
    source.frames = [natnet.Frame(n, [body]) for n in (10, 11, 14)]
    odometry.poll()
    assert odometry.counts["skipped"] == 2 and odometry.counts["absent"] == 3
    assert any("Streaming ID 4" in p and "9" in p for p in odometry.problems())
    assert not odometry.wait_for_pose(0.0)


def test_odometry_receives_from_its_thread_and_closes():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    odometry = MocapOdometry(MocapSettings(body_id=2, local_ip="127.0.0.1", data_port=port))
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for n in range(1, 6):
                body = natnet.Body(2, np.array([0.3, -0.2, 0.79]), np.array([1.0, 0, 0, 0]))
                sender.sendto(natnet.frame_packet(n, [body]), ("127.0.0.1", port))
                time.sleep(0.01)
        assert odometry.wait_for_pose(2.0)
        np.testing.assert_allclose(odometry.world_position, [0.3, -0.2, 0.79], atol=1e-3)
    finally:
        odometry.close()
    assert odometry.counts["frames"] == 5


def test_odometry_keeps_the_other_rigid_bodies_with_their_speed():
    source, clock = FakeSource(), Clock()
    source.frequency = 10_000_000  # Motive's timestamp clock, not its frame rate
    odometry = MocapOdometry(MocapSettings(body_id=4), source=source, clock=clock, start=False)
    robot = natnet.Body(4, np.array([0.0, 0.0, 0.79]), np.array([1.0, 0, 0, 0]))
    for n in range(1, 6):
        ball = natnet.Body(7, np.array([0.05 * n, 0.0, 1.0]), np.array([1.0, 0, 0, 0]), tracked=n != 3)
        resting = natnet.Body(8, np.array([1.0, 1.0, 0.1]), np.array([1.0, 0, 0, 0]))
        frame = natnet.Frame(n, [robot, ball, resting])
        frame.timestamp = 0.01 * n  # 100 Hz; the frames all arrive in one burst
        source.frames.append(frame)
    odometry.poll()
    ball, resting = odometry.others[7], odometry.others[8]
    assert (ball.frames, ball.tracked, ball.number) == (5, 4, 5)
    np.testing.assert_allclose(ball.position, [0.25, 0.0, 1.0])
    assert ball.speed == pytest.approx(5.0)  # 5 cm per 10 ms frame, also across the untracked frame
    assert ball.take_peak() == pytest.approx(5.0) and ball.peak_speed == 0.0
    assert resting.speed == 0.0 and odometry.other_bodies == {7, 8}
    back = natnet.Frame(30, [natnet.Body(7, np.array([2.0, 0.0, 1.0]), np.array([1.0, 0, 0, 0]))])
    back.timestamp = 0.30  # tracked again 0.25 s later, 1.75 m away
    source.frames.append(back)
    odometry.poll()
    assert ball.speed == 0.0 and ball.peak_speed == 0.0
    assert odometry.describe()["other_body_frames"] == {"7": {"frames": 6, "tracked": 5},
                                                       "8": {"frames": 5, "tracked": 5}}


def test_the_raw_log_keeps_every_body_at_the_full_rate(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    raw = tmp_path / "run" / "natnet.raw"
    odometry = MocapOdometry(MocapSettings(body_id=2, local_ip="127.0.0.1", data_port=port, raw_log=str(raw)))
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for n in range(1, 9):
                robot = natnet.Body(2, np.array([0.3, -0.2, 0.79]), np.array([1.0, 0, 0, 0]))
                ball = natnet.Body(5, np.array([0.1 * n, 0.0, 1.2]), np.array([1.0, 0, 0, 0]))
                sender.sendto(natnet.frame_packet(n, [robot, ball], markers=[(0.0, 2.0, 0.03)]),
                              ("127.0.0.1", port))
                time.sleep(0.01)
        assert odometry.wait_for_pose(2.0)
        deadline = time.monotonic() + 2.0
        while odometry.counts["frames"] < 8 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        odometry.close()
    assert odometry.describe()["raw_log"] == {"path": str(raw), "packets": 8}
    bodies, markers = natnet.raw_log_bodies(raw)
    assert sorted(bodies) == [2, 5]
    np.testing.assert_array_equal(bodies[5]["frame"], np.arange(1, 9))
    np.testing.assert_allclose(bodies[5]["position"][:, 0], 0.1 * np.arange(1, 9), atol=1e-6)
    assert bodies[5]["tracked"].all() and np.all(np.diff(bodies[5]["received"]) >= 0)
    assert len(markers) == 8 and markers[0][2].shape == (1, 3)


def test_a_frame_carries_motives_timestamp():
    frame = natnet.parse(natnet.frame_packet(3, timestamp=12.345))
    assert frame.timestamp == pytest.approx(12.345)


def test_born_place_alignment_matches_robojudo():
    """The same frame RoboJuDo's TransformAlignment(yaw_only=True, xy_only=True) gives."""
    scipy_rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    source, clock = FakeSource(), Clock()
    odometry = MocapOdometry(MocapSettings(body_id=4, imu_offset=(0.0, 0.0, 0.0)), source=source, clock=clock,
                             start=False)
    born = normalize(multiply(yaw_quaternion(0.7), from_rotation_vector([0.05, -0.03, 0.0])))
    feed(odometry, source, clock, position=np.array([1.5, -0.5, 0.8]), quaternion=born, velocity=np.zeros(3),
         seconds=0.3)
    odometry.set_zero()
    later = normalize(multiply(yaw_quaternion(1.1), from_rotation_vector([0.0, 0.08, 0.0])))
    feed(odometry, source, clock, position=np.array([2.0, 0.3, 0.75]), quaternion=later, velocity=np.zeros(3),
         seconds=0.6)
    odometry.update()

    euler = scipy_rotation.from_quat(born[[1, 2, 3, 0]]).as_euler("xyz")
    euler[:2] = 0.0
    base = scipy_rotation.from_euler("xyz", euler)
    expected_pos = base.inv().apply(np.array([2.0, 0.3, 0.75]) - np.array([1.5, -0.5, 0.0]))
    expected_quat = (base.inv() * scipy_rotation.from_quat(later[[1, 2, 3, 0]])).as_quat()
    np.testing.assert_allclose(odometry.pos, expected_pos, atol=2e-3)
    np.testing.assert_allclose(np.abs(odometry.quat @ expected_quat), 1.0, atol=1e-5)
