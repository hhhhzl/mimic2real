"""Motion capture as the robot's odometry: the pelvis position and linear velocity a
RoboJuDo environment reads, with the interface of RoboJuDo's ``ZedOdometry``.

A thread receives Motive's NatNet stream and feeds the rigid body's tracked poses into a
``PelvisEstimator``; the robot environment feeds it the pelvis IMU from every low-state
message (``add_imu``). ``update()``, once per control tick, takes the estimate at that
moment and gives it in RoboJuDo's conventions:

- ``pos``: the pelvis position in the born-place frame (``set_zero``: the pelvis's heading
  and floor position at that moment become the x axis and the origin; the height stays
  measured from Motive's floor), as RoboJuDo's ``TransformAlignment(yaw_only=True,
  xy_only=True)`` does for the other odometry sources;
- ``lin_vel``: the pelvis linear velocity in pelvis axes;
- ``quat``: the pelvis orientation in the born-place frame, x y z w.

``world_position`` and ``world_quaternion`` keep the estimate in Motive's frame, for the
record. ``is_valid`` is False before the first tracked pose and when the newest one was
captured more than ``timeout`` seconds ago; until then the estimate is carried on with the
IMU. The capture time comes from Motive's own stamps (``capture_clock``), so a frame that
waited in the network counts as old, however recently it arrived.

A tracked pose is not always a right one: markers that lie nearly symmetric, or one that moved,
let Motive fit the rigid body upside down or turned, with "tracked" still set. So every pose is
compared with the pelvis IMU's orientation at its capture time. When the tilt differs by more
than ``imu_tilt_limit`` or the heading, relative to the IMU's, has jumped by more than
``imu_heading_limit`` since the last orientation taken, the orientation is not Motive's but the
IMU's, turned to the heading of that last one. The position is still taken: a body turned over in
place keeps its centre, and only the way from there to the pelvis went wrong. A pose that also
moved further than the pelvis can, or that has nothing before it to go by, is left out like an
untracked one.

Motive also stops tracking while most markers are in view, when one of them does not fit. With
``settings.markers`` (the markers' places in the rigid body) such frames are solved here from the
single markers and the IMU (``markers.MarkerFallback``), and only then: a pose Motive tracks is taken as
above. The stream must carry Motive's labeled and unlabeled markers.

The other rigid bodies in the stream (the balls, say) are kept too: ``others`` holds each
one's newest pose, its frame counts and its speed. With ``settings.raw_log`` every packet is
written as received (``natnet.RawLog``), so all bodies and loose markers can be read back at
Motive's full rate (``natnet.raw_log_bodies``); its receive times use this object's clock. With
``settings.forward_to`` every packet also goes to another program, which reads it as from a relay
(``server=None``).

This module imports only numpy and the standard library.
"""

from __future__ import annotations

import bisect
import logging
import math
import select
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from mimic2real.mocap import natnet
from mimic2real.mocap.capture_clock import CaptureClock
from mimic2real.mocap.markers import MarkerFallback, MarkerModel
from mimic2real.mocap.pelvis import G1_PELVIS_IMU_OFFSET, PelvisEstimator, PelvisSettings
from mimic2real.mocap.rotations import IDENTITY, conjugate, multiply, normalize, rotate, yaw

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MocapSettings:
    body_id: int  # the G1 rigid body's Streaming ID in Motive
    server: str | None = None  # Motive's address; None: listen for tools/natnet_relay.py only
    local_ip: str = "0.0.0.0"  # this host's address on Motive's network
    multicast: str | None = None  # Motive's multicast group; None: unicast (or relayed)
    data_port: int = natnet.DATA_PORT
    command_port: int = natnet.COMMAND_PORT
    mount_offset: tuple = (0.0, 0.0, 0.0)  # the pelvis origin in the rigid body's frame (m)
    mount_rotation: tuple = tuple(IDENTITY)  # the pelvis frame in the rigid body's frame (wxyz)
    imu_offset: tuple = G1_PELVIS_IMU_OFFSET  # the pelvis IMU in the pelvis frame (m)
    imu_rotation: tuple = tuple(IDENTITY)  # the IMU frame in the pelvis frame (wxyz)
    position_std: float = 0.001  # m, one motion-capture position
    timeout: float = 0.2  # s since the capture of the newest tracked pose: not valid
    stop_on_loss: float | None = None  # s a policy may run without a tracked pose before the environment stops the robot
    wait: float = 5.0  # s the environment waits for the first tracked pose
    imu_tilt_limit: float | None = 15.0  # deg between a pose's tilt and the IMU's; more: the IMU's is taken (None: no check)
    imu_heading_limit: float | None = 20.0  # deg the heading may jump against the IMU's between orientations taken
    markers: str | None = None  # file of tools/mocap_marker_model.py: stand in for Motive when it does not track the body
    raw_log: str | None = None  # file for every NatNet packet as received: all rigid bodies and markers
    forward_to: str | None = None  # HOST:PORT that also gets every packet: Motive or a relay sends to one program only

    def pelvis_settings(self) -> PelvisSettings:
        names = {f.name for f in fields(PelvisSettings)}
        return PelvisSettings(**{k: getattr(self, k) for k in names if hasattr(self, k)})


TOO_LATE = 0.5  # s: frames older than this on arrival are counted and left out
WAITED = 0.05  # s: a frame that waited this long in the network counts as delayed
IMU_NEAR = 0.05  # s: a pose is compared with the IMU only if a sample this close to its capture is kept
MOVES = (0.03, 2.0)  # m, m/s: a pose the IMU speaks against is this near the one before it, or is left out
OTHER_SPEED_GAP = 0.1  # s: an other body's speed only between tracked poses this close


@dataclass
class OtherBody:
    """A rigid body in the stream other than the robot's."""

    frames: int = 0  # frames that carried it
    tracked: int = 0  # of those, frames with it tracked
    number: int = -1  # Motive's frame number of its newest tracked pose
    received: float = math.nan  # when that frame arrived (the odometry's clock)
    timestamp: float = math.nan  # that frame's time on Motive's clock (s)
    position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))  # m, Motive's frame
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))  # wxyz
    speed: float = 0.0  # m/s between its last two tracked poses (0 if over 0.1 s apart), Motive's clock
    peak_speed: float = 0.0  # m/s, the highest ``speed`` since ``take_peak``

    def take_peak(self):
        peak, self.peak_speed = self.peak_speed, 0.0
        return peak


def _yaw_quaternion(q):
    half = 0.5 * yaw(q)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)])


class MocapOdometry:
    """See the module docstring. ``source``: anything with ``open()``, ``poll(now)`` (frames
    that arrived, without blocking), ``close()``, and optionally ``sockets()`` to wait on;
    a ``natnet.NatNetSource`` from ``settings`` by default."""

    def __init__(self, settings: MocapSettings, *, source=None, clock=time.monotonic, start=True):
        self.settings = settings
        self.clock = clock
        self.estimator = PelvisEstimator(settings.pelvis_settings())
        self.raw = self.forward = None
        if source is None:
            taps = []
            if settings.raw_log:
                Path(settings.raw_log).parent.mkdir(parents=True, exist_ok=True)
                self.raw = natnet.RawLog(settings.raw_log)
                taps.append(self.raw.write)
            if settings.forward_to:
                self.forward = natnet.Forwarder(settings.forward_to)
                taps.append(self.forward.write)
            source = natnet.NatNetSource(
                settings.local_ip,
                settings.server,
                multicast=settings.multicast,
                data_port=settings.data_port,
                command_port=settings.command_port,
                tap=(lambda received, packet: [tap(received, packet) for tap in taps]) if taps else None,
                clock=clock,
            )
        self.source = source
        self.capture_clock = CaptureClock()
        self.counts = {"frames": 0, "skipped": 0, "untracked": 0, "absent": 0, "errors": 0, "delayed": 0, "too_late": 0,
                       "against_imu": 0, "against_imu_left_out": 0, "from_markers": 0}
        self.fallback = MarkerFallback(MarkerModel.load(settings.markers), settings.mount_rotation) if settings.markers else None
        self.longest_wait = 0.0  # s the longest a frame waited in the network
        self.others: dict[int, OtherBody] = {}
        self._imu_orientations: deque = deque(maxlen=250)  # (stamp, wxyz) as received
        self._heading = None  # rad from the IMU's heading to the captured one, at the last orientation taken
        self._last_taken = None  # (capture time, position) of the rigid body's last pose taken
        self._disagreeing = False
        self.largest_disagreement = {"tilt": 0.0, "heading": 0.0}  # deg, over the orientations not taken
        self._last_number = None
        self._latencies: list[float] = []
        self._zero = None  # (inverse yaw quaternion, floor position) of the born place
        self._valid = False
        self._lost_for = math.inf
        self._needed_since = -math.inf  # when the policy began to need the pose; None: it does not now
        self._estimate = None
        self._pos = np.zeros(3)
        self._lin_vel = np.zeros(3)
        self._quat = np.array([0.0, 0.0, 0.0, 1.0])
        self._stop = threading.Event()
        self._thread = None
        if start:
            self.start()

    # Receiving -------------------------------------------------------------

    def start(self):
        self.source.open()
        self._thread = threading.Thread(target=self._receive, name="mocap", daemon=True)
        self._thread.start()

    def _receive(self):
        sockets = getattr(self.source, "sockets", None)
        while not self._stop.is_set():
            try:
                self.poll()
            except Exception as exc:  # keep receiving; counted and logged
                self.counts["errors"] += 1
                logger.error(f"[MocapOdometry] receiving failed: {type(exc).__name__}: {exc}")
                time.sleep(0.1)
            waitable = [s for s in sockets() if s is not None] if sockets else []
            if waitable:
                select.select(waitable, [], [], 0.005)
            else:
                time.sleep(0.001)

    def poll(self):
        """Read what has arrived (the receiver thread calls this)."""
        now = self.clock()
        for frame in self.source.poll(now):
            self._take(frame, now if frame.received is None else frame.received)

    def _take(self, frame, received):
        self.counts["frames"] += 1
        if self._last_number is not None and frame.number > self._last_number + 1:
            self.counts["skipped"] += frame.number - self._last_number - 1
        self._last_number = frame.number
        captured = self.capture_clock.captured(frame, received)
        waited = self.capture_clock.waited
        self.longest_wait = max(self.longest_wait, waited)
        self.counts["delayed"] += waited > WAITED
        body = None
        for b in frame.bodies:
            if b.id == self.settings.body_id:
                body = b
            else:
                self._take_other(b, frame, received)
        if body is None or not body.tracked:
            self.counts["absent" if body is None else "untracked"] += 1
            self._take_markers(frame, captured, received)
            return
        if len(self._latencies) < 100_000:
            self._latencies.append(frame.latency)
        if received - captured > TOO_LATE:  # a pause's backlog: only its end is worth the time it takes
            self.counts["too_late"] += 1
            return
        quaternion = self._checked_orientation(captured, body.quaternion)
        if quaternion is not body.quaternion:
            self.counts["against_imu"] += 1
            if quaternion is None or not self._could_have_moved(captured, body.position):
                self.counts["against_imu_left_out"] += 1
                self._take_markers(frame, captured, received)
                return
        elif self.fallback is not None and self._heading is not None:
            imu = self._imu_at(captured)
            if imu is not None:
                self.fallback.follow(captured, body.position, normalize(quaternion), self._heading, frame.points, imu)
        self._last_taken = (captured, body.position)
        self.estimator.add_capture(captured, received, frame.number, body.position, quaternion)

    def _take_markers(self, frame, captured, received):
        """The rigid body's pose from the frame's single markers, where Motive gives none."""
        if self.fallback is None or received - captured > TOO_LATE:
            return
        imu = self._imu_at(captured)
        pose = None if imu is None else self.fallback.solve(captured, frame.points, imu)
        if pose is None:
            return
        self.counts["from_markers"] += 1
        self._last_taken = (captured, pose[0])
        self.estimator.add_capture(captured, received, frame.number, *pose)

    def _imu_at(self, captured):
        """The pelvis's orientation by its IMU (wxyz) at ``captured``, or None without a sample near it."""
        samples = list(self._imu_orientations)  # a copy: the low-state handler appends meanwhile
        if not samples:
            return None
        k = bisect.bisect_left(samples, captured, key=lambda sample: sample[0])
        stamp, imu = min(samples[max(0, k - 1):k + 1], key=lambda sample: abs(sample[0] - captured))
        if abs(stamp - captured) > IMU_NEAR or not np.linalg.norm(imu) > 0.5:
            return None
        return multiply(normalize(imu), conjugate(np.asarray(self.settings.imu_rotation, np.float64)))

    def _could_have_moved(self, captured, position):
        """Whether the rigid body can have come to ``position`` from its last pose taken."""
        if self._last_taken is None:
            return False
        gap = captured - self._last_taken[0]
        near, speed = MOVES
        return gap <= self.settings.timeout and np.linalg.norm(position - self._last_taken[1]) <= near + speed * gap

    def _checked_orientation(self, captured, quaternion):
        """The rigid body's orientation to take (see the module docstring): ``quaternion`` itself when
        it fits the IMU's at the capture time or there is none to compare with; else the IMU's with
        the last heading taken, or None before the first."""
        s = self.settings
        imu = self._imu_at(captured)
        if imu is None:
            return quaternion
        pelvis = normalize(multiply(normalize(quaternion), s.mount_rotation))
        w, x, y, z = multiply(pelvis, conjugate(imu))
        tilt = 2.0 * math.degrees(math.atan2(math.hypot(x, y), math.hypot(w, z)))
        heading = 2.0 * math.atan2(z, w)
        jump = 0.0 if self._heading is None else abs(math.degrees(math.remainder(heading - self._heading, math.tau)))
        agrees = ((s.imu_tilt_limit is None or tilt <= s.imu_tilt_limit)
                  and (s.imu_heading_limit is None or jump <= s.imu_heading_limit))
        if agrees:
            self._heading = heading
        else:
            largest = self.largest_disagreement
            largest["tilt"], largest["heading"] = max(largest["tilt"], tilt), max(largest["heading"], jump)
        if agrees == self._disagreeing:
            self._disagreeing = not agrees
            if agrees:
                logger.info("[MocapOdometry] the rigid body's orientation agrees with the IMU's again")
            else:
                logger.warning(f"[MocapOdometry] the rigid body's orientation is off the IMU's (tilt {tilt:.0f} deg, "
                               f"heading jump {jump:.0f} deg): the IMU's is taken until it agrees again")
        if agrees:
            return quaternion
        if self._heading is None:
            return None
        turn = np.array([math.cos(0.5 * self._heading), 0.0, 0.0, math.sin(0.5 * self._heading)])
        return multiply(multiply(turn, imu), conjugate(np.asarray(s.mount_rotation, np.float64)))

    def _take_other(self, b, frame, received):
        other = self.others.get(b.id)
        if other is None:
            other = self.others[b.id] = OtherBody()
        other.frames += 1
        if not b.tracked:
            return
        other.tracked += 1
        if other.number >= 0 and frame.number > other.number:
            dt = frame.timestamp - other.timestamp  # Motive's clock; arrival times jitter over a network
            if not dt > 0:
                dt = received - other.received
            if 0 < dt <= OTHER_SPEED_GAP:
                other.speed = float(np.linalg.norm(b.position - other.position)) / dt
                other.peak_speed = max(other.peak_speed, other.speed)
            else:  # back after an occlusion: where it went meanwhile is unknown
                other.speed = 0.0
        other.number, other.received, other.timestamp = frame.number, received, frame.timestamp
        other.position, other.quaternion = b.position, b.quaternion

    @property
    def other_bodies(self) -> set[int]:
        """Streaming IDs of the other rigid bodies seen so far."""
        return set(self.others)

    def add_imu(self, stamp, specific_force, gyro, quaternion=None):
        """One pelvis IMU sample (the robot environment's low-state handler calls this, 250
        times a second: it only stores the sample). ``quaternion``: the IMU's own orientation,
        wxyz; without it the captured poses are not checked."""
        self.estimator.add_imu(stamp, specific_force, gyro)
        if quaternion is not None:
            self._imu_orientations.append((stamp, quaternion))

    # The control loop ------------------------------------------------------

    def update(self, now=None):
        now = self.clock() if now is None else now
        estimate = self.estimator.estimate(now)
        self._lost_for = math.inf if estimate is None else max(0.0, now - estimate.captured)
        self._valid = self._lost_for <= self.settings.timeout
        if not self._valid:
            return
        self._estimate = estimate
        q = estimate.quaternion
        if self._zero is None:
            position, quaternion = estimate.position, q
        else:
            inverse, origin = self._zero
            position = rotate(inverse, estimate.position - origin)
            quaternion = normalize(multiply(inverse, q))
        self._pos = position
        self._quat = np.array([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
        self._lin_vel = rotate(conjugate(q), estimate.linear_velocity)

    def set_zero(self):
        """Make the current pelvis heading and floor position the born place."""
        self.update()
        estimate = self._estimate
        if estimate is None:
            logger.error("[MocapOdometry] set_zero: no tracked pose yet; the born place stays Motive's origin")
            return
        if not self._valid:
            logger.warning(f"[MocapOdometry] set_zero: no tracked pose for {self._lost_for:.1f} s; "
                           "the born place is the last one")
        origin = estimate.position.copy()
        origin[2] = 0.0
        self._zero = (conjugate(_yaw_quaternion(estimate.quaternion)), origin)
        logger.info(f"[MocapOdometry] born place: {np.round(origin[:2], 3)} m, "
                    f"heading {np.degrees(yaw(estimate.quaternion)):.1f} deg")
        self.update()

    def wait_for_pose(self, seconds):
        """True once a tracked pose has arrived, waiting up to ``seconds``."""
        deadline = self.clock() + seconds
        while self.clock() < deadline:
            self.update()
            if self._valid:
                return True
            time.sleep(0.01)
        return False

    @property
    def is_valid(self):
        return self._valid

    @property
    def lost_for(self):
        """Seconds from the capture of the newest tracked pose to the last ``update``."""
        return self._lost_for

    def needed(self, needed):
        """Say, once a tick, whether a policy that needs the pose runs. While none does, a loss is
        harmless (someone holds the robot and hides the markers), and the time before one started
        does not count towards ``stop_on_loss``. Never called: every loss counts."""
        if not needed:
            self._needed_since = None
        elif self._needed_since is None:
            self._needed_since = self.clock()

    @property
    def lost_too_long(self):
        """Whether the pose has been missing for more than ``stop_on_loss`` while it was needed."""
        limit = self.settings.stop_on_loss
        if limit is None or self._needed_since is None:
            return False
        return min(self._lost_for, self.clock() - self._needed_since) > limit

    @property
    def pos(self):
        return self._pos.copy()

    @property
    def lin_vel(self):
        return self._lin_vel.copy()

    @property
    def quat(self):
        return self._quat.copy()  # xyzw

    @property
    def world_position(self):
        """The newest valid estimate in Motive's frame (m), or None."""
        return None if self._estimate is None else self._estimate.position.copy()

    @property
    def world_quaternion(self):
        """The newest valid estimate's orientation in Motive's frame (wxyz), or None."""
        return None if self._estimate is None else self._estimate.quaternion.copy()

    @property
    def world_velocity(self):
        """The newest valid estimate's linear velocity in Motive's frame (m/s), or None."""
        return None if self._estimate is None else self._estimate.linear_velocity.copy()

    @property
    def estimate_time(self):
        """The time (this host's monotonic clock) the newest valid estimate holds for, or None."""
        return None if self._estimate is None else self._estimate.time

    @property
    def capture_age(self):
        """Seconds from the capture of the pose behind the newest valid estimate to that estimate."""
        return None if self._estimate is None else self._estimate.time - self._estimate.captured

    @property
    def frame_number(self):
        return -1 if self._estimate is None else self._estimate.frame

    def describe(self) -> dict:
        """Counts and what the source says about itself, for logs and the tick record."""
        latency = np.array(self._latencies) if self._latencies else np.zeros(0)
        out = {
            "body_id": self.settings.body_id,
            "counts": dict(self.counts),
            "other_bodies": sorted(self.other_bodies),
            "other_body_frames": {str(i): {"frames": o.frames, "tracked": o.tracked}
                                  for i, o in sorted(self.others.items())},
            "latency_ms": None if not latency.size else {
                "median": round(float(np.median(latency)) * 1e3, 2),
                "p99": round(float(np.percentile(latency, 99)) * 1e3, 2),
            },
        }
        out["longest_network_wait_ms"] = round(self.longest_wait * 1e3, 1)
        describe = getattr(self.source, "describe", None)
        if describe is not None:
            out["source"] = describe()
        if self.fallback is not None:
            out["markers"] = self.fallback.describe()
        if self.raw is not None:
            out["raw_log"] = {"path": str(self.settings.raw_log), "packets": self.raw.count}
        if self.forward is not None:
            out["forwarded"] = {"to": self.settings.forward_to, "packets": self.forward.count}
        return out

    def problems(self) -> list[str]:
        """What an operator should check, in sentences."""
        out = list(getattr(self.source, "problems", list)())
        c = self.counts
        if c["frames"] and c["absent"] == c["frames"]:
            seen = ", ".join(map(str, sorted(self.other_bodies))) or "none"
            out.append(f"No rigid body with Streaming ID {self.settings.body_id} in the stream "
                       f"(rigid bodies in it: {seen}).")
        elif c["frames"] and c["untracked"] and c["untracked"] + c["absent"] == c["frames"]:
            out.append(f"Rigid body {self.settings.body_id} is never tracked: are its markers seen?")
        if c["against_imu"]:
            largest = self.largest_disagreement
            out.append(f"Rigid body {self.settings.body_id} was turned against the pelvis IMU in {c['against_imu']} of "
                       f"{c['frames']} frames (tilt up to {largest['tilt']:.0f} deg, heading jumps up to "
                       f"{largest['heading']:.0f} deg): Motive fits it the wrong way round. The IMU's orientation was "
                       f"taken instead, and {c['against_imu_left_out']} poses were left out. Is the markers' layout "
                       "nearly symmetric, or one loose or hidden?")
        if self.fallback is not None:
            f = self.fallback
            if c["from_markers"]:
                out.append(f"Motive did not track rigid body {self.settings.body_id} in {c['from_markers']} frames that its "
                           "single markers gave the pose of: does one of them lie beside a reflection?")
            if f.counts["checks"] >= f.CHECKS and not f.ready:
                out.append(f"The marker model does not fit rigid body {self.settings.body_id} (off by up to "
                           f"{f.largest_difference[0] * 1e3:.0f} mm, {f.largest_difference[1]:.0f} deg): it did not stand in for "
                           "Motive. Was the rigid body made again? Measure it again (tools/mocap_marker_model.py).")
        if self.longest_wait > self.settings.timeout:
            out.append(f"Frames waited up to {self.longest_wait:.2f} s in the network ({c['delayed']} of {c['frames']} over "
                       f"{WAITED * 1e3:.0f} ms): the pose was lost meanwhile although the markers may have been seen.")
        return out

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.source.close()
        for tap in (self.raw, self.forward):
            if tap is not None:
                tap.close()
