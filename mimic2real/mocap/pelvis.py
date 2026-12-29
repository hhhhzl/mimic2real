"""The pelvis's position and linear velocity, from motion capture and the IMU.

Adapted from our internal deployment code (``deploy/perception/body.py``, commit
2a192637): the same filter, without its message bus, and safe to call from three threads
(the motion-capture receiver, the robot's low-state handler and the control loop).

- Position and linear velocity: a Kalman filter driven by the IMU's acceleration (its
  specific force turned to world axes, gravity added back, the lever arm's centripetal part
  taken out) and corrected by the pelvis positions motion capture measures (the rigid
  body's pose carried to the pelvis frame by its mount). Without IMU samples it falls back
  to a constant-velocity model with more process noise.
- Orientation: the newest measured one, carried on with the gyro.

The filter holds the state at the last capture; ``estimate(now)`` carries a copy of it to
``now`` through the IMU samples since, which takes the motion-capture latency out. IMU and
capture times must share a clock (``time.monotonic()`` of this host).

``add_imu`` runs in the robot's low-state handler (250 times a second on the robot), beside
the DDS decoding, so it only appends the raw sample to a bounded deque (no lock, no numpy): any
work there holds the interpreter lock and, in a test against the DDS simulator, stalled
the control program's start for minutes. The samples are converted when a capture or an
estimate uses them.

In simulation with 1 mm capture noise at 100 Hz and 6.7 ms latency, the deployment code's
estimate was off by 1.3 mm in position and 0.032 m/s in velocity; without the IMU the
velocity error was 0.2 m/s.
"""

from __future__ import annotations

import bisect
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from mimic2real.mocap.filters import PointFilter
from mimic2real.mocap.rotations import IDENTITY, from_rotation_vector, multiply, normalize

GRAVITY = np.array([0.0, 0.0, -9.81])
# The pelvis IMU of the 29-DoF G1 in the pelvis frame (site imu_in_pelvis of
# g1_29dof_rev_1_0.xml and unitree_mujoco's g1_29dof.xml).
G1_PELVIS_IMU_OFFSET = (0.04525, 0.0, -0.08339)


@dataclass(frozen=True)
class PelvisSettings:
    mount_offset: tuple = (0.0, 0.0, 0.0)  # the pelvis origin in the rigid body's frame (m)
    mount_rotation: tuple = tuple(IDENTITY)  # the pelvis frame in the rigid body's frame (wxyz)
    imu_offset: tuple = G1_PELVIS_IMU_OFFSET  # the IMU in the pelvis frame (m)
    imu_rotation: tuple = tuple(IDENTITY)  # the IMU frame in the pelvis frame (wxyz)
    position_std: float = 0.001  # m, one motion-capture position
    imu_noise: float = 0.2  # m/s^2 per sqrt(Hz): process noise with the IMU
    acceleration_noise: float = 0.8  # m/s^2 per sqrt(Hz): without it
    velocity_std: float = 1.0  # m/s, before the second measurement
    imu_history: int = 250  # IMU samples kept (1 s at the low-state reader's 250 Hz)
    restart_gap: float = 0.5  # s between captures after which the filter starts again from the new one


@dataclass(frozen=True)
class PelvisEstimate:
    time: float  # the time it holds for
    position: np.ndarray  # [3] world, m
    quaternion: np.ndarray  # [4] wxyz, the pelvis frame in the world
    linear_velocity: np.ndarray  # [3] world, m/s
    captured: float  # capture time of the newest tracked pose
    received: float  # when that pose arrived
    frame: int  # Motive's frame number of that pose


class PelvisEstimator:
    def __init__(self, settings: PelvisSettings | None = None):
        self.settings = settings or PelvisSettings()
        self.filter: PointFilter | None = None  # the state at the last capture
        self.quaternion = None  # the pelvis's, at the last capture
        self.captured = self.received = None
        self.frame = -1
        self.imu: deque = deque(maxlen=self.settings.imu_history)  # (stamp, force, gyro) as received
        self._lock = threading.Lock()  # captures and estimates; add_imu does not take it

    def mount(self, position, quaternion):
        """The pelvis pose from the rigid body's."""
        s = self.settings
        quaternion = normalize(quaternion)
        return (
            np.asarray(position, np.float64) + _matrix(quaternion) @ np.asarray(s.mount_offset, np.float64),
            normalize(multiply(quaternion, s.mount_rotation)),
        )

    # IMU -------------------------------------------------------------------

    def add_imu(self, stamp, specific_force, gyro):
        """One IMU sample in the IMU's own axes: specific force (m/s^2, +9.81 up at rest)
        and angular velocity (rad/s), in time order. Kept as given; see the module docstring."""
        self.imu.append((stamp, specific_force, gyro))

    def _samples(self):
        """The IMU samples, oldest first (a copy: ``list`` of a deque runs without
        releasing the interpreter lock, so ``add_imu`` cannot change it meanwhile)."""
        return list(self.imu)

    def _pelvis_axes(self, vector):
        return _matrix(self.settings.imu_rotation) @ np.asarray(vector, np.float64)

    def _accelerations(self, samples):
        """The pelvis origin's world acceleration from each IMU sample (IMU axes), at once:
        specific force turned to world axes, gravity added back, the lever arm's centripetal
        part taken out, all with the orientation of the last capture."""
        world = _matrix(self.quaternion)
        imu_to_world = world @ _matrix(self.settings.imu_rotation)
        offset = world @ np.asarray(self.settings.imu_offset, np.float64)
        force = np.array([sample[1] for sample in samples], np.float64) @ imu_to_world.T
        omega = np.array([sample[2] for sample in samples], np.float64) @ imu_to_world.T
        return force + GRAVITY - _cross(omega, _cross(omega, offset))

    def _carry(self, filter_, time, samples):
        """``filter_`` moved to ``time`` through the IMU samples: each sample's acceleration
        holds from its stamp to the next one's (the first one also before its stamp)."""
        s = self.settings
        if time <= filter_.time:
            return
        if not samples:
            filter_.predict(time, noise=s.acceleration_noise)
            return
        stamps = [sample[0] for sample in samples]
        first = max(0, bisect.bisect_right(stamps, filter_.time + 1e-12) - 1)
        last = max(first + 1, bisect.bisect_left(stamps, time - 1e-12))
        accelerations = self._accelerations(samples[first:last])
        for k, acceleration in zip(range(first, last), accelerations, strict=True):
            end = stamps[k + 1] if k + 1 < last else time
            filter_.predict(min(end, time), acceleration, s.imu_noise)
        filter_.predict(time, accelerations[-1], s.imu_noise)

    # Capture ---------------------------------------------------------------

    def add_capture(self, captured, received, frame, position, quaternion):
        """One tracked pose of the rigid body: captured at ``captured`` (this host's clock,
        latency taken out), arrived at ``received``."""
        s = self.settings
        position, quaternion = self.mount(position, quaternion)
        with self._lock:
            if self.filter is None or captured - self.filter.time > s.restart_gap:
                self.filter = PointFilter.start(
                    position, captured, position_std=s.position_std, velocity_std=s.velocity_std
                )
            else:
                self._carry(self.filter, captured, self._samples())
                self.filter.update(position, s.position_std)
            self.quaternion = quaternion
            self.captured, self.received, self.frame = float(captured), float(received), int(frame)

    def estimate(self, now) -> PelvisEstimate | None:
        """The pelvis at ``now``, or None before the first tracked pose."""
        with self._lock:
            if self.filter is None:
                return None
            samples = self._samples()
            gyro = self._pelvis_axes(samples[-1][2]) if samples else np.zeros(3)
            ahead = max(0.0, now - self.filter.time)
            quaternion = normalize(multiply(self.quaternion, from_rotation_vector(gyro * ahead)))
            carried = self.filter.copy()
            self._carry(carried, now, samples)
            return PelvisEstimate(
                time=float(now),
                position=carried.x[:3].copy(),
                quaternion=quaternion,
                linear_velocity=carried.x[3:].copy(),
                captured=self.captured,
                received=self.received,
                frame=self.frame,
            )


def _matrix(q):
    """The rotation matrix of the unit quaternion ``q`` (wxyz)."""
    w, x, y, z = (float(c) for c in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _cross(a, b):
    """``np.cross`` for vectors in the last axis, without its overhead (~0.1 ms a call)."""
    return np.stack((
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ), axis=-1)
