"""Other motions put in while a policy plays its own.

A run starts with the config's motion (``motion_file``), say a stand, and holds its last frame when
it is over. The policy also carries a library of motions, loaded before the run. A request
(``request_motion``) replaces the reference at the next control tick by a library motion from its
first frame, which in turn holds its last frame until the next request. A library motion that ends
where it can start again, as a dodge that comes back to the stand, can follow itself.

The new motion is put where the reference is: its first frame gets the heading and the floor position
of the frame the reference would have shown, whatever the robot's own error is. Nothing is blended, so a
motion is taken only if its first frame continues the reference (``CONTINUES``); any other request
is refused with the reason. While one motion is moving, others are therefore refused, unless
made to start from just that frame.

``MotionSwitching`` is the part a policy class mixes in. ``CommandPort`` lets another process on the
same computer ask for motions and see the robot's state:

  to ``port``      {"play": "side_left", "id": 7, "time": 1234.5}
  to ``state_to``  one message per control tick (``CommandPort.publish``): the pipeline's mode, the
                   motion and frame, the motions that would be taken now, the fate of the last
                   request, the pelvis in Motive's frame and the joints

Both are JSON in one UDP datagram; ``time`` is this computer's monotonic clock (``time.monotonic()``
of any process on it). Starting and stopping the policy stays with the remote control: a request
does nothing unless the policy is running.
"""

from __future__ import annotations

import json
import logging
import math
import socket
import time
from pathlib import Path

import numpy as np

from mimic2real.deploy.official_supermimic import quat_apply, quat_conjugate, quat_multiply, yaw_quat

logger = logging.getLogger(__name__)

# How far the new motion's first frame may be from the reference it continues.
CONTINUES = {"joint_pos": 0.05, "joint_vel": 0.5, "height": 0.02, "tilt_deg": 2.0}  # rad, rad/s, m, deg


def library_files(path):
    """The motion files of ``path``: a folder's ``.npz`` files, or one file."""
    path = Path(path)
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    if not files or not all(f.is_file() for f in files):
        raise FileNotFoundError(f"no motion files (.npz) at {path}")
    return files


class Frame:
    """What one reference frame has to share with the next motion's first: joints, height, tilt."""

    __slots__ = ("joint_pos", "joint_vel", "height", "up")

    def __init__(self, joint_pos, joint_vel, root_pos, root_quat_wxyz):
        self.joint_pos = np.asarray(joint_pos, dtype=np.float64)
        self.joint_vel = np.asarray(joint_vel, dtype=np.float64)
        self.height = float(root_pos[2])
        w, x, y, z = (float(v) for v in root_quat_wxyz)
        self.up = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])  # world z, pelvis axes

    def differs(self, other, joint_names):
        """Why ``other`` does not continue this frame, or None."""
        angle, speed = np.abs(other.joint_pos - self.joint_pos), np.abs(other.joint_vel - self.joint_vel)
        tilt = math.degrees(math.acos(min(1.0, max(-1.0, float(self.up @ other.up)))))
        if angle.max() > CONTINUES["joint_pos"]:
            return f"{joint_names[int(angle.argmax())]} would jump {angle.max():.2f} rad"
        if speed.max() > CONTINUES["joint_vel"]:
            return f"{joint_names[int(speed.argmax())]} would change speed by {speed.max():.1f} rad/s"
        if abs(other.height - self.height) > CONTINUES["height"]:
            return f"the pelvis would jump {abs(other.height - self.height):.3f} m in height"
        if tilt > CONTINUES["tilt_deg"]:
            return f"the pelvis would tilt by {tilt:.1f} deg"
        return None


class MotionSwitching:
    """Mixin for a motion-tracking policy with ``self.motion`` and a frame counter ``self.timestep``.

    The policy provides ``_load_motion(path)`` (a motion with ``name`` and ``length``),
    ``_reference(motion, frame)`` (a ``Frame``), ``_put_in(motion, frame)`` (make ``motion`` the
    reference from its frame 0, where the present one is at ``frame``) and
    ``_switching_joint_names``; it calls ``_load_library`` once its own motion is loaded,
    ``_back_to_own_motion`` in ``reset`` and ``_switch`` first in ``get_observation``."""

    library: dict = {}
    _own_motion = None
    _request = None
    last_request = None  # {"id", "motion", "accepted", "reason"}

    def _load_library(self, files):
        self._own_motion = self.motion
        self.library, self._first = {}, {}
        self.motion_files = [Path(self.cfg_policy.motion_file)]
        for path in files:
            motion = self._load_motion(path)
            if motion.name in self.library:
                raise ValueError(f"two library motions are called {motion.name}")
            self.library[motion.name] = motion
            self._first[motion.name] = self._reference(motion, 0)
            self.motion_files.append(Path(path))
        self._indices = {id(m): k for k, m in enumerate([self._own_motion, *self.library.values()])}
        if self.library:
            logger.info("Motion library: %s", ", ".join(f"{m.name} ({m.length} frames)" for m in self.library.values()))

    @property
    def motion_index(self):
        """0: the run's own motion; k: the library's k-th."""
        return 0 if self._own_motion is None else self._indices[id(self.motion)]

    def _present_frame(self):
        return min(self.timestep, self.motion.length - 1)

    def request_motion(self, name, number=None):
        """Ask for library motion ``name`` at the next tick; ``last_request`` then says what became of it."""
        self._request = (name, number)

    def ready_motions(self):
        """The library motions a request would get now."""
        if not self.library:
            return []
        present = self._reference(self.motion, self._present_frame())
        return [name for name, first in self._first.items()
                if present.differs(first, self._switching_joint_names) is None]

    def _back_to_own_motion(self):
        self._request = None
        if self._own_motion is not None:
            self.motion = self._own_motion

    def _switch(self):
        """Carry out the pending request, if any."""
        if self._request is None:
            return
        (name, number), self._request = self._request, None
        frame = self._present_frame()
        if name not in self.library:
            reason = f"no motion {name} in the library"
        else:
            reason = self._reference(self.motion, frame).differs(self._first[name], self._switching_joint_names)
        self.last_request = {"id": number, "motion": name, "accepted": reason is None, "reason": reason}
        if reason is not None:
            logger.warning("Refused %s at frame %s of %s: %s", name, frame, self.motion.name, reason)
            return
        logger.info("Playing %s from frame %s of %s", name, frame, self.motion.name)
        self._put_in(self.library[name], frame)
        self.motion = self.library[name]
        self.timestep = 0


def address(text):
    """HOST:PORT, or PORT on this computer."""
    host, _, port = str(text).rpartition(":")
    return host or "127.0.0.1", int(port)


def robot_state(env, policy, mode, running, now, odometry=None):
    """What another program is told after a control tick (JSON types only). ``odometry``: a ``MocapOdometry``."""
    state = {
        "time": now,
        "mode": mode,
        "running": bool(running),
        "motion": policy.motion.name,
        "frame": policy._present_frame(),
        "length": policy.motion.length,
        "ready": policy.ready_motions() if running else [],
        "last_request": policy.last_request,
        "joint_pos": np.round(np.asarray(env.dof_pos, dtype=np.float64), 5).tolist(),
        "pelvis": None,
    }
    if odometry is not None and odometry.world_position is not None:
        state["pelvis"] = {
            "position": np.round(odometry.world_position, 5).tolist(),
            "quaternion": np.round(odometry.world_quaternion, 6).tolist(),  # wxyz
            "velocity": np.round(odometry.world_velocity, 4).tolist(),
            "time": odometry.estimate_time,
            "tracked": bool(odometry.is_valid),
        }
    return state


class CommandPort:
    """Requests from, and the robot's state to, another process on this computer."""

    OLDEST = 0.1  # s: an older request was made for a moment that is over

    def __init__(self, port, state_to, clock=time.monotonic):
        self.clock, self.state_to = clock, address(state_to)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", int(port)))  # only processes on this computer
        self.socket.setblocking(False)
        self.port = self.socket.getsockname()[1]
        self.last_refused = None
        self.unsent = 0

    def poll(self, policy, running):
        """Pass the newest waiting request on to ``policy``. ``running``: the policy has control."""
        request = None
        while True:
            try:
                packet = self.socket.recv(65536)
            except (BlockingIOError, ConnectionRefusedError):
                break
            try:
                message = json.loads(packet)
                candidate = str(message["play"]), message.get("id"), float(message["time"])
            except (ValueError, KeyError, TypeError) as exc:
                logger.warning(f"Ignored a request that could not be read: {type(exc).__name__}: {exc}")
                continue
            if request is not None:
                self._refuse(request, "a newer request came with it")
            request = candidate
        if request is None:
            return
        name, number, asked = request
        age = self.clock() - asked
        if not running:
            self._refuse(request, "the policy is not running")
        elif not -0.01 <= age <= self.OLDEST:
            self._refuse(request, f"the request is {age:.2f} s old")
        else:
            self.last_refused = None
            policy.request_motion(name, number)

    def _refuse(self, request, reason):
        self.last_refused = {"id": request[1], "motion": request[0], "accepted": False, "reason": reason}
        logger.warning(f"Refused {request[0]}: {reason}")

    def publish(self, env, policy, mode, running):
        """Send the robot's state after a control tick."""
        state = robot_state(env, policy, mode, running, self.clock(), getattr(env, "mocap_odometry", None))
        if self.last_refused is not None:
            state["last_request"] = self.last_refused
        try:
            self.socket.sendto(json.dumps(state).encode(), self.state_to)
        except OSError:  # nobody listens: the robot goes on without them
            self.unsent += 1

    def close(self):
        self.socket.close()


def reference_poses(motions, indices, frames):
    """The reference a run showed, tick by tick: ``(root_pos, root_quat_wxyz, joint_pos)``.

    ``motions``: per library index, arrays ``(root_pos, root_quat, joint_pos)``, 0 the run's own;
    ``indices``, ``frames``: the record's ``ref_motion`` and ``ref_frame``. Each motion is put where the one
    before it was, as the policy does, in the coordinates of the run's own motion."""
    heading, offset = np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)
    floor = np.array([1.0, 1.0, 0.0])
    out = [], [], []
    before = None
    for index, frame in zip(np.asarray(indices, int), np.asarray(frames, int), strict=True):
        pos, quat, joints = motions[index]
        # A request was carried out at this tick: another motion, or the same one from its start again.
        if before is not None and (index != before[0] or frame < before[1]):
            old_pos, old_quat, _ = motions[before[0]]
            shown = min(before[1] + 1, len(old_pos) - 1)
            anchor_pos = quat_apply(heading, old_pos[shown]) + offset
            anchor_quat = quat_multiply(heading, old_quat[shown])
            heading = quat_multiply(yaw_quat(anchor_quat), quat_conjugate(yaw_quat(quat[0])))
            offset = anchor_pos * floor - quat_apply(heading, pos[0] * floor)
        out[0].append(quat_apply(heading, pos[frame]) + offset)
        out[1].append(quat_multiply(heading, quat[frame]))
        out[2].append(joints[frame])
        before = index, frame
    return tuple(np.array(v) for v in out)
