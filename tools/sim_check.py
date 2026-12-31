"""Run motion-tracking policies under robot-like disturbances in RoboJuDo-Plus's MuJoCo simulation.

Each episode plays one reference clip with one policy config under one named condition and
one seed, headless, and reports whether the robot stayed up, how well it tracked and how far
the pelvis drifted from the reference. The physics, observation code, inference and PD
control are RoboJuDo's own, plus these disturbances (combined with "+"):

  nominal      none
  sensors      IMU tilt bias 1 deg and noise 0.5 deg, gyro bias 0.02 and noise 0.05 rad/s,
               joint encoder bias +-0.01 rad and noise 0.005 rad, joint velocity noise 0.2 rad/s
  latency      15 ms from reading the state to the new targets acting (the action is delayed)
  gains        every joint's kp and kd scaled by U(0.85, 1.15)
  mass         torso +2 kg, pelvis centre of mass shifted 3 cm forward
  friction     floor and feet friction 0.25 (training: 0.3-1.2)
  joint_friction  dry friction in the joints as the first robot session's records suggest: 2 N m in
               the legs and the waist, 0.3 N m in the arms (the model has 0.1 everywhere)
  push         pelvis velocity kicks every 2-4 s: +-0.5 m/s horizontal, +-0.5 rad/s roll, pitch, yaw
  mocap        the pelvis pose from a simulated Motive through mimic2real's own estimator (IMU +
               motion capture), as on the robot. The stream is as measured on the first robot
               session: 120 Hz, Motive's own latency 25-40 ms (median 27), 5 ms on the network
               that no stamp shows, and every 5 s an 80 ms pause of the network. 1 mm noise, the
               rigid body 1 cm and 1 deg off its calibration, two 0.1-0.5 s occlusions
  mocap_harsh  the same with 3 mm noise, 20 ms more latency, 3 cm and 3 deg off, and the three long
               losses of that session: an occlusion of 0.7 s and network pauses of 1.8 and 4.0 s
  lost<S>      with mocap or mocap_harsh: one more occlusion, S seconds long
  hidden<S>    with mocap or mocap_harsh: the markers are hidden from before the start until S seconds
               after it, by whoever holds the robot
  ahead<X>,<Y> with mocap or mocap_harsh: the reference is placed X cm ahead and Y cm to the left of where
               the robot stands (ahead10,-3)
  strong_motors  the motors give whatever torque the PD law asks for, as the robot's do, instead of
               the effort the policies were trained with (the ankles gave 72 N m in the second robot
               session, 50 is their effort)
  turn<N>      with mocap or mocap_harsh: the rigid body's axes are also turned N degrees about
               the pelvis's vertical from the calibration (turn-46: a rigid body made while the
               robot hung 46 deg off the world's +x, as on the first robot session)

and two presets: realistic = sensors+latency+gains+mocap, harsh = sensors+latency+gains+mass+
friction+push+mocap_harsh. Without mocap the pelvis pose (used only by policies whose goal
needs it) is the simulator's. Policies that do not read the pelvis position ignore mocap.

PD targets beyond the joint limits are cut there, as the robot program does; ``--joint-targets`` picks
another rule (mimic2real.deploy.joint_limits). They are also kept from asking for more than the joints'
efforts, unless ``--no-torque-cap``. The report counts the ticks with a target cut and those with a joint
at its limit.

An episode starts from the default pose, upright, standing. ``--starts FILE`` starts it from other poses
instead, at rest, the lower foot on the floor: a .npz with ``joint_names``, ``joint_pos`` (n, joints) and
``pelvis_quat_wxyz`` (n, 4), such as the ticks at which the policy took over on the robot, where it hangs in
its harness and leans. ``run`` takes row ``--start``, ``sweep`` every row. ``--place-by pelvis`` puts the
reference's pelvis on the robot's instead of the ankles' midpoint (policies that read the pelvis position).

A run counts as fallen with the training failure test (pelvis height more than 0.25 m from
the reference, or projected-gravity z more than 0.8 from it). Drift is the horizontal
distance between the pelvis and the reference pelvis, both from their first tick, the
reference turned to the robot's starting heading.

  .venv-deploy/bin/python tools/sim_check.py run -c g1_official_supermimic_motion \\
      --policy-dir policies/official_supermimic --motion clip.npz --condition realistic --seed 1
  .venv-deploy/bin/python tools/sim_check.py sweep --out outputs/sim_check/<name> \\
      --policy official:g1_official_supermimic_motion:policies/official_supermimic \\
      --policy released:g1_supermimic_motion --motion clip.npz ... \\
      --condition nominal --condition realistic --seeds 3 --jobs 12

``run`` writes one JSON report to stdout. ``sweep`` writes ``episodes.jsonl`` (one report per
episode, resumable) and ``summary.json`` / ``summary.md`` (per policy and condition, and per
policy, motion and condition).
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from mimic2real.deploy.joint_limits import RULES, cap_torque, limit_targets  # noqa: E402

PRESETS = {
    "realistic": ("sensors", "latency", "gains", "mocap"),
    "harsh": ("sensors", "latency", "gains", "mass", "friction", "push", "mocap_harsh"),
}
PARTS = ("nominal", "sensors", "latency", "gains", "mass", "friction", "joint_friction", "strong_motors", "push",
         "mocap", "mocap_harsh")
JOINT_FRICTION = {"arms": 0.3, "legs and waist": 2.0}  # N m
MOCAP = {
    "mocap": dict(noise=0.001, more_latency=0.0, offset_error=0.01, rotation_error_deg=1.0,
                  occlusions=((2, 0.1, 0.5),), pauses=()),
    "mocap_harsh": dict(noise=0.003, more_latency=0.020, offset_error=0.03, rotation_error_deg=3.0,
                        occlusions=((2, 0.1, 0.5), (1, 0.7, 0.7)), pauses=(1.8, 4.0)),
}
# The stream on the first robot session (23 runs, through a relay over WiFi).
MOCAP_RATE = 120.0
LATENCY = ((0.0, 0.25, 0.5, 0.75, 1.0), (0.0248, 0.0250, 0.0266, 0.0330, 0.0400))  # Motive's own: quantiles, s
TRANSIT = 0.005  # s on the network, shown in no stamp
SHORT_PAUSE = (5.0, 0.08)  # s between the network's short pauses, and how long each is
MOTIVE_CLOCK_AHEAD = 4321.0  # s, Motive's clock and the robot's have unrelated origins
RIGID_BODY_OFFSET = np.array([0.0, 0.0, 0.10])  # the simulated rigid body's origin in the pelvis frame (m)
TURN = re.compile(r"turn-?\d+(\.\d+)?")
LOST = re.compile(r"lost\d+(\.\d+)?")
HIDDEN = re.compile(r"hidden\d+(\.\d+)?")
AHEAD = re.compile(r"ahead-?\d+(\.\d+)?,-?\d+(\.\d+)?")
BODY_ID = 1


def turn_of(parts):
    """Degrees of the ``turn<N>`` part, 0 without one."""
    return sum(float(p[4:]) for p in parts if TURN.fullmatch(p))


def lost_in(parts):
    """Lengths (s) of the ``lost<S>`` parts."""
    return sorted(float(p[4:]) for p in parts if LOST.fullmatch(p))


def hidden_until(parts):
    """Seconds of the ``hidden<S>`` part, None without one."""
    return max((float(p[6:]) for p in parts if HIDDEN.fullmatch(p)), default=None)


def parts_of(condition):
    parts = []
    for name in condition.split("+"):
        parts.extend(PRESETS.get(name, (name,)))
    unknown = [p for p in parts if p not in PARTS and not any(k.fullmatch(p) for k in (TURN, LOST, HIDDEN, AHEAD))]
    if unknown:
        raise ValueError(f"unknown condition parts {unknown}; known: {PARTS} and presets {tuple(PRESETS)}")
    return {p for p in parts if p != "nominal"}


def load_start(path, row, joint_names):
    """Row ``row`` of a ``--starts`` file: the joint positions in the order of ``joint_names`` and the pelvis's wxyz."""
    with np.load(path) as z:
        order = [list(z["joint_names"]).index(name) for name in joint_names]
        return z["joint_pos"][row][order].astype(np.float64), z["pelvis_quat_wxyz"][row].astype(np.float64)


def stand_in(env, joint_pos, pelvis_quat_wxyz):
    """Put the simulated robot at rest in this pose, the lowest point of its feet on the floor."""
    import mujoco

    model, data = env.model, env.data
    data.qpos[:3] = 0.0, 0.0, 1.0
    data.qpos[3:7] = pelvis_quat_wxyz / np.linalg.norm(pelvis_quat_wxyz)
    data.qpos[[int(model.joint(name).qposadr[0]) for name in env.joint_names]] = joint_pos
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    feet = {model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")}
    points = [g for g in range(model.ngeom) if model.geom_bodyid[g] in feet and model.geom_contype[g]]
    if any(model.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE for g in points):
        raise ValueError("the feet of this model do not touch the floor with spheres")
    data.qpos[2] -= min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in points)
    mujoco.mj_forward(model, data)
    env.reset()


class _HeadlessViewer:
    def __init__(self, *args, **kwargs):
        self.cam = SimpleNamespace(distance=0.0, elevation=0.0, azimuth=0.0, lookat=np.zeros(3))
        self.is_alive = False

    def render(self):
        pass

    def close(self):
        pass


def _cos_tilt(quat_wxyz):
    return float(1 - 2 * (quat_wxyz[1] ** 2 + quat_wxyz[2] ** 2))


def _yaw(quat_wxyz):
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _axis_angle_quat(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def _small_rotation(rng, std_rad):
    """A random rotation with each axis angle ~ N(0, std)."""
    v = rng.normal(0.0, std_rad, 3)
    angle = np.linalg.norm(v)
    return np.array([1.0, 0, 0, 0]) if angle < 1e-12 else _axis_angle_quat(v, angle)


class SimulatedMotive:
    """Frames of a rigid body on the pelvis, as Motive would stream them (a mocap source).

    An occlusion sends frames with the rigid body untracked; a pause of the network holds the
    frames back and delivers them together at its end."""

    def __init__(self, rng, *, noise, more_latency, offset_error, rotation_error_deg, occlusions, pauses, duration,
                 turn_deg=0.0, hidden=None, companion=None):
        from mimic2real.mocap import natnet

        self.natnet = natnet
        self.rng = rng
        self.companion = companion
        self.noise = noise
        self.more_latency = more_latency
        # The rigid body's true placement differs from the calibration the estimator is given.
        direction = rng.normal(size=3)
        self.true_offset = RIGID_BODY_OFFSET + offset_error * direction / np.linalg.norm(direction)
        axis = rng.normal(size=3)
        self.true_rotation = _axis_angle_quat(axis, np.radians(rotation_error_deg))
        if turn_deg:
            from mimic2real.deploy.official_supermimic import quat_multiply

            self.true_rotation = quat_multiply(_axis_angle_quat((0.0, 0.0, 1.0), np.radians(turn_deg)), self.true_rotation)
        self.occlusions = [] if hidden is None else [(-0.25, hidden)]
        for count, shortest, longest in occlusions:
            for _ in range(count):
                length = rng.uniform(shortest, longest)
                start = rng.uniform(1.0, max(1.0, duration - length))
                self.occlusions.append((start, start + length))
        every, short = SHORT_PAUSE
        first = rng.uniform(0.0, every)
        self.pauses = [(t, t + short) for t in np.arange(first, duration, every)]
        for length in pauses:
            start = rng.uniform(1.0, max(1.0, duration - length))
            self.pauses.append((start, start + length))
        self.last_arrival = -np.inf
        self.queue = deque()
        self.number = 0
        self.next_capture = None

    def open(self):
        pass

    def close(self):
        pass

    def capture(self, t, pelvis_pos, pelvis_quat):
        from mimic2real.deploy.official_supermimic import quat_apply, quat_multiply

        if self.next_capture is None:
            self.next_capture = t
        while self.next_capture <= t + 1e-9:
            self.number += 1
            tracked = not any(a <= self.next_capture < b for a, b in self.occlusions)
            position = pelvis_pos + quat_apply(pelvis_quat, self.true_offset) + self.rng.normal(0, self.noise, 3)
            quaternion = quat_multiply(pelvis_quat, self.true_rotation)
            bodies = [self.natnet.Body(BODY_ID, position, quaternion, tracked=tracked)]
            if self.companion is not None:
                bodies.extend(self.companion.bodies(self.next_capture))
            latency = float(np.interp(self.rng.uniform(), *LATENCY)) + self.more_latency
            transmit = self.next_capture + latency
            arrival = transmit + TRANSIT
            for a, b in self.pauses:
                if a <= arrival < b:
                    arrival = b
            arrival = self.last_arrival = max(arrival, self.last_arrival)
            frame = self.natnet.Frame(
                number=self.number, bodies=bodies, latency=latency, exposure=self.next_capture + MOTIVE_CLOCK_AHEAD,
                transmit=transmit + MOTIVE_CLOCK_AHEAD, received=arrival)
            self.queue.append((arrival, frame))
            self.next_capture += 1.0 / MOCAP_RATE

    def poll(self, now):
        frames = []
        while self.queue and self.queue[0][0] <= now + 1e-9:
            frames.append(self.queue.popleft()[1])
            if self.companion is not None:
                self.companion.take(frames[-1])
        return frames

    def lost_fraction(self, duration):
        """The share of ``duration`` in which no new pose could arrive."""
        t = np.arange(0.0, duration, 0.01)
        lost = np.zeros(len(t), dtype=bool)
        for a, b in (*self.occlusions, *self.pauses):
            lost |= (t >= a) & (t < b)
        return float(lost.mean()) if len(t) else 0.0


class Disturbances:
    """Replaces the environment's step and get_data to add the condition's disturbances."""

    def __init__(self, env, parts, rng, *, joint_targets, duration, uses_pelvis_position, companion=None,
                 torque_cap=True):
        import mujoco

        from mimic2real.deploy.official_supermimic import quat_multiply

        self.mujoco = mujoco
        self.quat_multiply = quat_multiply
        self.env, self.parts, self.rng = env, parts, rng
        self.model, self.data = env.model, env.data
        self.joint_targets = joint_targets
        self.torque_cap = torque_cap
        self.motor_limits = np.full(env.num_dofs, np.inf) if "strong_motors" in parts else env.torque_limits
        self.time = 0.0
        self.limits = np.asarray(env.position_limits, dtype=np.float64)
        self.cut_steps = 0
        self.at_limit_steps = 0
        self.steps = 0
        self.original_step = env.step
        self.original_get_data = env.get_data
        n = env.num_dofs
        self.kp = np.asarray(env.stiffness, dtype=np.float64).copy()
        self.kd = np.asarray(env.damping, dtype=np.float64).copy()
        if "gains" in parts:
            self.kp *= rng.uniform(0.85, 1.15, n)
            self.kd *= rng.uniform(0.85, 1.15, n)
        self.delay_substeps = int(round(0.015 / env.sim_dt)) if "latency" in parts else 0
        self.previous_target = None
        if "mass" in parts:
            torso = self.model.body("torso_link").id
            pelvis = self.model.body("pelvis").id
            self.model.body_mass[torso] += 2.0
            self.model.body_ipos[pelvis][0] += 0.03
        if "friction" in parts:
            floor = [i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == 0]
            feet = {self.model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
            for i in range(self.model.ngeom):
                if i in floor or self.model.geom_bodyid[i] in feet:
                    self.model.geom_friction[i, 0] = 0.25
        if "joint_friction" in parts:
            for name in env.joint_names:
                arm = any(part in name for part in ("shoulder", "elbow", "wrist"))
                dof = int(self.model.joint(name).dofadr[0])
                self.model.dof_frictionloss[dof] = JOINT_FRICTION["arms" if arm else "legs and waist"]
        ahead = [p[5:].split(",") for p in parts if AHEAD.fullmatch(p)]
        self.ahead = np.array(ahead[0], dtype=np.float64) / 100.0 if ahead else None
        self.heading_at_start = None
        self.push_times = []
        if "push" in parts:
            t = rng.uniform(2.0, 4.0)
            while t < duration:
                self.push_times.append(t)
                t += rng.uniform(2.0, 4.0)
        self.pushes = 0
        # Sensor biases, fixed for the episode.
        self.sensors = "sensors" in parts
        if self.sensors:
            self.tilt_bias = _small_rotation(rng, np.radians(1.0) / np.sqrt(3))
            self.gyro_bias = rng.normal(0, 0.02, 3)
            self.encoder_bias = rng.uniform(-0.01, 0.01, n)
        self.imu_ids = (self._sensor("imu-pelvis-linear-acceleration"), self._sensor("imu-pelvis-angular-velocity"))
        mocap = [p for p in ("mocap_harsh", "mocap") if p in parts]
        self.motive = self.odometry = None
        if companion is not None and not mocap:
            raise ValueError("a companion program reads the motion-capture stream: add mocap to the condition")
        if mocap and (uses_pelvis_position or companion is not None):
            spec = dict(MOCAP[mocap[0]], turn_deg=turn_of(parts), hidden=hidden_until(parts), companion=companion)
            spec["occlusions"] += tuple((1, seconds, seconds) for seconds in lost_in(parts))
            self._start_mocap(spec, duration)
        env.step = self.step
        env.get_data = self.get_data

    def _sensor(self, name):
        sensor = self.model.sensor(name)
        return int(sensor.adr[0]), int(sensor.dim[0])

    def _imu(self):
        (a, na), (g, ng) = self.imu_ids
        return self.data.sensordata[a:a + na].copy(), self.data.sensordata[g:g + ng].copy()

    def _pelvis(self):
        pos, quat = self.data.qpos[:3].copy(), self.data.qpos[3:7].copy()
        if self.ahead is not None:
            if self.heading_at_start is None:
                self.heading_at_start = _yaw(quat)
            c, s = np.cos(self.heading_at_start), np.sin(self.heading_at_start)
            grown = float(np.clip(self.time - 0.5, 0.0, 1.0))  # over one second, after the reference is placed
            pos[:2] -= grown * (self.ahead[0] * np.array([c, s]) + self.ahead[1] * np.array([-s, c]))
        return pos, quat

    def _start_mocap(self, spec, duration):
        from mimic2real.mocap.odometry import MocapOdometry, MocapSettings

        self.motive = SimulatedMotive(self.rng, duration=duration, **spec)
        settings = MocapSettings(body_id=BODY_ID, mount_offset=tuple(-RIGID_BODY_OFFSET))
        self.odometry = MocapOdometry(settings, source=self.motive, clock=lambda: self.time, start=False)
        # The robot stands still before tracking starts: fill the estimator with that.
        pos, quat = self._pelvis()
        acc, gyro = self._imu()
        for k in range(30):
            t = -0.3 + k * 0.01
            self.time = t
            self.motive.capture(t, pos, quat)
            self.odometry.add_imu(t, acc, gyro, quat)
            self.odometry.poll()
        self.time = 0.0
        self.odometry.poll()
        self.odometry.update()
        self.odometry.set_zero()
        self.valid_ticks = 0
        self.ticks = 0

    def step(self, pd_target, hand_pose=None):
        env, data = self.env, self.data
        target = np.asarray(pd_target, dtype=np.float64)
        measured = env.get_data()  # with the sensors' errors, as the robot program sees the joints
        if self.torque_cap:  # with the gains the program knows, not the motors' own
            target = cap_torque(target, env.torque_limits, np.asarray(env.stiffness), np.asarray(env.damping),
                                measured.dof_pos, measured.dof_vel)
        allowed = limit_targets(self.joint_targets, target, self.limits, measured.dof_pos, measured.dof_vel)
        self.steps += 1
        self.cut_steps += int(np.any(allowed != target))
        joints = np.asarray(env.dof_pos)
        self.at_limit_steps += int(np.any((joints < self.limits[:, 0] + 0.01) | (joints > self.limits[:, 1] - 0.01)))
        target = allowed
        if self.previous_target is None:
            self.previous_target = target
        asked, applied = [], []
        for substep in range(env.sim_decimation):
            active = self.previous_target if substep < self.delay_substeps else target
            torque = (active - env.dof_pos) * self.kp - env.dof_vel * self.kd
            asked.append(torque)
            torque = np.clip(torque, -self.motor_limits, self.motor_limits)
            applied.append(torque)
            data.ctrl[:] = 0.0
            data.ctrl[env._dof_actuator_indices] = torque
            if self.push_times and self.time >= self.push_times[0]:
                self.push_times.pop(0)
                data.qvel[0:2] += self.rng.uniform(-0.5, 0.5, 2)
                data.qvel[3:6] += self.rng.uniform(-0.5, 0.5, 3)
                self.pushes += 1
            self.mujoco.mj_step(self.model, data)
            self.time += env.sim_dt
            env.update(simple=True)
            if self.odometry is not None:
                acc, gyro = self._imu()
                pos, quat = self._pelvis()
                self.odometry.add_imu(self.time, acc, gyro, quat)
                self.motive.capture(self.time, pos, quat)
                self.odometry.poll()
        self.previous_target = target
        self.torque_asked, self.torque_applied = np.mean(asked, axis=0), np.mean(applied, axis=0)
        env.update(simple=False)

    def get_data(self):
        env_data = self.original_get_data()
        truth_quat = env_data.base_quat.copy()  # xyzw, born-place aligned
        if self.sensors:
            rng = self.rng
            noise = self.quat_multiply(_small_rotation(rng, np.radians(0.5) / np.sqrt(3)), self.tilt_bias)
            q = env_data.base_quat[[3, 0, 1, 2]]
            env_data.base_quat = self.quat_multiply(noise, q)[[1, 2, 3, 0]].astype(np.float32)
            if env_data.get("torso_quat") is not None:
                t = env_data.torso_quat[[3, 0, 1, 2]]
                env_data.torso_quat = self.quat_multiply(noise, t)[[1, 2, 3, 0]].astype(np.float32)
            env_data.base_ang_vel = (env_data.base_ang_vel + self.gyro_bias + rng.normal(0, 0.05, 3)).astype(np.float32)
            env_data.dof_pos = (env_data.dof_pos + self.encoder_bias + rng.normal(0, 0.005, len(self.kp))).astype(
                np.float32
            )
            env_data.dof_vel = (env_data.dof_vel + rng.normal(0, 0.2, len(self.kp))).astype(np.float32)
        if self.odometry is not None:
            self.odometry.update()
            self.ticks += 1
            self.valid_ticks += int(self.odometry.is_valid)
            env_data.base_pos = self.odometry.pos.astype(np.float32)
            env_data.odom_quat = self.odometry.quat.astype(np.float32)
            env_data.base_lin_vel = self.odometry.lin_vel.astype(np.float32)
            env_data.odom_valid = self.odometry.is_valid
        else:
            env_data.odom_quat = truth_quat
            env_data.odom_valid = True
        return env_data


def run_episode(config, motion, condition, seed, *, policy_dir=None, checkpoint=None, steps=None,
                joint_targets="clamp", trace=None, library=(), inserts=(), companion=None, torque_cap=True,
                place_by=None, start=None):
    """One episode; returns the report (a dict). ``trace``: write per-tick arrays to this .npz.

    ``library``, ``inserts``: motions the policy can switch to, and ``(name, second)`` for each time
    one is asked for, as another program would on the robot; without ``steps`` the episode then ends
    2 s after the last one is over.

    ``start``: ``(file, row)`` of a ``--starts`` file. ``place_by``: "feet" or "pelvis", for the policies that place
    the reference on the robot (default: the config's).

    ``companion``: that other program itself, run in step with the simulation (needs ``steps`` and
    mocap in the condition). It has ``bodies(t)``, the other rigid bodies (``natnet.Body``) Motive
    captures at ``t``; ``take(frame)``, called with every frame of the stream as it arrives; and
    ``tick(state, env)``, called after every control tick with what ``run_robot.py`` would send it
    (``motion_switch.robot_state``), which returns None or the motion it asks for as ``(name, id)``."""
    import mujoco_viewer

    mujoco_viewer.MujocoViewer = _HeadlessViewer
    import robojudo.pipeline
    from robojudo.config.config_manager import ConfigManager

    import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401  (registers the configs)
    from mimic2real.deploy.motion_switch import library_files, reference_poses, robot_state
    from mimic2real.deploy.official_supermimic import ReferenceMotion

    parts = parts_of(condition)
    key = f"{condition}|{Path(motion).name}|{seed}".encode()
    rng = np.random.default_rng([seed, int(hashlib.sha256(key).hexdigest()[:8], 16)])
    cfg = ConfigManager(config_name=config).get_cfg()
    if not cfg.env.is_sim:
        raise SystemExit(f"{config} is a hardware config; this tool is for simulation only")
    cfg.ctrl = []
    update = {"motion_file": Path(motion).resolve()}
    if policy_dir is not None:
        update["policy_dir"] = Path(policy_dir).resolve()
    if checkpoint is not None:
        update["checkpoint"] = Path(checkpoint).resolve()
    if place_by is not None and "place_by" in type(cfg.policy).model_fields:
        update["place_by"] = place_by
    cfg.policy = cfg.policy.model_copy(update=update)
    files = [f for path in library for f in library_files(path)]
    if files:
        cfg.policy = mimic2real.deploy.g1_supermimic_cfg.with_motion_library(cfg.policy, files)
    if hasattr(cfg.env, "visualize_extras"):
        cfg.env.visualize_extras = False
    cfg.env.random_heading = False
    started = time.perf_counter()
    pipeline = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    env = pipeline.env
    policy = pipeline._inner_policy()
    if start is not None:
        stand_in(env, *load_start(*start, list(env.joint_names)))
    motions = [ReferenceMotion(f, list(env.joint_names)) for f in (motion, *files)]
    lengths = {m.name: m.length for m in motions}
    inserts = sorted((round(second * 50), name) for name, second in inserts)
    if inserts:
        length = steps or max(tick + lengths[name] for tick, name in inserts) + 100
    elif companion is not None:
        if not steps:
            raise ValueError("an episode with a companion program needs steps")
        length = steps
    else:
        length = min(motions[0].length, steps or 1500)
    uses_position = hasattr(policy, "pelvis_pose")
    disturbances = Disturbances(
        env, parts, rng, joint_targets=joint_targets, duration=length / 50.0, uses_pelvis_position=uses_position,
        companion=companion, torque_cap=torque_cap,
    )
    feet = [env.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    heights, tilts, joint_errors, pelvis_xy, shown, step_ms = [], [], [], [], [], []
    asked = []
    fell_at, reason = None, None
    start_yaw = None
    foot_slip = []
    traced = {}
    for step in range(length):
        t0 = time.perf_counter()
        for tick, name in inserts:
            if tick == step:
                policy.request_motion(name, len(asked))
        before = getattr(policy, "last_request", None)
        pipeline.step()
        if getattr(policy, "last_request", None) is not before:
            asked.append({"at_s": round(step / 50.0, 2), **policy.last_request})
        step_ms.append(1000 * (time.perf_counter() - t0))
        if companion is not None:
            request = companion.tick(
                robot_state(env, policy, "RL_DEFAULT", True, disturbances.time, disturbances.odometry), env)
            if request is not None:
                policy.request_motion(*request)
        quat = env.data.qpos[3:7]
        height = float(env.data.qpos[2])
        if not np.isfinite(env.data.qpos).all():
            fell_at, reason = step, "non-finite state"
            break
        index = getattr(policy, "motion_index", 0)
        reference = motions[index]
        frame = min(max(policy.timestep - 1, 0), reference.length - 1)
        heights.append(height)
        pelvis_xy.append(env.data.qpos[:2].copy())
        shown.append((index, frame))
        if start_yaw is None:
            start_yaw = _yaw(quat)
        tilts.append(float(np.degrees(np.arccos(np.clip(_cos_tilt(quat), -1, 1)))))
        joint_errors.append(float(np.abs(np.asarray(env.dof_pos) - reference.joint_pos[frame]).mean()))
        foot_slip.append(env.data.xpos[feet].copy())
        if trace is not None:
            traced.setdefault("pelvis_pos", []).append(env.data.qpos[:3].copy())
            traced.setdefault("pelvis_quat_wxyz", []).append(env.data.qpos[3:7].copy())
            traced.setdefault("joint_pos", []).append(np.asarray(env.dof_pos, dtype=np.float64).copy())
            traced.setdefault("pelvis_velocity", []).append(env.data.qvel[:6].copy())
            traced.setdefault("joint_vel", []).append(np.asarray(env.dof_vel, dtype=np.float64).copy())
            traced.setdefault("joint_target", []).append(disturbances.previous_target.copy())
            if getattr(getattr(policy, "history", None), "rows", None) is not None:
                traced.setdefault("history_row", []).append(policy.history.rows[-1].copy())
                traced.setdefault("action", []).append(policy.last_action.copy())
            traced.setdefault("joint_torque_asked", []).append(disturbances.torque_asked)
            traced.setdefault("joint_torque", []).append(disturbances.torque_applied)
            traced.setdefault("frame", []).append(frame)
            traced.setdefault("motion", []).append(index)
            traced.setdefault("feet_pos", []).append(env.data.xpos[feet].copy())
            if uses_position:  # where the goal has the reference's pelvis
                placed_pos, placed_quat = policy.goal.pelvis([frame])
                traced.setdefault("placed_pelvis_pos", []).append(placed_pos[0])
                traced.setdefault("placed_pelvis_quat_wxyz", []).append(placed_quat[0])
            if disturbances.odometry is not None:
                o = disturbances.odometry
                traced.setdefault("odometry_pos", []).append(o.pos)
                traced.setdefault("odometry_quat_xyzw", []).append(o.quat)
                traced.setdefault("odometry_valid", []).append(o.is_valid)
                traced.setdefault("odometry_world_pos", []).append(
                    o.world_position if o.world_position is not None else np.full(3, np.nan))
        height_error = abs(height - reference.root_pos[frame][2])
        gravity_error = abs(_cos_tilt(quat) - _cos_tilt(reference.root_quat[frame]))
        if height_error > 0.25 or gravity_error > 0.8:
            fell_at, reason = step, "pelvis height" if height_error > 0.25 else "tilt"
            break
    reference_pelvis, reference_quat, _ = reference_poses(
        [(m.root_pos, m.root_quat, m.joint_pos) for m in motions], *np.array(shown).T)
    turn = start_yaw - _yaw(reference_quat[0])
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    robot_path = np.asarray(pelvis_xy) - pelvis_xy[0]
    reference_path = (reference_pelvis[:, :2] - reference_pelvis[0, :2]) @ rotation.T
    drift = np.linalg.norm(robot_path - reference_path, axis=1)
    mocap = None
    if disturbances.odometry is not None:
        mocap = {
            "valid_tick_fraction": round(disturbances.valid_ticks / max(disturbances.ticks, 1), 3),
            "lost_fraction": round(disturbances.motive.lost_fraction(len(heights) / 50.0), 3),
            "frames": disturbances.odometry.counts["frames"],
        }
    report = {
        "config": config,
        "policy": str(policy_dir or checkpoint or getattr(cfg.policy, "checkpoint", "")),
        "motion": "+".join([Path(motion).stem, *(f"{name}@{tick / 50:g}" for tick, name in inserts)]),
        "condition": condition,
        "seed": seed,
        "steps_planned": length,
        "steps": len(heights),
        "fell": fell_at is not None,
        "fell_at_s": None if fell_at is None else round(fell_at / 50.0, 2),
        "fall_reason": reason,
        "joint_error_mean_rad": round(float(np.mean(joint_errors)), 4),
        "drift_max_m": round(float(drift.max()), 3),
        "drift_end_m": round(float(drift[-1]), 3),
        "drift_mean_m": round(float(drift.mean()), 3),
        "tilt_max_deg": round(max(tilts), 1),
        "pushes": disturbances.pushes,
        "joint_targets": joint_targets,
        "torque_cap": torque_cap,
        "place_by": getattr(cfg.policy, "place_by", None),
        "start": None if start is None else f"{Path(start[0]).stem}:{start[1]}",
        "target_cut_fraction": round(disturbances.cut_steps / max(disturbances.steps, 1), 4),
        "joint_at_limit_fraction": round(disturbances.at_limit_steps / max(disturbances.steps, 1), 4),
        "mocap": mocap,
        "inserted": asked,
        "drift_after_insert_m": [round(float(drift[min(tick + lengths[name] - 1, len(drift) - 1)]), 3)
                                 for tick, name in inserts if tick < len(drift)],
        "step_ms_median": round(float(np.median(step_ms)), 2),
        "wall_s": round(time.perf_counter() - started, 1),
    }
    if trace is not None:
        np.savez(trace, joint_names=np.asarray(list(env.joint_names)),
                 motion_sha256=np.asarray([hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (motion, *files)]),
                 joint_stiffness=np.asarray(env.stiffness, dtype=np.float64), joint_targets=np.asarray(joint_targets),
                 **{k: np.asarray(v) for k, v in traced.items()})
    env.shutdown()
    return report


def parse_inserts(text):
    """``name@second,name@second`` as [(name, second), ...]."""
    inserts = []
    for item in text.split(","):
        name, _, second = item.partition("@")
        if not name or not second:
            raise argparse.ArgumentTypeError(f"{item!r} is not NAME@SECOND")
        inserts.append((name, float(second)))
    return inserts


def _worker(job):
    """One sweep episode in a worker process; RoboJuDo's prints go to the worker's log."""
    log = job.pop("log")
    with open(log, "a") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        try:
            return {"job": job["id"], "report": run_episode(**job["episode"])}
        except Exception as exc:  # reported, the sweep goes on
            return {"job": job["id"], "error": f"{type(exc).__name__}: {exc}"}


def _summary(reports):
    def stats(group):
        fell = [r["fell"] for r in group]
        up = [r for r in group if not r["fell"]]
        return {
            "episodes": len(group),
            "falls": int(sum(fell)),
            "fall_rate": round(float(np.mean(fell)), 3),
            "joint_error_mean_rad": round(float(np.mean([r["joint_error_mean_rad"] for r in group])), 4),
            "drift_max_m_median": round(float(np.median([r["drift_max_m"] for r in group])), 3),
            "drift_end_m_median_upright": round(float(np.median([r["drift_end_m"] for r in up])), 3) if up else None,
            "tilt_max_deg_median": round(float(np.median([r["tilt_max_deg"] for r in group])), 1),
        }

    by_condition, by_motion = {}, {}
    for r in reports:
        by_condition.setdefault((r["name"], r["condition"]), []).append(r)
        by_motion.setdefault((r["name"], r["motion"], r["condition"]), []).append(r)
    return {
        "by_condition": [{"policy": k[0], "condition": k[1], **stats(v)} for k, v in sorted(by_condition.items())],
        "by_motion": [
            {"policy": k[0], "motion": k[1], "condition": k[2], **stats(v)} for k, v in sorted(by_motion.items())
        ],
    }


def _markdown(summary, conditions, names):
    lines = ["| condition | " + " | ".join(f"{n}: falls" for n in names) + " | "
             + " | ".join(f"{n}: joint err (rad)" for n in names) + " | "
             + " | ".join(f"{n}: drift max (m, median)" for n in names) + " |"]
    lines.append("|" + "---|" * (1 + 3 * len(names)))
    rows = {(r["policy"], r["condition"]): r for r in summary["by_condition"]}
    for c in conditions:
        cells = []
        for field in ("falls", "joint_error_mean_rad", "drift_max_m_median"):
            for n in names:
                r = rows.get((n, c))
                if r is None:
                    cells.append("")
                elif field == "falls":
                    cells.append(f"{r['falls']}/{r['episodes']}")
                else:
                    cells.append(str(r[field]))
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def sweep(args):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = []
    for spec in args.policy:
        name, config, *rest = spec.split(":", 2)
        policies.append((name, config, rest[0] if rest else None))
    names = [p[0] for p in policies]
    starts = [None]
    if args.starts is not None:
        with np.load(args.starts) as z:
            starts = [(str(args.starts.resolve()), row) for row in range(len(z["joint_pos"]))]
    jobs = []
    for name, config, location in policies:
        for motion in args.motion:
            for inserts, condition, seed, start in itertools.product(
                    args.insert or [()], args.condition, range(1, args.seeds + 1), starts):
                episode = {"config": config, "motion": str(Path(motion).resolve()), "condition": condition,
                           "seed": seed, "steps": args.steps, "joint_targets": args.joint_targets,
                           "library": [str(f.resolve()) for f in args.motion_library], "inserts": inserts,
                           "torque_cap": args.torque_cap, "place_by": args.place_by, "start": start}
                if location is not None:
                    key = "policy_dir" if Path(location).is_dir() else "checkpoint"
                    episode[key] = str(Path(location).resolve())
                label = "+".join([Path(motion).stem, *(f"{n}@{s:g}" for n, s in inserts)])
                row = "" if start is None else f"|start {start[1]}"
                if args.trace_dir is not None:
                    args.trace_dir.mkdir(parents=True, exist_ok=True)
                    episode["trace"] = str(args.trace_dir.resolve() / re.sub(
                        r"[^\w.,@-]+", "_", f"{name}|{label[:80]}|{condition}|{seed}{row}.npz"))
                jobs.append({"id": f"{name}|{label}|{condition}|{seed}{row}", "name": name,
                             "episode": episode})
    episodes_file = out / "episodes.jsonl"
    done = {}
    if episodes_file.exists():
        for line in episodes_file.read_text().splitlines():
            record = json.loads(line)
            done[record["job"]] = record
    todo = [j for j in jobs if j["id"] not in done]
    (out / "sweep.json").write_text(json.dumps({"argv": sys.argv, "jobs": len(jobs)}, indent=2) + "\n")
    print(f"{len(jobs)} episodes, {len(todo)} to run on {args.jobs} processes", file=sys.stderr)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool, episodes_file.open("a") as sink:
        futures = []
        for index, job in enumerate(todo):
            job = dict(job, log=str(logs / f"worker_{index % args.jobs}.log"))
            futures.append(pool.submit(_worker, {k: job[k] for k in ("id", "episode", "log")}))
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            record["name"] = record["job"].split("|")[0]
            done[record["job"]] = record
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            if "error" in record:
                print(f"[{count}/{len(todo)}] {record['job']}: ERROR {record['error']}", file=sys.stderr)
            elif count % 20 == 0 or count == len(todo):
                print(f"[{count}/{len(todo)}] done", file=sys.stderr)
    reports = [dict(r["report"], name=r["name"]) for r in done.values() if "report" in r]
    errors = [r for r in done.values() if "error" in r]
    summary = _summary(reports)
    summary["errors"] = [{"job": r["job"], "error": r["error"]} for r in errors]
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "summary.md").write_text(_markdown(summary, args.condition, names))
    print((out / "summary.md").read_text())
    if errors:
        print(f"{len(errors)} episodes failed to run; see summary.json", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="one episode, JSON report on stdout")
    run.add_argument("-c", "--config", required=True)
    run.add_argument("--policy-dir", type=Path)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--motion", required=True)
    run.add_argument("--condition", default="nominal")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--steps", type=int, help="at most this many 50 Hz ticks (1500; with --insert, to its end)")
    run.add_argument("--trace", type=Path,
                     help="write per-tick arrays to this .npz: the pelvis pose, the joint positions and their velocities, "
                          "all after the tick; the policy's newest sensor row and action, the joint targets sent, the "
                          "joint torques (what the PD law asks and what the torque limits leave of it, means over the "
                          "tick), the reference frame and the odometry (tools/compare_replay.py shows it beside a "
                          "robot run)")
    many = commands.add_parser("sweep", help="policies x motions x conditions x seeds in parallel")
    many.add_argument("--out", required=True)
    many.add_argument("--policy", action="append", required=True,
                      help="name:config[:policy folder or checkpoint]")
    many.add_argument("--motion", action="append", required=True)
    many.add_argument("--condition", action="append", required=True)
    many.add_argument("--seeds", type=int, default=3)
    many.add_argument("--steps", type=int)
    many.add_argument("--jobs", type=int, default=8)
    many.add_argument("--trace-dir", type=Path, help="write every episode's per-tick arrays there, as run's --trace")
    run.add_argument("--start", type=int, default=0, metavar="ROW", help="which row of --starts (default 0)")
    for command in (run, many):
        command.add_argument("--joint-targets", choices=RULES, default="clamp",
                             help="what is done to PD targets beyond the joint limits (mimic2real.deploy.joint_limits)")
        command.add_argument("--no-torque-cap", dest="torque_cap", action="store_false",
                             help="let PD targets ask for more torque than the joints' efforts")
        command.add_argument("--place-by", choices=("feet", "pelvis"),
                             help="what of the reference is put where the robot's is at the start (default: feet)")
        command.add_argument("--starts", type=Path, metavar="FILE", help="poses to start from (see above)")
        command.add_argument("--motion-library", type=Path, nargs="+", default=[], metavar="PATH",
                             help="motions the policy can switch to (.npz files or folders), as run_robot.py's")
        command.add_argument("--insert", type=parse_inserts, metavar="NAME@SECOND[,...]",
                             action="append" if command is many else "store",
                             help="ask for these library motions at these times, while --motion plays or holds its "
                                  "last frame (sweep: once per sequence)")
    args = parser.parse_args()
    for condition in getattr(args, "condition", []) if args.command == "sweep" else [args.condition]:
        parts_of(condition)
    if args.command == "sweep":
        sweep(args)
        return
    report_fd = os.dup(1)
    os.dup2(2, 1)
    report = run_episode(args.config, args.motion, args.condition, args.seed, policy_dir=args.policy_dir,
                         checkpoint=args.checkpoint, steps=args.steps, joint_targets=args.joint_targets, trace=args.trace,
                         library=args.motion_library, inserts=args.insert or (), torque_cap=args.torque_cap,
                         place_by=args.place_by, start=None if args.starts is None else (args.starts, args.start))
    with os.fdopen(report_fd, "w") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
