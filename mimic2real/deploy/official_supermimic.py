"""The official SuperMimic actor with an onboard-sensor history and a root-position goal.

The policy comes as a folder with ``policy_manifest.json`` and ``policy_weights.npz``
(schema ``*.official_supermimic_policy.v1``), exported from a training run of the official
SuperMimic trainer (github.com/HybridRobotics/supermimic) whose actor reads:

- ``history`` (10, 93): ten control ticks, oldest first, of the sensor observation
  ``[projected_gravity(3), gyro(3), joint_pos - default(29), joint_vel(29), last_action(29)]``
  (the trainer's ``_sensor_actor_group``). At the start every row is the first observation.
  A policy trained to read motion capture as a sensor (observation mode
  ``proprio_with_captured_pelvis``) has five more numbers in every row, 98 in all:
  ``[pelvis height(1), pelvis linear velocity in its own axes(3), age(1)]``, the age being
  the seconds since motion capture was lost (0 while it is tracked, at most 1).
- ``goal`` (670): the reference at frames ``t, t+5, ..., t+45`` (clamped to the clip's
  last frame), laid out ``[joint_pos(29) joint_vel(29)] x 10``, then the reference
  pelvis position in the robot's pelvis frame (3 x 10), then the reference pelvis
  orientation relative to the robot's (rotation 6D: the first two columns of the
  rotation matrix, row by row; 6 x 10). This is the trainer's world-model goal; the
  official actor drops the position block, this one keeps it.

The action is the network's output ``a``; the joint target is ``a * action_scale +
action_offset``, and ``a`` is the next observation's last action.

Positions in the goal are metric and not normalized, so the robot's pelvis position
matters at the centimetre level: on the robot it comes from motion capture. The reference
is moved once, at the start, onto the robot's heading and floor position (height kept).
``CapturedPelvis`` puts the pelvis pose together: the tilt from the IMU, the heading and the
position from motion capture, and what to take for them while motion capture is lost. An export
can bound the horizontal position error its goal shows (``goal_position_limit_m``).

The control loop runs the network through ONNX Runtime as one call. Run op by op with
torch, each of its ~35 operations gives up Python's GIL and waits to take it back, and in
the robot program a busy thread (the 500 Hz DDS state handler) makes each wait up to the
interpreter's 5 ms switch interval: 15-140 ms per tick on a loaded machine, against 3 ms
for the single call. torch computes the same network as the load-time reference.

Nothing here imports RoboJuDo or a simulator; ``official_supermimic_policy`` wraps it.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
HISTORY_LENGTH = 10
SCHEMA_SUFFIX = "official_supermimic_policy.v1"
# The numbers in one row of the history, by the export's observation mode.
CAPTURED_PELVIS_MODE = "proprio_with_captured_pelvis"
OBSERVATION_WIDTHS = {"proprio": 93, CAPTURED_PELVIS_MODE: 98}
CAPTURED_PELVIS_COLUMNS = ("height", "velocity_x", "velocity_y", "velocity_z", "age")
# The trainer's per-term uniform noise half-widths on the sensor observation.
SENSOR_NOISE_HALF_WIDTHS = {
    "projected_gravity": 0.05,
    "gyro": 0.2,
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "last_action": 0.0,
}
# The ONNX actor must give the trainer's actions (native_policy_oracle.npz) to this tolerance.
ORACLE_TOLERANCE = 1e-4


# -- quaternions, wxyz -------------------------------------------------------------------
def quat_conjugate(q):
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate((q[..., :1], -q[..., 1:]), axis=-1)


def quat_multiply(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_apply(q, v):
    q, v = np.asarray(q, dtype=np.float64), np.asarray(v, dtype=np.float64)
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), axis=-1),
            np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), axis=-1),
            np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1),
        ),
        axis=-2,
    )


def yaw_quat(q):
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = np.zeros_like(yaw)
    return np.stack((np.cos(yaw / 2), zero, zero, np.sin(yaw / 2)), axis=-1)


def rotation_6d(q):
    """First two columns of the rotation matrix, row by row (the trainer's ``quat_to_rot6d``)."""
    return quat_matrix(q)[..., :, :2].reshape(*np.shape(q)[:-1], 6)


# -- the observation -----------------------------------------------------------------------
def sensor_observation(base_quat_wxyz, gyro, joint_pos_rel, joint_vel, last_action):
    """One row of the history; ``gyro`` in the pelvis frame, joints in the policy's order."""
    gravity = quat_apply(quat_conjugate(base_quat_wxyz), np.array([0.0, 0.0, -1.0]))
    return np.concatenate((gravity, gyro, joint_pos_rel, joint_vel, last_action)).astype(np.float32)


class SensorHistory:
    """The ten-row window; the first row fills it, as at the trainer's episode start."""

    def __init__(self, length=HISTORY_LENGTH):
        self.length = length
        self.rows = None

    def reset(self):
        self.rows = None

    def push(self, row):
        row = np.asarray(row, dtype=np.float32)
        if self.rows is None:
            self.rows = np.repeat(row[None], self.length, axis=0)
        else:
            self.rows = np.concatenate((self.rows[1:], row[None]), axis=0)
        return self.rows


# -- the reference -------------------------------------------------------------------------
class ReferenceMotion:
    """A 50 fps reference: joint positions and velocities and the pelvis pose, policy order.

    Reads both file layouts: the trainer's (``root_pos_w``, ``root_quat_w``, ``joint_pos``,
    ``joint_vel``, ``joint_names``) and the tracking file mimic2real plays (``body_pos_w``,
    ``body_quat_w`` with a ``pelvis`` body, ``joint_pos``, ``joint_vel``, ``joint_names``).
    """

    def __init__(self, path, joint_names):
        path = Path(path)
        with np.load(path, allow_pickle=False) as source:
            files = set(source.files)
            stored = [str(name) for name in source["joint_names"].tolist()]
            if sorted(stored) != sorted(joint_names):
                raise ValueError(f"{path.name}: joints differ from the policy's")
            order = [stored.index(name) for name in joint_names]
            fps = float(np.asarray(source["fps"]).reshape(-1)[0]) if "fps" in files else 50.0
            if not np.isclose(fps, 50.0):
                raise ValueError(f"{path.name}: the policy runs at 50 fps, the file has {fps}")
            if {"root_pos_w", "root_quat_w"} <= files:
                root_pos, root_quat = source["root_pos_w"], source["root_quat_w"]
            elif {"body_pos_w", "body_quat_w", "body_names"} <= files:
                if "quaternion_order" in files and str(source["quaternion_order"]) != "wxyz":
                    raise ValueError(f"{path.name}: quaternions must be wxyz")
                pelvis = [str(name) for name in source["body_names"].tolist()].index("pelvis")
                root_pos, root_quat = source["body_pos_w"][:, pelvis], source["body_quat_w"][:, pelvis]
            else:
                raise ValueError(f"{path.name}: no pelvis pose (root_pos_w or body_pos_w)")
            self.joint_pos = np.asarray(source["joint_pos"], dtype=np.float64)[:, order]
            self.joint_vel = np.asarray(source["joint_vel"], dtype=np.float64)[:, order]
        self.root_pos = np.asarray(root_pos, dtype=np.float64)
        self.root_quat = np.asarray(root_quat, dtype=np.float64)
        self.root_quat /= np.linalg.norm(self.root_quat, axis=-1, keepdims=True)
        self.length = len(self.joint_pos)
        self.name = path.stem
        if self.length < 2 or not all(
            np.isfinite(a).all() for a in (self.joint_pos, self.joint_vel, self.root_pos, self.root_quat)
        ):
            raise ValueError(f"{path.name}: needs at least two finite frames")

    def window(self, frame):
        offsets = np.arange(NUM_GOAL_FRAMES) * GOAL_FRAME_STRIDE
        return np.minimum(int(frame) + offsets, self.length - 1)


class AnkleMidpoint:
    """Where the midpoint of the two ankles is, from the pelvis: forward kinematics with MuJoCo."""

    BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")

    def __init__(self, model_path, joint_names):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.joints = np.array([self.model.joint(name).qposadr[0] for name in joint_names])
        self.bodies = np.array([self.model.body(name).id for name in self.BODIES])

    def __call__(self, root_quat_wxyz, joint_pos):
        """(3,), in the axes of the world ``root_quat_wxyz`` is given in."""
        self.data.qpos[:3] = 0.0
        self.data.qpos[3:7] = root_quat_wxyz
        self.data.qpos[self.joints] = joint_pos
        self.mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.bodies].mean(axis=0)


class MotionGoal:
    """The 670-D goal for one reference, placed on the robot by ``align``.

    With ``ankles`` (an ``AnkleMidpoint``) and the robot's joint positions, ``align`` puts the
    midpoint of the reference's ankles where the robot's is; without, the pelvis on the pelvis.
    A robot that hangs in its harness when the policy takes over leans, its pelvis up to 19 cm ahead
    of its ankles. The pelvis on the pelvis then asks it to go on leaning like that, on its toes
    with 30-45 N m in the ankles for as long as the motion lasts. The feet are what stays where it is.
    """

    def __init__(self, motion: ReferenceMotion, ankles: AnkleMidpoint | None = None):
        self.motion = motion
        self.ankles = ankles
        self.heading = np.array([1.0, 0.0, 0.0, 0.0])
        self.offset = np.zeros(3)
        self.aligned = False

    def align(self, robot_pos, robot_quat_wxyz, frame=0, joint_pos=None):
        """Turn and shift the reference so that at ``frame`` its pelvis has the robot's heading, and its
        ankles' midpoint (with ``joint_pos``, the robot's) or its pelvis the robot's floor position;
        heights stay as recorded (both measured from the floor)."""
        frame = min(int(frame), self.motion.length - 1)
        self.heading = quat_multiply(yaw_quat(robot_quat_wxyz), quat_conjugate(yaw_quat(self.motion.root_quat[frame])))
        start, robot = self.motion.root_pos[frame], np.asarray(robot_pos, dtype=np.float64)
        if self.ankles is not None and joint_pos is not None:
            start = start + self.ankles(self.motion.root_quat[frame], self.motion.joint_pos[frame])
            robot = robot + self.ankles(robot_quat_wxyz, joint_pos)
        floor = np.array([1.0, 1.0, 0.0])
        self.offset = robot * floor - quat_apply(self.heading, start * floor)
        self.aligned = True

    def continue_with(self, motion, frame):
        """Take ``motion`` as the reference from its frame 0, put where the present one is at ``frame``."""
        position, quat = self.pelvis([frame])
        self.motion = motion
        self.align(position[0], quat[0])

    def pelvis(self, frames):
        """The aligned reference pelvis position and orientation at ``frames``."""
        heading = np.broadcast_to(self.heading, (len(frames), 4))
        return (
            quat_apply(heading, self.motion.root_pos[frames]) + self.offset,
            quat_multiply(heading, self.motion.root_quat[frames]),
        )

    def __call__(self, frame, robot_pos, robot_quat_wxyz):
        frames = self.motion.window(frame)
        content = np.concatenate((self.motion.joint_pos[frames], self.motion.joint_vel[frames]), axis=-1)
        target_pos, target_quat = self.pelvis(frames)
        inverse = np.broadcast_to(quat_conjugate(robot_quat_wxyz), (len(frames), 4))
        relative_pos = quat_apply(inverse, target_pos - np.asarray(robot_pos, dtype=np.float64))
        relative_ori = rotation_6d(quat_multiply(inverse, target_quat))
        return np.concatenate((content.reshape(-1), relative_pos.reshape(-1), relative_ori.reshape(-1))).astype(
            np.float32
        )


class CapturedPelvis:
    """The robot's pelvis pose for the goal, from the IMU and motion capture.

    Tilt: the IMU's, always. It measures gravity in the pelvis's own axes, so it needs no
    calibration and has no latency; motion capture gives the tilt of the rigid body.

    Heading: motion capture's, kept as the turn from the IMU's heading to it. While capture is
    lost the turn stays and the IMU's gyro carries the heading on.

    Position: motion capture's. While it is lost the robot's position is not known, and the last
    one is worse than none: the reference moves on, the error to a position that no longer
    changes grows, and the policy runs after it and falls. So the last error to the reference is
    let go to zero over ``release`` seconds, after which the goal is that of a robot on its
    reference: the policy tracks the motion without position feedback. When capture is back, the
    error it measures comes in over ``resume`` seconds.

    ``limit``: the longest horizontal error the goal shows (m); a longer one keeps its direction.

    ``columns`` are the five numbers a policy that reads motion capture as a sensor has in every
    row of its history: the height of the position above, the captured linear velocity (0 while
    capture is lost) and the age, counted from the first tick without a valid pose.
    """

    def __init__(self, release=0.2, resume=0.5, dt=0.02, limit=None, maximum_age=1.0):
        self.release, self.resume, self.dt = float(release), float(resume), float(dt)
        self.limit = math.inf if limit is None else float(limit)
        self.maximum_age = float(maximum_age)
        self.reset()

    def reset(self):
        self.turn = None  # heading from the IMU's frame to motion capture's, wxyz
        self.error = np.zeros(3)  # reference minus robot at the last captured position
        self.weight = 1.0  # of that error in the goal
        self.age = 0.0  # s since capture was lost

    def orientation(self, imu_quat_wxyz, captured_quat_wxyz, valid):
        if valid or self.turn is None:
            # the rotation about the vertical closest to captured * imu^-1
            w, _, _, z = quat_multiply(captured_quat_wxyz, quat_conjugate(imu_quat_wxyz))
            norm = math.hypot(w, z)
            if norm > 1e-6:
                self.turn = np.array([w / norm, 0.0, 0.0, z / norm])
            elif self.turn is None:
                self.turn = np.array([1.0, 0.0, 0.0, 0.0])
        return quat_multiply(self.turn, imu_quat_wxyz)

    def position(self, captured_pos, reference_pos, valid):
        """The position to take for the robot's, given the reference's at the same tick; once a tick."""
        if valid:
            self.error = reference_pos - np.asarray(captured_pos, dtype=np.float64)
            self.weight = min(1.0, self.weight + self.dt / max(self.resume, self.dt))
            self.age = 0.0
        else:
            self.weight = max(0.0, self.weight - self.dt / max(self.release, self.dt))
            self.age = min(self.maximum_age, self.age + self.dt)
        error = self.weight * self.error
        level = math.hypot(error[0], error[1])
        if level > self.limit:
            error[:2] *= self.limit / level
        return reference_pos - error

    def columns(self, position, velocity, valid):
        """``CAPTURED_PELVIS_COLUMNS`` at this tick: ``position`` as ``position()`` returned it,
        ``velocity`` captured, in the pelvis's own axes."""
        velocity = np.asarray(velocity, dtype=np.float64) if valid else np.zeros(3)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("The pelvis's linear velocity must be a finite 3-vector")
        return np.array([position[2], *velocity, self.age], dtype=np.float32)


# -- the network ---------------------------------------------------------------------------
def actor_onnx(arrays, layers, eps, layer_norm_eps):
    """The actor as an ONNX graph (opset 17) from the exported weights: inputs ``goal``
    (batch, 670) and ``history`` (batch, 10, 93 or 98), output ``action`` (batch, 29)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, initializers = [], []

    def constant(value):
        name = f"constant_{len(initializers)}"
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def add(op, inputs, **attributes):
        output = f"value_{len(nodes)}"
        nodes.append(helper.make_node(op, inputs, [output], **attributes))
        return output

    def normalize(value, prefix):
        centered = add("Sub", [value, constant(arrays[prefix + "._mean"])])
        return add("Div", [centered, constant(arrays[prefix + "._std"] + np.float32(eps))])

    def mlp(value, prefix):
        for index in range(0, 3 * layers + 1, 3):
            value = add("Gemm", [value, constant(arrays[f"{prefix}.{index}.weight"]),
                                 constant(arrays[f"{prefix}.{index}.bias"])], transB=1)
            if index == 3 * layers:
                return value
            value = add("LayerNormalization", [value, constant(arrays[f"{prefix}.{index + 1}.weight"]),
                                               constant(arrays[f"{prefix}.{index + 1}.bias"])],
                        axis=-1, epsilon=float(layer_norm_eps))
            # exact GELU: x * (1 + erf(x / sqrt 2)) / 2
            erf = add("Erf", [add("Div", [value, constant(np.float32(math.sqrt(2.0)))])])
            value = add("Mul", [add("Mul", [value, add("Add", [erf, constant(np.float32(1.0))])]),
                                constant(np.float32(0.5))])
        return value

    latent = add("Tanh", [mlp(normalize("goal", "goal_normalizers.motion"), "encoders.motion")])
    observations = add("Reshape", [normalize("history", "obs_normalizer"), constant(np.array([0, -1], np.int64))])
    action = mlp(add("Concat", [latent, observations], axis=1), "decoder")
    nodes.append(helper.make_node("Identity", [action], ["action"]))
    goal_width = arrays["goal_normalizers.motion._mean"].shape[-1]
    sensor_width = arrays["obs_normalizer._mean"].shape[-1]
    action_width = arrays[f"decoder.{3 * layers}.weight"].shape[0]
    graph = helper.make_graph(
        nodes,
        "official_supermimic_actor",
        [
            helper.make_tensor_value_info("goal", TensorProto.FLOAT, ["batch", goal_width]),
            helper.make_tensor_value_info("history", TensorProto.FLOAT, ["batch", HISTORY_LENGTH, sensor_width]),
        ],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", action_width])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


class PortableActor:
    """The exported actor (LayerNorm + exact GELU MLPs): ONNX Runtime on the CPU in the control
    loop, checked at load against the trainer's own actions and torch."""

    def __init__(self, directory, threads=1):
        import onnxruntime
        import torch

        directory = Path(directory)
        self.manifest = json.loads((directory / "policy_manifest.json").read_text())
        manifest = self.manifest
        if not str(manifest.get("schema", "")).endswith(SCHEMA_SUFFIX):
            raise ValueError(f"{directory}: not an official SuperMimic policy export")
        mode = manifest.get("observation_mode")
        if mode not in OBSERVATION_WIDTHS or manifest.get("history_length") != HISTORY_LENGTH:
            raise ValueError("The policy must read ten rows of onboard sensors")
        if manifest["observation_dimension"] != OBSERVATION_WIDTHS[mode]:
            raise ValueError(f"A row of the policy's history must have {OBSERVATION_WIDTHS[mode]} numbers")
        self.reads_captured_pelvis = mode == CAPTURED_PELVIS_MODE
        # columns, maximum_age_s, release_s and resume_s, as trained; None: the policy was trained without
        self.captured_pelvis = manifest["captured_pelvis"] if self.reads_captured_pelvis else None
        if self.reads_captured_pelvis and tuple(self.captured_pelvis["columns"]) != CAPTURED_PELVIS_COLUMNS:
            raise ValueError("The policy's motion-capture inputs differ from " + ", ".join(CAPTURED_PELVIS_COLUMNS))
        self.goal_position_limit = manifest.get("goal_position_limit_m")
        if (manifest.get("goal_frames"), manifest.get("goal_frame_stride")) != (NUM_GOAL_FRAMES, GOAL_FRAME_STRIDE):
            raise ValueError("The policy's goal window differs from ten frames five apart")
        self.goal_dimension = int(manifest["task_goal_dimensions"]["motion"])
        if self.goal_dimension != NUM_GOAL_FRAMES * (2 * manifest["action_dimension"] + 9):
            raise ValueError("Only the goal with the root position (670-D for 29 joints) is supported")
        weights = directory / "policy_weights.npz"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != manifest["weights_sha256"]:
            raise ValueError(f"{weights}: SHA-256 differs from the manifest")
        with np.load(weights, allow_pickle=False) as source:
            if set(source.files) != set(manifest["parameter_shapes"]):
                raise ValueError("Weight names differ from the manifest")
            arrays = {name: np.array(source[name], dtype=np.float32) for name in source.files}
        positions = arrays["goal_normalizers.motion._std"][0, 20 * manifest["action_dimension"]:][:30]
        if not np.all(positions == 1):
            raise ValueError("The goal's position block must keep its metric scale")
        self.torch = torch
        torch.set_num_threads(threads)
        self.parameters = {name: torch.from_numpy(value) for name, value in arrays.items()}
        self.joint_names = list(manifest["joint_names"])
        self.action_scale = np.asarray(manifest["action_scale"], dtype=np.float32)
        self.action_offset = np.asarray(manifest["action_offset"], dtype=np.float32)
        self.observation_dimension = int(manifest["observation_dimension"])
        self.layers = len(manifest["hidden_dimensions"])
        self.eps = float(manifest["normalization_epsilon"])
        self.layer_norm_eps = float(manifest["layer_norm_epsilon"])

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        model = actor_onnx(arrays, self.layers, self.eps, self.layer_norm_eps)
        self.session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        self._check(directory / "native_policy_oracle.npz")

    def _check(self, oracle_path):
        """The ONNX actor against the trainer's recorded actions, or against torch without them."""
        if oracle_path.is_file():
            with np.load(oracle_path, allow_pickle=False) as oracle:
                goal, history, expected = oracle["goal"], oracle["history"], oracle["action"]
            source = "the trainer's actions"
        else:
            rng = np.random.default_rng(0)
            goal = rng.normal(size=(4, self.goal_dimension)).astype(np.float32)
            history = rng.normal(size=(4, HISTORY_LENGTH, self.observation_dimension)).astype(np.float32)
            expected = self.reference(goal, history)
            source = "torch"
        error = float(np.abs(self(goal, history) - expected).max())
        if not error <= ORACLE_TOLERANCE:
            raise ValueError(f"The ONNX actor differs from {source} by {error:.2e} (allowed {ORACLE_TOLERANCE})")
        self.check_error = error

    def _shapes(self, goal, history):
        goal = np.ascontiguousarray(goal, dtype=np.float32)
        history = np.ascontiguousarray(history, dtype=np.float32)
        single = goal.ndim == 1
        if single:
            goal, history = goal[None], history[None]
        if goal.shape[-1] != self.goal_dimension or history.shape[-2:] != (
            HISTORY_LENGTH,
            self.observation_dimension,
        ):
            raise ValueError("Goal or history shape differs from the policy's")
        return goal, history, single

    def __call__(self, goal, history):
        """The raw action for one ``goal`` (670,) and ``history`` (10, 93 or 98), or batches of them."""
        goal, history, single = self._shapes(goal, history)
        action = self.session.run(["action"], {"goal": goal, "history": history})[0]
        return action[0] if single else action

    def _normalize(self, value, prefix):
        p = self.parameters
        return (value - p[prefix + "._mean"]) / (p[prefix + "._std"] + self.eps)

    def _mlp(self, value, prefix):
        functional = self.torch.nn.functional
        p = self.parameters
        for index in range(0, 3 * self.layers + 1, 3):
            value = functional.linear(value, p[f"{prefix}.{index}.weight"], p[f"{prefix}.{index}.bias"])
            if index == 3 * self.layers:
                return value
            value = functional.layer_norm(
                value,
                (value.shape[-1],),
                p[f"{prefix}.{index + 1}.weight"],
                p[f"{prefix}.{index + 1}.bias"],
                self.layer_norm_eps,
            )
            value = functional.gelu(value, approximate="none")
        return value

    def reference(self, goal, history):
        """The same network with torch, op by op (the trainer's layers); not for the control loop."""
        goal, history, single = self._shapes(goal, history)
        torch = self.torch
        with torch.inference_mode():
            goal, history = torch.from_numpy(goal), torch.from_numpy(history)
            latent = torch.tanh(self._mlp(self._normalize(goal, "goal_normalizers.motion"), "encoders.motion"))
            observations = self._normalize(history, "obs_normalizer").reshape(history.shape[0], -1)
            action = self._mlp(torch.cat((latent, observations), dim=-1), "decoder").numpy()
        return action[0] if single else action

    def joint_target(self, action):
        return np.asarray(action, dtype=np.float32) * self.action_scale + self.action_offset
