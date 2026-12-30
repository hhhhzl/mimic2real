"""Motion trackers that correct the reference's own joint targets: MimicNow, PartyMimic, BlinkMimic, XMimic.

These four train different ways but give the robot the same kind of policy, so one loader reads
their checkpoints (``ResidualTracker.load``):

  MimicNow    github.com/wangyenjen/MimicNow        ``mimicnow_seed*.pt``
  PartyMimic  ``g1_mlp.pt``                         adds the keypoint errors below
  BlinkMimic  1 and 2, ``ckpt_*.pt``, ``blinkmimic2_seed*.pt``
  XMimic      github.com/nico-bohlinger/xmimic      ``ckpt_*.npz`` of a run without ``--pi_body``

The action is ``a = prior(reference) + decoder(encoder(goal), history)``:

- ``history`` (10, 99): ten control ticks, oldest first, of ``[joint_pos - default (29), joint_vel (29),
  gyro (3), projected gravity (3), last action (29), reference pelvis orientation relative to the
  robot's (rotation 6D)]``. At the start every row is the first observation.
- ``goal`` (730): the reference's next ten frames ``t+1 ... t+10`` (clamped to the last), each
  ``[pelvis displacement (3) and orientation (6D) in the heading frame of the reference at t, linear (3) and
  angular (3) velocity in that frame's own pelvis axes, joint_pos (29), 0.1 joint_vel (29)]``. The
  velocities are differences of the reference's poses, as the trainers compute them.
- ``prior``: the PD target that holds the reference at ``t+1``,
  ``(q_ref - default + rho kd / kp qd_ref) / action_scale``; rho is 0.25 for MimicNow, 0 for the others.
- PartyMimic's decoder also reads how far the robot's wrists, ankles and torso are from the
  reference's at ``t`` (27), both relative to their own pelvis and heading.
- MimicNow averages the network with its own left-right mirror image.

Nothing in the goal or the history depends on where the robot is: these policies need no motion
capture, and nothing brings the robot back when it has drifted away from the reference.

What depends only on the reference (goal encoding, prior, reference keypoints) is computed once
per motion (``encode``); the control loop runs the decoder. The joint target is
``a * action_scale + default``. Nothing here imports RoboJuDo or a simulator; the RoboJuDo policy is in
``residual_tracker_policy``. ``tools/check_residual_tracker.py`` compares all of it with the authors' code.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mimic2real.deploy.official_supermimic import (
    quat_apply,
    quat_conjugate,
    quat_multiply,
    rotation_6d,
    yaw_quat,
)

CONTROL_DT = 0.02
HISTORY = 10
GOAL_FRAMES = 10
ACTION_LIMIT = 20.0  # the trainers clamp the action to this
NORM_EPS = 1e-2
KEYPOINT_ERRORS = 27
# Torso first, then wrists and ankles: PartyMimic's keypoints without the pelvis.
KEYPOINT_BODIES = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link",
                   "right_ankle_roll_link")


# -- the reference -------------------------------------------------------------------------
def _differences(x):
    """Velocity of a 50 Hz sequence: central differences, one-sided at the ends."""
    v = np.empty_like(x)
    v[1:-1] = (x[2:] - x[:-2]) / (2 * CONTROL_DT)
    v[0], v[-1] = (x[1] - x[0]) / CONTROL_DT, (x[-1] - x[-2]) / CONTROL_DT
    return v


def rotation_vector(q):
    """wxyz quaternion to rotation vector, by the shorter way."""
    q = np.asarray(q, dtype=np.float64)
    q = np.where(q[..., :1] < 0, -q, q)
    sine = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(sine, q[..., :1])
    return q[..., 1:] * np.where(sine < 1e-9, 2.0, angle / np.maximum(sine, 1e-12))


def reference_velocities(root_pos, root_quat, joint_pos):
    """Pelvis linear and angular velocity (world) and joint velocities, by differences of the poses."""
    turn = np.empty_like(root_pos)
    turn[1:-1] = rotation_vector(quat_multiply(root_quat[2:], quat_conjugate(root_quat[:-2]))) / (2 * CONTROL_DT)
    turn[0] = rotation_vector(quat_multiply(root_quat[1], quat_conjugate(root_quat[0]))) / CONTROL_DT
    turn[-1] = rotation_vector(quat_multiply(root_quat[-1], quat_conjugate(root_quat[-2]))) / CONTROL_DT
    return _differences(root_pos), turn, _differences(joint_pos)


def goals(root_pos, root_quat, joint_pos):
    """The goal at every frame of a 50 Hz reference: (frames, 10 * (15 + 2 joints))."""
    length = len(joint_pos)
    velocity, turn, joint_vel = reference_velocities(root_pos, root_quat, joint_pos)
    to_own = quat_conjugate(root_quat)
    velocity, turn = quat_apply(to_own, velocity), quat_apply(to_own, turn)
    future = np.minimum(np.arange(length)[:, None] + np.arange(1, GOAL_FRAMES + 1), length - 1)
    to_heading = np.repeat(quat_conjugate(yaw_quat(root_quat))[:, None], GOAL_FRAMES, axis=1)
    parts = (
        quat_apply(to_heading, root_pos[future] - root_pos[:, None]),
        rotation_6d(quat_multiply(to_heading, root_quat[future])),
        velocity[future],
        turn[future],
        joint_pos[future],
        0.1 * joint_vel[future],
    )
    return np.concatenate(parts, axis=-1).reshape(length, -1).astype(np.float32)


class Keypoints:
    """Forward kinematics of PartyMimic's keypoints, with MuJoCo, from the robot's MJCF."""

    def __init__(self, model_path, joint_names):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.joints = np.array([self.model.joint(name).qposadr[0] for name in joint_names])
        self.bodies = np.array([self.model.body(name).id for name in KEYPOINT_BODIES])

    def __call__(self, root_quat, joint_pos):
        """Positions relative to the pelvis and wxyz orientations of the keypoints, in the pelvis's heading frame."""
        self.data.qpos[:3] = 0.0
        self.data.qpos[3:7] = quat_multiply(quat_conjugate(yaw_quat(root_quat)), root_quat)
        self.data.qpos[self.joints] = joint_pos
        self.mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.bodies].copy(), self.data.xquat[self.bodies].copy()


def keypoint_errors(robot, reference):
    """PartyMimic's (27,): wrist and ankle position errors, their orientation errors, the torso's orientation error."""
    position = robot[0] - reference[0]
    turn = rotation_vector(quat_multiply(quat_conjugate(reference[1]), robot[1]))
    return np.concatenate((position[1:].reshape(-1), turn[1:].reshape(-1), turn[0]))


# -- the observation -----------------------------------------------------------------------
def observation(base_quat_wxyz, gyro, joint_pos_rel, joint_vel, last_action, reference_quat_wxyz):
    """One row of the history; ``reference_quat_wxyz`` is the reference pelvis turned to the robot's heading at the
    start."""
    to_pelvis = quat_conjugate(base_quat_wxyz)
    gravity = quat_apply(to_pelvis, np.array([0.0, 0.0, -1.0]))
    relative = rotation_6d(quat_multiply(to_pelvis, reference_quat_wxyz))
    return np.concatenate((joint_pos_rel, joint_vel, gyro, gravity, last_action, relative)).astype(np.float32)


# -- the network ---------------------------------------------------------------------------
class _Normalize(nn.Module):
    def __init__(self, mean, var):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", torch.sqrt(var + NORM_EPS**2))

    def forward(self, x):
        return (x - self.mean) / self.std


def _mlp(weights, name):
    """The ELU network ``name.0, name.2, ...`` of a state dict; its entries are taken out of ``weights``."""
    layers, index = [], 0
    while f"{name}.{index}.weight" in weights:
        weight, bias = weights.pop(f"{name}.{index}.weight"), weights.pop(f"{name}.{index}.bias")
        if weight.ndim != 2:
            raise ValueError(f"{name}.{index} is not a linear layer: only plain ELU networks are supported")
        layer = nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data, layer.bias.data = weight.clone(), bias.clone()
        layers += [layer, nn.ELU()]
        index += 2
    if not layers:
        raise ValueError(f"the checkpoint has no {name} network")
    return nn.Sequential(*layers[:-1])


def _mirror(joint_names):
    """MimicNow's left-right mirror of the joints: where each comes from, and its sign (roll and yaw turn over)."""
    swap = {"left": "right", "right": "left"}
    source = [joint_names.index(f"{swap[n.split('_', 1)[0]]}_{n.split('_', 1)[1]}")
              if n.split("_", 1)[0] in swap else k for k, n in enumerate(joint_names)]
    return source, [-1.0 if "_roll_" in n or "_yaw_" in n else 1.0 for n in joint_names]


_VECTOR, _TURN, _ROTATION = (1.0, -1.0, 1.0), (-1.0, 1.0, -1.0), (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)


class ResidualTracker(nn.Module):
    """One of the four methods' policies for the G1. ``joint_names``: the order of its joints, which the checkpoints
    do not carry (all use the G1's own); ``default_pos``, ``action_scale``, ``kd_over_kp``: the robot's, in it."""

    def __init__(self, weights, joint_names, default_pos, action_scale, kd_over_kp, *, rho=0.0, prior=True, skip=0,
                 tilt_only=False, method="", training=None):
        super().__init__()
        weights = dict(weights)
        self.method, self.training_args = method, training or {}
        self.rho, self.skip = float(rho), int(skip)
        # XMimic's sim-to-real recipe shows the policy the difference in tilt only, not in heading.
        self.tilt_only = bool(tilt_only)
        self.joint_names = list(joint_names)
        self.joints = len(self.joint_names)
        constants = {"default": default_pos, "scale": action_scale, "kd_over_kp": kd_over_kp}
        # The constants a checkpoint does carry must be the robot's.
        stored = {"default": ("ref_q0", "prior.default_q"), "scale": ("ref_alpha", "prior.alpha"),
                  "kd_over_kp": ("prior.kd_over_kp",)}
        for name, value in constants.items():
            value = torch.as_tensor(np.asarray(value, dtype=np.float32))
            for key in stored[name]:
                if key in weights and not torch.allclose(weights.pop(key).float(), value, rtol=1e-4, atol=1e-6):
                    raise ValueError(f"the checkpoint's {key} differs from the robot's")
            self.register_buffer(name, value)
        self.prior = bool(prior)
        self.mirrored = bool(weights.pop("symmetric_policy", False))
        self.encoder, self.decoder = _mlp(weights, "enc"), _mlp(weights, "dec")
        self.goal_norm = _Normalize(weights.pop("goal_norm.mean"), weights.pop("goal_norm.var"))
        mean, var = weights.pop("obs_norm.mean"), weights.pop("obs_norm.var")
        self.row = 3 * self.joints + 12
        self.keypoints = len(mean) == self.row + KEYPOINT_ERRORS
        self.history_norm = _Normalize(mean[:self.row], var[:self.row])
        self.error_norm = _Normalize(mean[self.row:], var[self.row:])
        for key in ("obs_norm.count", "goal_norm.count"):
            weights.pop(key, None)
        if weights:
            raise ValueError(f"the checkpoint has parts this loader does not know: {sorted(weights)}")
        self.latent = self.encoder[-1].out_features + self.skip * (15 + 2 * self.joints)
        errors = KEYPOINT_ERRORS if self.keypoints else 0
        expected = {"observation": self.row + errors, "goal": GOAL_FRAMES * (15 + 2 * self.joints),
                    "encoder input": GOAL_FRAMES * (15 + 2 * self.joints),
                    "decoder input": self.latent + HISTORY * self.row + errors, "action": self.joints}
        found = {"observation": len(mean), "goal": len(self.goal_norm.mean),
                 "encoder input": self.encoder[0].in_features, "decoder input": self.decoder[0].in_features,
                 "action": self.decoder[-1].out_features}
        if found != expected:
            raise ValueError(f"the checkpoint's sizes are {found}, not {expected}")
        # What the decoder gets beside the history: latent (twice when mirrored), prior, keypoint errors.
        self.condition = self.latent * (1 + self.mirrored) + self.joints + errors
        source, sign = _mirror(self.joint_names)
        n = self.joints
        self.register_buffer("joint_source", torch.tensor(source))
        self.register_buffer("joint_sign", torch.tensor(sign))
        row = [*source, *(n + s for s in source), *range(2 * n, 2 * n + 6), *(2 * n + 6 + s for s in source),
               *range(3 * n + 6, 3 * n + 12)]
        self.register_buffer("row_source", torch.tensor(row))
        self.register_buffer("row_sign", torch.tensor([*sign, *sign, *_TURN, *_VECTOR, *sign, *_ROTATION]))
        frame = [*range(15), *(15 + s for s in source), *(15 + n + s for s in source)]
        self.register_buffer("goal_source", torch.tensor([k * (15 + 2 * n) + i for k in range(GOAL_FRAMES) for i in frame]))
        self.register_buffer("goal_sign", torch.tensor(
            [*_VECTOR, *_ROTATION, *_VECTOR, *_TURN, *sign, *sign] * GOAL_FRAMES))
        for name, value in self.state_dict().items():
            if not torch.isfinite(value).all():
                raise ValueError(f"the checkpoint has a non-finite {name}")
        self.eval().requires_grad_(False)

    @classmethod
    def load(cls, path, joint_names, default_pos, action_scale, kd_over_kp):
        """Read a checkpoint of any of the four, as its trainer writes it."""
        path = Path(path)
        robot = (joint_names, default_pos, action_scale, kd_over_kp)
        if path.suffix == ".npz":
            return cls._load_xmimic(path, robot)
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        weights = {name: value.float() for name, value in saved["pi"].items()}
        args = saved.get("args", {})
        if (args.get("hist", HISTORY), args.get("goal_frames", GOAL_FRAMES)) != (HISTORY, GOAL_FRAMES):
            raise ValueError(f"{path.name}: the policy must read ten ticks and ten goal frames")
        architecture = saved.get("architecture")
        if architecture is not None:  # MimicNow
            if architecture.get("pi_body") or architecture.get("pi_res"):
                raise ValueError(f"{path.name}: XMimic's --pi_body and --pi_res networks are not supported")
            mode = architecture.get("action_prior", "off")
            if mode not in ("off", "reference_pd"):
                raise ValueError(f"{path.name}: unknown action prior {mode}")
            return cls(weights, *robot, rho=architecture.get("action_prior_rho", 0.0), prior=mode == "reference_pd",
                       skip=architecture.get("pi_skip", 0), method="MimicNow", training=args)
        unsupported = {"interface": "joint", "grip": False, "ref_enc": "mlp", "kp_skip": False, "pi_arch": "mlp",
                       "pi_goal_feet": False, "pi_fourier": None, "goal_offsets": "", "heading": "x"}
        for name, plain in unsupported.items():
            if (args.get(name) or plain) != plain:
                raise ValueError(f"{path.name}: trained with {name}={args[name]!r}, which this loader does not know")
        keypoints = args.get("obs_err", "none") == "kp"
        return cls(weights, *robot, prior="ref_q0" in weights, method="PartyMimic" if keypoints else "BlinkMimic",
                   training=args)

    @classmethod
    def _load_xmimic(cls, path, robot):
        with np.load(path, allow_pickle=False) as source:
            arrays = {name: source[name] for name in source.files}
        args = json.loads(str(arrays.pop("meta")))["args"]
        plain = {"pi_act": "elu", "pi_norm": "none", "pi_gate": 0, "pi_body": 0, "pi_res": 0,
                 "hist": HISTORY, "goal_frames": GOAL_FRAMES}
        for name, value in plain.items():
            if args.get(name, value) != value:
                raise ValueError(f"{path.name}: trained with --{name} {args[name]}; only {value!r} is supported")
        test = [arrays.pop(name, None) for name in ("test_oh", "test_g", "test_a")]
        weights = {}
        for name, value in arrays.items():
            network, _, rest = name.partition(".")
            if network in ("enc", "dec"):  # layers are counted without the activations, matrices are transposed
                index, _, leaf = rest.partition(".")
                name = f"{network}.{2 * int(index)}.{ {'w': 'weight', 'b': 'bias'}.get(leaf, leaf) }"
                value = value.T if leaf == "w" else value
            weights[name] = torch.from_numpy(np.array(value, dtype=np.float32))
        tracker = cls(weights, *robot, rho=args.get("action_prior_rho", 0.0), skip=args.get("pi_skip", 0),
                      tilt_only=args.get("obs_mode", "default") == "tilt", method="XMimic", training=args)
        if test[0] is not None:  # the actions its trainer computed for these inputs, in half precision
            action = tracker(torch.from_numpy(test[0]), tracker.reference_condition(torch.from_numpy(test[1]))).numpy()
            error = np.abs(action - test[2]).max() / max(1.0, np.abs(test[2]).max())
            if not error < 0.05:
                raise ValueError(f"{path.name}: actions differ from XMimic's own by {error:.1%} of the largest")
        return tracker

    # -- the reference's part: once per motion ------------------------------------------------
    def _encode(self, goal):
        normalized = self.goal_norm(goal)
        latent = torch.tanh(self.encoder(normalized))
        return torch.cat((latent, normalized[..., : self.skip * (15 + 2 * self.joints)]), -1)

    def _prior(self, goal):
        n = self.joints
        if not self.prior:
            return torch.zeros_like(goal[..., :n])
        target = goal[..., 15:15 + n] - self.default + self.rho * self.kd_over_kp * 10 * goal[..., 15 + n:15 + 2 * n]
        return target / self.scale

    def reference_condition(self, goal):
        """What the decoder needs of ``goal`` (batch, 730): latent, mirrored latent, prior."""
        if not self.mirrored:
            return torch.cat((self._encode(goal), self._prior(goal)), -1)
        mirrored = goal[..., self.goal_source] * self.goal_sign
        prior = (self._prior(goal) + self._prior(mirrored)[..., self.joint_source] * self.joint_sign) / 2
        return torch.cat((self._encode(goal), self._encode(mirrored), prior), -1)

    def encode(self, goal, batch=256):
        """``reference_condition`` of every frame, as numpy."""
        with torch.inference_mode():
            parts = [self.reference_condition(torch.from_numpy(goal[k:k + batch])) for k in range(0, len(goal), batch)]
        out = torch.cat(parts).numpy()
        if not np.isfinite(out).all():
            raise ValueError("the reference gives a non-finite goal encoding")
        return out

    # -- the control loop's part -----------------------------------------------------------------
    def forward(self, history, condition):
        """``history`` (batch, 10, 99), ``condition`` (batch, self.condition): ``reference_condition`` and, for
        PartyMimic, the keypoint errors. Returns the action (batch, 29)."""
        z, n = self.latent, self.joints
        rows = self.history_norm(history).flatten(-2)
        if self.keypoints:
            rows = torch.cat((rows, self.error_norm(condition[..., -KEYPOINT_ERRORS:])), -1)
        action = self.decoder(torch.cat((condition[..., :z], rows), -1))
        start = z
        if self.mirrored:
            rows = self.history_norm(history[..., self.row_source] * self.row_sign).flatten(-2)
            mirrored = self.decoder(torch.cat((condition[..., z:2 * z], rows), -1))
            action = (action + mirrored[..., self.joint_source] * self.joint_sign) / 2
            start = 2 * z
        return action + condition[..., start:start + n]
