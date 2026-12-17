"""Generate an in-place SuperMimic reference clip: repeated squats or a side-to-side weight shift.

LAFAN1 has no slow, in-place squat or weight shift, so these clips are built from scratch.
Every frame keeps both feet flat on the ground where they started and puts the whole-body
centre of mass where the default pose has it, shifted sideways for a weight shift, so the
reference is statically balanced in every frame. The clip starts and ends in RoboJuDo-Plus's
default pose, the pose Y ramps to before X starts tracking, so tracking starts without a
jump. Arms and waist stay in that pose; only the legs and the pelvis move.

  squat  lower the pelvis by --depth (leaning it forward by --lean), pause, rise, pause
  sway   shift the centre of mass --shift to the left, pause, back, to the right, pause, back

Each move follows a minimum-jerk profile over --move seconds and the pattern repeats --reps
times. After the last rep the default pose is held for --tail seconds, so the operator can
press B before the clip ends. Velocities and body states come from the LAFAN1 converter's
motion_to_arrays, so the clip follows the training clips' conventions.

Run it with the training environment:
  .venv/bin/python tools/make_synthetic_clip.py squat [--reps 3] [--depth 0.10]
  .venv/bin/python tools/make_synthetic_clip.py sway [--reps 2] [--shift 0.05]
Writes data/motions/synthetic_<mode>.npz by default and prints the kinematic checks: foot
drift, joint-limit margin and how far the centre of mass stays inside the feet.
"""

import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
SUPERMIMIC = WORKSPACE / "third_party/supermimic_mjlab"
CONVERTER = SUPERMIMIC / "scripts/data/convert_lafan_to_npz.py"
FPS = 50.0
# Height of the lowest foot contact point in the LAFAN1 clips' standing frames.
FOOT_CLEARANCE = 0.0045
# RoboJuDo-Plus g1_supermimic_policy_cfg._DEFAULT; every other joint is zero.
DEFAULT_POSE = {
    "left_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_hip_pitch_joint": -0.312,
    "right_knee_joint": 0.669,
    "right_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_elbow_joint": 0.6,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_elbow_joint": 0.6,
}
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
SIDES = ("left", "right")
IK_DAMPING = 1e-3
IK_TOLERANCE = 1e-7
# Roughly how far the centre of mass moves per metre of pelvis travel with the feet fixed.
COM_PER_PELVIS = 0.8
COM_TOLERANCE = 1e-6


def load_converter():
    spec = importlib.util.spec_from_file_location("convert_lafan_to_npz", CONVERTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def min_jerk(start: float, end: float, count: int) -> np.ndarray:
    """count samples after start up to end, with zero velocity and acceleration at both ends."""
    tau = np.arange(1, count + 1) / count
    return start + (end - start) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)


def progress(args) -> np.ndarray:
    """Per-frame squat depth fraction in [0, 1], or sideways shift fraction in [-1, 1] (+ is left)."""
    if args.mode == "squat":
        rep = [(1, args.move), (1, args.pause), (0, args.move), (0, args.pause)]
    else:
        rep = [(1, args.move), (1, args.pause), (0, args.move), (-1, args.move), (-1, args.pause), (0, args.move)]
    values = [np.zeros(round(args.lead * FPS) + 1)]
    for target, seconds in [*rep * args.reps, (0, args.tail)]:
        values.append(min_jerk(values[-1][-1], target, round(seconds * FPS)))
    return np.concatenate(values)


class Legs:
    """Damped least-squares IK that holds each ankle_roll_link at a fixed world pose."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.feet = {side: model.body(f"{side}_ankle_roll_link").id for side in SIDES}
        joints = {side: [model.joint(f"{side}_{name}_joint").id for name in LEG_JOINTS] for side in SIDES}
        self.qadr = {side: model.jnt_qposadr[ids] for side, ids in joints.items()}
        self.vadr = {side: model.jnt_dofadr[ids] for side, ids in joints.items()}
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.targets = {}

    def hold_current_feet(self):
        self.targets = {side: (self.data.xpos[b].copy(), self.data.xquat[b].copy()) for side, b in self.feet.items()}

    def solve(self, iterations=100):
        """Move the leg joints until both feet are on target; leaves kinematics and COM up to date."""
        model, data = self.model, self.data
        inverse = np.empty(4)
        for _ in range(iterations):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            errors = {}
            for side, body in self.feet.items():
                position, quaternion = self.targets[side]
                error = np.empty(6)
                error[:3] = position - data.xpos[body]
                mujoco.mju_negQuat(inverse, data.xquat[body])
                difference = np.empty(4)
                mujoco.mju_mulQuat(difference, quaternion, inverse)
                mujoco.mju_quat2Vel(error[3:], difference, 1.0)
                errors[side] = error
            if max(np.abs(e).max() for e in errors.values()) < IK_TOLERANCE:
                return
            for side, error in errors.items():
                mujoco.mj_jacBody(model, data, self.jacp, self.jacr, self.feet[side])
                jacobian = np.vstack([self.jacp[:, self.vadr[side]], self.jacr[:, self.vadr[side]]])
                gram = jacobian @ jacobian.T + IK_DAMPING**2 * np.eye(6)
                data.qpos[self.qadr[side]] += jacobian.T @ np.linalg.solve(gram, error)
        raise RuntimeError("leg IK did not converge; the pelvis target is out of reach")


def pitch_quaternion(angle: float) -> np.ndarray:
    """Rotation about the world y axis; positive tilts the pelvis forward."""
    return np.array([np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0])


def support_margin(points: np.ndarray, com: np.ndarray) -> np.ndarray:
    """Signed distance of each COM (N, 2) to the convex hull of points (M, 2): positive inside."""
    ordered = sorted(map(tuple, points))

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) >= 2 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                       - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    hull = np.array(half(ordered) + half(ordered[::-1]))  # counter-clockwise
    edges = np.roll(hull, -1, axis=0) - hull
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1) / np.linalg.norm(edges, axis=1, keepdims=True)
    return np.min(np.einsum("ek,nek->ne", normals, com[:, None, :] - hull[None]), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("squat", "sway"))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--depth", type=float, default=0.10, help="squat: pelvis drop [m]")
    parser.add_argument("--lean", type=float, default=0.15, help="squat: forward pelvis tilt at full depth [rad]")
    parser.add_argument("--shift", type=float, default=0.05, help="sway: sideways centre-of-mass shift [m]")
    parser.add_argument("--move", type=float, default=2.0, help="seconds per move")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds held at each end of a move")
    parser.add_argument("--lead", type=float, default=2.0, help="seconds in the default pose before the first move")
    parser.add_argument("--tail", type=float, default=40.0, help="seconds in the default pose after the last move")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.reps < 1 or min(args.move, args.pause, args.lead, args.tail) <= 0:
        parser.error("--reps must be at least 1 and every duration positive")

    converter = load_converter()
    # The training robot, compiled as the converter compiles it for the LAFAN1 clips.
    model, joint_names, body_names, model_source = converter.load_robot()
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or model.body(1).name != body_names[0]:
        raise SystemExit("expected the floating base as the first joint, on the first body (pelvis)")
    data = mujoco.MjData(model)
    legs = Legs(model, data)

    # Frame 0: the default pose, pelvis upright over the origin, lowest foot point at the ground.
    data.qpos[:] = model.qpos0
    data.qpos[:3] = 0.0, 0.0, 1.0
    data.qpos[3:7] = 1.0, 0.0, 0.0, 0.0
    for name, value in DEFAULT_POSE.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_kinematics(model, data)
    contacts = [g for g in range(model.ngeom)
                if model.geom_bodyid[g] in legs.feet.values() and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    lowest = min(data.geom_xpos[g, 2] - model.geom_size[g, 0] for g in contacts)
    data.qpos[2] += FOOT_CLEARANCE - lowest
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    legs.hold_current_feet()
    start_height = data.qpos[2]
    start_com = data.subtree_com[1, :2].copy()
    support = data.geom_xpos[contacts, :2].copy()

    fractions = progress(args)
    qpos = np.empty((len(fractions), model.nq))
    com = np.empty((len(fractions), 2))
    for frame, fraction in enumerate(fractions):
        if args.mode == "squat":
            data.qpos[2] = start_height - args.depth * fraction
            data.qpos[3:7] = pitch_quaternion(args.lean * fraction)
            target = start_com
        else:
            target = start_com + (0.0, args.shift * fraction)
        for _ in range(50):
            legs.solve()
            error = target - data.subtree_com[1, :2]
            if np.abs(error).max() < COM_TOLERANCE:
                break
            data.qpos[:2] += error / COM_PER_PELVIS
        else:
            raise RuntimeError(f"frame {frame}: centre of mass did not settle on target")
        qpos[frame] = data.qpos
        com[frame] = data.subtree_com[1, :2]

    # The converter takes root position, wxyz quaternion and joints in LAFAN1 CSV order.
    csv_adr = [model.jnt_qposadr[model.joint(name).id] for name in converter.CSV_JOINT_NAMES]
    motion = np.concatenate([qpos[:, :7], qpos[:, csv_adr]], axis=1)
    arrays = converter.motion_to_arrays(model, joint_names, body_names, motion, FPS)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    description = "synthetic " + json.dumps(settings, sort_keys=True)
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "robot.mjb"
        mujoco.mj_saveModel(model, str(binary), None)
        model_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    arrays.update({
        "source_file": np.asarray(description),
        "source_sha256": np.asarray(hashlib.sha256(description.encode()).hexdigest()),
        "input_fps": np.array([FPS], dtype=np.float32),
        "input_quaternion_order": np.asarray("wxyz"),
        "model_source": np.asarray(model_source),
        "model_sha256": np.asarray(model_hash),
        "mujoco_version": np.asarray(mujoco.__version__),
        "schema_version": np.array([1], dtype=np.int32),
    })
    output = args.output or WORKSPACE / "data/motions" / f"synthetic_{args.mode}.npz"
    converter.save_npz(output, arrays)

    # Checks on the saved arrays, not on the solver's own state.
    bodies = list(body_names)
    feet = [bodies.index(f"{side}_ankle_roll_link") for side in SIDES]
    foot_pos = arrays["body_pos_w"][:, feet].astype(float)
    foot_quat = arrays["body_quat_w"][:, feet].astype(float)
    foot_tilt = 2 * np.arccos(np.clip(np.abs(np.sum(foot_quat * foot_quat[:1], axis=-1)), 0, 1))
    hinge = [model.joint(name).id for name in joint_names]
    low, high = model.jnt_range[hinge, 0], model.jnt_range[hinge, 1]
    margin = np.minimum(arrays["joint_pos"] - low, high - arrays["joint_pos"]).min(axis=0)
    tightest = int(np.argmin(margin))
    pelvis = arrays["body_pos_w"][:, 0].astype(float)
    leg = [joint_names.index(f"{side}_{name}_joint") for side in SIDES for name in LEG_JOINTS]
    report = {
        "output": str(output),
        "frames": len(fractions),
        "duration_s": round((len(fractions) - 1) / FPS, 2),
        "pelvis_height_m": [round(float(pelvis[:, 2].min()), 3), round(float(pelvis[:, 2].max()), 3)],
        "pelvis_travel_m": {axis: round(float(np.ptp(pelvis[:, i])), 3) for i, axis in enumerate("xy")},
        "com_travel_m": {axis: round(float(np.ptp(com[:, i])), 3) for i, axis in enumerate("xy")},
        "com_support_margin_min_m": round(float(support_margin(support, com).min()), 3),
        "foot_drift_max_m": float(np.abs(foot_pos - foot_pos[:1]).max()),
        "foot_rotation_max_rad": float(foot_tilt.max()),
        "joint_limit_margin_min_rad": round(float(margin[tightest]), 3),
        "joint_nearest_limit": joint_names[tightest],
        "leg_joint_range_rad": {joint_names[j]: [round(float(arrays["joint_pos"][:, j].min()), 3),
                                                 round(float(arrays["joint_pos"][:, j].max()), 3)]
                                for j in leg[:6]},
        "joint_speed_max_rad_s": round(float(np.abs(arrays["joint_vel"]).max()), 3),
    }
    print(json.dumps(report, indent=2))
    if margin[tightest] < 0.05:
        raise SystemExit(f"{joint_names[tightest]} comes within 0.05 rad of its limit; use a smaller --depth or --shift")


if __name__ == "__main__":
    main()
