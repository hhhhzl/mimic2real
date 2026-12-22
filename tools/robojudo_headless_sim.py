"""Run a RoboJuDo-Plus simulation pipeline without a window and report whether the robot stays up.

RoboJuDo's MujocoEnv always opens a mujoco_viewer window and its simulation
configs listen to the keyboard. This runner swaps the viewer for a stub, drops
the keyboard controller and steps the pipeline as fast as it can, so a deployment
checkpoint can be checked from a terminal or a script. The physics, observation
construction, inference backend and PD control are RoboJuDo's own.

Run it with the deployment environment (.venv-deploy), not the training one:
  .venv-deploy/bin/python tools/robojudo_headless_sim.py [-c g1_supermimic_motion] [--steps 1500]
      [--checkpoint policy.pt] [--motion walk1_subject1 | path/to/clip.npz]
--checkpoint and --motion replace the config's policy checkpoint and reference clip, so
several checkpoints and clips can be compared under one configuration.
A motion policy counts as fallen with the training failure test: pelvis height
more than 0.25 m from the reference, or projected-gravity z more than 0.8 from
the reference. Other policies use an absolute base height (--min-height).
PD targets beyond the joint limits are counted the way the robot run sees them: UnitreeSdkEnv
clamps them on hardware and logs at most one "Clamped Unitree PD targets" line a second,
while MuJoCo applies them unclamped, as in training. --clamp-targets clamps them here too.
Exits non-zero on a fall or a non-finite state.
Only the JSON report goes to stdout; RoboJuDo's own log lines are sent to stderr.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]

class _HeadlessViewer:
    """Enough of mujoco_viewer.MujocoViewer for MujocoEnv to run without a display."""

    def __init__(self, *args, **kwargs):
        self.cam = SimpleNamespace(distance=0.0, elevation=0.0, azimuth=0.0, lookat=np.zeros(3))
        self.is_alive = False

    def render(self):
        pass

    def close(self):
        pass


def _cos_tilt(quat_wxyz) -> float:
    """z of the body's up axis in the world frame, i.e. cosine of the tilt from vertical."""
    return float(1 - 2 * (quat_wxyz[1] ** 2 + quat_wxyz[2] ** 2))


def _yaw(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", default="g1_supermimic_motion")
    parser.add_argument("--steps", type=int, default=1500, help="control steps at 50 Hz")
    parser.add_argument("--min-height", type=float, default=0.5,
                        help="base height that counts as a fall for policies without a reference motion [m]")
    parser.add_argument("--checkpoint", type=Path, help="policy checkpoint instead of the config's")
    parser.add_argument("--motion", help="LAFAN1 clip name or .npz path instead of the config's reference motion")
    parser.add_argument("--clamp-targets", action="store_true",
                        help="clamp PD targets to the joint limits as UnitreeSdkEnv does on the robot")
    args = parser.parse_args()

    # RoboJuDo logs and prints to stdout; keep stdout for the report alone.
    sys.stdout.flush()
    report_fd = os.dup(1)
    os.dup2(2, 1)

    import mujoco_viewer

    mujoco_viewer.MujocoViewer = _HeadlessViewer
    import robojudo.pipeline
    from robojudo.config.config_manager import ConfigManager

    import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401  (registers the configs)

    cfg = ConfigManager(config_name=args.config).get_cfg()
    if not cfg.env.is_sim:
        sys.exit(f"{args.config} is a hardware config; this runner is for simulation only")
    cfg.ctrl = []
    update = {}
    if args.checkpoint is not None:
        update["checkpoint"] = args.checkpoint.resolve()
    if args.motion is not None:
        motion_file = Path(args.motion)
        if motion_file.suffix != ".npz":
            motion_file = WORKSPACE / "third_party/supermimic_mjlab/src/assets/motions/g1/lafan1_npz" / f"{args.motion}.npz"
        if not motion_file.is_file():
            sys.exit(f"motion file not found: {motion_file}")
        update["motion_file"] = motion_file
    if update:
        cfg.policy = cfg.policy.model_copy(update=update)
    if hasattr(cfg.env, "visualize_extras"):
        cfg.env.visualize_extras = False
    pipeline = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    env = pipeline.env
    policy = pipeline._inner_policy()
    motion = getattr(policy, "motion", None)
    reference_index = None
    if motion is not None:
        names = list(policy.cfg_obs_dof.joint_names)
        reference_index = [names.index(n) for n in env.joint_names]
        pelvis = list(motion.body_names).index("pelvis")

    policy_dt = 1.0 / getattr(cfg.policy, "freq", 50)  # one pipeline.step() is one control step
    limits = np.asarray(env.position_limits, dtype=np.float64)
    overshoots = []
    env_step = env.step

    def step_with_limits(pd_target, hand_pose=None):
        target = np.asarray(pd_target, dtype=np.float64)
        clamped = np.clip(target, limits[:, 0], limits[:, 1])
        overshoots.append(target - clamped)
        return env_step(clamped if args.clamp_targets else pd_target, hand_pose)

    env.step = step_with_limits
    heights, tilts, joint_errors, height_errors, gravity_errors, step_ms = [], [], [], [], [], []
    pelvis_xy, reference_pelvis, foot_pos = [], [], []
    feet = [env.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    fell_at = None
    start_yaw = reference_start_yaw = None
    for step in range(args.steps):
        start = time.perf_counter()
        pipeline.step()
        step_ms.append(1000 * (time.perf_counter() - start))
        height = float(env.data.qpos[2])
        quat = env.data.qpos[3:7]
        gravity_z = _cos_tilt(quat)
        heights.append(height)
        pelvis_xy.append(np.array(env.data.qpos[:2]))
        if start_yaw is None:
            start_yaw = _yaw(quat)
        foot_pos.append(np.array(env.data.xpos[feet]))
        tilts.append(float(np.degrees(np.arccos(np.clip(gravity_z, -1, 1)))))
        if not np.isfinite(env.data.qpos).all():
            sys.exit(f"non-finite simulator state at step {step}")
        if reference_index is not None:
            # The policy has advanced its frame counter; compare with the frame it tracked.
            frame = min(max(policy.timestep - 1, 0), motion.length - 1)
            reference = motion.data["joint_pos"][frame].numpy()[reference_index]
            joint_errors.append(float(np.abs(np.asarray(env.dof_pos) - reference).mean()))
            reference_pelvis.append(motion.data["body_pos_w"][frame, pelvis].numpy())
            if reference_start_yaw is None:
                reference_start_yaw = _yaw(motion.data["body_quat_w"][frame, pelvis].numpy())
            height_errors.append(abs(height - float(reference_pelvis[-1][2])))
            gravity_errors.append(abs(gravity_z - _cos_tilt(motion.data["body_quat_w"][frame, pelvis].numpy())))
            fallen = height_errors[-1] > 0.25 or gravity_errors[-1] > 0.8
        else:
            fallen = height < args.min_height
        if fallen:
            fell_at = step
            break
    over = np.abs(np.asarray(overshoots)) if overshoots else np.zeros((0, len(limits)))
    clamped_steps = np.flatnonzero(over.max(axis=1) > 0) if len(over) else np.array([], dtype=int)
    line_times, line_overshoots, last_line = [], [], -np.inf
    for index in clamped_steps:
        if index * policy_dt - last_line >= 1.0:
            last_line = index * policy_dt
            line_times.append(last_line)
            line_overshoots.append(float(over[index].max()))
    log_lines = len(line_times)
    target_limits = {
        "clamped": args.clamp_targets,
        "steps_beyond_limits_fraction": round(len(clamped_steps) / max(len(over), 1), 4),
        "log_lines_per_min": round(60 * log_lines / max(len(over) * policy_dt, policy_dt), 1),
        "log_lines_per_10s": np.bincount(np.asarray(line_times, dtype=int) // 10,
                                           minlength=int(len(over) * policy_dt // 10) + 1).tolist(),
        # Largest overshoot among the logged lines in each 10 s, sampled as the robot log samples it.
        "logged_overshoot_max_per_10s": [
            round(max((o for t, o in zip(line_times, line_overshoots) if int(t // 10) == b), default=0.0), 2)
            for b in range(int(len(over) * policy_dt // 10) + 1)
        ],
        "overshoot_max_rad": {
            env.joint_names[j]: round(float(over[:, j].max()), 3)
            for j in np.flatnonzero(over.max(axis=0) > 0)
        } if len(over) else {},
    }
    drift = None
    if reference_pelvis:
        # Both paths from their first tick, the reference turned to the robot's starting heading.
        # The policy sees only the reference's relative motion, so a drift is never corrected.
        turn = start_yaw - reference_start_yaw
        rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        robot_path = np.asarray(pelvis_xy) - pelvis_xy[0]
        reference_path = (np.asarray(reference_pelvis)[:, :2] - reference_pelvis[0][:2]) @ rotation.T
        drift = np.linalg.norm(robot_path - reference_path, axis=1)
    report = {
        "config": args.config,
        "checkpoint": str(getattr(cfg.policy, "checkpoint", "")),
        "motion": getattr(motion, "name", None),
        "inference_backend": getattr(policy, "inference_backend", None),
        "checkpoint_iteration": getattr(policy, "saved", {}).get("iteration"),
        "reference_dim": getattr(getattr(policy, "model", None), "reference_dim", None),
        "actor_dims": getattr(policy, "saved", {}).get("config", {}).get("actor_dims"),
        "steps": len(heights),
        "fell_at_step": fell_at,
        "base_height_min": round(min(heights), 3),
        "base_height_mean": round(float(np.mean(heights)), 3),
        "reference_height_min": round(float(np.min(reference_pelvis, axis=0)[2]), 3) if reference_pelvis else None,
        # Peak-to-peak pelvis travel, to see whether an in-place motion was followed or only stood through.
        "pelvis_travel_xy_m": np.ptp(pelvis_xy, axis=0).round(3).tolist(),
        "reference_pelvis_travel_xy_m": (
            np.ptp(np.asarray(reference_pelvis, dtype=float), axis=0)[:2].round(3).tolist() if reference_pelvis else None
        ),
        # Horizontal pelvis distance from where the reference puts it: largest, and at the last tick.
        "pelvis_drift_from_reference_m": (
            {"max": round(float(drift.max()), 3), "end": round(float(drift[-1]), 3)} if drift is not None else None
        ),
        # Per foot (left, right): horizontal travel and highest lift above its lowest point; steps show up here.
        "foot_travel_xy_m": np.linalg.norm(np.ptp(foot_pos, axis=0)[:, :2], axis=-1).round(3).tolist(),
        "foot_lift_max_m": np.ptp(foot_pos, axis=0)[:, 2].round(3).tolist(),
        "tilt_max_deg": round(max(tilts), 1),
        "joint_tracking_error_mean_rad": round(float(np.mean(joint_errors)), 4) if joint_errors else None,
        "pelvis_height_error_max": round(max(height_errors), 3) if height_errors else None,
        "gravity_z_error_max": round(max(gravity_errors), 3) if gravity_errors else None,
        "pd_targets_beyond_joint_limits": target_limits,
        "pipeline_step_ms_median": round(float(np.median(step_ms)), 2),
        "pipeline_step_ms_p99": round(float(np.percentile(step_ms, 99)), 2),
    }
    sys.stdout.flush()
    with os.fdopen(report_fd, "w") as report_out:
        report_out.write(json.dumps(report, indent=2) + "\n")
    env.shutdown()
    if fell_at is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
