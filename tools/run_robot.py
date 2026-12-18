"""Run a RoboJuDo-Plus pipeline on the robot (or the DDS simulator) from this Mac.

Adapted from RoboJuDo-Plus ``scripts/run_pipeline.py`` (commit bc8652a, CC BY 4.0,
Copyright (c) 2025 HansZ8). It knows RoboJuDo's configs and the ones in mimic2real.deploy,
and differs from the original in these points:
  * --net-if and --motion override the config's network interface and reference clip;
  * the main loop sleeps in short slices, because macOS wakes a 20 ms sleep 5-25 ms late;
  * garbage collection is frozen once the pipeline is built, because a full collection
    paused the control loop and the command writer for 20-70 ms;
  * the recorder and GR00T options are left out.

Usage:
  .venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7
      [--motion dance2_subject5 | --motion data/motions/synthetic_sway.npz]
"""

# Fix OMP performance issue on ARM platforms (Jetson); has to precede the numpy import.
import os
import platform

if platform.machine().startswith("aarch64"):
    os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import gc
import logging
import time
from pathlib import Path

import robojudo.pipeline
from robojudo.config.config_manager import ConfigManager

import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401  (registers the configs)

logger = logging.getLogger("robojudo")


def sleep_precisely(seconds: float, slice_s: float = 0.002):
    """Sleep in short slices: macOS can wake a single 20 ms sleep 5-25 ms late."""
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(slice_s, remaining))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", required=True, help="name of the config class to use")
    parser.add_argument("--net-if", help="robot-facing network interface instead of the config's")
    parser.add_argument("--motion", help="reference clip instead of the config's: a .npz path, or a clip name "
                        "looked up in the folder of the config's own clip")
    return parser.parse_args()


def load_config(args):
    cfg = ConfigManager(config_name=args.config).get_cfg()
    if args.net_if is not None:
        if not hasattr(cfg.env, "unitree"):
            raise SystemExit(f"--net-if applies to Unitree hardware configs; {args.config} has none")
        cfg.env.unitree.net_if = args.net_if
    if args.motion is not None:
        current = getattr(cfg.policy, "motion_file", None)
        if current is None:
            raise SystemExit(f"--motion applies to motion-tracking configs; {args.config} has no motion_file")
        motion = Path(args.motion)
        if motion.suffix != ".npz":
            motion = Path(current).parent / f"{args.motion}.npz"
        if not motion.is_file():
            raise SystemExit(f"motion clip not found: {motion}")
        cfg.policy = cfg.policy.model_copy(update={"motion_file": motion.resolve()})
        logger.info(f"Using motion: {cfg.policy.motion_file}")
    return cfg


def main():
    args = parse_args()
    logger.info(f"Using config: {args.config}")
    cfg = load_config(args)

    pipeline_class = getattr(robojudo.pipeline, cfg.pipeline_type)
    logger.info(f"Using pipeline: {cfg.pipeline_type} -> {pipeline_class}")
    pipeline = pipeline_class(cfg=cfg)
    # Models, motion caches and SDK objects built above are long-lived. Freezing them
    # keeps later full garbage collections short: an unfrozen one took 20-70 ms and
    # stalled the control loop and the command writer thread together.
    gc.collect()
    gc.freeze()

    if not cfg.env.is_sim:
        pipeline.prepare()
    elif getattr(pipeline, "_has_default_pose_mode", False):
        pipeline._set_default_pose_mode(True)
        logger.warning("Sim mode — holding default pose, press R to start motion")

    try:
        while not getattr(pipeline, "should_exit", False):
            time_start = time.time()
            pipeline.step()
            time_diff = time.time() - time_start

            # keep the pipeline running at the desired frequency
            if not cfg.run_fullspeed:
                time_diff = pipeline.dt - time_diff
                if time_diff > 0:
                    sleep_precisely(time_diff)
                elif not cfg.env.is_sim:
                    logger.error(f"Warning: frame drop -> {time_diff}")
                    if time_diff < -0.2:
                        logger.critical("Exiting due to excessive frame drop")
                        pipeline.env.shutdown()
                        time.sleep(10)
                        break
    finally:
        close_recording = getattr(pipeline, "close_recording", None)
        if close_recording is not None:
            close_recording()
        ctrl_manager = getattr(pipeline, "ctrl_manager", None)
        if ctrl_manager is not None:
            ctrl_manager.close()


if __name__ == "__main__":
    main()
