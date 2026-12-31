"""Run a RoboJuDo-Plus pipeline on the robot (or the DDS simulator) from this Mac.

Adapted from RoboJuDo-Plus ``scripts/run_pipeline.py`` (commit bc8652a, CC BY 4.0,
Copyright (c) 2025 HansZ8). It knows RoboJuDo's configs and the ones in mimic2real.deploy,
and differs from the original in these points:
  * --net-if and --motion override the config's network interface and reference clip;
  * the main loop sleeps in short slices, because macOS wakes a 20 ms sleep 5-25 ms late;
  * garbage collection is frozen once the pipeline is built, because a full collection
    paused the control loop and the command writer for 20-70 ms;
  * every tick of the main loop is recorded by mimic2real.deploy.tick_recorder into
    outputs/robot_logs/<UTC time>_<config>/ (--record-dir to choose, --no-record to turn off);
  * --mocap-body takes the pelvis from motion capture (OptiTrack Motive) as odometry, read
    and recorded every tick (mimic2real.mocap; docs/deployment.md, "Motion capture"); the
    record folder also gets natnet.raw, every packet as received, so the other rigid bodies
    (the balls) and loose markers are kept at Motive's full rate;
  * with motion capture the rigid body's turn on the pelvis is checked: its tilt against the IMU's
    before the start (a policy that reads the captured pose does not start when they differ), and
    the whole turn from the run's own record at the end, printed and kept as mount.json;
  * --motion-library gives the policy other motions to switch to while it runs, asked for by another
    program on this computer through --command-port (mimic2real.deploy.motion_switch;
    docs/deployment.md, "Motions on request"); --mocap-forward passes that program Motive's stream;
  * --policy-dir picks the exported official SuperMimic policy, whose configs need --mocap-body;
  * SIGTERM, SIGHUP and SIGINT (Ctrl+C) damp the robot, hold the damping --stop-hold seconds and
    then exit, as L1+R1+A does; an error in the loop also damps before the program ends. So a
    remote stop (tmux send-keys C-c, kill) never leaves the robot without commands mid-motion;
  * RoboJuDo's own recorder and the GR00T options are left out.

Usage:
  .venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7
      [--motion dance2_subject5 | --motion data/motions/synthetic_sway.npz]
      [--policy-dir policies/official_supermimic]   (g1_official_supermimic_motion_real, needs --mocap-body)
      [--record-dir outputs/robot_logs/<name> | --no-record]
      [--mocap-body <Streaming ID> (--mocap-server <Motive's address> | --mocap-relayed)]
"""

# Fix OMP performance issue on ARM platforms (Jetson); has to precede the numpy import.
import os
import platform

if platform.machine().startswith("aarch64"):
    os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import dataclasses
import gc
import json
import logging
import signal
import sys
import time
from pathlib import Path

import numpy as np
import robojudo.pipeline
from robojudo.config.config_manager import ConfigManager

import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401  (registers the configs)
from mimic2real.deploy.motion_switch import CommandPort, library_files
from mimic2real.deploy.tick_recorder import TickRecorder, check_record_dir, default_record_dir, load_record
from mimic2real.mocap.mount import mount_report, tilt_difference_deg
from mimic2real.mocap.odometry import MocapSettings
from mimic2real.mocap.rotations import normalize, rotate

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
    parser.add_argument("--policy-dir", type=Path,
                        help="exported official SuperMimic policy folder instead of the config's")
    parser.add_argument("--checkpoint", type=Path, help="policy checkpoint file instead of the config's")
    parser.add_argument("--joint-targets", choices=("clamp", "approach"), default="clamp",
                        help="PD targets beyond the joint limits: cut at the limit (default), or let through as far as "
                             "the joint still has room to it (mimic2real.deploy.joint_limits)")
    parser.add_argument("--place-by", choices=("feet", "pelvis"), default="feet",
                        help="official SuperMimic configs: what of the reference is put where the robot's is at the start, "
                             "the midpoint of the ankles (default) or the pelvis")
    parser.add_argument("--motion", help="reference clip instead of the config's: a .npz path, or a clip name "
                        "looked up in the folder of the config's own clip")
    switch = parser.add_argument_group("motions on request, from another program on this computer")
    switch.add_argument("--motion-library", nargs="+", type=Path, metavar="PATH",
                        help="motions to switch to while --motion plays or holds its last frame: .npz files or folders")
    switch.add_argument("--command-port", type=int, default=1520, help="UDP port the requests come in on")
    switch.add_argument("--state-to", default="127.0.0.1:1521", metavar="[HOST:]PORT",
                        help="where the robot's state goes every tick")
    record = parser.add_mutually_exclusive_group()
    record.add_argument("--record-dir", type=Path, help="new or empty folder for the per-tick record "
                        "(default: outputs/robot_logs/<UTC time>_<config>/)")
    record.add_argument("--no-record", action="store_true", help="do not record the ticks")
    mocap = parser.add_argument_group("motion capture (OptiTrack Motive) as odometry")
    mocap.add_argument("--mocap-body", type=int, help="Streaming ID of the G1's rigid body; turns it on")
    where = mocap.add_mutually_exclusive_group()
    where.add_argument("--mocap-server", help="Motive's address (this host is on Motive's network)")
    where.add_argument("--mocap-relayed", action="store_true",
                       help="only listen for packets tools/natnet_relay.py forwards to this host")
    mocap.add_argument("--mocap-multicast", nargs="?", const="239.255.42.99",
                       help="join Motive's multicast group (default group 239.255.42.99) instead of unicast")
    mocap.add_argument("--mocap-local-ip", default="0.0.0.0", help="this host's address on Motive's network")
    mocap.add_argument("--mocap-port", type=int, default=1511, help="data port (and the relay's target port)")
    mocap.add_argument("--mocap-forward", metavar="[HOST:]PORT",
                       help="also send every packet of Motive's stream there, for a second program that reads it")
    mocap.add_argument("--mocap-mount", type=float, nargs=3, metavar=("X", "Y", "Z"), default=(0.0, 0.0, 0.0),
                       help="the pelvis origin from the rigid body's pivot, m, along the pelvis's own axes "
                            "(forward, left, up)")
    mocap.add_argument("--mocap-mount-rotation", type=float, nargs=4, metavar=("W", "X", "Y", "Z"),
                       default=(1.0, 0.0, 0.0, 0.0),
                       help="the pelvis's axes in the rigid body's (a quaternion), as tools/mocap_mount_rotation.py "
                            "measures it from a run; the default takes the rigid body's axes for the pelvis's, "
                            "which holds only if it was made with the robot upright and facing the world's +x")
    mocap.add_argument("--mocap-stop-on-loss", type=float, nargs="?", const=0.2, metavar="SECONDS",
                       help="damp the robot once the policy has run this long without a tracked pose (0.2 s if no number "
                            "is given); a loss before the policy starts does not count; "
                            "without it a policy that reads the pose tracks on without position feedback")
    mocap.add_argument("--mocap-imu-limit", type=float, default=15.0, metavar="DEG",
                       help="take the pelvis IMU's orientation while the captured tilt is further than this from it: "
                            "Motive fits the rigid body the wrong way round (0: always take Motive's)")
    mocap.add_argument("--mocap-markers", metavar="FILE",
                       help="where the markers sit in the rigid body (tools/mocap_marker_model.py): while Motive does not "
                            "track the body, its pose is solved from the single markers and the IMU")
    parser.add_argument("--stop-hold", type=float, default=2.0,
                        help="seconds the damping command is held after a stop signal, before the program exits")
    args = parser.parse_args()
    if args.mocap_body is None and (args.mocap_server or args.mocap_relayed):
        parser.error("--mocap-server / --mocap-relayed need --mocap-body")
    if args.mocap_body is not None and not (args.mocap_server or args.mocap_relayed):
        parser.error("--mocap-body needs --mocap-server <Motive's address> or --mocap-relayed")
    return args


def mocap_settings(args) -> MocapSettings:
    rotation = normalize(args.mocap_mount_rotation)
    return MocapSettings(
        body_id=args.mocap_body,
        server=args.mocap_server,
        local_ip=args.mocap_local_ip,
        multicast=args.mocap_multicast,
        data_port=args.mocap_port,
        mount_offset=tuple(float(v) for v in rotate(rotation, args.mocap_mount)),  # to the rigid body's axes
        mount_rotation=tuple(float(v) for v in rotation),
        stop_on_loss=args.mocap_stop_on_loss,
        **({} if args.mocap_imu_limit > 0 else {"imu_heading_limit": None}),
        imu_tilt_limit=args.mocap_imu_limit if args.mocap_imu_limit > 0 else None,
        forward_to=args.mocap_forward,
        markers=args.mocap_markers,
    )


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
    if args.motion_library:
        from mimic2real.deploy.g1_supermimic_cfg import with_motion_library

        try:
            files = [f for path in args.motion_library for f in library_files(path)]
            cfg.policy = with_motion_library(cfg.policy, files)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"--motion-library: {exc}") from None
    if args.policy_dir is not None:
        if not hasattr(cfg.policy, "policy_dir"):
            raise SystemExit(f"--policy-dir applies to the official SuperMimic configs; {args.config} has none")
        if not (args.policy_dir / "policy_manifest.json").is_file():
            raise SystemExit(f"no policy_manifest.json in {args.policy_dir}")
        cfg.policy = cfg.policy.model_copy(update={"policy_dir": args.policy_dir.resolve()})
        logger.info(f"Using policy: {cfg.policy.policy_dir}")
    if args.checkpoint is not None:
        if "checkpoint" not in type(cfg.policy).model_fields:
            raise SystemExit(f"--checkpoint does not apply to {args.config}")
        if not args.checkpoint.is_file():
            raise SystemExit(f"no checkpoint at {args.checkpoint}")
        cfg.policy = cfg.policy.model_copy(update={"checkpoint": args.checkpoint.resolve()})
        logger.info(f"Using policy: {cfg.policy.checkpoint}")
    if args.place_by != "feet":
        if not hasattr(cfg.policy, "place_by"):
            raise SystemExit(f"--place-by applies to the official SuperMimic configs; {args.config} places no reference")
        cfg.policy = cfg.policy.model_copy(update={"place_by": args.place_by})
    if args.joint_targets != "clamp":
        from mimic2real.deploy.g1_supermimic_cfg import G1MocapRealEnvCfg

        if not isinstance(cfg.env, G1MocapRealEnvCfg):
            raise SystemExit(f"--joint-targets applies to the real-robot configs in mimic2real.deploy, not {args.config}")
        cfg.env = cfg.env.model_copy(update={"joint_targets": args.joint_targets})
        logger.warning("PD targets may go beyond the joint limits while the joints are away from them")
    if getattr(cfg, "mocap_required", False) and args.mocap_body is None:
        raise SystemExit(f"{args.config} reads the pelvis position: start it with motion capture (--mocap-body)")
    if args.mocap_body is not None:
        from mimic2real.deploy.g1_supermimic_cfg import G1MocapRealEnvCfg

        if not isinstance(cfg.env, G1MocapRealEnvCfg):
            raise SystemExit(f"--mocap-body applies to the real-robot configs in mimic2real.deploy; "
                             f"{args.config} has {type(cfg.env).__name__}")
        cfg.env = cfg.env.model_copy(update={"odometry_type": "MOCAP", "mocap": mocap_settings(args)})
        logger.info(f"Odometry: motion capture, rigid body {args.mocap_body}")
    return cfg


MOCAP_RAW_LOG = "natnet.raw"


def with_mocap_raw_log(cfg, record_dir):
    """Write every motion-capture packet into the record folder: returns the files the run
    puts there before the tick record starts."""
    mocap = getattr(cfg.env, "mocap", None)
    if record_dir is None or mocap is None or getattr(cfg.env, "odometry_type", None) != "MOCAP":
        return ()
    path = str(Path(record_dir) / MOCAP_RAW_LOG)
    cfg.env = cfg.env.model_copy(update={"mocap": dataclasses.replace(mocap, raw_log=path)})
    logger.info(f"Motion capture: every packet (all rigid bodies) to {path}")
    return (MOCAP_RAW_LOG,)


def record_dir_from_args(args):
    if args.no_record:
        return None
    if args.record_dir is None:
        return default_record_dir(args.config)
    try:
        return check_record_dir(args.record_dir)
    except FileExistsError as exc:
        raise SystemExit(f"--record-dir: {exc}") from None


def close_pipeline(pipeline):
    close_recording = getattr(pipeline, "close_recording", None)
    if close_recording is not None:
        close_recording()
    ctrl_manager = getattr(pipeline, "ctrl_manager", None)
    if ctrl_manager is not None:
        ctrl_manager.close()


FRESH_STATE_AGE = 0.02  # s
FRESH_STATE_WAIT = 1.0  # s


def wait_for_fresh_state(env, age=FRESH_STATE_AGE, wait=FRESH_STATE_WAIT):
    """Wait until the robot's low state is at most ``age`` old and, with motion capture, a tracked
    pose is within its timeout, for up to ``wait`` seconds.

    The full garbage collection before the loop holds the interpreter lock for about 0.2 s on the
    robot's Orin, and the low-state and motion-capture threads cannot take messages meanwhile: the
    first tick then found the state 0.2 s old, past the 0.1 s state timeout, and damped the robot,
    and found no tracked pose within its timeout (which can damp with --mocap-stop-on-loss). Envs without
    the check (the MuJoCo simulation) skip the wait; if the state stays old, the first tick's
    checks damp as before.
    """
    is_fresh = getattr(env, "state_is_fresh", None)
    if is_fresh is None:
        return
    odometry = getattr(env, "mocap_odometry", None)

    def ready():
        if not is_fresh(age):
            return False
        if odometry is None:
            return True
        odometry.update()
        return bool(odometry.is_valid)

    deadline = time.monotonic() + wait
    while not ready() and time.monotonic() < deadline:
        time.sleep(0.002)


LARGEST_TILT_DIFFERENCE_DEG = 2.0


def rigid_body_tilt_off(env, seconds=0.5):
    """Degrees between the captured pelvis's tilt and the IMU's, averaged over ``seconds``; None
    without a tracked pose."""
    odometry = env.mocap_odometry
    captured, imu = [], []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        odometry.update()
        if odometry.is_valid:
            captured.append(odometry.world_quaternion)
            imu.append(np.array(env.low_state.imu_state.quaternion, dtype=np.float64))  # wxyz
        time.sleep(0.02)
    return tilt_difference_deg(np.array(captured), np.array(imu)) if captured else None


def check_rigid_body_tilt(env, needs_pose):
    """Refuse to start a policy that reads the captured pose when the rigid body is tilted on the
    pelvis: then it was not made on an upright robot, and its heading is probably off as well,
    which turns every position error the policy sees. Other policies only get the warning."""
    if getattr(env, "mocap_odometry", None) is None:
        return
    off = rigid_body_tilt_off(env)
    if off is None:
        if needs_pose:
            raise SystemExit("Not started: motion capture gives no tracked pose of the rigid body")
        return
    logger.info(f"Motion capture: the rigid body's tilt differs from the pelvis IMU's by {off:.1f} deg")
    if off <= LARGEST_TILT_DIFFERENCE_DEG:
        return
    message = (f"the rigid body is tilted {off:.1f} deg on the pelvis (allowed {LARGEST_TILT_DIFFERENCE_DEG:g}): make it "
               "again with the robot standing upright and facing the world's +x, or measure its turn with a policy "
               "that does not read it (tools/mocap_mount_rotation.py) and pass --mocap-mount-rotation")
    if needs_pose:
        raise SystemExit(f"Not started: {message}")
    logger.warning(f"Motion capture: {message}, before running a policy that reads the captured pose")


def report_mount(folder):
    """Measure the rigid body's turn on the pelvis from the run's own record, print it and keep it
    as mount.json. Never raises: the run is over and its record is safe."""
    try:
        report = mount_report({Path(folder).name: load_record(folder)})
    except Exception as exc:
        logger.warning(f"Motion capture: the rigid body's turn on the pelvis was not measured ({exc})")
        return None
    (Path(folder) / "mount.json").write_text(json.dumps(report, indent=2) + "\n")
    turn = report["rigid_body_turn_left_uncorrected"]
    heading = f"{turn['yaw_deg']:.1f} deg about the vertical" if report["heading_measured"] else (
        "not measured about the vertical (the pelvis tilted too little)")
    line = (f"Motion capture: the rigid body is turned {heading}, pitch {turn['pitch_deg']:.1f}, "
            f"roll {turn['roll_deg']:.1f} deg on the pelvis")
    if report["within_limit"]:
        logger.info(line)
    else:
        logger.error(f"{line}. CALIBRATION IS OFF: do not run a policy that reads the captured pose without "
                     f"{report['run_robot_argument']}")
    return report


def policy_mode(pipeline):
    """The pipeline's mode by name; a pipeline without modes always runs its policy."""
    return getattr(getattr(pipeline, "mode", None), "name", "RL_DEFAULT")


def policy_running(pipeline):
    return policy_mode(pipeline) == "RL_DEFAULT"


STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


class StopSignals:
    """Turns SIGTERM, SIGHUP and SIGINT into a request the control loop answers by damping."""

    def __init__(self):
        self.name = None
        self.previous = {}

    def install(self):
        for sig in STOP_SIGNALS:
            self.previous[sig] = signal.signal(sig, self._handle)

    def restore(self):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)
        self.previous = {}

    def _handle(self, signum, frame):
        if self.name is None:
            self.name = signal.Signals(signum).name
        else:
            logger.warning(f"{signal.Signals(signum).name} while stopping: the robot is already being damped")


def damp(pipeline, reason):
    """Damp the robot (the env's shutdown, as for L1+R1+A and an excessive frame drop)."""
    shutdown = getattr(getattr(pipeline, "env", None), "shutdown", None)
    if shutdown is None:
        return False
    logger.critical(f"Damping the robot: {reason}")
    shutdown()
    return True


def main():
    args = parse_args()
    logger.info(f"Using config: {args.config}")
    cfg = load_config(args)
    record_dir = record_dir_from_args(args)
    early_files = with_mocap_raw_log(cfg, record_dir)

    pipeline_class = getattr(robojudo.pipeline, cfg.pipeline_type)
    logger.info(f"Using pipeline: {cfg.pipeline_type} -> {pipeline_class}")
    pipeline = pipeline_class(cfg=cfg)
    recorder = None
    if record_dir is not None:
        try:
            recorder = TickRecorder(pipeline, record_dir, config_name=args.config, cfg=cfg, argv=sys.argv,
                                    allowed_files=early_files)
        except BaseException:
            logger.critical("Could not start the tick record; use --no-record to run without it")
            close_pipeline(pipeline)
            raise
        logger.info(f"Recording every tick to {recorder.folder}")
        if recorder.absent_fields:
            logger.warning("Tick record fields without a source (NaN / -1): " + ", ".join(recorder.absent_fields))
    # Models, motion caches and SDK objects built above are long-lived. Freezing them
    # keeps later full garbage collections short: an unfrozen one took 20-70 ms and
    # stalled the control loop and the command writer thread together.
    gc.collect()
    gc.freeze()
    env = getattr(pipeline, "env", None)
    wait_for_fresh_state(env)
    try:
        check_rigid_body_tilt(env, needs_pose=getattr(cfg, "mocap_required", False))
    except SystemExit as exc:
        close_pipeline(pipeline)
        if recorder is not None:
            recorder.close(str(exc))
        raise

    requests = None
    if args.motion_library:
        requests = CommandPort(args.command_port, args.state_to)
        logger.info(f"Motions on request: port {requests.port}; the robot's state goes to {args.state_to}")
    stop = StopSignals()
    stop.install()
    if not cfg.env.is_sim:
        pipeline.prepare()
    elif getattr(pipeline, "_has_default_pose_mode", False):
        pipeline._set_default_pose_mode(True)
        logger.warning("Sim mode — holding default pose, press R to start motion")

    odometry = getattr(env, "mocap_odometry", None)
    exit_reason = "the pipeline asked to exit"
    damped = False
    try:
        while not getattr(pipeline, "should_exit", False):
            if stop.name is not None:
                exit_reason = f"stopped by {stop.name}"
                damped = damp(pipeline, exit_reason)
                if damped:
                    sleep_precisely(args.stop_hold)
                break
            start_wall_ns = time.time_ns()
            if recorder is not None:
                recorder.begin_tick(start_wall_ns, time.monotonic_ns())
            if requests is not None:
                requests.poll(pipeline._inner_policy(), policy_running(pipeline))
            if odometry is not None:
                odometry.needed(policy_running(pipeline))
            pipeline.step()
            if recorder is not None:
                recorder.end_tick(time.time_ns(), time.monotonic_ns())
            if requests is not None:
                requests.publish(env, pipeline._inner_policy(), policy_mode(pipeline), policy_running(pipeline))
            # Busy time includes the recorder's copy, so the sleep below absorbs it.
            busy = time.time() - start_wall_ns * 1e-9

            # keep the pipeline running at the desired frequency
            if not cfg.run_fullspeed:
                time_diff = pipeline.dt - busy
                if recorder is not None:
                    recorder.finish_tick(busy, max(time_diff, 0.0), frame_drop=time_diff <= 0)
                if time_diff > 0:
                    sleep_precisely(time_diff)
                elif not cfg.env.is_sim:
                    logger.error(f"Warning: frame drop -> {time_diff}")
                    if time_diff < -0.2:
                        exit_reason = "excessive frame drop"
                        logger.critical("Exiting due to excessive frame drop")
                        pipeline.env.shutdown()
                        time.sleep(10)
                        break
            elif recorder is not None:
                recorder.finish_tick(busy, 0.0, frame_drop=False)
    except BaseException as exc:
        exit_reason = "KeyboardInterrupt" if isinstance(exc, KeyboardInterrupt) else (
            f"exception: {type(exc).__name__}: {exc}")
        if not damped:
            try:
                if damp(pipeline, exit_reason):
                    sleep_precisely(args.stop_hold)
            except BaseException:
                logger.exception("Could not damp the robot")
        raise
    finally:
        stop.restore()
        if requests is not None:
            requests.close()
        try:
            close_pipeline(pipeline)
        finally:
            odometry = getattr(env, "mocap_odometry", None)
            if recorder is not None:
                folder = recorder.close(exit_reason)
                logger.info(f"Tick record: {recorder.n_ticks} ticks in {folder} ({exit_reason})")
                if odometry is not None and recorder.n_ticks:
                    report_mount(folder)
            for problem in odometry.problems() if odometry is not None else ():
                logger.warning(f"Motion capture: {problem}")


if __name__ == "__main__":
    main()
