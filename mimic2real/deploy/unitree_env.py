"""RoboJuDo-Plus environment that drives a Unitree robot through unitree_sdk2py, for use on macOS.

Adapted from RoboJuDo-Plus ``robojudo/environment/unitree_env.py`` (commit bc8652a,
CC BY 4.0, Copyright (c) 2025 HansZ8) and changed to follow its ``UnitreeCppEnv``:
writer thread, command modes, joint limits (``joint_limits``), watchdogs and state checks, and with
motion capture as a fourth odometry source (``odometry_type="MOCAP"``, ``mimic2real.mocap``).
"""

import logging
import threading
import time
from enum import Enum

import numpy as np
from robojudo.environment import Environment, env_registry
from robojudo.environment.env_cfgs import UnitreeEnvCfg
from robojudo.environment.utils.unitree_command import (
    MotorMode,
    init_cmd_go,
    init_cmd_hg,
)
from robojudo.environment.utils.unitree_rotation import transform_imu_data
from robojudo.tools.retarget import HandRetarget
from robojudo.utils.rotation import TransformAlignment
from robojudo.utils.util_func import calc_heading_quat_np
from scipy.spatial.transform import Rotation as sRot

# Unitree SDK
from unitree_sdk2py.core.channel import (  # type: ignore
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import (  # type: ignore
    unitree_go_msg_dds__LowCmd_,
    unitree_go_msg_dds__SportModeState_,
    unitree_hg_msg_dds__HandCmd_,
    unitree_hg_msg_dds__LowCmd_,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo  # type: ignore
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo  # type: ignore
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_ as SportModeState  # type: ignore
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_  # type: ignore
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdHG  # type: ignore
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG  # type: ignore
from unitree_sdk2py.utils.crc import CRC  # type: ignore
from unitree_sdk2py.utils.thread import RecurrentThread  # type: ignore

from mimic2real.deploy.joint_limits import cap_torque, limit_targets

logger = logging.getLogger(__name__)

STATE_WAIT_SECONDS = 10.0
MOTION_SWITCHER_ATTEMPTS = 6
# The G1 publishes its low state 1000 times a second. Decoding one message in Python costs about
# 0.5 ms on the robot's Orin and checking its CRC 0.4 ms, all under the interpreter lock: handling
# every message took most of a core and the control loop overran every tick. The state reader
# takes only the newest message, this often.
STATE_READ_PERIOD = 0.004


class LatestStateReader:
    """Takes the newest message of a topic every ``period`` seconds and hands it to ``handler``.

    The reader keeps one message (history depth 1), so messages that arrive between two reads are
    replaced before Python decodes them; a DDS listener would decode every one of them.
    """

    def __init__(self, topic: str, msg_type, handler, period: float = STATE_READ_PERIOD):
        from cyclonedds.qos import Policy, Qos  # type: ignore
        from unitree_sdk2py.core.channel import ChannelFactory  # type: ignore

        self._channel = ChannelFactory().CreateChannel(topic, msg_type)
        self._channel.SetReader(Qos(Policy.History.KeepLast(1)))
        self._handler = handler
        self._period = period
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="low_state", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            sample = self._channel.Read(0.5)  # waits for the next message, then takes the newest
            if sample is not None and hasattr(sample, "motor_state"):  # not an invalid sample
                self._handler(sample)
            self._stop.wait(self._period)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


class CommandMode(Enum):
    PASSIVE = "passive"
    DAMPING = "damping"
    POSITION = "position"


@env_registry.register
class UnitreeSdkEnv(Environment):
    """Unitree robot through unitree_sdk2py, with the deployment safety of UnitreeCppEnv.

    Commands follow unitree_cpp's UnitreeController: a writer thread republishes the
    current motor command every ``control_dt``, ``step`` also publishes immediately,
    and three command modes exist (passive, damping, position). With
    ``command_timeout`` set, a position command older than the timeout is replaced by
    damping in the writer thread; with ``state_timeout`` set, ``update`` raises once the
    low state goes stale, after switching to damping. LowState messages with a bad CRC
    are dropped. Unlike unitree_cpp, the motion-control service is only released when
    commands are enabled (``act``), so an observe-only run never drops a standing robot.
    """

    cfg_env: UnitreeEnvCfg

    def __init__(self, cfg_env: UnitreeEnvCfg, device="cpu"):
        self.enabled: bool = cfg_env.act
        self._control_joint_names: set[str] = set()
        self._last_clamp_log_time = 0.0
        self._command_lock = threading.Lock()
        self._command_mode = CommandMode.PASSIVE
        self._command_q = self._command_dq = self._command_tau = None
        self._command_kp = self._command_kd = None
        self._last_command_time = 0.0
        self._last_state_time = 0.0
        self._watchdog_reported = False
        self._crc = CRC()
        self._crc_errors = 0
        self._last_crc_log_time = 0.0
        # Read-only by mimic2real.deploy.tick_recorder; they never change control.
        self._update_low_state = None  # LowState message the latest update() read
        self._update_count = 0  # update() calls that completed
        self._step_count = 0  # step() calls
        self._last_pd_target = None  # target of the latest step(), before the joint limits
        # Motion capture (odometry_type "MOCAP"); fed with the pelvis IMU by the low-state handler.
        self.mocap_odometry = None
        self._mocap_was_valid = None
        self._joint_targets = getattr(cfg_env, "joint_targets", "clamp")
        self._cap_torque = getattr(cfg_env, "cap_torque", True)
        super().__init__(cfg_env=cfg_env, device=device)

        self.RemoteControllerHandler = None
        self.robot = self.cfg_env.unitree.robot
        self._control_dt = self.cfg_env.unitree.control_dt
        self._msg_type = self.cfg_env.unitree.msg_type
        self._control_mode = self.cfg_env.unitree.control_mode
        if self._control_mode != "position":
            raise ValueError("UnitreeSdkEnv supports position control only")
        self._motor_dof_count = cfg_env.motor_dof_count or self.num_dofs
        self._dof_idx = None if cfg_env.joint2motor_idx is None else np.asarray(cfg_env.joint2motor_idx, dtype=np.int64)
        self.stiffness, self.damping = self._validate_gains(self.stiffness, self.damping)
        self._set_motor_command(CommandMode.PASSIVE)

        ChannelFactoryInitialize(0, self.cfg_env.unitree.net_if)

        self.sport_state: SportModeState = None
        self.low_state: LowStateHG | LowStateGo = None

        if self._msg_type == "hg":
            # g1 and h1_2 use the hg msg type
            self.low_cmd = unitree_hg_msg_dds__LowCmd_()
            self.mode_pr_ = MotorMode.PR
            self.mode_machine_ = 0
            init_cmd_hg(self.low_cmd, self.mode_machine_, self.mode_pr_)
            low_cmd_type, low_state_type = LowCmdHG, LowStateHG
        elif self._msg_type == "go":
            # h1 uses the go msg type
            self.low_cmd = unitree_go_msg_dds__LowCmd_()
            init_cmd_go(self.low_cmd, weak_motor=self.cfg_env.weak_motor)
            low_cmd_type, low_state_type = LowCmdGo, LowStateGo
        else:
            raise ValueError("Invalid msg_type")
        if len(self.low_cmd.motor_cmd) < self._motor_dof_count:
            raise ValueError(f"{self._msg_type} LowCmd has fewer than {self._motor_dof_count} motor slots")

        self.lowstate_reader = LatestStateReader(self.cfg_env.unitree.lowstate_topic, low_state_type,
                                                 self._low_state_handler)
        self._init_done = False
        self.wait_for_low_state()

        if self.enabled:
            self._release_motion_control()
        self.lowcmd_publisher_ = ChannelPublisher(self.cfg_env.unitree.lowcmd_topic, low_cmd_type)
        self.lowcmd_publisher_.Init()

        # Odometry setup
        self._odometry_type = self.cfg_env.odometry_type
        if self._odometry_type == "ZED":
            assert self.cfg_env.zed_cfg is not None, "zed_cfg must be set if odometry_type is 'ZED'"
            from robojudo.tools.zed_odometry import ZedOdometry

            self.zed_odometry = ZedOdometry(self.cfg_env.zed_cfg)
        elif self._odometry_type == "UNITREE":
            self.sport_state = unitree_go_msg_dds__SportModeState_()
            self.sport_state_subscriber = ChannelSubscriber(self.cfg_env.unitree.sport_state_topic, SportModeState)
            self.sport_state_subscriber.Init(self.SportStateHandler, 10)
        elif self._odometry_type == "MOCAP":
            self._start_mocap()

        # Hand setup
        self.hand_type = self.cfg_env.unitree.hand_type
        if self.hand_type == "Inspire":
            self.hand_retarget = HandRetarget(self.cfg_env.hand_retarget)
        else:
            self.hand_retarget = None

        if self.hand_type == "Dex-3":
            self.left_hand_cmd = unitree_hg_msg_dds__HandCmd_()
            self.left_hand_cmd_publisher = ChannelPublisher("rt/dex3/left/cmd", HandCmd_)
            self.left_hand_cmd_publisher.Init()

            self.right_hand_cmd = unitree_hg_msg_dds__HandCmd_()
            self.right_hand_cmd_publisher = ChannelPublisher("rt/dex3/right/cmd", HandCmd_)
            self.right_hand_cmd_publisher.Init()
        elif self.hand_type == "Inspire":
            from inspire_sdkpy import inspire_dds, inspire_hand_defaut  # type: ignore

            self.left_hand_cmd = inspire_hand_defaut.get_inspire_hand_ctrl()
            self.left_hand_cmd_publisher = ChannelPublisher("rt/inspire_hand/ctrl/l", inspire_dds.inspire_hand_ctrl)
            self.left_hand_cmd_publisher.Init()

            self.right_hand_cmd = inspire_hand_defaut.get_inspire_hand_ctrl()
            self.right_hand_cmd_publisher = ChannelPublisher("rt/inspire_hand/ctrl/r", inspire_dds.inspire_hand_ctrl)
            self.right_hand_cmd_publisher.Init()
        elif self.hand_type == "NONE":
            pass
        else:
            raise ValueError(f"Invalid hand type: {self.hand_type}")

        self.lowcmd_send_thread = RecurrentThread(interval=self._control_dt, target=self._write_command, name="control")
        self.lowcmd_send_thread.Start()

        # born place alignment extra for h1 torso
        if self.robot == "h1":
            self.torso_align = TransformAlignment()

        self.self_check()

    # -- connection -------------------------------------------------------------
    def wait_for_low_state(self):
        deadline = time.monotonic() + STATE_WAIT_SECONDS
        while self.low_state is None or self.low_state.tick == 0:
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"[UnitreeSdkEnv] no valid low state on {self.cfg_env.unitree.lowstate_topic} "
                    f"via {self.cfg_env.unitree.net_if} within {STATE_WAIT_SECONDS:.0f} s"
                )
            time.sleep(self._control_dt)
        logger.info("Successfully connect to the robot")
        self._init_done = True
        if self._msg_type == "hg":
            logger.info(f"[UnitreeSdkEnv] {self.robot} mode_machine {self.low_state.mode_machine}")

    def _release_motion_control(self):
        """Release the robot's motion-control service so low-level commands take effect."""
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (  # type: ignore
            MotionSwitcherClient,
        )

        switcher = MotionSwitcherClient()
        switcher.SetTimeout(5.0)
        switcher.Init()
        for _ in range(MOTION_SWITCHER_ATTEMPTS):
            code, result = switcher.CheckMode()
            if code != 0 or not isinstance(result, dict):
                logger.warning(f"[UnitreeSdkEnv] motion switcher unavailable (code {code}); assuming released")
                return
            if not result.get("name"):
                logger.info("[UnitreeSdkEnv] motion control service released")
                return
            logger.warning(f"[UnitreeSdkEnv] releasing motion control service {result.get('name')!r}")
            release_code, _ = switcher.ReleaseMode()
            if release_code != 0:
                raise RuntimeError(f"[UnitreeSdkEnv] ReleaseMode failed with code {release_code}")
            time.sleep(1.0)
        raise RuntimeError("[UnitreeSdkEnv] motion control service is still active")

    def self_check(self):
        assert self._init_done, "[UnitreeSdkEnv] not inited as expected, no data received."
        for _ in range(10):
            self.update()
            time.sleep(0.02)

    def reset(self):
        self.reset_alignment()

    def set_born_place(self, quat: np.ndarray | None = None, pos: np.ndarray | None = None):
        quat_ = self.base_quat if quat is None else quat
        pos_ = self.base_pos if pos is None else pos
        super().set_born_place(quat_, pos_)
        logger.info(f"[UnitreeSdkEnv] born place set to pos: {pos_}, quat: {quat_}")

        if self.robot == "h1":
            torso_quat = self.torso_quat
            torso_quat = calc_heading_quat_np(torso_quat)  # keep yaw only
            self.torso_align.set_base(quat=torso_quat)

        if self._odometry_type == "ZED":
            self.zed_odometry.set_zreo()
        elif self._odometry_type == "MOCAP":
            self.mocap_odometry.set_zero()

    def _start_mocap(self):
        """Motion capture as odometry: start the receiver, then wait for the rigid body."""
        from mimic2real.mocap.odometry import MocapOdometry

        settings = getattr(self.cfg_env, "mocap", None)
        if settings is None:
            raise ValueError("odometry_type 'MOCAP' needs cfg_env.mocap (mimic2real.mocap.odometry.MocapSettings)")
        if self.robot != "g1":
            raise ValueError("odometry_type 'MOCAP' uses the pelvis IMU of the G1; robot is " + self.robot)
        odometry = MocapOdometry(settings)
        self.mocap_odometry = odometry  # the low-state handler feeds it from here on
        if not odometry.wait_for_pose(settings.wait):
            problems = odometry.problems() or ["no tracked pose arrived"]
            odometry.close()
            self.mocap_odometry = None
            raise RuntimeError(
                f"[UnitreeSdkEnv] motion capture: no tracked pose of rigid body {settings.body_id} within "
                f"{settings.wait:.0f} s. " + " ".join(problems)
            )
        logger.info(f"[UnitreeSdkEnv] motion capture: rigid body {settings.body_id} tracked, "
                    f"pelvis at {odometry.world_position.round(3)} m in Motive's frame")

    def _update_mocap(self):
        odometry = self.mocap_odometry
        odometry.update()
        valid = odometry.is_valid
        if valid:
            self._base_pos = odometry.pos
            self._base_lin_vel = odometry.lin_vel
        if valid != self._mocap_was_valid:
            if valid:
                logger.info("[UnitreeSdkEnv] motion capture: tracking")
            else:
                logger.warning(f"[UnitreeSdkEnv] motion capture: no tracked pose for {odometry.settings.timeout} s; "
                               "base position and velocity held")
            self._mocap_was_valid = valid
        limit = odometry.settings.stop_on_loss
        if odometry.lost_too_long and self.enabled:
            self.command_damping(self.cfg_env.unitree.shutdown_damping)
            raise RuntimeError(f"UnitreeSdkEnv lost motion capture for {odometry.lost_for:.2f} s (stop_on_loss "
                               f"{limit} s); damping commands were sent")

    def get_data(self):
        """RoboJuDo's environment data; with motion capture also ``odom_quat`` (the pelvis
        orientation, x y z w, in the frame of ``base_pos``) and ``odom_valid`` (a tracked pose
        within the timeout), for policies whose goal needs the pelvis pose."""
        env_data = super().get_data()
        if self.mocap_odometry is not None:
            env_data["odom_quat"] = self.mocap_odometry.quat
            env_data["odom_valid"] = self.mocap_odometry.is_valid
        return env_data

    # -- state ------------------------------------------------------------------
    def SportStateHandler(self, msg: SportModeState):
        self.sport_state = msg

    def _low_state_handler(self, msg: LowStateHG | LowStateGo):
        # Like unitree_cpp, validate the CRC of hg messages (G1, H1-2) and drop bad ones.
        if self._msg_type == "hg" and self._crc.Crc(msg) != msg.crc:
            self._crc_errors += 1
            now = time.monotonic()
            if now - self._last_crc_log_time >= 1.0:
                logger.error(f"[UnitreeSdkEnv] low state CRC errors: {self._crc_errors}; messages dropped")
                self._last_crc_log_time = now
            return
        self.low_state = msg
        self._last_state_time = time.monotonic()
        if self._msg_type == "hg":
            self.mode_machine_ = msg.mode_machine
        if self.mocap_odometry is not None:
            imu = msg.imu_state
            self.mocap_odometry.add_imu(self._last_state_time, imu.accelerometer, imu.gyroscope, imu.quaternion)

    def state_is_fresh(self, timeout: float) -> bool:
        if timeout == 0.0:
            return True
        return self._last_state_time > 0 and time.monotonic() - self._last_state_time <= timeout

    def update(self):
        state_timeout = self.cfg_env.unitree.state_timeout
        if self.enabled and state_timeout > 0.0 and not self.state_is_fresh(state_timeout):
            self.command_damping(self.cfg_env.unitree.shutdown_damping)
            raise RuntimeError("UnitreeSdkEnv low state became stale; damping commands were sent")

        low_state = self.low_state
        self._update_low_state = low_state
        self._dof_pos = self._motor_to_logical([m.q for m in low_state.motor_state[: self._motor_dof_count]], np.float32)
        self._dof_vel = self._motor_to_logical(
            [m.dq for m in low_state.motor_state[: self._motor_dof_count]], np.float32
        )

        if self.robot == "g1":
            quat = np.array(low_state.imu_state.quaternion, dtype=np.float32)[[1, 2, 3, 0]]
            ang_vel = np.array(low_state.imu_state.gyroscope, dtype=np.float32)
            rpy = np.array(low_state.imu_state.rpy, dtype=np.float32)
            if not (np.isfinite(quat).all() and np.isfinite(ang_vel).all()):
                if self.enabled:
                    self.command_damping(self.cfg_env.unitree.shutdown_damping)
                raise RuntimeError("UnitreeSdkEnv received a non-finite IMU state; damping commands were sent")

            if self.born_place_align:
                quat = self.base_align.align_quat(quat)

            self._base_quat = quat
            self._base_ang_vel = ang_vel
            self._base_rpy = rpy

        elif self.robot == "h1":
            # h1 imu is on the torso
            # imu data needs to be transformed to the pelvis frame
            torso_quat = np.array(low_state.imu_state.quaternion, dtype=np.float32)[[1, 2, 3, 0]]
            torso_ang_vel = np.array(low_state.imu_state.gyroscope, dtype=np.float32)

            if self.born_place_align:
                torso_quat = self.torso_align.align_quat(torso_quat)

            self._torso_quat = torso_quat
            self._torso_ang_vel = torso_ang_vel

            # Warn: torso index fixed
            waist_index = int(self._dof_idx[10]) if self._dof_idx is not None else 10
            waist_yaw = low_state.motor_state[waist_index].q
            waist_yaw_omega = low_state.motor_state[waist_index].dq
            base_quat, base_ang_vel = transform_imu_data(
                waist_yaw=waist_yaw,
                waist_yaw_omega=waist_yaw_omega,
                imu_quat=torso_quat[[3, 0, 1, 2]],
                imu_omega=torso_ang_vel,
            )

            self._base_quat = base_quat[[1, 2, 3, 0]]
            self._base_ang_vel = base_ang_vel
            self._base_rpy = sRot.from_quat(base_quat, scalar_first=True).as_euler("xyz")

        if not (np.isfinite(self._dof_pos).all() and np.isfinite(self._dof_vel).all()):
            if self.enabled:
                self.command_damping(self.cfg_env.unitree.shutdown_damping)
            raise RuntimeError("UnitreeSdkEnv received non-finite joint state; damping commands were sent")

        # odometry
        if self._odometry_type == "ZED":
            self.zed_odometry.update()
            if self.zed_odometry.is_valid:
                # born place aligned in zed_odometry
                self._base_pos = self.zed_odometry.pos
                self._base_lin_vel = self.zed_odometry.lin_vel
        elif self._odometry_type == "DUMMY":
            self._base_pos = np.array([0.0, 0.0, 0.8])
            self._base_lin_vel = np.array([0.0, 0.0, 0.0])
        elif self._odometry_type == "UNITREE":
            base_pos = np.array(self.sport_state.position, dtype=np.float32)
            # Unitree's source-language odometry contract defines velocity along
            # the robot axes, so it is already in the body frame expected by the
            # policy. Rotating it with the independently sampled low-state IMU
            # would corrupt the velocity whenever the robot has a nonzero yaw.
            self._base_lin_vel = np.array(self.sport_state.velocity, dtype=np.float32)
            self._base_pos = self.base_align.align_pos(base_pos) if self.born_place_align else base_pos
        elif self._odometry_type == "MOCAP":
            # aligned to the born place in mocap_odometry, like ZED
            self._update_mocap()

        # FK
        if self.update_with_fk:
            fk_info = self.fk()
            self._torso_pos = fk_info[self._torso_name]["pos"]
            if self.robot != "h1":
                self._torso_quat = fk_info[self._torso_name]["quat"]
                self._torso_ang_vel = fk_info[self._torso_name]["ang_vel"]

        # controller
        if self.RemoteControllerHandler:
            self.RemoteControllerHandler(bytes(low_state.wireless_remote))
        self._update_count += 1

    # -- commands ---------------------------------------------------------------
    def step(self, pd_target, hand_pose=None):
        assert len(pd_target) == self.num_dofs, "pd_target len should be num_dofs of env"
        positions = np.asarray(pd_target, dtype=np.float64)
        self._last_pd_target = positions
        self._step_count += 1
        if not np.isfinite(positions).all():
            self.command_damping(self.cfg_env.unitree.shutdown_damping)
            raise FloatingPointError("UnitreeSdkEnv received a non-finite PD target; damping commands were sent")

        wanted = cap_torque(positions, self.torque_limits, self.stiffness, self.damping,
                            self._dof_pos, self._dof_vel) if self._cap_torque else positions
        clipped_positions = limit_targets(self._joint_targets, wanted, self.position_limits,
                                          self._dof_pos, self._dof_vel)
        clipped_indices = np.flatnonzero(clipped_positions != wanted)
        now = time.monotonic()
        if len(clipped_indices) and now - self._last_clamp_log_time >= 1.0:
            details = [
                f"{self.joint_names[i]}={positions[i]:.4f}->{clipped_positions[i]:.4f}"
                for i in clipped_indices
                if self.joint_names[i] in self._control_joint_names
            ]
            if details:
                logger.warning("Clamped Unitree PD targets: %s", ", ".join(details))
                self._last_clamp_log_time = now

        if self.enabled:
            self._set_motor_command(
                CommandMode.POSITION,
                q=self._logical_to_motor(clipped_positions),
                kp=self._logical_to_motor(self.stiffness),
                kd=self._logical_to_motor(self.damping),
            )
            self._write_command()

        # hand retarget
        if hand_pose is not None and self.hand_retarget is not None:
            hand_pose = self.hand_retarget.from_pose_to_cmd(hand_pose)
            logger.debug(f"Hand pose retargeted: {hand_pose}")
        if hand_pose is not None and self.enabled:
            match self.hand_type:
                case "Dex-3":
                    self.send_dex_hand_cmd(hand_pose)
                case "Inspire":
                    self.send_inspire_hand_cmd(hand_pose)

    def command_passive(self):
        if self.enabled:
            self._set_motor_command(CommandMode.PASSIVE)
            self._write_command()

    def command_damping(self, damping=5.0):
        if not np.isfinite(damping) or damping < 0.0:
            raise ValueError("Damping must be finite and non-negative")
        if self.enabled:
            self._set_motor_command(CommandMode.DAMPING, kd=np.full(self._motor_dof_count, float(damping)))
            self._write_command()

    def arm_position_control(self):
        """Hold the measured joint positions with the current gains."""
        if self.enabled:
            q = np.array([m.q for m in self.low_state.motor_state[: self._motor_dof_count]], dtype=np.float64)
            self._set_motor_command(
                CommandMode.POSITION,
                q=q,
                kp=self._logical_to_motor(self.stiffness),
                kd=self._logical_to_motor(self.damping),
            )
            self._write_command()

    def set_control_joint_names(self, joint_names):
        joint_names = list(joint_names)
        if joint_names != self.joint_names:
            raise ValueError("UnitreeSdkEnv only supports controlling the complete environment joint layout")
        self._control_joint_names = set(joint_names)

    def shutdown(self):
        self.command_damping(self.cfg_env.unitree.shutdown_damping)
        self.enabled = False

    def set_gains(self, stiffness, damping):
        stiffness, damping = self._validate_gains(stiffness, damping)
        self.stiffness = stiffness
        self.damping = damping

    def _set_motor_command(self, mode: CommandMode, q=None, kp=None, kd=None):
        """Store the motor-order command that the writer thread publishes."""
        zeros = np.zeros(self._motor_dof_count)
        with self._command_lock:
            self._command_mode = mode
            self._command_q = zeros if q is None else np.asarray(q, dtype=np.float64)
            self._command_dq = zeros
            self._command_tau = zeros
            self._command_kp = zeros if kp is None else np.asarray(kp, dtype=np.float64)
            self._command_kd = zeros if kd is None else np.asarray(kd, dtype=np.float64)
            if mode == CommandMode.POSITION:
                self._last_command_time = time.monotonic()
                self._watchdog_reported = False

    def _write_command(self):
        """Publish the current command; replace a stale position command with damping first."""
        if not self.enabled and self._command_mode != CommandMode.DAMPING:
            return
        timeout = self.cfg_env.unitree.command_timeout
        if (
            self._command_mode == CommandMode.POSITION
            and timeout > 0.0
            and time.monotonic() - self._last_command_time > timeout
        ):
            self._set_motor_command(
                CommandMode.DAMPING, kd=np.full(self._motor_dof_count, self.cfg_env.unitree.shutdown_damping)
            )
            if not self._watchdog_reported:
                logger.error("Unitree position-command watchdog expired; damping enabled")
                self._watchdog_reported = True
        with self._command_lock:
            cmd = self.low_cmd
            if self._msg_type == "hg":
                cmd.mode_pr = self.mode_pr_
                cmd.mode_machine = self.mode_machine_
            for i in range(self._motor_dof_count):
                motor = cmd.motor_cmd[i]
                motor.q = float(self._command_q[i])
                motor.dq = float(self._command_dq[i])
                motor.kp = float(self._command_kp[i])
                motor.kd = float(self._command_kd[i])
                motor.tau = float(self._command_tau[i])
            cmd.crc = self._crc.Crc(cmd)
            self.lowcmd_publisher_.Write(cmd)

    # -- hands ------------------------------------------------------------------
    def send_dex_hand_cmd(self, hand_pose):
        assert len(hand_pose) == 14

        for i in range(7):
            self.left_hand_cmd.motor_cmd[i].q = hand_pose[i]
            self.left_hand_cmd.motor_cmd[i].dq = 0
            self.left_hand_cmd.motor_cmd[i].kp = 1
            self.left_hand_cmd.motor_cmd[i].kd = 0.1
            self.left_hand_cmd.motor_cmd[i].tau = 0

            self.right_hand_cmd.motor_cmd[i].q = hand_pose[i + 7]
            self.right_hand_cmd.motor_cmd[i].dq = 0
            self.right_hand_cmd.motor_cmd[i].kp = 1
            self.right_hand_cmd.motor_cmd[i].kd = 0.1
            self.right_hand_cmd.motor_cmd[i].tau = 0

        self.left_hand_cmd_publisher.Write(self.left_hand_cmd)
        self.right_hand_cmd_publisher.Write(self.right_hand_cmd)

    def send_inspire_hand_cmd(self, hand_pose: np.ndarray):
        assert hand_pose.shape == (2, 6), "inspire hand_pose should be a (2, 6) array"

        if hand_pose.dtype != np.int32:
            hand_pose = hand_pose.astype(np.int32)

        self.left_hand_cmd.angle_set = hand_pose[0].tolist()
        self.left_hand_cmd.mode = 0b0001  # angle control
        self.right_hand_cmd.angle_set = hand_pose[1].tolist()
        self.right_hand_cmd.mode = 0b0001  # angle control

        self.left_hand_cmd_publisher.Write(self.left_hand_cmd)
        self.right_hand_cmd_publisher.Write(self.right_hand_cmd)

    # -- joint/motor mapping ----------------------------------------------------
    def _logical_to_motor(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.num_dofs,):
            raise ValueError(f"Logical joint data must have shape ({self.num_dofs},)")
        if self._dof_idx is None:
            return values.copy()
        motor_values = np.zeros(self._motor_dof_count, dtype=values.dtype)
        motor_values[self._dof_idx] = values
        return motor_values

    def _motor_to_logical(self, values, dtype=np.float64) -> np.ndarray:
        motor_values = np.asarray(values, dtype=dtype)
        if motor_values.shape != (self._motor_dof_count,):
            raise ValueError(f"Motor feedback must have shape ({self._motor_dof_count},)")
        if self._dof_idx is None:
            return motor_values.copy()
        return motor_values[self._dof_idx].copy()

    def _validate_gains(self, stiffness, damping):
        stiffness = np.asarray(stiffness, dtype=np.float64)
        damping = np.asarray(damping, dtype=np.float64)
        expected_shape = (self.num_dofs,)
        if stiffness.shape != expected_shape or damping.shape != expected_shape:
            raise ValueError(f"Stiffness and damping must each have shape {expected_shape}")
        if not np.isfinite(stiffness).all() or not np.isfinite(damping).all():
            raise ValueError("Stiffness and damping must contain only finite values")
        if np.any(stiffness < 0.0) or np.any(damping < 0.0):
            raise ValueError("Stiffness and damping must be non-negative")
        return stiffness, damping
