"""RoboJuDo-Plus policy for MimicNow, PartyMimic, BlinkMimic and XMimic checkpoints.

The policy, its observation and its goal are in ``mimic2real.deploy.residual_tracker``. This class
feeds them from RoboJuDo's environment data: ``base_quat`` (IMU), ``base_ang_vel``, ``dof_pos``, ``dof_vel``
and the last action. The reference is turned to the robot's heading at the first tick after a reset;
from then on the IMU carries the heading. No motion capture is read: with it the pelvis is only
recorded. Other motions can be put in while one plays (``mimic2real.deploy.motion_switch``).

The action goes out as ``a * action_scale``; the pipeline adds the default pose.
"""

import logging

import numpy as np
from robojudo.policy import Policy, policy_registry
from robojudo.policy.supermimic_policy import onnx_cpu_session

from mimic2real.deploy.motion_switch import Frame, MotionSwitching
from mimic2real.deploy.official_supermimic import (
    ReferenceMotion,
    SensorHistory,
    quat_conjugate,
    quat_multiply,
    yaw_quat,
)
from mimic2real.deploy.residual_tracker import (
    ACTION_LIMIT,
    HISTORY,
    Keypoints,
    ResidualTracker,
    goals,
    keypoint_errors,
    observation,
)

logger = logging.getLogger(__name__)


class _EncodedMotion(ReferenceMotion):
    """A reference with what the tracker needs of every frame."""

    def __init__(self, path, tracker, keypoints):
        super().__init__(path, tracker.joint_names)
        self.condition = tracker.encode(goals(self.root_pos, self.root_quat, self.joint_pos))
        self.keypoints = None
        if keypoints is not None:
            self.keypoints = [keypoints(q, j) for q, j in zip(self.root_quat, self.joint_pos, strict=True)]


@policy_registry.register
class ResidualTrackerMotionPolicy(MotionSwitching, Policy):
    def __init__(self, cfg_policy, device="cpu"):
        if not cfg_policy.checkpoint.is_file():
            raise FileNotFoundError(f"no checkpoint at {cfg_policy.checkpoint} (tools/download_trackers.py)")
        dof = cfg_policy.obs_dof
        super().__init__(cfg_policy, device)
        self.action_scales = np.asarray(cfg_policy.action_scales, dtype=np.float32)
        kd_over_kp = np.asarray(dof.damping, dtype=np.float64) / np.asarray(dof.stiffness, dtype=np.float64)
        self.tracker = ResidualTracker.load(
            cfg_policy.checkpoint, dof.joint_names, dof.default_pos, self.action_scales, kd_over_kp)
        self.kinematics = Keypoints(cfg_policy.kinematics_model, dof.joint_names) if self.tracker.keypoints else None
        self.motion = self._load_motion(cfg_policy.motion_file)
        # One call a tick, outside Python's GIL (see official_supermimic).
        self.session = onnx_cpu_session(
            self.tracker, self.tracker.row, self.tracker.condition, cfg_policy.torch_num_threads)
        self._load_library(cfg_policy.motion_library)
        self.history = SensorHistory(HISTORY)
        self.reset()
        logger.info("Loaded a %s policy from %s with motion %s (%s frames)",
                    self.tracker.method, cfg_policy.checkpoint, self.motion.name, self.motion.length)

    def reset(self):
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.history.reset()
        self.heading = None  # turns the reference to the robot's heading, wxyz
        self.timestep = 0
        self._paused = False
        self._back_to_own_motion()

    def reset_alignment(self, env_data=None):
        del env_data
        self.heading = None
        self.history.reset()

    def get_init_dof_pos(self):
        return self.motion.joint_pos[0].astype(np.float32).copy()

    # -- motion_switch -----------------------------------------------------------------------
    @property
    def _switching_joint_names(self):
        return self.tracker.joint_names

    def _load_motion(self, path):
        return _EncodedMotion(path, self.tracker, self.kinematics)

    def _reference(self, motion, frame):
        return Frame(motion.joint_pos[frame], motion.joint_vel[frame], motion.root_pos[frame], motion.root_quat[frame])

    def _put_in(self, motion, frame):
        if self.heading is not None:
            present, first = yaw_quat(self.motion.root_quat[frame]), yaw_quat(motion.root_quat[0])
            self.heading = quat_multiply(self.heading, quat_multiply(present, quat_conjugate(first)))

    # -- the control loop --------------------------------------------------------------------------
    def get_observation(self, env_data, ctrl_data):
        del ctrl_data
        self._switch()
        motion = self.motion
        frame = self.timestep % motion.length if self.cfg_policy.loop_motion else self._present_frame()
        quat = np.asarray(env_data.base_quat, dtype=np.float64)[[3, 0, 1, 2]]
        if not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3):
            raise ValueError("base_quat must be a finite unit quaternion (x, y, z, w)")
        if self.heading is None:
            self.heading = quat_multiply(yaw_quat(quat), quat_conjugate(yaw_quat(motion.root_quat[frame])))
        joint_pos = np.asarray(env_data.dof_pos, dtype=np.float64)
        history = self.history.push(observation(
            quat, np.asarray(env_data.base_ang_vel, dtype=np.float64), joint_pos - self.default_dof_pos,
            np.asarray(env_data.dof_vel, dtype=np.float64), self.last_action,
            self._shown_orientation(quat, motion.root_quat[frame])))
        condition = motion.condition[frame]
        if self.kinematics is not None:
            errors = keypoint_errors(self.kinematics(quat, joint_pos), motion.keypoints[frame])
            condition = np.concatenate((condition, errors))
        # With a library the last frame is held for the next request.
        done = not self.cfg_policy.loop_motion and not self.library and self.timestep >= motion.length
        return np.concatenate((history.reshape(-1), condition)).astype(np.float32), {
            "motion_name": motion.name,
            "frame": frame,
            "motion_index": self.motion_index,
            "CALLBACK": ["[MOTION_DONE]"] if done else [],
        }

    def _shown_orientation(self, robot, reference):
        """The reference pelvis orientation the observation compares the robot's with."""
        if self.tracker.tilt_only:
            turn = quat_multiply(yaw_quat(robot), quat_conjugate(yaw_quat(reference)))
            return quat_multiply(turn, reference)
        return quat_multiply(self.heading, reference)

    def get_action(self, obs):
        values = np.asarray(obs, dtype=np.float32)
        split = HISTORY * self.tracker.row
        action = self.session.run(["action"], {"history": values[:split].reshape(1, HISTORY, -1),
                                               "condition": values[None, split:]})[0][0]
        if not np.isfinite(action).all():
            raise ValueError("The policy returned a non-finite action")
        self.last_action = np.clip(action, -ACTION_LIMIT, ACTION_LIMIT).astype(np.float32)
        return self.last_action * self.action_scales

    def post_step_callback(self, commands=None):
        commands = commands or []
        if "[MOTION_RESET]" in commands or "[MOTION_FADE_IN]" in commands:
            self.reset()
            return
        if "[MOTION_FADE_OUT]" in commands:
            self._paused = True
        if not self._paused:
            self.timestep += 1
