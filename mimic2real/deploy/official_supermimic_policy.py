"""RoboJuDo-Plus policy for the official SuperMimic actor with a root-position goal.

The actor, its observation and its goal are in ``mimic2real.deploy.official_supermimic``.
This class feeds it from RoboJuDo's environment data:

- the sensor row from ``base_quat`` (projected gravity), ``base_ang_vel`` (pelvis gyro),
  ``dof_pos`` / ``dof_vel`` (the pipeline reorders them to the policy's joints) and the last
  action; for a policy that reads motion capture as a sensor also the pelvis height,
  ``base_lin_vel`` (in the pelvis's axes) and the seconds since motion capture was lost;
- the goal's robot pelvis pose (``CapturedPelvis``): the tilt from ``base_quat``, the heading
  from ``odom_quat`` (the orientation in the same frame as ``base_pos``) and the position from
  ``base_pos``. Without ``odom_quat`` the heading is ``base_quat``'s too. In simulation both
  come from the simulator, on the robot from motion capture: the real-robot config refuses to
  start without it. While ``odom_valid`` is False the position error goes to zero and the IMU
  carries the heading on; the times are those the policy was trained with, if its export says.

The reference is placed on the robot at the first tick after a reset (the pelvis's heading and
the floor position of the ankles' midpoint, or of the pelvis with ``place_by="pelvis"``; heights
as recorded), and once more at the first captured pose if motion capture was
lost at that moment. With a motion library (``mimic2real.deploy.motion_switch``) other motions
can be put in while it plays. The action goes out as ``a * action_scale``; the pipeline
adds the default pose, which is the policy's ``action_offset``.
"""

import logging

import numpy as np
from robojudo.policy import Policy, policy_registry
from robojudo.tools.tool_cfgs import DoFConfig

from mimic2real.deploy.motion_switch import Frame, MotionSwitching
from mimic2real.deploy.official_supermimic import (
    AnkleMidpoint,
    CapturedPelvis,
    MotionGoal,
    PortableActor,
    ReferenceMotion,
    SensorHistory,
    sensor_observation,
)

logger = logging.getLogger(__name__)


def _wxyz(xyzw, name):
    q = np.asarray(xyzw, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-3):
        raise ValueError(f"{name} must be a finite unit quaternion (x, y, z, w)")
    return q[[3, 0, 1, 2]]


@policy_registry.register
class OfficialSuperMimicMotionPolicy(MotionSwitching, Policy):
    def __init__(self, cfg_policy, device="cpu"):
        actor = PortableActor(cfg_policy.policy_dir, threads=cfg_policy.torch_num_threads)
        bootstrap = cfg_policy.obs_dof
        names = actor.joint_names
        if sorted(names) != sorted(bootstrap.joint_names):
            raise ValueError("The policy's joints differ from the configured G1 joints")
        order = [bootstrap.joint_names.index(name) for name in names]
        default = np.asarray(bootstrap.default_pos, dtype=np.float32)[order]
        if not np.allclose(default, actor.action_offset, atol=1e-6):
            raise ValueError("The policy's action offset differs from the configured default pose")
        expected_scale = np.asarray(cfg_policy.action_scales, dtype=np.float32)[order]
        if not np.allclose(expected_scale, actor.action_scale, rtol=1e-5):
            raise ValueError("The policy's action scale differs from the configured gains (0.25 effort / kp)")
        dof = DoFConfig(
            joint_names=names,
            default_pos=actor.action_offset.tolist(),
            **{
                key: [getattr(bootstrap, key)[i] for i in order]
                for key in ("stiffness", "damping", "torque_limits", "position_limits")
            },
        )
        cfg_policy = cfg_policy.model_copy(update={"obs_dof": dof, "action_dof": dof})
        super().__init__(cfg_policy, device)
        self.actor = actor
        self.motion = ReferenceMotion(cfg_policy.motion_file, names)
        ankles = AnkleMidpoint(cfg_policy.kinematics_model, names) if cfg_policy.place_by == "feet" else None
        self.goal = MotionGoal(self.motion, ankles)
        self.history = SensorHistory()
        trained = actor.captured_pelvis or {}
        self.pelvis = CapturedPelvis(
            trained.get("release_s", cfg_policy.capture_release_s),
            trained.get("resume_s", cfg_policy.capture_resume_s),
            1.0 / cfg_policy.freq,
            limit=actor.goal_position_limit,
            maximum_age=trained.get("maximum_age_s", 1.0),
        )
        self._load_library(cfg_policy.motion_library)
        self.reset()
        logger.info(
            "Loaded the official SuperMimic actor from %s (%s, %s numbers in a sensor row, goal %s-D) "
            "with motion %s (%s frames)",
            cfg_policy.policy_dir,
            actor.manifest.get("origin", "?"),
            actor.observation_dimension,
            actor.goal_dimension,
            self.motion.name,
            self.motion.length,
        )

    def reset(self):
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.history.reset()
        self.pelvis.reset()
        self.goal.aligned = False
        self._aligned_while_lost = False
        self.timestep = 0
        self._paused = False
        self._odometry_valid = None
        self._back_to_own_motion()
        self.goal.motion = self.motion

    @property
    def _switching_joint_names(self):
        return self.actor.joint_names

    def _load_motion(self, path):
        return ReferenceMotion(path, self.actor.joint_names)

    def _reference(self, motion, frame):
        return Frame(motion.joint_pos[frame], motion.joint_vel[frame], motion.root_pos[frame], motion.root_quat[frame])

    def _put_in(self, motion, frame):
        if self.goal.aligned:
            self.goal.continue_with(motion, frame)
        else:
            self.goal.motion = motion

    def reset_alignment(self, env_data=None):
        del env_data
        self.goal.aligned = False
        self.pelvis.reset()
        self.history.reset()

    def get_init_dof_pos(self):
        return self.motion.joint_pos[0].astype(np.float32).copy()

    def _frame(self):
        if self.cfg_policy.loop_motion:
            return self.timestep % self.motion.length
        return min(self.timestep, self.motion.length - 1)

    def pelvis_pose(self, env_data, frame):
        """The robot's pelvis position and wxyz orientation for the goal at reference ``frame``;
        places the reference on the robot when that is due."""
        position = np.asarray(env_data.base_pos, dtype=np.float64)
        quat = env_data.get("odom_quat")
        if quat is None:
            if self.cfg_policy.require_odometry:
                raise RuntimeError("This policy needs the pelvis pose from motion capture "
                                   "(odom_quat); start it with --mocap-body")
            quat = env_data.base_quat
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("base_pos must be a finite 3-vector")
        valid = bool(env_data.get("odom_valid", True))
        if valid != self._odometry_valid:
            if not valid:
                logger.warning("Odometry has no fresh pose: tracking without position feedback")
            elif self._odometry_valid is not None:
                logger.info("Odometry is back")
            self._odometry_valid = valid
        quat = self.pelvis.orientation(_wxyz(env_data.base_quat, "base_quat"), _wxyz(quat, "odom_quat"), valid)
        if not self.goal.aligned or (valid and self._aligned_while_lost):
            self.goal.align(position, quat, frame, np.asarray(env_data.dof_pos, dtype=np.float64))
            self._aligned_while_lost = not valid
        reference = self.goal.pelvis([frame])[0][0]
        return self.pelvis.position(position, reference, valid), quat

    def get_observation(self, env_data, ctrl_data):
        del ctrl_data
        self._switch()
        frame = self._frame()
        base_quat = _wxyz(env_data.base_quat, "base_quat")
        row = sensor_observation(
            base_quat,
            np.asarray(env_data.base_ang_vel, dtype=np.float64),
            np.asarray(env_data.dof_pos, dtype=np.float64) - self.default_dof_pos,
            np.asarray(env_data.dof_vel, dtype=np.float64),
            self.last_action,
        )
        position, quat = self.pelvis_pose(env_data, frame)
        if self.actor.reads_captured_pelvis:
            if env_data.base_lin_vel is None:
                raise RuntimeError("This policy reads the pelvis's linear velocity (base_lin_vel) from motion "
                                   "capture; start it with --mocap-body")
            row = np.concatenate((row, self.pelvis.columns(position, env_data.base_lin_vel, self._odometry_valid)))
        history = self.history.push(row)
        goal = self.goal(frame, position, quat)
        # With a library the last frame is held for the next request.
        done = not self.cfg_policy.loop_motion and not self.library and self.timestep >= self.motion.length
        observation = np.concatenate((history.reshape(-1), goal)).astype(np.float32)
        return observation, {
            "motion_name": self.motion.name,
            "frame": frame,
            "motion_index": self.motion_index,
            "CALLBACK": ["[MOTION_DONE]"] if done else [],
        }

    def get_action(self, obs):
        values = np.asarray(obs, dtype=np.float32)
        split = 10 * self.actor.observation_dimension
        history = values[:split].reshape(10, self.actor.observation_dimension)
        action = self.actor(values[split:], history)
        if not np.isfinite(action).all():
            raise ValueError("The policy returned a non-finite action")
        self.last_action = action.astype(np.float32).copy()
        return action * self.actor.action_scale

    def post_step_callback(self, commands=None):
        commands = commands or []
        if "[MOTION_RESET]" in commands or "[MOTION_FADE_IN]" in commands:
            self.reset()
            return
        if "[MOTION_FADE_OUT]" in commands:
            self._paused = True
        if not self._paused:
            self.timestep += 1
