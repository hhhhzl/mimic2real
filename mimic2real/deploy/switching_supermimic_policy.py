"""RoboJuDo's motion policy for the supermimic_mjlab checkpoint, with a library of motions to switch to
(``mimic2real.deploy.motion_switch``)."""

import numpy as np
import torch
from robojudo.policy import policy_registry
from robojudo.policy.supermimic_policy import (
    SuperMimicMotion,
    SuperMimicMotionPolicy,
    quat_conjugate,
    quat_mul,
    reference_features,
    yaw_quat,
)

from mimic2real.deploy.motion_switch import Frame, MotionSwitching


@policy_registry.register
class SwitchingSuperMimicMotionPolicy(MotionSwitching, SuperMimicMotionPolicy):
    def __init__(self, cfg_policy, device="cpu"):
        super().__init__(cfg_policy, device)
        self._encoded = {id(self.motion): self.latent_cache}
        self._load_library(cfg_policy.motion_library)

    @property
    def _switching_joint_names(self):
        return self.cfg_obs_dof.joint_names

    def _load_motion(self, path):
        motion = SuperMimicMotion(path, self.cfg_obs_dof.joint_names)
        self._encoded[id(motion)] = None if self.latent_cache is None else self._encode(motion)
        return motion

    def _encode(self, motion):
        """The reference's latent for every frame: it does not depend on where the motion is put."""
        default = self.model.default_q
        with torch.inference_mode():
            latents = [
                self.model.encoder(self.model.goal_norm(
                    reference_features(motion.future(frame), default, self.model.reference_dim)[None])).tanh()[0].numpy()
                for frame in range(motion.length)
            ]
        latents = np.stack(latents)
        if not np.isfinite(latents).all():
            raise ValueError(f"Non-finite latent of motion {motion.name}")
        return latents

    def _reference(self, motion, frame):
        data = motion.data
        return Frame(data["joint_pos"][frame].numpy(), data["joint_vel"][frame].numpy(),
                     data["body_pos_w"][frame, 0].numpy(), data["body_quat_w"][frame, 0].numpy())  # body 0: the pelvis

    def _put_in(self, motion, frame):
        if self.heading_offset is not None:
            present, first = self.motion.data["body_quat_w"][frame, 0], motion.data["body_quat_w"][0, 0]
            turn = quat_mul(yaw_quat(present), quat_conjugate(yaw_quat(first)))
            self.heading_offset = quat_mul(self.heading_offset, turn)
        self.latent_cache = self._encoded[id(motion)]

    def reset(self):
        super().reset()
        self._back_to_own_motion()
        if self._own_motion is not None:
            self.latent_cache = self._encoded[id(self.motion)]

    def get_observation(self, env_data, ctrl_data):
        self._switch()
        observation, extras = super().get_observation(env_data, ctrl_data)
        extras["motion_index"] = self.motion_index
        if self.library:  # the last frame is held for the next request
            extras["CALLBACK"] = []
        return observation, extras
