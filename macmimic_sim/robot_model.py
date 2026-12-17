"""The exported training model plus the conventions that map mjlab tensors onto MjData.

mjlab state vectors (``SuperMimicEnv.read_state``) are laid out as
  root_pos(3) root_quat_wxyz(4) joint_pos(J) root_lin_vel_w(3) root_ang_vel_w(3) joint_vel(J)
with every velocity in the world frame. A MuJoCo free joint stores linear
velocity in the world frame but angular velocity in the body frame, so the
angular part is rotated on the way in and out. Actuators are not in joint order
in the compiled model; ``actuator_of_joint`` maps joint-ordered targets to ctrl.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from macmimic_sim.upstream import ASSETS


@dataclass(frozen=True)
class RobotModel:
    model: mujoco.MjModel
    meta: dict
    qpos_adr: np.ndarray
    dof_adr: np.ndarray
    actuator_of_joint: np.ndarray
    default_q: np.ndarray
    action_scale: np.ndarray
    decimation: int

    @classmethod
    def load(cls, robot: str = "g1_29dof", assets: Path = ASSETS) -> "RobotModel":
        meta = json.loads((assets / f"{robot}_supermimic.json").read_text())
        model = mujoco.MjModel.from_binary_path(str(assets / f"{robot}_supermimic.mjb"))
        return cls(
            model=model,
            meta=meta,
            qpos_adr=np.asarray(meta["joint_qpos_adr"]),
            dof_adr=np.asarray(meta["joint_dof_adr"]),
            actuator_of_joint=np.asarray(meta["actuator_of_joint"]),
            default_q=np.asarray(meta["default_q"]),
            action_scale=np.asarray(meta["action_scale"]),
            decimation=int(meta["simulation"]["decimation"]),
        )

    @property
    def num_joints(self) -> int:
        return len(self.default_q)

    def write_state(self, data: mujoco.MjData, state: np.ndarray) -> None:
        """Set qpos/qvel from an mjlab state vector and run forward kinematics."""
        J = self.num_joints
        quat = state[3:7]
        mujoco.mj_resetData(self.model, data)
        data.qpos[:3] = state[:3]
        data.qpos[3:7] = quat
        data.qpos[self.qpos_adr] = state[7 : 7 + J]
        data.qvel[:3] = state[7 + J : 10 + J]
        mujoco.mju_rotVecQuat(data.qvel[3:6], state[10 + J : 13 + J], _conjugate(quat))
        data.qvel[self.dof_adr] = state[13 + J :]
        mujoco.mj_forward(self.model, data)

    def read_state(self, data: mujoco.MjData) -> np.ndarray:
        angular_w = np.empty(3)
        mujoco.mju_rotVecQuat(angular_w, data.qvel[3:6], data.qpos[3:7])
        return np.concatenate((
            data.qpos[:3], data.qpos[3:7], data.qpos[self.qpos_adr],
            data.qvel[:3], angular_w, data.qvel[self.dof_adr],
        ))

    def joint_targets(self, action: np.ndarray, encoder_bias: np.ndarray | float = 0.0) -> np.ndarray:
        """PD targets of mjlab JointPositionAction: default_q + scale * action - encoder_bias."""
        return self.default_q + self.action_scale * action - encoder_bias

    def write_targets(self, data: mujoco.MjData, targets: np.ndarray) -> None:
        data.ctrl[self.actuator_of_joint] = targets


def _conjugate(quat: np.ndarray) -> np.ndarray:
    return np.array((quat[0], -quat[1], -quat[2], -quat[3]))
