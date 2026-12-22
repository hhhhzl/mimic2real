"""RoboJuDo-Plus configs for SuperMimic on the 29-DoF G1; importing this module registers them.

  g1_supermimic_motion_real      released checkpoint, real robot
  g1_supermimic_motion_mac       checkpoint trained on this Mac, simulation
  g1_supermimic_motion_real_mac  checkpoint trained on this Mac, real robot

The simulation config of the released checkpoint, g1_supermimic_motion, is RoboJuDo's own.

The real-robot configs take motion capture as odometry when asked (``tools/run_robot.py
--mocap-body``): ``G1MocapRealEnvCfg`` adds ``odometry_type="MOCAP"`` and its settings.
"""

from typing import Literal

from pydantic import model_validator
from robojudo.config import cfg_registry
from robojudo.config.g1.env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from robojudo.config.g1.g1_supermimic_cfg import g1_supermimic_motion
from robojudo.config.g1.policy.g1_supermimic_policy_cfg import (
    G1SuperMimicDoF,
    G1SuperMimicMotionPolicyCfg,
)
from robojudo.controller.ctrl_cfgs import UnitreeCtrlCfg
from robojudo.environment import env_registry

from mimic2real.mocap.odometry import MocapSettings
from mimic2real.upstream import LAFAN_NPZ_DIR, RELEASED_POLICY, SUPERMIMIC_ROOT

# Loaded on first use, so simulation configs do not need unitree_sdk2py.
env_registry.add("UnitreeSdkEnv", "mimic2real.deploy.unitree_env")

MAC_POLICY = SUPERMIMIC_ROOT / "outputs/supermimic/m2_aligned/policy_best.pt"
SIM_MOTION = LAFAN_NPZ_DIR / "dance1_subject1.npz"
REAL_MOTION = LAFAN_NPZ_DIR / "walk1_subject1.npz"


class G1MocapRealEnvCfg(G1RealEnvCfg):
    """G1RealEnvCfg that also takes motion capture as odometry (``odometry_type="MOCAP"``)."""

    odometry_type: Literal["NONE", "DUMMY", "UNITREE", "ZED", "MOCAP"] = "DUMMY"  # pyright: ignore
    mocap: MocapSettings | None = None

    @model_validator(mode="after")
    def check_mocap(self):
        if self.odometry_type == "MOCAP" and self.mocap is None:
            raise ValueError("mocap must be set if odometry_type is 'MOCAP'")
        return self


@cfg_registry.register
class g1_supermimic_motion_real(g1_supermimic_motion):
    """29-DoF motion tracking on a real G1 through unitree_sdk2py, with four-mode remote control.

    Uses the Python UnitreeSdkEnv, so it also runs where unitree_cpp cannot be built (macOS).
    Remote: A passive, B damping, Y ramp to the default pose, X start tracking once the
    ramp is complete, L1+R1+A shutdown. The policy needs no odometry; with
    ``--mocap-body`` the pelvis from motion capture is still read and recorded. Override the
    interface with ``tools/run_robot.py --net-if <name>``.
    """

    pipeline_type: str = "G1LocomanipulationPipeline"
    env: G1MocapRealEnvCfg = G1MocapRealEnvCfg(
        env_type="UnitreeSdkEnv",
        dof=G1SuperMimicDoF(),
        unitree=G1UnitreeCfg(
            net_if="eth0",  # Set to the robot-facing network interface.
            enable_odometry=False,
            command_timeout=0.1,
            state_timeout=0.1,
            shutdown_damping=5.0,
        ),
        odometry_type="DUMMY",
    )
    ctrl: list[UnitreeCtrlCfg] = [
        UnitreeCtrlCfg(
            combination_init_buttons=["L1", "R1"],
            triggers={
                "A": "[PASSIVE_DEFAULT]",
                "B": "[DAMPING_DEFAULT]",
                "Y": "[JOINT_DEFAULT]",
                "X": "[RL_DEFAULT]",
                "L1+R1+A": "[SHUTDOWN]",
            },
        )
    ]
    policy: G1SuperMimicMotionPolicyCfg = G1SuperMimicMotionPolicyCfg(
        checkpoint=RELEASED_POLICY, motion_file=REAL_MOTION
    )
    joint_default_dof: G1SuperMimicDoF = G1SuperMimicDoF()
    joint_default_duration: float = 1.5
    default_damping: float = 5.0
    do_safety_check: bool = True


@cfg_registry.register
class g1_supermimic_motion_mac(g1_supermimic_motion):
    """g1_supermimic_motion with the Mac-trained checkpoint, simulation only."""

    policy: G1SuperMimicMotionPolicyCfg = G1SuperMimicMotionPolicyCfg(checkpoint=MAC_POLICY, motion_file=SIM_MOTION)


@cfg_registry.register
class g1_supermimic_motion_real_mac(g1_supermimic_motion_real):
    """g1_supermimic_motion_real with the Mac-trained checkpoint."""

    policy: G1SuperMimicMotionPolicyCfg = G1SuperMimicMotionPolicyCfg(checkpoint=MAC_POLICY, motion_file=REAL_MOTION)
