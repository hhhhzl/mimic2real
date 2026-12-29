"""RoboJuDo-Plus configs for SuperMimic on the 29-DoF G1; importing this module registers them.

  g1_supermimic_motion_real      released checkpoint, real robot
  g1_supermimic_motion_mac       checkpoint trained on this Mac, simulation
  g1_supermimic_motion_real_mac  checkpoint trained on this Mac, real robot
  g1_official_supermimic_motion       official SuperMimic actor with the root-position goal, simulation
  g1_official_supermimic_motion_real  the same on the real robot; needs motion capture (--mocap-body)

The simulation config of the released checkpoint, g1_supermimic_motion, is RoboJuDo's own.
The official SuperMimic actor comes as an exported folder (policy_manifest.json,
policy_weights.npz; mimic2real.deploy.official_supermimic), by default in
policies/official_supermimic/; tools/run_robot.py --policy-dir picks another.

The real-robot configs take motion capture as odometry when asked (``tools/run_robot.py
--mocap-body``): ``G1MocapRealEnvCfg`` adds ``odometry_type="MOCAP"`` and its settings.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from robojudo.config import cfg_registry
from robojudo.config.g1.env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from robojudo.config.g1.g1_supermimic_cfg import g1_supermimic_motion
from robojudo.config.g1.policy.g1_supermimic_policy_cfg import (
    G1SuperMimicDoF,
    G1SuperMimicMotionPolicyCfg,
)
from robojudo.controller.ctrl_cfgs import UnitreeCtrlCfg
from robojudo.environment import env_registry
from robojudo.policy import policy_registry
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig

from mimic2real.mocap.odometry import MocapSettings
from mimic2real.upstream import LAFAN_NPZ_DIR, RELEASED_POLICY, SUPERMIMIC_ROOT, WORKSPACE

# Loaded on first use, so simulation configs do not need unitree_sdk2py.
env_registry.add("UnitreeSdkEnv", "mimic2real.deploy.unitree_env")
policy_registry.add("OfficialSuperMimicMotionPolicy", "mimic2real.deploy.official_supermimic_policy")

MAC_POLICY = SUPERMIMIC_ROOT / "outputs/supermimic/m2_aligned/policy_best.pt"
OFFICIAL_POLICY = WORKSPACE / "policies/official_supermimic"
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


class G1OfficialSuperMimicPolicyCfg(PolicyCfg):
    """The official SuperMimic actor (mimic2real.deploy.official_supermimic_policy).

    Gains, default pose and action scales are SuperMimic's training ones (the same as the
    released checkpoint's); the policy checks its export against them.
    """

    robot: str = "g1"
    policy_type: str = "OfficialSuperMimicMotionPolicy"
    disable_autoload: bool = True
    freq: Literal[50] = 50
    history_length: Literal[10] = 10
    obs_dof: DoFConfig = G1SuperMimicDoF()
    action_dof: DoFConfig = G1SuperMimicDoF()
    action_scales: list[float] = G1SuperMimicMotionPolicyCfg.model_fields["action_scales"].default
    policy_dir: Path = OFFICIAL_POLICY
    motion_file: Path = SIM_MOTION
    torch_num_threads: int = Field(default=1, ge=1)
    loop_motion: bool = False
    # Stop if the environment gives no odometry orientation (odom_quat): set on the robot,
    # where base_pos without motion capture is not the pelvis position.
    require_odometry: bool = False
    # Motion capture lost: seconds in which the last position error is let go, and in which the
    # measured one comes in again once capture is back (official_supermimic.CapturedPelvis).
    capture_release_s: float = Field(default=0.2, ge=0.0)
    capture_resume_s: float = Field(default=0.5, ge=0.0)

    @property
    def policy_file(self) -> str:
        return str(self.policy_dir)


@cfg_registry.register
class g1_official_supermimic_motion(g1_supermimic_motion):
    """g1_supermimic_motion with the official SuperMimic actor; the goal's pelvis pose comes from
    the simulator."""

    policy: G1OfficialSuperMimicPolicyCfg = G1OfficialSuperMimicPolicyCfg()


@cfg_registry.register
class g1_official_supermimic_motion_real(g1_supermimic_motion_real):
    """g1_supermimic_motion_real with the official SuperMimic actor, which reads the pelvis
    position: the pelvis pose comes from motion capture. tools/run_robot.py refuses the config
    without --mocap-body, and the policy stops at its first tick if the environment gives no
    motion-capture orientation (``odom_quat``)."""

    policy: G1OfficialSuperMimicPolicyCfg = G1OfficialSuperMimicPolicyCfg(
        motion_file=REAL_MOTION, require_odometry=True
    )
    mocap_required: bool = True
