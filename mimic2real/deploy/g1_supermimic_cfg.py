"""RoboJuDo-Plus configs for SuperMimic on the 29-DoF G1; importing this module registers them.

  g1_supermimic_motion_real      released checkpoint, real robot
  g1_supermimic_motion_mac       checkpoint trained on this Mac, simulation
  g1_supermimic_motion_real_mac  checkpoint trained on this Mac, real robot
  g1_official_supermimic_motion       official SuperMimic actor with the root-position goal, simulation
  g1_official_supermimic_motion_real  the same on the real robot; needs motion capture (--mocap-body)
  g1_mimicnow_motion, g1_partymimic_motion, g1_blinkmimic_motion, g1_xmimic_motion   those methods' policies,
                                 simulation; with _real at the end, on the real robot. No motion capture needed

The simulation config of the released checkpoint, g1_supermimic_motion, is RoboJuDo's own.
The official SuperMimic actor comes as an exported folder (policy_manifest.json,
policy_weights.npz; mimic2real.deploy.official_supermimic), by default in
policies/official_supermimic/; tools/run_robot.py --policy-dir picks another. The checkpoints of the
other four are in policies/<method>/ (tools/download_trackers.py), or anywhere with --checkpoint.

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
from mimic2real.upstream import LAFAN_NPZ_DIR, RELEASED_POLICY, ROBOJUDO_ROOT, SUPERMIMIC_ROOT, WORKSPACE

# Loaded on first use, so simulation configs do not need unitree_sdk2py.
env_registry.add("UnitreeSdkEnv", "mimic2real.deploy.unitree_env")
policy_registry.add("OfficialSuperMimicMotionPolicy", "mimic2real.deploy.official_supermimic_policy")
policy_registry.add("SwitchingSuperMimicMotionPolicy", "mimic2real.deploy.switching_supermimic_policy")
policy_registry.add("ResidualTrackerMotionPolicy", "mimic2real.deploy.residual_tracker_policy")

MAC_POLICY = SUPERMIMIC_ROOT / "outputs/supermimic/m2_aligned/policy_best.pt"
OFFICIAL_POLICY = WORKSPACE / "policies/official_supermimic"
G1_MODEL = ROBOJUDO_ROOT / "assets/robots/g1/g1_29dof_rev_1_0.xml"
SIM_MOTION = LAFAN_NPZ_DIR / "dance1_subject1.npz"
REAL_MOTION = LAFAN_NPZ_DIR / "walk1_subject1.npz"


class G1MocapRealEnvCfg(G1RealEnvCfg):
    """G1RealEnvCfg that also takes motion capture as odometry (``odometry_type="MOCAP"``)."""

    odometry_type: Literal["NONE", "DUMMY", "UNITREE", "ZED", "MOCAP"] = "DUMMY"  # pyright: ignore
    mocap: MocapSettings | None = None
    joint_targets: Literal["clamp", "approach"] = "clamp"
    """What is done to PD targets beyond the joint limits, see mimic2real.deploy.joint_limits."""
    cap_torque: bool = True
    """Keep the PD law from asking for more than the joints' efforts (``dof.torque_limits``), as in training."""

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


class G1SwitchingSuperMimicMotionPolicyCfg(G1SuperMimicMotionPolicyCfg):
    """RoboJuDo's motion policy with other motions to switch to (``mimic2real.deploy.motion_switch``)."""

    policy_type: str = "SwitchingSuperMimicMotionPolicy"
    motion_library: list[Path] = []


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
    motion_library: list[Path] = []  # motions to switch to while motion_file plays (motion_switch)
    torch_num_threads: int = Field(default=1, ge=1)
    loop_motion: bool = False
    # Stop if the environment gives no odometry orientation (odom_quat): set on the robot,
    # where base_pos without motion capture is not the pelvis position.
    require_odometry: bool = False
    # Motion capture lost: seconds in which the last position error is let go, and in which the
    # measured one comes in again once capture is back (official_supermimic.CapturedPelvis). An
    # export of a policy that was trained with losses says them itself.
    capture_release_s: float = Field(default=0.2, ge=0.0)
    capture_resume_s: float = Field(default=0.5, ge=0.0)
    # What of the reference is put where the robot's is when the policy takes over: the midpoint of the
    # ankles, or the pelvis (mimic2real.deploy.official_supermimic.MotionGoal).
    place_by: Literal["feet", "pelvis"] = "feet"
    kinematics_model: Path = G1_MODEL

    @property
    def policy_file(self) -> str:
        return str(self.policy_dir)


def with_motion_library(cfg_policy, files):
    """``cfg_policy`` with ``files`` to switch to while it plays its own motion."""
    if getattr(cfg_policy, "loop_motion", False):
        raise ValueError("a looping motion never holds a frame to switch from")
    files = [Path(f).resolve() for f in files]
    if hasattr(cfg_policy, "motion_library"):
        return cfg_policy.model_copy(update={"motion_library": files})
    if type(cfg_policy) is not G1SuperMimicMotionPolicyCfg:
        raise ValueError(f"{type(cfg_policy).__name__} cannot switch motions")
    fields = {name: getattr(cfg_policy, name) for name in type(cfg_policy).model_fields if name != "policy_type"}
    return G1SwitchingSuperMimicMotionPolicyCfg(**fields, motion_library=files)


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


class G1ResidualTrackerPolicyCfg(PolicyCfg):
    """MimicNow, PartyMimic, BlinkMimic or XMimic (mimic2real.deploy.residual_tracker_policy). All four train with
    SuperMimic's gains, default pose and action scales; the policy checks what its checkpoint says."""

    robot: str = "g1"
    policy_type: str = "ResidualTrackerMotionPolicy"
    disable_autoload: bool = True
    freq: Literal[50] = 50
    history_length: Literal[10] = 10
    obs_dof: DoFConfig = G1SuperMimicDoF()
    action_dof: DoFConfig = G1SuperMimicDoF()
    action_scales: list[float] = G1SuperMimicMotionPolicyCfg.model_fields["action_scales"].default
    checkpoint: Path
    kinematics_model: Path = G1_MODEL  # MJCF for PartyMimic's keypoint errors
    motion_file: Path = SIM_MOTION
    motion_library: list[Path] = []  # motions to switch to while motion_file plays (motion_switch)
    torch_num_threads: int = Field(default=1, ge=1)
    loop_motion: bool = False

    @property
    def policy_file(self) -> str:
        return str(self.checkpoint)


def _tracker(checkpoint, motion):
    return G1ResidualTrackerPolicyCfg(checkpoint=WORKSPACE / "policies" / checkpoint, motion_file=motion)


@cfg_registry.register
class g1_mimicnow_motion(g1_supermimic_motion):
    """g1_supermimic_motion with MimicNow's policy, trained on 129,514 BONES-SEED motions."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("mimicnow/mimicnow_seed0.pt", SIM_MOTION)


@cfg_registry.register
class g1_mimicnow_motion_real(g1_supermimic_motion_real):
    """g1_supermimic_motion_real with MimicNow's policy."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("mimicnow/mimicnow_seed0.pt", REAL_MOTION)


@cfg_registry.register
class g1_partymimic_motion(g1_supermimic_motion):
    """g1_supermimic_motion with PartyMimic's policy."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("partymimic/g1_mlp.pt", SIM_MOTION)


@cfg_registry.register
class g1_partymimic_motion_real(g1_supermimic_motion_real):
    """g1_supermimic_motion_real with PartyMimic's policy."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("partymimic/g1_mlp.pt", REAL_MOTION)


@cfg_registry.register
class g1_blinkmimic_motion(g1_supermimic_motion):
    """g1_supermimic_motion with a BlinkMimic policy; by default BlinkMimic 2's, the one with public weights."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("blinkmimic/blinkmimic2_seed1.pt", SIM_MOTION)


@cfg_registry.register
class g1_blinkmimic_motion_real(g1_supermimic_motion_real):
    """g1_supermimic_motion_real with a BlinkMimic policy."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("blinkmimic/blinkmimic2_seed1.pt", REAL_MOTION)


@cfg_registry.register
class g1_xmimic_motion(g1_supermimic_motion):
    """g1_supermimic_motion with an XMimic policy of one's own training: there are no public weights."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("xmimic/policy.npz", SIM_MOTION)


@cfg_registry.register
class g1_xmimic_motion_real(g1_supermimic_motion_real):
    """g1_supermimic_motion_real with an XMimic policy of one's own training."""

    policy: G1ResidualTrackerPolicyCfg = _tracker("xmimic/policy.npz", REAL_MOTION)
