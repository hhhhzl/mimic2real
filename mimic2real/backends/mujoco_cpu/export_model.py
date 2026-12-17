"""Export the exact MuJoCo model that supermimic_mjlab trains on, for the CPU backend.

The scene is compiled by mjlab itself (robot asset edits, PD actuators, armature,
collision filters, foot spheres, solver options), so the CPU simulator steps the
same model the GPU training uses. Alongside the binary model, a JSON file records
the action mapping and robot constants read from the live mjlab objects, plus
versions and hashes for provenance.

Usage: python -m mimic2real.backends.mujoco_cpu.export_model [--robot g1_29dof]
Writes assets/<robot>_supermimic.mjb and assets/<robot>_supermimic.json
"""

import argparse
import hashlib
import json
import re
from importlib.metadata import version

import mujoco
import numpy as np

from mimic2real.upstream import ASSETS, LAFAN_NPZ_DIR, SUPERMIMIC_ROOT, git_commit, use_supermimic


PREFIX = "robot/"  # mjlab attaches the robot entity under this name prefix
FOOT_PATTERN = re.compile(r"^robot/(left|right)_foot[1-4]_collision$")


def _names(model, obj, count):
    return [mujoco.mj_id2name(model, obj, i) for i in range(count)]


def _per_joint(value, count) -> list[float]:
    """mjlab stores scale/offset as a float or a (num_envs, count) tensor."""
    array = np.asarray(value.cpu() if hasattr(value, "cpu") else value, dtype=np.float64)
    return np.broadcast_to(array.reshape(-1, count)[0] if array.ndim else array, (count,)).tolist()


def _id(model, obj, name):
    index = mujoco.mj_name2id(model, obj, name)
    if index < 0:
        raise KeyError(f"{name!r} not found in the compiled model")
    return index


def export(robot: str) -> dict:
    use_supermimic()
    from src.tasks.supermimic.config.task_cfg import TRACKED_BODIES, FoundationConfig
    from src.tasks.supermimic.env import SuperMimicEnv

    # One clip is enough to build the scene; evaluation settings (no randomization)
    # leave every model field at its nominal value.
    config = FoundationConfig(
        robot=robot, num_envs=1, manifest=LAFAN_NPZ_DIR / "manifest.json", clips=("walk1_subject1",)
    )
    env = SuperMimicEnv(config, device="cpu")
    model = env.sim.mj_model
    robot_entity = env.robot
    term = env.action_manager.get_term("joint_pos")

    joint_names = list(robot_entity.joint_names)
    geom_names = _names(model, mujoco.mjtObj.mjOBJ_GEOM, model.ngeom)
    joint_ids = [_id(model, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + n) for n in joint_names]
    joint_dof = [int(model.jnt_dofadr[j]) for j in joint_ids]
    joint_qpos = [int(model.jnt_qposadr[j]) for j in joint_ids]
    # Actuators are ordered by mjlab's actuator groups, not by joint order.
    actuator_joint = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0])).removeprefix(PREFIX)
        for a in range(model.nu)
    ]
    actuator_of_joint = [actuator_joint.index(n) for n in joint_names]
    foot_ids = [i for i, n in enumerate(geom_names) if n and FOOT_PATTERN.match(n)]
    torso_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + "torso_link")
    if foot_ids[0] != env.foot_geom_id or torso_id != env.torso_id:
        raise RuntimeError("foot/torso ids disagree with SuperMimicEnv's own lookup")

    ASSETS.mkdir(exist_ok=True)
    stem = ASSETS / f"{robot}_supermimic"
    mujoco.mj_saveModel(model, str(stem.with_suffix(".mjb")), None)
    blob = stem.with_suffix(".mjb").read_bytes()

    sim_cfg = env.cfg.sim
    meta = {
        "robot": robot,
        "mjb_sha256": hashlib.sha256(blob).hexdigest(),
        "versions": {
            "mujoco": mujoco.__version__,
            "mjlab": version("mjlab"),
            "mujoco_warp": version("mujoco-warp"),
            "supermimic_mjlab_commit": git_commit(SUPERMIMIC_ROOT),
        },
        "simulation": {
            "physics_dt": float(model.opt.timestep),
            "decimation": int(env.cfg.decimation),
            "control_dt": float(env.step_dt),
            "iterations": int(model.opt.iterations),
            "ls_iterations": int(model.opt.ls_iterations),
            "integrator": int(model.opt.integrator),
            "cone": int(model.opt.cone),
            "disableflags": int(model.opt.disableflags),
            "nconmax": int(sim_cfg.nconmax),
            "njmax": int(sim_cfg.njmax),
        },
        "counts": {k: int(getattr(model, k)) for k in ("nq", "nv", "nu", "nbody", "ngeom", "njnt")},
        "joint_names": joint_names,
        "joint_qpos_adr": joint_qpos,
        "joint_dof_adr": joint_dof,
        "actuator_joint": actuator_joint,
        "actuator_of_joint": actuator_of_joint,
        "root_body_id": _id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + "pelvis"),
        # PD target = default_q + action_scale * action - encoder_bias (mjlab JointPositionAction)
        "default_q": robot_entity.data.default_joint_pos[0].tolist(),
        "action_scale": _per_joint(term.scale, len(joint_names)),
        "action_offset": _per_joint(term.offset, len(joint_names)),
        "actuator_gainprm0": model.actuator_gainprm[:, 0].tolist(),
        "actuator_biasprm": model.actuator_biasprm[:, :3].tolist(),
        "actuator_forcerange": model.actuator_forcerange.tolist(),
        "actuator_forcelimited": model.actuator_forcelimited.tolist(),
        "dof_armature": model.dof_armature[joint_dof].tolist(),
        "dof_damping": model.dof_damping[joint_dof].tolist(),
        "dof_frictionloss": model.dof_frictionloss[joint_dof].tolist(),
        "joint_range": model.jnt_range[joint_ids].tolist(),
        # Reset clamps to the hard limits; the joint-limit reward uses the soft ones.
        "joint_pos_limits": robot_entity.data.joint_pos_limits[0].tolist(),
        "soft_joint_pos_limits": robot_entity.data.soft_joint_pos_limits[0].tolist(),
        "tracked_bodies": list(TRACKED_BODIES),
        "tracked_body_ids": [_id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + b) for b in TRACKED_BODIES],
        "torso_body_id": torso_id,
        "foot_geom_ids": foot_ids,
        "foot_geom_names": [geom_names[i].removeprefix(PREFIX) for i in foot_ids],
        "terrain_geom_id": _id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain"),
        "terrain_friction": model.geom_friction[_id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")].tolist(),
        "nominal_torso_ipos": model.body_ipos[torso_id].tolist(),
        "nominal_foot_friction": model.geom_friction[foot_ids].tolist(),
    }
    _check_roundtrip(model, mujoco.MjModel.from_binary_path(str(stem.with_suffix(".mjb"))))
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    env.close()
    return meta


ROUNDTRIP_FIELDS = (
    "body_mass", "body_ipos", "body_inertia", "body_pos", "body_quat", "geom_friction", "geom_contype",
    "geom_conaffinity", "geom_condim", "geom_priority", "geom_size", "actuator_gainprm", "actuator_biasprm",
    "actuator_forcerange", "actuator_trnid", "dof_armature", "dof_damping", "dof_frictionloss", "jnt_range",
    "qpos0",
)


def _check_roundtrip(original, reloaded):
    """The saved binary must reproduce the in-memory mjlab model field by field."""
    for field in ROUNDTRIP_FIELDS:
        if not np.array_equal(getattr(original, field), getattr(reloaded, field)):
            raise RuntimeError(f"saved model differs from mjlab's compiled model in {field}")
    for field in ("timestep", "iterations", "ls_iterations", "integrator", "cone", "disableflags", "tolerance"):
        if getattr(original.opt, field) != getattr(reloaded.opt, field):
            raise RuntimeError(f"saved model differs in opt.{field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default="g1_29dof", choices=("g1_29dof", "g1_23dof"))
    args = parser.parse_args()
    meta = export(args.robot)
    path = ASSETS / f"{args.robot}_supermimic.mjb"
    reloaded = mujoco.MjModel.from_binary_path(str(path))
    if reloaded.nu != meta["counts"]["nu"] or reloaded.ngeom != meta["counts"]["ngeom"]:
        raise SystemExit("reloaded model does not match the exported counts")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, sha256 {meta['mjb_sha256'][:12]})")
    print(json.dumps({k: meta[k] for k in ("simulation", "counts", "foot_geom_names", "versions")}, indent=1))


if __name__ == "__main__":
    main()
