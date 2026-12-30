"""Compare mimic2real's MimicNow / PartyMimic / BlinkMimic policy with the authors' own code.

For a stretch of a motion the robot is put near the reference (random joint, tilt and velocity errors),
and both sides compute the action from the same state, each from its own history of observations and
its own last action: the authors' ``MDP.obs``, ``MotionLib.goal`` and ``Policy``, and the RoboJuDo policy this
repository runs, goal encoding, ONNX decoder and all. The robot also stands turned by 40 degrees for our
side, which must not matter.

The authors' packages import their simulators; those imports are replaced by empty stand-ins, since
nothing here simulates. PartyMimic and BlinkMimic 2 take their robot model from mjlab
(``mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml`` in the mjlab 1.6.0 wheel): give it with --robot-model.

Usage:
  .venv/bin/python tools/check_residual_tracker.py mimicnow --code <MimicNow checkout> \\
      --checkpoint policies/mimicnow/mimicnow_seed0.pt --motion clip.npz
  .venv/bin/python tools/check_residual_tracker.py partymimic --code <PartyMimic checkout> \\
      --robot-model <mjlab>/asset_zoo/robots/unitree_g1/xmls/g1.xml \\
      --checkpoint policies/partymimic/g1_mlp.pt --motion clip.npz
Exit code 1 if an action differs by more than --tolerance.
"""

import argparse
import importlib
import importlib.abc
import importlib.machinery
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))
SIMULATORS = ("mjlab", "isaaclab", "isaaclab_newton", "mujoco_warp", "warp", "newton")
# package, directory of the package in the checkout, module with the robot
PACKAGES = {
    "mimicnow": ("mimicnow", ".", "mimicnow.robot"),
    "partymimic": ("partymimic", "src", "partymimic.g1mj.g1mj_constants"),
    "blinkmimic2": ("blinkmimic2", "src", "blinkmimic2.mjlab_g1.mjlab_g1_constants"),
    "blinkmimic": ("blinkmimic", "src", "blinkmimic.g1.g1_constants"),
}


class _StandIn(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in SIMULATORS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


class Authors:
    """The authors' observation, goal and network for one motion, on the CPU."""

    def __init__(self, method, code, checkpoint, motion, robot_model):
        package, folder, robot = PACKAGES[method]
        sys.meta_path.insert(0, _StandIn())
        sys.path.insert(0, str((Path(code) / folder).resolve()))
        if robot_model is not None:
            constants = importlib.import_module("mjlab.asset_zoo.robots.unitree_g1.g1_constants")
            constants.G1_XML = str(robot_model)
        part = lambda name: importlib.import_module(f"{package}.{name}")  # noqa: E731
        networks, motions, mdp, kinematics = (part(n) for n in ("networks", "motion", "mdp", "kinematics"))
        self.robot = importlib.import_module(robot)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        args = saved["args"]
        self.frames = args["goal_frames"]
        with tempfile.TemporaryDirectory() as folder:
            if method == "mimicnow":
                self.names = self.robot.G1_JOINT_NAMES
                default = self.robot.default_joint_pos_list()
                kin = kinematics.G1Kinematics("cpu")
                library = self._mimicnow_library(Path(code), motion, motions, kin, Path(folder))
                shape = saved["architecture"]
                policy = networks.Policy(mdp.OBS_DIM, 730, hist=args["hist"], hidden=shape["policy_hidden"],
                                         encoder_hidden=shape["encoder_hidden"], action_prior=shape["action_prior"],
                                         action_prior_rho=shape["action_prior_rho"])
                self.mdp = mdp.MDP(kin, library, torch.tensor(default))
            else:
                spec = self.robot.SPEC
                self.names = list(spec.joint_names)
                default = spec.default_joint_pos_list()
                kin = kinematics.Kinematics(spec, "cpu")
                order = [motion.names.index(n) for n in self.names]
                arrays = motion.root_pos, motion.root_quat, motion.joint_pos[:, order], 50.0
                library = motions.MotionLib(["clip"], kin, "cpu", lambda path: arrays)
                sizes = {}
                if hasattr(library, "set_interface"):
                    interface = args.get("interface", "joint"), args.get("obs_err", "none")
                    library.set_interface(interface[0], spec.tracked_bodies, interface[1])
                    sizes = dict(zip(("interface", "obs_err"), interface, strict=True))
                policy = networks.Policy(mdp.obs_dim(29, **sizes), library.goal_dim(self.frames), 29, hist=args["hist"],
                                         **networks.policy_kwargs(args, spec))
                self.mdp = mdp.MDP(kin, library, torch.tensor(default), 40)
        policy.load_state_dict(saved["pi"])
        self.policy, self.library = policy.eval(), library
        self.history, self.last_action = None, torch.zeros(1, 29)

    @staticmethod
    def _mimicnow_library(code, motion, motions, kin, folder):
        sys.path.insert(0, str(code.resolve() / "tools"))
        resample = importlib.import_module("prepare_bones_seed").resample_state
        order = [motion.names.index(n) for n in kinematics_names(kin)]
        parts = (motion.root_pos, motion.root_quat, motion.joint_pos[:, order])
        states = resample(*(torch.tensor(x, dtype=torch.float32) for x in parts), 50.0)
        np.save(folder / "states.npy", states)
        clips = [{"name": "clip", "resampled_frames": len(states)}]
        (folder / "library.json").write_text(json.dumps({"num_frames": len(states), "motions": clips}))
        torch.cuda.mem_get_info = lambda device=None: (1 << 50, 1 << 50)  # it checks the memory of a GPU
        return motions.MotionLib(folder, kin, "cpu")

    def __call__(self, frame, state):
        f = torch.tensor([frame])
        state = tuple(torch.tensor(x, dtype=torch.float32)[None] for x in state)
        with torch.inference_mode():
            row = self.mdp.obs(state, self.last_action, torch.zeros(1, 40), f)
            if self.history is None:
                self.history = row[:, None].repeat(1, 10, 1)
            else:
                self.history = torch.cat((self.history[:, 1:], row[:, None]), 1)
            action = self.policy(self.history, self.library.goal(f, self.frames)).clamp(-20, 20)
        self.last_action = action
        return action[0].numpy()


def kinematics_names(kin):
    return sys.modules[type(kin).__module__].G1_JOINT_NAMES


def compare(method, code, checkpoint, motion_file, *, robot_model=None, ticks=100, seed=0):
    from robojudo.tools.dof import DoFAdapter  # noqa: F401  (RoboJuDo must be importable before the stand-ins)

    import mimic2real.deploy.g1_supermimic_cfg as configs
    from mimic2real.deploy.official_supermimic import ReferenceMotion, quat_apply, quat_conjugate, quat_matrix, quat_multiply
    from mimic2real.deploy.residual_tracker import reference_velocities
    from mimic2real.deploy.residual_tracker_policy import ResidualTrackerMotionPolicy

    cfg = configs.G1ResidualTrackerPolicyCfg(checkpoint=Path(checkpoint).resolve(), motion_file=Path(motion_file).resolve())
    ours = ResidualTrackerMotionPolicy(cfg)
    names = ours.tracker.joint_names
    motion = ReferenceMotion(motion_file, names)
    motion.names = names
    theirs = Authors(method, code, checkpoint, motion, robot_model)
    assert list(theirs.names) == list(names), "the joint orders differ"

    rng = np.random.default_rng(seed)
    velocity, turn, joint_vel = reference_velocities(motion.root_pos, motion.root_quat, motion.joint_pos)
    turned = np.array([np.cos(np.radians(20)), 0.0, 0.0, np.sin(np.radians(20))])
    # Past the end of the motion too, where the goal window is clamped.
    start = max(0, motion.length - ticks + 5)
    ours.timestep = start
    differences, largest = [], 0.0
    for frame in range(start, start + ticks):
        shown = min(frame, motion.length - 1)
        lean = np.zeros(3) if frame == start else rng.normal(0, 0.06, 3)  # at the start: the reference's own heading
        quat = quat_multiply(motion.root_quat[shown], np.concatenate(([1.0], lean / 2)))
        quat /= np.linalg.norm(quat)
        spin = turn[shown] + rng.normal(0, 0.5, 3)
        joint_pos = motion.joint_pos[shown] + rng.normal(0, 0.08, 29)
        joint_rate = joint_vel[shown] + rng.normal(0, 0.8, 29)
        state = (motion.root_pos[shown] + rng.normal(0, 0.1, 3), quat_matrix(quat), velocity[shown], spin, joint_pos,
                 joint_rate)
        expected = theirs(shown, state)
        env = MagicMock()
        env.base_quat = quat_multiply(turned, quat)[[1, 2, 3, 0]]
        env.base_ang_vel = quat_apply(quat_conjugate(quat), spin)
        env.dof_pos, env.dof_vel = joint_pos, joint_rate
        observation, _ = ours.get_observation(env, None)
        ours.get_action(observation)
        ours.post_step_callback()
        differences.append(np.abs(ours.last_action - expected).max())
        largest = max(largest, float(np.abs(expected).max()))
    return {"method": ours.tracker.method, "checkpoint": Path(checkpoint).name, "motion": motion.name, "ticks": ticks,
            "largest_difference": float(np.max(differences)), "largest_action": largest,
            "authors_code": str(Path(code).name)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=sorted(PACKAGES))
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--robot-model", type=Path)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    report = compare(args.method, args.code, args.checkpoint, args.motion, robot_model=args.robot_model,
                     ticks=args.ticks, seed=args.seed)
    print(json.dumps(report))
    return int(report["largest_difference"] > args.tolerance)


if __name__ == "__main__":
    raise SystemExit(main())
