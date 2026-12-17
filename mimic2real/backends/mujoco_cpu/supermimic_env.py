"""supermimic_mjlab's SuperMimicEnv with the simulator replaced by batched CPU MuJoCo.

Same task, interface and transitions as ``src/tasks/supermimic/env.py``: reset
sampling, reference reset state, noisy observation history, rewards, failure terms
and episode bookkeeping are copied from it line by line and call the same shared
tensor functions. The physics model is the exact one mjlab compiles (exported by
``mimic2real.backends.mujoco_cpu.export_model``). Only simulator reads and writes differ:

  mjlab                                  here
  robot.data root_link_* / body_link_*   BatchedMujoco arrays after kinematics + cvel
  JointPositionAction                    ctrl = default_q + scale * action - encoder_bias
  startup events (friction, torso COM)   sampled once in __init__, applied per world
  reset event (encoder bias)             sampled in reset() for the reset worlds
  set_const after the COM event          mj_setConst per world (contact regularization)

Random draws use the same generators as upstream where they are the env's own
(reset sampler, reset/sensor noise); the randomization draws use torch's global CPU
generator, as mjlab's events use the global generator of their device. Two changes
only save work: a reset computes observations (and draws their sensor noise) for the
reset worlds only, where upstream computes all and keeps those rows; and a reset
inside step() skips building policy inputs that step() rebuilds right after. Tensors live
on ``device`` (cpu or mps). The simulator is float64; state handed out is float32 like
MuJoCo Warp's.

``UPSTREAM_SOURCES`` pins the upstream files mirrored here; tests fail when one of
them changes so that this copy can be re-synchronized.
"""

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from mimic2real.backends.mujoco_cpu.batched import BatchedMujoco, WorldField
from mimic2real.upstream import ASSETS, use_supermimic

use_supermimic()
from src.tasks.supermimic.config.morphology import tracked_bodies  # noqa: E402
from src.tasks.supermimic.config.task_cfg import MOTION_ANCHOR_INDEX, FoundationConfig  # noqa: E402
from src.tasks.supermimic.data.motion_library import MotionLibrary  # noqa: E402
from src.tasks.supermimic.mdp.reset_sampler import ResetSampler  # noqa: E402
from src.tasks.supermimic.mdp.resets import reference_reset_state  # noqa: E402
from src.tasks.supermimic.mdp.rewards import tracking_reward  # noqa: E402
from src.tasks.supermimic.mdp.state import (  # noqa: E402
    ObservationHistory,
    add_sensor_noise,
    motion_anchor_ori_b,
    observe,
    quat_inverse_apply,
)
from src.tasks.supermimic.mdp.terminations import failure_terms  # noqa: E402

# sha256 of the upstream files whose logic is mirrored here (supermimic_mjlab 9e65cb0a7db4).
UPSTREAM_SOURCES = {
    "src/tasks/supermimic/env.py": "09be1423f953ee65975d6d3d8d1847680ecfbc77c4cde60e40a510b95c7262cc",
    "src/tasks/supermimic/env_cfg.py": "e9bbedbab91c44237b9b78766a40d776d01b095df083f620abeb149aec897a12",
}

# Randomization of env_cfg.make_env_cfg, applied when FoundationConfig.randomization is set.
FOOT_FRICTION_RANGE = (0.3, 1.2)  # absolute sliding friction, one value per world for all foot geoms
ENCODER_BIAS_RANGE = (-0.01, 0.01)  # per joint, resampled at every reset
TORSO_COM_RANGES = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))  # added to torso body_ipos


def default_threads() -> int:
    # Measured on an M2 (4P+4E): 4 to 6 threads are fastest; more contend for the GIL.
    return 6


class MujocoCpuSuperMimicEnv:
    backend = "mujoco_cpu"

    def __init__(
        self,
        config: FoundationConfig,
        device: str = "cpu",
        render_mode=None,
        *,
        library: MotionLibrary | None = None,
        threads: int | None = None,
        assets: Path = ASSETS,
    ):
        if render_mode is not None:
            raise ValueError("The CPU MuJoCo backend is headless; use the mjlab backend for viewers")
        self.foundation_config = config
        self.layout = config.layout
        self.tracked_bodies = tracked_bodies(config.robot)
        self.device = str(device)
        self.num_envs = config.num_envs
        stem = Path(assets) / f"{config.robot}_supermimic"
        if not stem.with_suffix(".mjb").exists():
            raise FileNotFoundError(
                f"{stem}.mjb missing; run python -m mimic2real.backends.mujoco_cpu.export_model --robot {config.robot}"
            )
        meta = self.meta = json.loads(stem.with_suffix(".json").read_text())
        if tuple(meta["tracked_bodies"]) != tuple(self.tracked_bodies):
            raise ValueError("Exported model tracks different bodies than this supermimic_mjlab checkout")
        self.joint_names = tuple(meta["joint_names"])
        simulation = meta["simulation"]
        self.physics_dt = simulation["physics_dt"]
        self.step_dt = simulation["control_dt"]
        self.cfg = SimpleNamespace(
            decimation=simulation["decimation"],
            episode_length_s=config.episode_length_s,
            seed=config.seed,
            sim=SimpleNamespace(
                nconmax=simulation["nconmax"],
                njmax=simulation["njmax"],
                mujoco=SimpleNamespace(
                    timestep=simulation["physics_dt"],
                    iterations=simulation["iterations"],
                    ls_iterations=simulation["ls_iterations"],
                ),
            ),
        )
        self.seed(config.seed)
        self.sim = BatchedMujoco(
            stem.with_suffix(".mjb"), self.num_envs, threads or default_threads(), meta["root_body_id"]
        )
        self._qpos_adr = np.asarray(meta["joint_qpos_adr"])
        self._dof_adr = np.asarray(meta["joint_dof_adr"])
        self._actuator_of_joint = np.asarray(meta["actuator_of_joint"])
        self._root = meta["root_body_id"]
        self._tracked = np.asarray(meta["tracked_body_ids"])
        self.body_ids = torch.tensor(meta["tracked_body_ids"], device=device)
        num_joints = len(self.joint_names)
        if num_joints != self.layout.num_joints:
            raise ValueError("Exported model and robot layout disagree on the joint count")

        def per_env(values) -> Tensor:
            tensor = torch.tensor(values, dtype=torch.float32, device=device)
            return tensor.expand(self.num_envs, *tensor.shape).clone()

        self.default_joint_pos = per_env(meta["default_q"])
        self.joint_pos_limits = per_env(meta["joint_pos_limits"])
        self.soft_joint_pos_limits = per_env(meta["soft_joint_pos_limits"])
        self.action_scale = torch.tensor(meta["action_scale"], dtype=torch.float32, device=device)
        self.action_offset = torch.tensor(meta["action_offset"], dtype=torch.float32, device=device)
        self.encoder_bias = torch.zeros(self.num_envs, num_joints, device=device)

        if library is None:
            library = self._load_library(config, device)
        elif (
            library.joint_names != self.joint_names
            or library.body_names != tuple(self.tracked_bodies)
            or library.lengths.device != self.body_ids.device
        ):
            raise ValueError("Shared motion library must match robot layout and device")
        self.library = library
        self.foot_geom_ids = np.asarray(meta["foot_geom_ids"])
        self.torso_id = int(meta["torso_body_id"])
        self.sampler = (
            ResetSampler(
                self.library.lengths,
                mode=config.sampling,
                seed=config.seed,
                softmax_cap=config.reset_softmax_cap,
            )
            if self.library is not None
            else None
        )
        self.generator = torch.Generator(device=device).manual_seed(config.seed)
        self.motion_id = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.frame_id = torch.zeros_like(self.motion_id)
        self.episode_id = torch.full_like(self.motion_id, -1)
        self.previous_action = torch.zeros(self.num_envs, self.layout.num_joints, device=device)
        self.context = torch.zeros(self.num_envs, self.layout.context_dim, device=device)
        self.history = ObservationHistory(self.num_envs, config.history_length, device, config.observation_dim)
        self.clean_history = ObservationHistory(self.num_envs, config.history_length, device, config.observation_dim)
        self.current_observation = torch.zeros(self.num_envs, config.observation_dim, device=device)
        self.clean_observation = torch.zeros_like(self.current_observation)
        self.episode_start_frame = torch.zeros_like(self.frame_id)
        self.episode_reward_sum = torch.zeros(self.num_envs, device=device)
        self.episode_discounted_return = torch.zeros_like(self.episode_reward_sum)
        # ManagerBasedRlEnv bookkeeping that the task reads and writes.
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.common_step_counter = 0
        self._sim_step_counter = 0
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.reset_terminated = torch.zeros_like(self.reset_buf)
        self.reset_time_outs = torch.zeros_like(self.reset_buf)
        self.reward_buf = torch.zeros(self.num_envs, device=device)
        self.obs_buf = {}
        self.extras = {}
        self._apply_startup_randomization()
        self._refresh()
        self._initialize_task()
        self.reset()

    def _load_library(self, config, device):
        return MotionLibrary(
            config.manifest,
            self.joint_names,
            self.tracked_bodies,
            device=device,
            clips=config.clips,
            motion=config.motion,
            motion_dir=config.motion_dir,
            storage=config.motion_storage,
            fk_cache_frames=config.motion_fk_cache_frames,
            load_workers=config.motion_load_workers,
            show_progress=config.motion_load_progress,
        )

    def _initialize_task(self):
        pass

    # -- randomization (env_cfg.make_env_cfg events) ---------------------------------
    def _apply_startup_randomization(self) -> None:
        n, nominal_com = self.num_envs, np.asarray(self.meta["nominal_torso_ipos"])
        if self.foundation_config.randomization:
            friction = _uniform(FOOT_FRICTION_RANGE, (n,))
            com_offset = torch.stack([_uniform(r, (n,)) for r in TORSO_COM_RANGES], dim=-1)
        else:
            friction = torch.ones(n)
            com_offset = torch.zeros(n, 3)
        self._foot_friction = friction
        self._com_offset = com_offset
        foot = (self.foot_geom_ids, 0)
        foot_friction = friction.double().numpy()[:, None].repeat(len(self.foot_geom_ids), 1)
        self.sim.set_world_fields(
            [
                WorldField("geom_friction", foot, foot_friction),
                WorldField("body_ipos", (self.torso_id,), nominal_com + com_offset.double().numpy()),
            ],
            recompute_constants=self.foundation_config.randomization,
        )

    def _sample_encoder_bias(self, env_ids: Tensor) -> None:
        low, high = ENCODER_BIAS_RANGE if self.foundation_config.randomization else (0.0, 0.0)
        bias = _uniform((low, high), (len(env_ids), self.layout.num_joints))
        self.encoder_bias[env_ids] = bias.to(self.device)

    @staticmethod
    def seed(seed: int = -1) -> int:
        """mjlab's seed_rng: Python, NumPy and torch (all devices)."""
        if seed == -1:
            seed = np.random.randint(0, 10_000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return seed

    # -- simulator state -----------------------------------------------------------
    def _refresh(self, env_ids: Tensor | None = None) -> None:
        """Copy batch-array rows into the float32 device tensors (state, tracked bodies)."""
        sim = self.sim
        worlds = slice(None) if env_ids is None else env_ids.cpu().numpy()
        count = self.num_envs if env_ids is None else len(env_ids)
        linear, angular = sim.body_velocity_w(np.concatenate(([self._root], self._tracked)), worlds)
        xpos, xquat = sim.xpos[worlds], sim.xquat[worlds]
        state = np.concatenate(
            (
                xpos[:, self._root],
                xquat[:, self._root],
                sim.qpos[worlds][:, self._qpos_adr],
                linear[:, 0],
                angular[:, 0],
                sim.qvel[worlds][:, self._dof_adr],
            ),
            axis=-1,
        )
        bodies = np.concatenate(
            (xpos[:, self._tracked], xquat[:, self._tracked], linear[:, 1:], angular[:, 1:]), axis=-1
        )
        packed = torch.from_numpy(np.concatenate((state, bodies.reshape(count, -1)), axis=-1))
        packed = packed.to(dtype=torch.float32).to(self.device)
        if env_ids is not None:
            self._packed[env_ids] = packed
            return
        self._packed = packed
        width = state.shape[-1]
        self._state = packed[:, :width]
        body = packed[:, width:].reshape(self.num_envs, len(self._tracked), 13)
        self._bodies = {
            "body_pos_w": body[..., 0:3],
            "body_quat_w": body[..., 3:7],
            "body_lin_vel_w": body[..., 7:10],
            "body_ang_vel_w": body[..., 10:13],
        }

    def read_state(self) -> Tensor:
        return self._state.clone()

    def read_bodies(self) -> dict[str, Tensor]:
        return {key: value.clone() for key, value in self._bodies.items()}

    def write_state(
        self, env_ids: Tensor, root: Tensor, joint_pos: Tensor, joint_vel: Tensor, *, reset: bool = False
    ) -> None:
        """Write root state [xyz, wxyz, world lin vel, world ang vel] and joints, no stepping.

        reset=True also clears the rest of MjData first, as an episode reset does.
        """
        model = self.sim.model
        count = len(env_ids)
        angular_b = quat_inverse_apply(root[:, 3:7], root[:, 10:13])
        qpos = np.zeros((count, model.nq))
        qvel = np.zeros((count, model.nv))
        root64 = root.cpu().double().numpy()
        qpos[:, 0:7] = root64[:, 0:7]
        qpos[:, self._qpos_adr] = joint_pos.cpu().double().numpy()
        qvel[:, 0:3] = root64[:, 7:10]
        qvel[:, 3:6] = angular_b.cpu().double().numpy()
        qvel[:, self._dof_adr] = joint_vel.cpu().double().numpy()
        self.sim.reset(env_ids.cpu().numpy(), qpos, qvel, reset_data=reset)
        self._refresh(env_ids)

    # -- task (mirrors env.py) -------------------------------------------------------
    def _observations(
        self, state: Tensor, reference: dict | None = None, env_ids: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Observations of all worlds, or of env_ids only (state is always the full batch)."""
        rows = slice(None) if env_ids is None else env_ids
        state = state[rows]
        reference_quat = anchor_orientation = None
        if reference is None and (
            self.foundation_config.relative_orientation or self.foundation_config.motion_anchor_ori_b
        ):
            reference = self.library.get_frame(self.motion_id[rows], self.frame_id[rows])
        if self.foundation_config.relative_orientation:
            reference_quat = reference["body_quat_w"][..., 0, :]
        if self.foundation_config.motion_anchor_ori_b:
            anchor_orientation = motion_anchor_ori_b(
                self._bodies["body_quat_w"][rows, MOTION_ANCHOR_INDEX],
                reference["body_quat_w"][..., MOTION_ANCHOR_INDEX, :],
            )
        clean = observe(
            state,
            self.previous_action[rows],
            self.default_joint_pos[rows],
            self.context[rows],
            reference_quat,
            anchor_orientation,
        )
        noisy = (
            add_sensor_noise(clean, self.generator, self.layout.num_joints)
            if self.foundation_config.sensor_noise
            else clean.clone()
        )
        return clean, noisy

    def policy_input(self) -> dict:
        return {
            "history": self.history.data.clone(),
            "future_reference": self.library.get_future(
                self.motion_id, self.frame_id, self.foundation_config.future_length
            ),
        }

    def replay_frame(self, motion_id: int, frame_id: int) -> dict[str, Tensor]:
        """Kinematic preview only: write a reference pose, without physics stepping."""
        motions = torch.full_like(self.motion_id, motion_id)
        frames = torch.full_like(self.frame_id, frame_id)
        reference = self.library.get_frame(motions, frames)
        root = self.library.root_state(motions, frames)
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.write_state(env_ids, root, reference["joint_pos"], reference["joint_vel"], reset=False)
        return self.read_bodies()

    def reset(self, *, seed=None, env_ids=None, options=None, policy_inputs: bool = True):
        """Optional options={'motion_id': tensor, 'frame_id': tensor} fixes starts.

        step() passes policy_inputs=False: it rebuilds obs_buf right after the reset.
        """
        if seed is not None:
            self.seed(seed)
            self.generator.manual_seed(seed)
            self.sampler.generator.manual_seed(seed)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        options = options or {}
        if "motion_id" in options:
            motion = torch.as_tensor(options["motion_id"], dtype=torch.long, device=self.device).expand(len(env_ids))
            frame = torch.as_tensor(options.get("frame_id", 0), dtype=torch.long, device=self.device).expand(
                len(env_ids)
            )
            self.library.get_frame(motion, frame)  # validate before changing simulation
            if (frame >= self.library.lengths[motion] - 1).any():
                raise ValueError("Reset needs a reference frame with a successor")
        else:
            motion, frame = self.sampler.sample(len(env_ids))
        self._reset_idx(env_ids)
        self.motion_id[env_ids], self.frame_id[env_ids] = motion, frame
        self.episode_start_frame[env_ids] = frame
        self.episode_reward_sum[env_ids] = 0
        self.episode_discounted_return[env_ids] = 0
        self.episode_id[env_ids] += 1
        self.previous_action[env_ids] = 0
        reference = self.library.get_frame(motion, frame)
        root = self.library.root_state(motion, frame)
        root, joint_pos, joint_vel = reference_reset_state(
            root,
            reference["joint_pos"],
            reference["joint_vel"],
            self.joint_pos_limits[env_ids],
            perturb=self.foundation_config.reset_noise,
            generator=self.generator,
        )
        self._apply_reset_state(env_ids, root, joint_pos, joint_vel)
        clean, noisy = self._observations(self.read_state(), env_ids=env_ids)
        self.clean_observation[env_ids], self.current_observation[env_ids] = clean, noisy
        self.history.reset(env_ids, noisy)
        self.clean_history.reset(env_ids, clean)
        if policy_inputs:
            self.obs_buf = self.policy_input()
        return self.obs_buf, self.extras

    def _reset_idx(self, env_ids: Tensor) -> None:
        """ManagerBasedRlEnv._reset_idx for this scene: reset event, episode counter.

        The simulator reset itself (mjwarp reset_data) happens in _apply_reset_state,
        which writes the new state into freshly reset MjData.
        """
        self._sample_encoder_bias(env_ids)
        self.episode_length_buf[env_ids] = 0

    def _apply_reset_state(self, env_ids, root, joint_pos, joint_vel):
        """Common simulator reset writes/context refresh for both task interfaces."""
        self.write_state(env_ids, root.clone(), joint_pos, joint_vel, reset=True)
        ids = env_ids.cpu()
        self.context[env_ids, 0] = self._foot_friction[ids].to(self.device)
        self.context[env_ids, 1 : 1 + self.layout.num_joints] = self.encoder_bias[env_ids]
        self.context[env_ids, 1 + self.layout.num_joints :] = self._com_offset[ids].to(self.device)

    def _step_physics(self, action):
        # JointPositionAction: processed = scale * action + default offset; the
        # actuator target subtracts the (simulated) encoder calibration error.
        target = action * self.action_scale + self.action_offset - self.encoder_bias
        ctrl = np.empty((self.num_envs, self.sim.model.nu))
        ctrl[:, self._actuator_of_joint] = target.cpu().double().numpy()
        self.sim.step(ctrl, self.cfg.decimation)
        self._sim_step_counter += self.cfg.decimation
        # Checked on the host arrays the state is built from, before the upload.
        if not (np.isfinite(self.sim.qpos).all() and np.isfinite(self.sim.qvel).all()):
            raise FloatingPointError("Nonfinite simulator state")
        self._refresh()
        return self.read_state()

    @torch.no_grad()
    def step(self, action: Tensor):
        if action.shape != (self.num_envs, self.layout.num_joints) or not torch.isfinite(action).all():
            raise ValueError("Expected finite normalized actions matching robot joint count")
        action = action.to(self.device).clone()
        if self.foundation_config.action_clip is not None:
            action.clamp_(-self.foundation_config.action_clip, self.foundation_config.action_clip)
        transition = {
            "state": self.read_state().clone(),
            "action": action.clone(),
            "previous_action": self.previous_action.clone(),
            "observation": self.current_observation.clone(),
            "clean_observation": self.clean_observation.clone(),
            "context": self.context.clone(),
            "motion_id": self.motion_id.clone(),
            "frame_id": self.frame_id.clone(),
            "episode_id": self.episode_id.clone(),
            "episode_step": self.episode_length_buf.clone(),
        }
        next_state = self._step_physics(action)
        next_frame = (self.frame_id + 1).minimum(self.library.lengths[self.motion_id] - 1)
        reference = self.library.get_frame(self.motion_id, next_frame)
        reward, metrics = tracking_reward(
            next_state,
            self.read_bodies(),
            reference,
            action,
            self.previous_action,
            self.soft_joint_pos_limits,
        )
        failure = failure_terms(next_state, reference)
        terminated = failure["height_failure"] | failure["tilt_failure"]
        if not self.foundation_config.terminate_on_failure:
            terminated = torch.zeros_like(terminated)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        max_episode_steps = math.ceil(self.foundation_config.episode_length_s / self.step_dt)
        time_out = self.episode_length_buf >= max_episode_steps
        motion_end = next_frame == self.library.lengths[self.motion_id] - 1
        done = terminated | time_out | motion_end
        self.previous_action.copy_(action)
        clean, noisy = self._observations(next_state, reference)
        transition.update(
            {
                "next_state": next_state.clone(),
                "next_observation": noisy.clone(),
                "next_clean_observation": clean.clone(),
                "reward": reward.clone(),
                "terminated": terminated.clone(),
                "time_out": time_out.clone(),
                "motion_end": motion_end.clone(),
            }
        )
        self.clean_observation.copy_(clean)
        self.current_observation.copy_(noisy)
        self.history.append(noisy)
        self.clean_history.append(clean)
        self.episode_reward_sum += reward
        self.episode_discounted_return += self.sampler.gamma ** transition["episode_step"] * reward
        reset_ids = done.nonzero(as_tuple=False).flatten()
        episode_stats = {
            "steps": self.episode_length_buf[reset_ids].clone(),
            "return": self.episode_reward_sum[reset_ids].clone(),
            "terminated": terminated[reset_ids].clone(),
            "time_out": time_out[reset_ids].clone(),
            "motion_end": motion_end[reset_ids].clone(),
        }
        if self.foundation_config.sampling == "return":
            self.sampler.update_episodes(
                self.motion_id[reset_ids],
                self.episode_start_frame[reset_ids],
                self.episode_discounted_return[reset_ids],
                self.episode_length_buf[reset_ids],
                max_episode_steps,
            )
        self.frame_id.copy_(next_frame)
        self.reset_buf = done.clone()
        self.reset_terminated = terminated.clone()
        self.reset_time_outs = (time_out | motion_end).clone()
        if reset_ids.numel():
            self.reset(env_ids=reset_ids, policy_inputs=False)
        self.reward_buf = reward
        self.obs_buf = self.policy_input()
        self.extras = {
            "transition": transition,
            "metrics": {k: v.clone() for k, v in (metrics | failure).items()},
            "episodes": episode_stats,
        }
        return self.obs_buf, reward, terminated, time_out | motion_end, self.extras

    def close(self) -> None:
        self.sim.close()


def _uniform(bounds: tuple[float, float], shape: tuple[int, ...]) -> Tensor:
    """mjlab sample_uniform on the global CPU generator: rand * (high - low) + low."""
    low, high = bounds
    return torch.rand(shape) * (high - low) + low
