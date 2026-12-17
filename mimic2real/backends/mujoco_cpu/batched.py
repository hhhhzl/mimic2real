"""Many independent worlds of one MuJoCo model, stepped on CPU threads.

Every world has its own MjData. A few model fields differ per world (randomized
friction, a body's centre of mass, and the constants mj_setConst derives from it),
so each thread owns a copy of the model and writes those fields before it steps
one of its worlds. mj_step releases the GIL; the Python work per world is a handful
of array copies. Worlds are handed out in chunks several times smaller than a
thread's share, so threads on efficiency cores take fewer of them.

After a step or a reset the class runs forward kinematics and the velocity pass,
then copies qpos, qvel, xpos, xquat, cvel and the root subtree COM of every world
into batch arrays, so callers read whole batches without touching MjData.
MuJoCo's automatic reset on a diverged acceleration is disabled: a diverged world
keeps its non-finite state and the caller detects it, as with MuJoCo Warp.
"""

import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

# Constants mj_setConst recomputes when a body's inertial frame moves, and which
# the constraint solver reads (impedance regularization of contacts and limits).
SET_CONST_FIELDS = ("body_invweight0", "dof_invweight0", "tendon_invweight0")


@dataclass(frozen=True)
class WorldField:
    """Per-world values of one model field: model.<name>[index] = values[world]."""

    name: str
    index: tuple
    values: np.ndarray


class BatchedMujoco:
    def __init__(self, model_path: Path, num_worlds: int, threads: int, root_body: int):
        if num_worlds < 1 or threads < 1:
            raise ValueError("Need at least one world and one thread")
        self.threads = min(threads, num_worlds)
        self.model_path = Path(model_path)
        self.models = [self._load(model_path) for _ in range(self.threads)]
        model = self.model = self.models[0]
        self.num_worlds, self.root_body = num_worlds, root_body
        self.datas = [mujoco.MjData(model) for _ in range(num_worlds)]
        # Several chunks per thread, taken in order by whichever thread is free.
        self.chunks = np.array_split(np.arange(num_worlds), min(num_worlds, 4 * self.threads))
        self._local = threading.local()
        self._slots = itertools.count()
        self.fields: list[WorldField] = []
        self.ctrl = np.zeros((num_worlds, model.nu))
        self.qpos = np.zeros((num_worlds, model.nq))
        self.qvel = np.zeros((num_worlds, model.nv))
        self.xpos = np.zeros((num_worlds, model.nbody, 3))
        self.xquat = np.zeros((num_worlds, model.nbody, 4))
        self.cvel = np.zeros((num_worlds, model.nbody, 6))
        self.subtree_com = np.zeros((num_worlds, 3))
        self.pool = ThreadPoolExecutor(self.threads, thread_name_prefix="mujoco")
        # Attribute access on MjModel/MjData builds a new array object every time and
        # costs GIL time per world; the arrays never move, so keep the views.
        self._model_views = [[] for _ in self.models]
        self._data_views = [
            (d.ctrl, d.qpos, d.qvel, d.xpos, d.xquat, d.cvel, d.subtree_com[root_body]) for d in self.datas
        ]
        for world, data in enumerate(self.datas):
            self._sense(model, data)
            self._read(world)

    @staticmethod
    def _load(path: Path) -> mujoco.MjModel:
        model = mujoco.MjModel.from_binary_path(str(path))
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        return model

    # -- per-world model fields ------------------------------------------------
    def set_world_fields(self, fields: list[WorldField], recompute_constants: bool = False) -> None:
        """Install per-world model values; optionally derive mj_setConst fields per world."""
        for field in fields:
            if len(field.values) != self.num_worlds:
                raise ValueError(f"{field.name}: expected one value per world")
        fields = list(fields)
        if recompute_constants:
            fields += self._derived_constants(fields)
        self.fields = fields
        self._model_views = [[getattr(model, field.name) for field in fields] for model in self.models]
        for slot in range(self.threads):
            self._apply_fields(slot, 0)

    def _derived_constants(self, fields: list[WorldField]) -> list[WorldField]:
        scratch = self._load(self.model_path)
        data = mujoco.MjData(scratch)
        names = [n for n in SET_CONST_FIELDS if getattr(scratch, n).size]
        derived = {n: np.empty((self.num_worlds, *getattr(scratch, n).shape)) for n in names}
        for world in range(self.num_worlds):
            for field in fields:
                getattr(scratch, field.name)[field.index] = field.values[world]
            mujoco.mj_setConst(scratch, data)
            for n in names:
                derived[n][world] = getattr(scratch, n)
        return [WorldField(n, (slice(None),), derived[n]) for n in names]

    def _apply_fields(self, slot: int, world: int) -> None:
        for view, field in zip(self._model_views[slot], self.fields, strict=True):
            view[field.index] = field.values[world]

    def _slot(self) -> int:
        """Index of the calling pool thread's model copy, assigned on its first task."""
        slot = getattr(self._local, "slot", None)
        if slot is None:
            slot = self._local.slot = next(self._slots)
            if slot >= self.threads:
                raise RuntimeError("More simulation threads than model copies")
        return slot

    # -- stepping ----------------------------------------------------------------
    def step(self, ctrl: np.ndarray, nstep: int) -> None:
        """Hold ctrl (num_worlds, nu) for nstep physics steps in every world."""
        self.ctrl[:] = ctrl
        list(self.pool.map(self._step_chunk, self.chunks, itertools.repeat(nstep)))

    def _step_chunk(self, worlds: np.ndarray, nstep: int) -> None:
        slot = self._slot()
        model = self.models[slot]
        for world in worlds.tolist():
            data = self.datas[world]
            self._apply_fields(slot, world)
            self._data_views[world][0][:] = self.ctrl[world]
            mujoco.mj_step(model, data, nstep)
            self._sense(model, data)
            self._read(world)

    def reset(self, worlds: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, reset_data: bool = True) -> None:
        """Write qpos/qvel rows into these worlds and refresh their kinematics.

        With reset_data (an episode reset) the rest of MjData, including the solver
        warm start, is cleared first, like mjwarp.reset_data.
        """
        worlds = np.asarray(worlds)
        rows = np.array_split(np.arange(len(worlds)), min(len(worlds), self.threads)) if len(worlds) else []
        list(self.pool.map(lambda part: self._reset_rows(worlds, part, qpos, qvel, reset_data), rows))

    def _reset_rows(self, worlds, rows, qpos, qvel, reset_data) -> None:
        slot = self._slot()
        model = self.models[slot]
        for row in rows.tolist():
            world = int(worlds[row])
            data = self.datas[world]
            self._apply_fields(slot, world)
            if reset_data:
                mujoco.mj_resetData(model, data)
            views = self._data_views[world]
            views[1][:] = qpos[row]
            views[2][:] = qvel[row]
            self._sense(model, data)
            self._read(world)

    def forward(self) -> None:
        """Recompute derived quantities of all worlds after external qpos/qvel writes."""
        list(self.pool.map(self._forward_chunk, self.chunks))

    def _forward_chunk(self, worlds: np.ndarray) -> None:
        slot = self._slot()
        model = self.models[slot]
        for world in worlds.tolist():
            self._apply_fields(slot, world)
            self._sense(model, self.datas[world])
            self._read(world)

    @staticmethod
    def _sense(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        # Poses, the COM frame and cvel: everything the batch arrays expose.
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)

    def _read(self, world: int) -> None:
        _, qpos, qvel, xpos, xquat, cvel, subtree_com = self._data_views[world]
        self.qpos[world] = qpos
        self.qvel[world] = qvel
        self.xpos[world] = xpos
        self.xquat[world] = xquat
        self.cvel[world] = cvel
        self.subtree_com[world] = subtree_com

    # -- derived velocities --------------------------------------------------------
    def body_velocity_w(self, bodies: np.ndarray, worlds=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """World-frame (linear, angular) velocity of each body's frame origin.

        cvel is a spatial velocity about the root subtree COM; shifting it to the
        body origin gives the linear part. Same definition as mjlab's body_link_vel_w.
        """
        cvel = self.cvel[worlds][:, bodies]
        angular = cvel[..., :3]
        offset = self.subtree_com[worlds][:, None, :] - self.xpos[worlds][:, bodies]
        linear = cvel[..., 3:] - np.cross(angular, offset)
        return linear, angular

    def contacts(self) -> np.ndarray:
        return np.array([data.ncon for data in self.datas])

    def close(self) -> None:
        self.pool.shutdown(wait=True)
