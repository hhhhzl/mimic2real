"""The rigid body's pose from its single markers and the pelvis IMU, for frames in which Motive
sends none.

Motive stops tracking a rigid body when its markers do not fit the shape it was made with: one hidden
and another pulled aside by a reflection beside it are enough, even with four good markers in view.
The robot knows its tilt from the IMU, so only the position and the heading are left to find, and
three markers that fit each other give both.

``MarkerModel``: where the markers sit in the rigid body's own axes, measured from a run or a
recording in which Motive tracked it (``model_from_frames``, ``tools/mocap_marker_model.py``).

``MarkerSolver.solve``: one frame. Every marker of the model is looked for near where the last
poses say it should be, among all points of the frame, labeled or not; a point that does not fit the
others is dropped. After a longer loss the points are searched for the model again.

``MarkerFallback``: the solver behind Motive, as ``MocapOdometry`` uses it. While Motive tracks, it
keeps the newest poses and now and then solves the frame too: only when the two agree may it
stand in for Motive, so a model of another rigid body, or of one made again, is never used.

numpy only.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mimic2real.mocap.rotations import conjugate, multiply, normalize


def _matrix(q):
    w, x, y, z = (float(c) for c in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _about_vertical(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class MarkerModel:
    points: np.ndarray  # [n, 3] m, in the rigid body's frame
    report: dict = field(default_factory=dict)  # how it was measured

    def save(self, path):
        content = {"markers_in_rigid_body_m": np.round(self.points, 5).tolist(), "measured": self.report}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(content, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        content = json.loads(Path(path).read_text())
        points = np.array(content["markers_in_rigid_body_m"], np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError(f"{path}: needs at least three markers as [x, y, z]")
        return cls(points, content.get("measured", {}))


@dataclass(frozen=True)
class Solution:
    position: np.ndarray  # [3] m, the mean of the model's markers in Motive's frame
    quaternion: np.ndarray  # wxyz, the pelvis's axes in Motive's frame
    used: np.ndarray  # indices of the model's markers it rests on
    error: float  # m, rms distance of those from where the pose puts them


class MarkerSolver:
    NEAR = 0.03  # m from where a marker is expected
    FITS = 0.008  # m from where the pose puts it, after the fit
    RECENT = 0.2  # s: after a longer loss the model is searched for again
    SPREAD = 0.06  # m: the used markers' horizontal spread (root of the summed squares) that gives a heading
    TURN = math.radians(6.0)  # the heading may differ this much from the IMU-carried one between frames
    SEARCH_EVERY = 0.1  # s

    def __init__(self, points, fewest=3):
        """``points`` [n, 3]: the markers along the pelvis's axes, from their mean. ``fewest``: a pose
        rests on at least this many of them."""
        self.points, self.fewest = np.asarray(points, np.float64), fewest
        self.heading = None  # rad from the IMU's heading to Motive's frame
        self.position = self.velocity = self.time = None
        self.searched = -math.inf
        self.counts = {"frames": 0, "solved": 0, "searches": 0, "ambiguous": 0}

    # one frame -------------------------------------------------------------

    def solve(self, captured, points, imu_quaternion) -> Solution | None:
        """``points`` [m, 3]: all markers of the frame captured at ``captured`` (s);
        ``imu_quaternion``: the pelvis's orientation by the IMU then, wxyz, its own heading."""
        self.counts["frames"] += 1
        points = np.asarray(points, np.float64).reshape(-1, 3)
        tilted = self.points @ _matrix(imu_quaternion).T  # the IMU's tilt and heading
        fit = None
        if self.time is not None and 0.0 <= captured - self.time <= self.RECENT:
            expected = self.position + self.velocity * (captured - self.time)
            fit = self._track(points, tilted, expected, self.heading)
        if fit is None and len(points) and captured - self.searched >= self.SEARCH_EVERY:
            self.searched = captured
            fit = self._search(points, tilted)
        if fit is None:
            return None
        position, heading, used, error = fit
        gap = None if self.time is None else captured - self.time
        if gap is None or not 0.0 < gap <= self.RECENT:
            self.velocity = np.zeros(3)
        else:
            blend = min(1.0, gap / 0.03)
            self.velocity = self.velocity + blend * ((position - self.position) / gap - self.velocity)
        self.position, self.heading, self.time = position, heading, captured
        self.counts["solved"] += 1
        turn = np.array([math.cos(0.5 * heading), 0.0, 0.0, math.sin(0.5 * heading)])
        return Solution(position, multiply(turn, imu_quaternion), used, error)

    def _match(self, points, expected, near):
        """Pairs (model marker, point), each used once, the nearest first."""
        distance = np.linalg.norm(expected[:, None] - points[None], axis=-1)
        pairs = []
        for flat in np.argsort(distance, axis=None):
            i, j = divmod(int(flat), len(points))
            if distance[i, j] > near:
                break
            if all(i != a and j != b for a, b in pairs):
                pairs.append((i, j))
        return pairs

    def _fit(self, points, tilted, pairs, heading, fewest, turn_limit):
        """(position, heading, used, rms) over ``pairs``, dropping the worst until all fit."""
        pairs = list(pairs)
        while len(pairs) >= fewest:
            i, j = (np.array(v) for v in zip(*pairs, strict=True))
            model, seen = tilted[i], points[j]
            a, b = model - model.mean(0), seen - seen.mean(0)
            angle = heading
            if math.sqrt((a[:, :2] ** 2).sum()) >= self.SPREAD:
                measured = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(),
                                      (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]).sum())
                off = math.remainder(measured - heading, math.tau)
                angle = heading + min(max(off, -turn_limit), turn_limit)
            turn = _about_vertical(angle)
            position = seen.mean(0) - turn @ model.mean(0)
            off = np.linalg.norm(position + model @ turn.T - seen, axis=1)
            if off.max() <= self.FITS:
                return position, angle, np.sort(i), float(np.sqrt((off ** 2).mean()))
            pairs.pop(int(off.argmax()))
        return None

    def _track(self, points, tilted, expected, heading):
        if not len(points):
            return None
        near = points[np.linalg.norm(points - expected, axis=1) < 0.6]
        if not len(near):
            return None
        pairs = self._match(near, expected + tilted @ _about_vertical(heading).T, self.NEAR)
        return self._fit(near, tilted, pairs, heading, self.fewest, self.TURN)

    def _search(self, points, tilted):
        """The model among all points: every pairing of one marker with one point is tried, with
        the heading known from before or, the first time, with every heading."""
        self.counts["searches"] += 1
        headings = [self.heading] if self.heading is not None else np.radians(np.arange(0.0, 360.0, 4.0))
        slack = 0.012 if self.heading is not None else 0.02
        fewest = max(self.fewest, math.ceil(0.6 * len(tilted)))
        found = []
        for heading in headings:
            turned = tilted @ _about_vertical(heading).T
            starts = (points[None] - turned[:, None]).reshape(-1, 3)  # the model's mean, by each pairing
            distance = np.linalg.norm((starts[:, None] + turned[None])[:, :, None] - points[None, None], axis=-1)
            fits = (distance.min(-1) <= slack).sum(1)
            for k in np.argsort(-fits)[:3]:
                if fits[k] < fewest:
                    break
                pairs = self._match(points, starts[k] + turned, slack)
                limit = self.TURN if self.heading is not None else math.radians(10.0)
                fit = self._fit(points, tilted, pairs, float(heading), fewest, limit)
                if fit is not None:
                    found.append(fit)
        if not found:
            return None
        best = min(found, key=lambda fit: (-len(fit[2]), fit[3]))
        for other in found:
            apart = abs(math.remainder(other[1] - best[1], math.tau)) > math.radians(15) or (
                np.linalg.norm(other[0] - best[0]) > 0.03)
            if apart and len(other[2]) >= len(best[2]) and other[3] < 2.0 * best[3] + 0.0005:
                self.counts["ambiguous"] += 1
                return None
        return best



class MarkerFallback:
    CHECK_EVERY = 0.5  # s between the comparisons with Motive
    CHECKS, AGREEING = 6, 4  # it may stand in while this many of the last checks agreed
    AGREES = (0.015, math.radians(8.0))  # m, rad between the two poses
    REACH = (0.1, 2.0)  # m, m/s: how far from the last pose the body may be found again

    def __init__(self, model: MarkerModel, mount_rotation):
        """``mount_rotation``: the pelvis's axes in the rigid body's (wxyz), as ``MocapSettings`` has it."""
        self.model = model
        self.mount_rotation = normalize(mount_rotation)
        self.centre = model.points.mean(0)
        self.solver = MarkerSolver((model.points - self.centre) @ _matrix(self.mount_rotation))
        self.poses: deque = deque(maxlen=7)  # (capture time, position, quaternion, heading): Motive's newest
        self.checks: deque = deque(maxlen=self.CHECKS)
        self.checked = -math.inf
        self.counts = {"checks": 0, "agreed": 0, "asked": 0, "not_ready": 0, "solved": 0}
        self.largest_difference = [0.0, 0.0]  # m, deg, over the checks
        self.used: dict[int, int] = {}  # markers a pose rested on -> frames it stood in for Motive

    @property
    def ready(self):
        return sum(self.checks) >= self.AGREEING

    def follow(self, captured, position, quaternion, heading, points, imu):
        """A pose Motive tracked: ``heading`` is the turn (rad) from the heading of ``imu``, the pelvis's
        orientation by the IMU at that time, to Motive's."""
        self.poses.append((captured, position, quaternion, heading))
        if captured - self.checked < self.CHECK_EVERY or not len(points):
            return
        self.checked = captured
        self._start_from_motive()
        found = self._solve(captured, points, imu)
        self.counts["checks"] += 1
        if found is None:
            self.checks.append(False)
            return
        apart = float(np.linalg.norm(found[0] - position))
        turned = abs(math.remainder(self.solver.heading - heading, math.tau))
        self.largest_difference = [max(self.largest_difference[0], apart),
                                   max(self.largest_difference[1], math.degrees(turned))]
        self.checks.append(apart <= self.AGREES[0] and turned <= self.AGREES[1])
        self.counts["agreed"] += self.checks[-1]

    def solve(self, captured, points, imu):
        """(position, quaternion) of the rigid body in a frame Motive did not track it in, or None."""
        self.counts["asked"] += 1
        if not self.ready:
            self.counts["not_ready"] += 1
            return None
        if self.poses:
            self._start_from_motive()
            self.poses.clear()
        found = self._solve(captured, points, imu)
        if found is not None:
            self.counts["solved"] += 1
            self.used[self.solved_with] = self.used.get(self.solved_with, 0) + 1
        return found

    def _start_from_motive(self):
        """Set the solver to Motive's newest poses, which it has not seen."""
        first, last = self.poses[0], self.poses[-1]
        span = last[0] - first[0]
        solver = self.solver
        solver.time, solver.heading = last[0], last[3]
        solver.position = last[1] + _matrix(last[2]) @ self.centre
        solver.velocity = (last[1] - first[1]) / span if 0.02 < span < 0.2 else np.zeros(3)
        solver.searched = -math.inf
        self.last = (last[0], solver.position)

    def _solve(self, captured, points, imu):
        solution = self.solver.solve(captured, points, imu)
        if solution is None:
            return None
        near, speed = self.REACH
        if np.linalg.norm(solution.position - self.last[1]) > near + speed * max(0.0, captured - self.last[0]):
            self.solver.time = None  # found somewhere the robot cannot have gone: search again
            return None
        self.last = (captured, solution.position)
        self.solved_with = len(solution.used)
        quaternion = multiply(solution.quaternion, conjugate(self.mount_rotation))
        return solution.position - _matrix(quaternion) @ self.centre, quaternion

    def describe(self):
        out = {**self.counts, "markers": len(self.model.points), "ready": self.ready,
               "largest_difference_from_motive": {"mm": round(self.largest_difference[0] * 1e3, 1),
                                                  "heading_deg": round(self.largest_difference[1], 1)},
               "markers_used": {str(k): v for k, v in sorted(self.used.items())}}
        return out


# -- measuring the model ----------------------------------------------------------------------


STEADY, AROUND, SHARE = 0.006, 0.02, 0.85  # m, m: a marker's places within 2 cm lie to 85 % within 6 mm of their median


def _rigid(model, seen):
    """(rotation, position, largest distance) with ``seen = rotation @ model + position``, least squares."""
    a, b = model - model.mean(0), seen - seen.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    rotation = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0]) @ vt
    position = seen.mean(0) - rotation @ model.mean(0)
    return rotation, position, float(np.linalg.norm(model @ rotation.T + position - seen, axis=1).max())


def _densest(places):
    """(centre, share within ``STEADY`` of it among those within ``AROUND``, how many) of the densest spot."""
    few = places[:: max(1, len(places) // 400)]
    counts = (np.linalg.norm(few[:, None] - few[None], axis=-1) < STEADY).sum(1)
    centre = few[int(counts.argmax())]
    for _ in range(3):
        centre = np.median(places[np.linalg.norm(places - centre, axis=1) < STEADY], 0)
    distance = np.linalg.norm(places - centre, axis=1)
    inside = int((distance < STEADY).sum())
    return centre, inside / int((distance < AROUND).sum()), inside


def model_from_frames(frames, body_id, *, every=5, radius=0.2, seen_in=0.5):
    """The model from ``natnet.Frame``s in which Motive tracked the rigid body and labeled its markers.

    Motive's labels alone are not enough: beside a reflection a label jumps between the two, and the
    rigid body itself may have been made with the reflection in it. So the labels that stay in place
    set the frame of the body, and then every point near it is looked at: a marker is a spot where the
    points gather tightly in at least ``seen_in`` of the frames. A reflection wanders and drops out."""
    placed, labeled = [], {}
    for frame in frames:
        body = next((b for b in frame.bodies if b.id == body_id and b.tracked), None)
        own = frame.labels >> 16 == body_id
        if body is None or own.sum() < 4 or frame.number % every:
            continue
        inside = (frame.points - body.position) @ _matrix(normalize(body.quaternion))
        placed.append((inside, frame.labels))
        for label, place in zip(frame.labels[own].tolist(), inside[own], strict=True):
            labeled.setdefault(label, []).append(place)
    if len(placed) < 100:
        raise ValueError(f"rigid body {body_id} was tracked with labeled markers in only {len(placed) * every} frames: "
                         "is 'Labeled Markers' on in Motive's streaming settings?")
    base = {}
    for label, places in sorted(labeled.items()):
        centre, share, _ = _densest(np.array(places))
        if share >= SHARE and len(places) > 0.5 * len(placed):
            base[label] = centre
    if len(base) < 4:
        raise ValueError(f"only {len(base)} of the rigid body's {len(labeled)} markers keep their place in it")
    near, frames_used = [], 0
    for inside, labels in placed:
        rows = [k for k, label in enumerate(labels.tolist()) if label in base]
        if len(rows) < 4:
            continue
        rotation, position, off = _rigid(np.array([base[int(labels[k])] for k in rows]), inside[rows])
        if off > STEADY:
            continue
        again = (inside - position) @ rotation
        near.append(again[np.linalg.norm(again, axis=1) < radius])
        frames_used += 1
    left, points, spots = np.concatenate(near), [], []
    while len(left) >= 0.1 * frames_used:
        centre, share, count = _densest(left)
        distance = np.linalg.norm(left - centre, axis=1)
        spot = {"at_mm": np.round(centre * 1e3, 1).tolist(), "seen": round(count / frames_used, 2),
                "steady": round(share, 2), "marker": share >= SHARE and count >= seen_in * frames_used}
        spots.append(spot)
        if spot["marker"]:
            points.append(centre)
        left = left[distance > AROUND]
    if len(points) < 4:
        raise ValueError(f"only {len(points)} markers keep their place near the rigid body: {spots}")
    return MarkerModel(np.array(points), {"body_id": body_id, "frames": frames_used, "spots": spots})
