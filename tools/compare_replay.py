"""Replay a robot run beside its reference and a simulated run, in one MuJoCo scene.

Up to three kinds of robot share one floor, each in its own colour:

  real        a run's tick record (``outputs/robot_logs/<run>``): the joint angles the encoders
              read; the pelvis position and heading from motion capture and its tilt from the IMU
  reference   the motion file the run played
  simulation  a run of ``tools/sim_check.py run --trace``, any number of them

Each robot is put on the reference's pose at the moment its policy took over, the way the policy
itself places the reference, so what separates them afterwards is tracking error. A frame shows
all of them at the same reference frame. A run that switched motions (``--motion-library``, the files
in the order the run had them) shows its reference put together from the record, and a simulation of
the same requests at the same time since the start. The real robot's feet are put on the floor at that
moment (the mount height of the rigid body may have been off), and the rigid body's turn on the
pelvis is measured from the record itself (``mimic2real.mocap.mount``). A record without motion
capture is shown standing in place: joints and tilt only.

  # a video: .mp4 (needs imageio and imageio-ffmpeg) or .gif; headless machines: MUJOCO_GL=egl
  python tools/compare_replay.py --record outputs/robot_logs/<run> --motion <file.npz> \\
      --sim nominal=trace.npz --video out.mp4
  # a window: space pauses, left / right step, R restarts, "," and "." change the speed
  python tools/compare_replay.py --record outputs/robot_logs/<run> --motion <file.npz> --view

On macOS a window needs ``mjpython`` in place of ``python``. Without ``--video`` or ``--view``
it only prints how far each robot's pelvis ended and strayed from the reference's.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mimic2real.deploy.motion_switch import library_files, reference_poses
from mimic2real.deploy.tick_recorder import load_record
from mimic2real.mocap.mount import PelvisAboveFeet, correction_from_record

G1_MODEL = ROOT / "third_party/RoboJuDo-Plus/assets/robots/g1/g1_29dof_rev_1_0.xml"
MODE_RL = 3
ODOM_TRACKED = 6
COLOURS = {  # rgba
    "real": (0.95, 0.45, 0.10, 1.0),
    "reference": (0.30, 0.75, 0.35, 0.45),
    "simulation": ((0.20, 0.45, 0.95, 1.0), (0.60, 0.30, 0.85, 1.0), (0.10, 0.70, 0.75, 1.0)),
}


# -- rotations, wxyz -----------------------------------------------------------------------
def multiply(a, b):
    aw, ax, ay, az = np.moveaxis(np.asarray(a, np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, np.float64), -1, 0)
    return np.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), -1)


def yaw_of(q):
    w, x, y, z = np.moveaxis(np.asarray(q, np.float64), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def about_z(angle):
    angle = np.asarray(angle, np.float64)
    zero = np.zeros_like(angle)
    return np.stack((np.cos(angle / 2), zero, zero, np.sin(angle / 2)), -1)


def turn_xy(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(xy, np.float64) @ np.array([[c, s], [-s, c]])


# -- the three sources ---------------------------------------------------------------------
class Track:
    """One robot over the shown steps: its pelvis pose, joints (by name) and a note per step."""

    def __init__(self, kind, label, colour, pos, quat, joint_pos, joint_names, notes=None):
        self.kind, self.label, self.colour = kind, label, colour
        self.pos, self.quat, self.joint_pos = np.asarray(pos), np.asarray(quat), np.asarray(joint_pos)
        self.joint_names = [str(name) for name in joint_names]
        self.notes = notes if notes is not None else [""] * len(self.pos)

    def placed(self, anchor_pos, anchor_quat, at=0):
        """Turned and shifted so that step ``at`` has the anchor's heading and floor position."""
        turn = yaw_of(anchor_quat) - yaw_of(self.quat[at])
        pos = self.pos.copy()
        pos[:, :2] = turn_xy(self.pos[:, :2] - self.pos[at, :2], turn) + np.asarray(anchor_pos)[:2]
        self.pos, self.quat = pos, multiply(about_z(turn), self.quat)
        return self

    def take(self, steps):
        steps = np.clip(np.asarray(steps), 0, len(self.pos) - 1)
        return Track(self.kind, self.label, self.colour, self.pos[steps], self.quat[steps], self.joint_pos[steps],
                     self.joint_names, [self.notes[k] for k in steps])


class Reference:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as source:
            files = set(source.files)
            self.joint_names = [str(name) for name in source["joint_names"].tolist()]
            self.joint_pos = np.asarray(source["joint_pos"], np.float64)
            if {"root_pos_w", "root_quat_w"} <= files:
                self.pos, self.quat = source["root_pos_w"], source["root_quat_w"]
            else:
                pelvis = [str(name) for name in source["body_names"].tolist()].index("pelvis")
                self.pos, self.quat = source["body_pos_w"][:, pelvis], source["body_quat_w"][:, pelvis]
            self.pos, self.quat = np.asarray(self.pos, np.float64), np.asarray(self.quat, np.float64)
            self.segments = None
            if {"segment_index", "composite"} <= files:
                kinds = [segment["kind"] for segment in json.loads(str(source["composite"])).get("segments", [])]
                index = np.asarray(source["segment_index"])
                if kinds and index.max() < len(kinds):
                    self.segments = [kinds[i] for i in index]
        self.name = Path(path).stem
        self.length = len(self.joint_pos)

    def switched(self, library, shown):
        """The reference of a run that switched motions, one frame per step: ``shown`` has the step's
        motion (0 this one, k the k-th of ``library``) and frame."""
        motions = [self, *library]
        order = [[m.joint_names.index(name) for name in self.joint_names] for m in motions]
        index, frame = np.asarray(shown).T
        if index.max() >= len(motions):
            raise SystemExit("the run had more library motions than --motion-library gives")
        out = Reference.__new__(Reference)
        out.name, out.length, out.joint_names, out.segments = self.name, len(index), self.joint_names, None
        out.pos, out.quat, out.joint_pos = reference_poses(
            [(m.pos, m.quat, m.joint_pos[:, o]) for m, o in zip(motions, order, strict=True)], index, frame)
        out.labels = [f"{motions[i].name}, frame {f}" for i, f in zip(index, frame, strict=True)]
        return out

    def track(self, frames):
        frames = np.clip(np.asarray(frames), 0, self.length - 1)
        labels = getattr(self, "labels", None)
        notes = [labels[f] if labels else f"frame {f}" + (f" ({self.segments[f]})" if self.segments else "") for f in frames]
        return Track("reference", "reference", COLOURS["reference"], self.pos[frames], self.quat[frames],
                     self.joint_pos[frames], self.joint_names, notes)


def real_track(folder, tail_s, correction=None):
    """The record from the tick the policy took over to ``tail_s`` after it gave up control.

    Returns ``(track, reference motion and frame per step, report)``.
    """
    record = load_record(folder)
    manifest = record.manifest
    mode = np.asarray(record["pipeline_mode"])
    running = np.flatnonzero(mode == MODE_RL)
    if running.size == 0:
        raise SystemExit(f"{folder}: the policy never ran in this record")
    first, last_running = int(running[0]), int(running[-1])
    last = min(len(mode) - 1, last_running + round(tail_s * 50))
    steps = np.arange(first, last + 1)
    names = manifest["joint_names"]
    joints = np.asarray(record["dof_pos"], np.float64)[steps]
    imu = np.asarray(record["imu_quat_wxyz"], np.float64)[steps]
    imu /= np.linalg.norm(imu, axis=1, keepdims=True)
    codes = manifest.get("codes", {}).get("pipeline_mode", {})
    report = {"record": str(folder), "ticks": len(steps), "policy_ticks": int((mode[steps] == MODE_RL).sum())}
    tracked = np.asarray(record["odom_source"])[steps] == ODOM_TRACKED if "odom_source" in record else np.zeros(len(steps), bool)
    feet = PelvisAboveFeet(names, G1_MODEL)
    if tracked.any():
        if correction is None:
            correction, estimate = correction_from_record(record)
            report["rigid_body_turn_measured"] = estimate
        capture = multiply(np.asarray(record["mocap_quat_wxyz"], np.float64)[steps], correction)
        # Heading from motion capture, tilt from the IMU; an occlusion keeps the last heading offset.
        offset = np.unwrap(yaw_of(capture) - yaw_of(imu))
        held = np.maximum.accumulate(np.where(tracked, np.arange(len(steps)), -1))
        offset = offset[np.where(held < 0, np.flatnonzero(tracked)[0], held)]
        quat = multiply(about_z(offset), imu)
        pos = np.asarray(record["mocap_pos"], np.float64)[steps].copy()
        start = slice(0, 25)
        on_floor = np.median([feet.height(joints[k], quat[k]) for k in range(*start.indices(len(steps)))])
        lift = float(on_floor - np.median(pos[start, 2]))
        pos[:, 2] += lift
        report["lifted_to_put_the_feet_on_the_floor_m"] = round(lift, 3)
    else:
        quat = imu
        pos = np.zeros((len(steps), 3))
        pos[:, 2] = [feet.height(joints[k], quat[k]) for k in range(len(steps))]
        report["note"] = "no motion capture in this record: shown in place, feet on the floor"
    motions = np.zeros(len(steps), int)
    if "ref_motion" in record:
        motions = np.asarray(record["ref_motion"])[steps].astype(int)
    held = np.maximum.accumulate(np.where(mode[steps] == MODE_RL, np.arange(len(steps)), 0))  # after the policy stops
    shown = np.stack((np.maximum(motions, 0), np.asarray(record["ref_frame"])[steps].astype(int)), axis=1)[held]
    notes = []
    for k, step in enumerate(steps):
        name = codes.get(str(int(mode[step])), str(int(mode[step]))).replace("_DEFAULT", "").lower()
        notes.append(("policy" if mode[step] == MODE_RL else name) + ("" if tracked[k] or not tracked.any() else ", capture lost"))
    return Track("real", "real", COLOURS["real"], pos, quat, joints, names, notes), shown, report


def simulation_track(spec, number):
    label, _, path = spec.rpartition("=")
    with np.load(path, allow_pickle=False) as trace:
        if "joint_pos" not in trace.files:
            raise SystemExit(f"{path}: no joint positions; record it again with this version of tools/sim_check.py")
        track = Track("simulation", label or Path(path).stem, COLOURS["simulation"][number % 3], trace["pelvis_pos"],
                      trace["pelvis_quat_wxyz"], trace["joint_pos"], trace["joint_names"].tolist())
        frame = np.asarray(trace["frame"]).astype(int)
        motion = np.asarray(trace["motion"]).astype(int) if "motion" in trace.files else np.zeros_like(frame)
        return track, np.stack((motion, frame), axis=1)


# -- drawing -------------------------------------------------------------------------------
class Scene:
    """One model, one ``MjData`` per robot; the first robot is drawn by the model, the others added."""

    def __init__(self, tracks):
        import mujoco

        self.mujoco = mujoco
        self.tracks = tracks
        self.model = mujoco.MjModel.from_xml_path(str(G1_MODEL))
        self.datas = [mujoco.MjData(self.model) for _ in tracks]
        self.address = [[int(self.model.joint(name).qposadr[0]) for name in track.joint_names] for track in tracks]
        self.model.mat_reflectance[:] = 0.0
        robot = self.model.geom_bodyid != 0
        self.model.geom_matid[robot] = -1
        self.model.geom_rgba[robot] = tracks[0].colour
        self.option = mujoco.MjvOption()
        self.perturb = mujoco.MjvPerturb()

    def pose(self, step):
        for track, data, address in zip(self.tracks, self.datas, self.address, strict=True):
            data.qpos[:3], data.qpos[3:7] = track.pos[step], track.quat[step]
            data.qpos[address] = track.joint_pos[step]
            self.mujoco.mj_forward(self.model, data)

    def add_others(self, scene):
        """Append the other robots' geoms to ``scene`` in their colours."""
        for track, data in zip(self.tracks[1:], self.datas[1:], strict=True):
            before = scene.ngeom
            self.mujoco.mjv_addGeoms(self.model, data, self.option, self.perturb,
                                     self.mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for geom in scene.geoms[before:scene.ngeom]:
                geom.rgba[:] = track.colour
                geom.matid = -1

    def centre(self, step):
        return np.mean([track.pos[step] for track in self.tracks], axis=0)

    def bounds(self, steps):
        points = np.concatenate([track.pos[steps] for track in self.tracks])
        return points.min(axis=0), points.max(axis=0)

    def spread(self, step):
        points = np.array([track.pos[step, :2] for track in self.tracks])
        return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def draw_frames(scene, steps, every, size, captions, title=None, follow=True):
    """The frames as images: a view from the side and one from above, with the legend.

    ``follow``: the cameras follow the robots; otherwise they stand still and take in the whole run.
    """
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    width, height = size
    scene.model.vis.global_.offwidth, scene.model.vis.global_.offheight = width, height
    renderer = mujoco.Renderer(scene.model, height, width)
    cameras = []
    for azimuth, elevation in ((140.0, -15.0), (90.0, -89.0)):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth, camera.elevation = azimuth, elevation
        cameras.append(camera)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    white = (255, 255, 255)
    lookat = scene.centre(0)
    reach = 3.0
    if not follow:
        low, high = scene.bounds(steps)
        lookat = (low + high) / 2
        reach = max(3.0, 2.4 + 1.1 * float(np.linalg.norm(high[:2] - low[:2])))
    for step in steps[::every]:
        scene.pose(step)
        if follow:  # smoothly
            lookat += 0.15 * (scene.centre(step) - lookat)
            reach += 0.15 * (max(3.0, 2.4 + 1.3 * scene.spread(step)) - reach)
        panels = []
        for camera, zoom in zip(cameras, (1.0, 1.25), strict=True):
            camera.lookat[:] = (lookat[0], lookat[1], 0.75)
            camera.distance = reach * zoom
            renderer.update_scene(scene.datas[0], camera)
            scene.add_others(renderer.scene)
            panels.append(renderer.render())
        image = Image.fromarray(np.concatenate(panels, axis=1))
        draw = ImageDraw.Draw(image)
        top = 8
        if title:
            draw.text((10, top), title, fill=white, font=font)
            top += 22
        draw.text((10, top), f"t = {step / 50:5.2f} s   {captions[step]}", fill=white, font=font)
        for row, track in enumerate(scene.tracks):
            line = top + 24 + 20 * row
            draw.rectangle((10, line + 2, 24, line + 16), fill=tuple(int(255 * c) for c in track.colour[:3]))
            note = f": {track.notes[step]}" if track.notes[step] else ""
            draw.text((32, line), track.label + note, fill=white, font=font)
        draw.text((width + 10, 8), "from above", fill=white, font=font)
        yield image
    renderer.close()


def write_video(images, path, fps):
    """An .mp4 (needs imageio-ffmpeg) or a .gif (Pillow alone), by the file name."""
    if str(path).lower().endswith(".gif"):
        # One palette for all frames, so that only what moved is stored from frame to frame.
        # The palette is drawn from frames across the run and must cover the robots' colours, which
        # fill little of the picture.
        from PIL import Image

        images = list(images)
        sample = [images[k] for k in np.linspace(0, len(images) - 1, 8).astype(int)]
        sheet = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
        for row, image in enumerate(sample):
            sheet.paste(image, (0, row * image.height))
        palette = sheet.quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        images = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
        images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)
        return
    import imageio.v2 as imageio

    with imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8) as writer:
        for image in images:
            writer.append_data(np.asarray(image))


def show_window(scene, steps, captions):
    import mujoco.viewer

    state = {"step": 0, "paused": False, "speed": 1.0}

    def on_key(key):
        if key == 32:  # space
            state["paused"] = not state["paused"]
        elif key in (262, 263):  # right, left
            state["paused"] = True
            state["step"] = int(np.clip(state["step"] + (1 if key == 262 else -1), 0, len(steps) - 1))
        elif key == 82:  # R
            state["step"] = 0
        elif key in (44, 46):  # "," and "."
            state["speed"] = float(np.clip(state["speed"] * (0.5 if key == 44 else 2.0), 0.0625, 4.0))

    for track in scene.tracks:
        print(f"  {track.label}: rgb {tuple(round(c, 2) for c in track.colour[:3])}")
    with mujoco.viewer.launch_passive(scene.model, scene.datas[0], key_callback=on_key) as viewer:
        shown = -1
        while viewer.is_running():
            started = time.perf_counter()
            step = steps[state["step"]]
            scene.pose(step)
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                scene.add_others(viewer.user_scn)
                viewer.cam.lookat[:2] = scene.centre(step)[:2]
            viewer.sync()
            if state["step"] != shown and (state["paused"] or state["step"] % 50 == 0):
                print(f"t = {step / 50:5.2f} s   {captions[step]}   " +
                      "   ".join(f"{t.label}: {t.notes[step]}" for t in scene.tracks))
            shown = state["step"]
            if not state["paused"]:
                state["step"] = (state["step"] + 1) % len(steps)
            time.sleep(max(0.0, 0.02 / state["speed"] - (time.perf_counter() - started)))


# -- putting it together -------------------------------------------------------------------
def build(args):
    """The tracks over the shown steps (reference last), a caption per step and the report."""
    reference = Reference(args.motion) if args.motion else None
    report, tracks = {}, []
    if args.record:
        correction = None if args.mount_correction is None else np.asarray(args.mount_correction, np.float64)
        real, shown, report["real"] = real_track(Path(args.record), args.tail, correction)
        tracks.append(real)
    simulations = [simulation_track(spec, number) for number, spec in enumerate(args.sim)]
    if not args.record:
        if not simulations:
            raise SystemExit("give --record, --sim, or both")
        shown = simulations[0][1]
    if shown[:, 0].any():
        if reference is None or not args.motion_library:
            raise SystemExit("the run switched motions: give --motion and its --motion-library")
        files = [f for path in args.motion_library for f in library_files(path)]
        reference = reference.switched([Reference(f) for f in files], shown)
        frames = np.arange(len(shown))
        simulations = [(track, np.arange(len(played))) for track, played in simulations]  # the same time, not frame
    else:
        frames = shown[:, 1]
        simulations = [(track, played[:, 1]) for track, played in simulations]
    if reference is None:
        anchor_pos, anchor_quat = np.zeros(3), np.array([1.0, 0, 0, 0])
    else:
        anchor_pos, anchor_quat = reference.pos[min(frames[0], reference.length - 1)], reference.quat[min(frames[0], reference.length - 1)]
    if args.record:
        tracks[0].placed(anchor_pos, anchor_quat)
    for track, sim_frames in simulations:
        # The simulated step that played the same reference frame (its last one once it has ended).
        steps = np.clip(np.searchsorted(sim_frames, frames, side="left"), 0, len(sim_frames) - 1)
        start = int(np.searchsorted(sim_frames, frames[0]))
        tracks.append(track.placed(anchor_pos, anchor_quat, at=min(start, len(sim_frames) - 1)).take(steps))
    if reference is not None:
        tracks.append(reference.track(frames))
        for track in tracks[:-1]:
            apart = np.linalg.norm(track.pos[:, :2] - tracks[-1].pos[:, :2], axis=1)
            report.setdefault("pelvis_from_reference_m", {})[track.label] = {
                "max": round(float(apart.max()), 3), "end": round(float(apart[-1]), 3)}
    captions = [tracks[-1].notes[k] if reference is not None else f"frame {frames[k]}" for k in range(len(frames))]
    if reference is not None:
        tracks[-1].notes = [""] * len(frames)
    return tracks, captions, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", help="a tick record folder of a robot run")
    parser.add_argument("--motion", help="the reference motion file the run played")
    parser.add_argument("--motion-library", type=Path, nargs="+", default=[], metavar="PATH",
                        help="the run's --motion-library, if it switched motions")
    parser.add_argument("--sim", action="append", default=[], metavar="[LABEL=]TRACE.npz",
                        help="a trace of tools/sim_check.py run --trace; repeat for more")
    parser.add_argument("--tail", type=float, default=3.0, help="seconds shown after the policy gave up control")
    parser.add_argument("--mount-correction", type=float, nargs=4, metavar=("W", "X", "Y", "Z"),
                        help="the rigid body's turn on the pelvis (default: measured from the record)")
    parser.add_argument("--video", help="write this .mp4 or .gif")
    parser.add_argument("--title", help="video: a line above the legend")
    parser.add_argument("--fixed-camera", action="store_true",
                        help="video: the cameras stand still and take in the whole run (smaller .gif files)")
    parser.add_argument("--every", type=int, default=2, help="video: draw every n-th 50 Hz step (default 2: 25 fps)")
    parser.add_argument("--size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"), help="video: one panel")
    parser.add_argument("--view", action="store_true", help="open a window")
    args = parser.parse_args()
    tracks, captions, report = build(args)
    print(json.dumps(report, indent=2))
    scene = Scene(tracks)
    steps = np.arange(len(captions))
    if args.video:
        images = draw_frames(scene, steps, args.every, tuple(args.size), captions, args.title, not args.fixed_camera)
        write_video(images, args.video, 50 / args.every)
        print(f"wrote {args.video}")
    if args.view:
        show_window(scene, steps, captions)


if __name__ == "__main__":
    main()
