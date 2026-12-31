# Deployment

The robot commands are in the [README](../README.md#3-sim2real). This page has the checklist to go
through first, motion capture, the official SuperMimic policy that reads the pelvis position, the
simulation check to run before it goes on the robot, what was changed to control the robot from
macOS, and how the simulated robot works. The steps of the first session with the composite motions
are in [first-robot-session.md](first-robot-session.md); there the program runs on the robot's own
computer, driven over WiFi from the GPU server with `tools/robot_remote.py`.

## Before running on the robot

- The robot hangs on the gantry. Starting the program releases the robot's sport mode through the
  motion switcher, and the joints go passive.
- Power the Mac from the wall and run nothing else on it. On battery, macOS timers wake late by up
  to 10 ms even with the sliced sleeps described below, and up to 25 ms without them.
- Use a wired interface. `--net-if` overrides the config's `eth0`. Secure the cable and the
  adapter: four of the six policy runs on 2026-12-15 ended because the link dropped. The remote's
  buttons and the program's damping commands travel over the same link, so after a drop neither
  reaches the other side. Keep the gantry rope attached.
- Run `tools/watch_robot_state.py` first. It never sends a command. Check the message rate, gaps,
  motor temperatures and joints at their limits.
- Every LAFAN1 clip starts in a T-pose. supermimic_deploy refuses to start when a joint is more
  than 0.15 rad from the first frame, and the raised arms sag about 0.4 rad under PD control, so
  expect it to refuse unless `--skip-start-pose-check` is given.

Even on wall power, with the simulated robot also running, this Mac paused all processes at once
for 25 to 65 ms a few times a minute (garbage collection ruled out). That stays inside the 100 ms
command timeout.

## Remote buttons of `run_robot.py`

| button | mode |
|---|---|
| A | passive: motors off |
| B | damping |
| Y | move to the default pose |
| X | run the policy; accepted once the default pose is reached |
| L1+R1+A | damp and exit |

## Keeping a log

```bash
mkdir -p outputs/robot_runs
caffeinate -i -s .venv-deploy/bin/python -u tools/run_robot.py -c g1_supermimic_motion_real_mac \
  --net-if en7 --motion walk1_subject1 2>&1 | tee -i outputs/robot_runs/$(date +%H%M%S)-mac-walk.log
```

The log holds events and warnings. Joint states, commands and timing go to the
[per-tick record](#per-tick-record).

## Per-tick record

`run_robot.py` records every tick of its main loop, on the robot and on the simulated robot alike,
into `outputs/robot_logs/<UTC time>_<config>/` (for example
`outputs/robot_logs/20261222T153012Z_g1_supermimic_motion_real/`; `outputs/` is not tracked).
`--record-dir <dir>` picks the folder instead, which must be new or empty; `--no-record` turns
recording off. `tools/check_deploy_on_dds_sim.py` puts the record in `ticks/` of its run folder.

```
manifest.json     config name and full config, command line, mimic2real commit, dirty flag and
                  submodule commits, host, start and end clocks, exit reason, checkpoint and motion
                  file with SHA-256 (motion fps and frame count), joint names, joint-to-motor map,
                  joint limits, gains at start, one entry per field (dtype, shape, unit, source),
                  absent fields with the reason, code tables, chunk list
ticks_00000.npz   ticks 0-2999 (60 s at 50 Hz): one array per field, one row per tick
ticks_00001.npz   ticks 3000-5999, and so on; the last chunk is partial
```

The loop copies each tick into preallocated arrays; it never writes to disk. A background thread
saves each full chunk. The partial chunk and the final manifest are written at exit: L1+R1+A,
Ctrl+C, an exception, and the excessive-frame-drop exit. A `kill` loses the partial chunk (up to
60 s), and the manifest then still says `"status": "recording"`. Copying one tick takes about
35 µs on the GPU server (field `capture_ns` measures it on every tick); the loop's sleep absorbs it.
A tick is 1.4 kB, a chunk 4.3 MB (saved uncompressed in about 20 ms), an hour about 260 MB.

| fields | unit | source |
|---|---|---|
| `t_start_wall_ns`, `t_start_mono_ns` | ns | `time.time_ns()` (Unix epoch, to match motion capture) and `time.monotonic_ns()` at loop start |
| `t_step_end_wall_ns`, `t_step_end_mono_ns`, `step_ns` | ns | the same clocks after `pipeline.step()`, and its duration |
| `loop_busy_ns`, `sleep_request_ns`, `frame_drop` | ns, flag | what the loop compares with `pipeline.dt`, the sleep it asks for, its frame drop |
| `capture_ns`, `tick` | ns, count | the recorder's own cost; tick index |
| `state_age_ns`, `state_updated`, `low_state_tick`, `crc_errors` | ns, flag, ms, count | age of the latest LowState at loop start, whether `update()` completed, the robot tick of the message it read, CRC rejects so far |
| `dof_pos`, `dof_vel`, `tau_est` | rad, rad/s, N·m | joint state `update()` read, logical joint order |
| `imu_quat_wxyz`, `imu_gyro`, `imu_acc`, `imu_rpy` | 1, rad/s, m/s², rad | raw IMU values of the same LowState message |
| `base_quat_xyzw`, `base_ang_vel`, `base_rpy`, `torso_quat_xyzw`, `torso_ang_vel`, `torso_pos` | 1, rad/s, rad, m | what the env derived from them (torso by forward kinematics) |
| `base_pos`, `base_lin_vel`, `odom_source` | m, m/s, code | base position and velocity the env used, and their source (`DUMMY` is a constant, not a measurement) |
| `cmd_mode`, `cmd_enabled`, `cmd_q`, `cmd_dq`, `cmd_kp`, `cmd_kd`, `cmd_tau`, `cmd_time_mono_ns` | code, flag, rad, rad/s, N·m/rad, N·m·s/rad, N·m, ns | the motor command as written to LowCmd (after the joint-limit clamp), logical order, and when the latest position command was set |
| `pd_target` | rad | target passed to `env.step()`, before the clamp; NaN when `step()` was not called |
| `pipeline_mode`, `policy_ran`, `action_raw`, `ref_frame` | code, flag, 1, frame | pipeline mode, whether the policy ran, its raw action (policy joint order, `manifest["policy"]["joint_names"]`), the reference frame it tracked (reference time = `ref_frame / manifest["motion"]["fps"]`) |

Code tables (`cmd_mode`, `pipeline_mode`, `odom_source`) are in `manifest["codes"]`. A field whose
source this environment lacks is NaN (float) or -1 (integer) on every tick and is listed in
`manifest["absent_fields"]` with the reason; with RoboJuDo's MuJoCo environment, for example, the
LowState and LowCmd fields are absent. To read the frame and the raw action, the recorder wraps the
policy instance's `get_observation` and `get_action` with pass-through functions while it records.
Ticks run inside RoboJuDo's own loops (`RlPipeline.prepare()` and blend-in of non-four-mode
pipelines) are not recorded; the four-mode configs here run every tick through the main loop.

```python
import numpy as np
from mimic2real.deploy.tick_recorder import load_record

record = load_record("outputs/robot_logs/20261222T153012Z_g1_supermimic_motion_real")
record.manifest["joint_names"]                       # column order of dof_pos, cmd_q, ...
period_ms = np.diff(record["t_start_mono_ns"]) / 1e6
limits = np.array(record.manifest["env"]["position_limits"])
clamped = (record["pd_target"] < limits[:, 0]) | (record["pd_target"] > limits[:, 1])
policy = record["policy_ran"] == 1
frames = record["ref_frame"][policy]                 # replay these reference frames in simulation
```

## Motion capture

OptiTrack Motive tracks a rigid body on the G1's pelvis. With `--mocap-body`, `run_robot.py` reads it
as odometry: the pelvis position and linear velocity, from motion capture fused with the pelvis IMU
(`mimic2real/mocap/`), go to the environment's `base_pos` and `base_lin_vel` and to the
[per-tick record](#per-tick-record). The released and Mac checkpoints do not read them. For those
runs it is a record of where the pelvis went, set against the reference. Policies that need position
feedback read the same values.

**In Motive.**

1. Markers on a rigid part of the pelvis or torso, not the arms: three or more, not in a line, at
   distances that all differ, so the orientation is unique.
2. Stand the robot straight, facing Motive's +x (the red axis of the floor grid). Select the
   markers, then right-click → Create Rigid Body. The rigid body takes the world axes at that
   moment, so its +x is the robot's forward. Note its Streaming ID.
3. Streaming on, Up Axis Z, meters, Rigid Bodies on.

**Check the stream first,** without the robot:

```bash
.venv-deploy/bin/python tools/watch_mocap.py --body <ID> --server <Motive's address>
```

Once a second it prints the frame rate, frames Motive skipped, the pelvis position in Motive's
frame, yaw and speed. Facing +x, the yaw reads about 0. Below it comes one line per other rigid body
in the stream (the balls, each a rigid body of its own): frames per second that carried it and how
many had it tracked, its position, its speed between its last two tracked frames (timed by Motive's
frame clock; 0 after a gap over 0.1 s) and its peak speed in that second. At the end it lists what
to check (wrong ID, body never tracked, no packets). If the Mac cannot reach Motive's network, copy
`tools/natnet_relay.py` (standard library only) to a machine that can, run
`python natnet_relay.py --motive <Motive's address> --to <the Mac's address>:1511` there, and use
`--relayed` instead of `--server`.

**Run.**

```bash
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7 --motion walk1_subject1 \
  --mocap-body <ID> --mocap-server <Motive's address>      # or --mocap-relayed
```

- At start the program waits up to 5 s for a tracked pose of the rigid body, and stops with what
  to check if none comes.
- Before the start it compares the rigid body's tilt with the IMU's for half a second. Above 2° the
  rigid body was not made on an upright robot: a policy that reads the captured pose does not start,
  the others start with a warning.
- The estimate is carried on with the IMU between captures. Once the newest tracked pose is 0.2 s
  old it counts as lost: the base position and velocity keep their last values and the log says so.
  A policy that reads the pose then tracks on without position feedback
  ([below](#policies-that-read-the-pelvis-position)). `--mocap-stop-on-loss [SECONDS]` damps the
  robot instead, once the policy has run that long without a pose (0.2 s without a number). Before the
  policy starts a loss does no harm: whoever holds the robot may hide the markers, press the start
  and step away. The reference is then placed on the robot again when the pose is back.
- The age counts from the camera's exposure, by Motive's own stamps, not from the arrival. When the
  network pauses, its frames arrive together afterwards, all of them old: those over 0.5 s old are
  left out. The manifest counts them (`delayed`, `too_late`, `longest_network_wait_ms`), and the
  problems listed at the end tell a network pause from markers nobody saw.
- Every orientation is compared with the pelvis IMU's: its tilt has to be within 15° of it
  (`--mocap-imu-limit DEG`, 0 turns the check off) and its heading must not jump by more than 20°
  against it. Markers that lie nearly symmetric let Motive fit the rigid body upside down, "tracked"
  still set, when it finds the body again after a hidden frame; on the robot the body's centre stayed
  where it was, but the pelvis, 7 cm from it along the body's axes, seemed 0.15 m lower for 11 s. The
  IMU's orientation is then taken with the last heading, and Motive's position. A pose that also jumps
  away counts as lost. The manifest counts both (`against_imu`, `against_imu_left_out`) and the end of
  the run names them. The cure is the markers: at least five, fixed to the hard shell, all distances
  different, not all in one plane.
- **Single markers behind Motive.** Motive stops tracking a rigid body when its markers do not fit the
  shape it was made with; one hidden marker and a reflection beside another are enough. With
  `--mocap-markers FILE` the pose of such frames is solved from the single markers and the IMU, as long as
  three of them fit within 8 mm. A pose Motive tracks is always taken from Motive. The stream needs
  Motive's Labeled Markers and Unlabeled Markers switched on. The file comes from one or more runs with
  the same rigid body; a spot that wanders, as a reflection does, stays out of it:

  ```bash
  python tools/mocap_marker_model.py outputs/robot_logs/<run>/natnet.raw --body 84 --output data/g1_markers.json
  ```

  Twice a second the program compares its own solution with Motive's and uses it only while they agree
  (15 mm, 8 deg), so the file of an older rigid body does nothing; the report at the end of the run then
  says so. With all markers hidden, `--mocap-stop-on-loss` damps the robot as before.
- At the end it measures the rigid body's whole turn on the pelvis from the run's own record, prints
  it and writes `mount.json` into the record folder. Above 5° it is an error, with the
  `--mocap-mount-rotation` to pass next time.
- `--mocap-mount X Y Z` is the pelvis origin from the rigid body's pivot, along the pelvis's own
  axes (forward, left, up). With the default 0 the rigid body's origin (the markers' centre in
  Motive's default) stands in for the pelvis: paths and drift from the start are right, the height
  is the markers' height, and turning moves the point by the offset. Measure the offset when the
  absolute pelvis height matters (`tools/mocap_mount_height.py` gives Z from a standing run).
- `--mocap-mount-rotation W X Y Z` is the pelvis's axes in the rigid body's. The default takes the
  rigid body's axes for the pelvis's, which holds only if step 2 above was done exactly. **Measure
  it before running a policy that reads the pelvis pose:** every run with motion capture compares the
  tilt the IMU measured with the tilt of the captured pose and prints the argument at its end
  (`mount.json`; `tools/mocap_mount_rotation.py <records>` does the same for one or several records).
  The run must tilt the pelvis in more than one direction: a motion with steps, or the
  hanging robot tilted by hand (the program records in every mode). On the first robot session the
  rigid body, made while the robot hung, was 46° off about the vertical; the two policies with
  position feedback then saw every position error turned by 46° and walked away from the reference
  or fell, and the simulation check with that turn (`--condition mocap+turn-46`) does the same.

**What it gives.**

| where | what |
|---|---|
| `base_pos` | the pelvis in the born-place frame: its heading and floor position when the env sets the born place (as for RoboJuDo's other odometry sources), height from Motive's floor |
| `base_lin_vel` | the pelvis linear velocity in pelvis axes |
| record `mocap_pos`, `mocap_quat_wxyz` | the pelvis in Motive's frame (after the mount) |
| record `mocap_time_mono_ns`, `mocap_age_ns`, `mocap_frame` | when the estimate holds, how old its newest capture was, Motive's frame number |
| record `odom_source` | 6: a tracked pose captured within 0.2 s; 7: none, value held |
| `mount.json` in the record folder | the rigid body's turn on the pelvis, measured from this run |
| manifest `mocap` | the settings, frame, skipped-frame and delayed-frame counts, Motive's latency, the longest wait in the network, the other rigid bodies seen and their frame counts, what to check |
| `natnet.raw` in the record folder | every NatNet packet as received, so every rigid body (the balls too) and the loose markers at Motive's full rate; `mimic2real.mocap.natnet.raw_log_bodies(path)` splits it into per-body arrays (receive time on the tick record's monotonic clock, Motive's frame number, position, quaternion, tracked) |

In a simulated walk with 1 mm capture noise at 100 Hz and 6.7 ms latency, the estimate is off by
1.2 mm in position and 0.030 m/s in velocity (RMS). Without the IMU the velocity error is 0.096 m/s.
The code is our internal deployment estimator, rewritten to share the control program's
interpreter: each capture costs about 0.4 ms and each control tick's estimate about 0.3 ms, and the
250 Hz IMU feed only appends to a queue.

**With the simulated robot.** `tools/check_deploy_on_dds_sim.py --mocap` also makes the simulator
stand in for Motive (`--natnet-to` of `unitree_dds_sim.py`: the pelvis as a rigid body 10 cm above
it, 1 mm noise, 6.7 ms latency). It hides the markers for 0.3 s once, and its summary compares the
recorded estimate with the simulator's truth. Run it with and without `--mocap` and compare the
frame drops before the first run on the robot.

## Policies that read the pelvis position

The official SuperMimic actor trained with a root-position goal reads the same onboard sensors as the
released checkpoint (projected gravity, pelvis gyro, joint positions and velocities, last action;
ten 50 Hz rows) plus a 670-D goal: for the reference frames t, t+5, ..., t+45, the joint positions and
velocities, and the reference pelvis position and orientation in the robot's pelvis frame. That
position and orientation come from the pelvis pose, so on the robot they need motion capture.
`mimic2real/deploy/official_supermimic.py` builds the observation and the goal and runs the exported
network with ONNX Runtime on the CPU as one call (about 3 ms a tick on one thread; run op by op
with torch, the robot program's busy DDS thread made it 15–140 ms). `official_supermimic_policy.py` is the
RoboJuDo policy around it.

**Policies that also read motion capture as a sensor.** An export whose manifest says
`observation_mode: proprio_with_captured_pelvis` has five more numbers in each of the ten rows: the
pelvis height, its linear velocity in the pelvis's axes (`base_lin_vel`), and the seconds since motion
capture was lost (0 while it is tracked, at most 1). Its manifest also says in what time a lost
position error is let go and comes back, as it was trained, and how long a horizontal position error
its goal shows at most (`goal_position_limit_m`). It runs with the same config and the same command.

**The policy files.** Copy the export folder (`policy_manifest.json`, `policy_weights.npz`,
`native_policy_oracle.npz`) to `policies/official_supermimic/`, or point `--policy-dir` at it. The
folder is not tracked. Loading checks the weights' SHA-256 against the manifest, the goal layout, and
that the joint order, default pose and action scales match the configured G1 gains.

**The goal on the robot.** At the first tick the reference is turned to the pelvis's heading and
shifted so that the midpoint of its ankles is where the robot's is (forward kinematics from the joints, the
IMU's tilt and the captured pelvis). A robot in its harness leans when the policy takes over: in the
second robot session its pelvis was 5 to 19 cm ahead of its ankles. With the pelvis put on the pelvis, as
until then and still with `--place-by pelvis`, the reference stands that far ahead of the robot's feet, and
the robot leaned after it with 27 to 45 N·m in the ankles for as long as it stood. From the same 17 poses in simulation the
larger ankle torque of standing is 7 N·m by the feet and 14 by the pelvis (medians), and the feet move
5 cm instead of 18 to get there; no run fell either way. Heights stay as recorded, so `base_pos` must be the
pelvis height above the floor: measure the rigid body's offset from the pelvis and pass it as
`--mocap-mount` (with the default 0, the goal sees the markers' height as the pelvis height). The
goal takes the pelvis's position and heading from motion capture and its tilt from the IMU, so a
rigid body a few degrees off does not tilt the goal.

```bash
.venv-deploy/bin/python tools/run_robot.py -c g1_official_supermimic_motion_real --net-if en7 \
  --policy-dir policies/official_supermimic --motion data/motions/<clip>.npz \
  --mocap-body <ID> --mocap-server <Motive's address> --mocap-mount <X Y Z> \
  --mocap-mount-rotation <W X Y Z>
```

- `run_robot.py` refuses `g1_official_supermimic_motion_real` without `--mocap-body`, and with a rigid
  body tilted more than 2° on the pelvis.
- Without a tracked pose for 0.2 s the policy tracks on without position feedback: the position error
  in the goal goes to zero within 0.2 s, and the gyro carries the heading. Once capture is back, the
  measured error comes in again over 0.5 s (`capture_release_s`, `capture_resume_s` of the policy
  config; an export that says its own times keeps those). The robot drifts meanwhile, as a policy without position feedback does.
  `--mocap-stop-on-loss SECONDS` damps it after a loss that long.
- `g1_official_supermimic_motion` is the same policy in RoboJuDo's MuJoCo simulation, where the pose
  is the simulator's.

## MimicNow, PartyMimic, BlinkMimic and XMimic

Four trackers that learn a correction to the reference's own joint targets. Their networks see the
same thing in the same order, so one loader (`mimic2real/deploy/residual_tracker.py`) reads all of
their checkpoints as their trainers write them, and one policy class plays them.

| method | configs | weights |
|---|---|---|
| [MimicNow](https://github.com/wangyenjen/MimicNow) | `g1_mimicnow_motion`, `_real` | public, trained on 129,514 BONES-SEED motions. Code Apache-2.0; the data under the BONES-SEED licence |
| [PartyMimic](https://github.com/Roboparty/PartyMimic) | `g1_partymimic_motion`, `_real` | public. Code MIT; the weights follow the licences of their motions, some of them non-commercial (LAFAN1) |
| [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) | `g1_blinkmimic_motion`, `_real` | public, CC BY-NC 4.0 (non-commercial), with credit to Bones Studio. Code MIT |
| [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) | the same, with `--checkpoint` | none: train with its code (MIT) |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | `g1_xmimic_motion`, `_real`, with `--checkpoint` | none: train with its code (MIT), without `--pi_body`: its `bones1`, `lafan1` and `lafan4` presets need `--pi_body 0` |

```bash
.venv-deploy/bin/python tools/download_trackers.py          # the public ones, to policies/<method>/
.venv-deploy/bin/python tools/sim_check.py run -c g1_mimicnow_motion --motion data/motions/<clip>.npz
.venv-deploy/bin/python tools/run_robot.py -c g1_mimicnow_motion_real --net-if en7 --motion data/motions/<clip>.npz
.venv-deploy/bin/python tools/run_robot.py -c g1_xmimic_motion_real --checkpoint <run>/ckpt_<n>.npz ...
```

For the robot's own computer, copy the weights after the code:
`tools/robot_remote.py push policies/mimicnow/ policies/mimicnow`.

- They read the onboard sensors only, no motion capture: joint positions and velocities, gyro, tilt, and
  the pelvis orientation relative to the reference. Nothing brings the robot back when it has
  drifted from where the reference is. `--mocap-body` still records the pelvis.
- All four train with SuperMimic's gains, default pose and action scales. The loader compares what a
  checkpoint says about them with the robot's, and refuses networks it would read wrongly.
- `tools/check_residual_tracker.py` runs a checkpoint beside its authors' own code, given a checkout
  of it: over 100 ticks with random joint, tilt and velocity errors the actions of the three public
  policies differ by less than 1e-5 (the largest actions are 4 to 6). An XMimic file is compared at every
  load with the example its trainer stores in it.
- None of the four has been on the robot from this repository. How they do in simulation is in
  [results.md](results.md#four-more-trackers-in-simulation).

## Motions on request

With `--motion-library` a policy carries more motions than the one it starts with, and another program
on the same computer can ask for them while it runs. The run starts as always (Y, then X) with
`--motion`, say a stand, whose last frame is held; so is the last frame of every motion asked for.

```bash
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7 \
  --motion data/motions/stand.npz --motion-library data/motions/dodges/ \
  --mocap-body <ID> --mocap-server <Motive's address> --mocap-forward 1512
```

- **Requests** are JSON datagrams to `--command-port` (1520, this computer only):
  `{"play": "side_left", "id": 7, "time": <time.monotonic()>}`. The motion takes over at the next
  control tick from its first frame, turned and shifted to where the reference stands.
- **Nothing is blended.** A request is taken only if the motion's first frame continues the reference
  (joints within 0.05 rad and 0.5 rad/s, height within 2 cm, tilt within 2°), and refused with the reason
  otherwise. So motions meant to follow each other have to share their first and last pose, and a
  moving robot finishes its motion first.
- **State** goes to `--state-to` (127.0.0.1:1521) every tick: mode, motion and frame, the motions that
  would be taken now, what became of the last request, the captured pelvis and the joints.
- **`--mocap-forward`** passes every packet of Motive's stream on, so the other program can read the
  other rigid bodies (a ball) without a second connection.
- The remote stays in charge: a request does nothing unless the policy is running, and B damps the
  robot as always.
- The record holds the motion of every tick (`ref_motion`, names in the manifest's `motion_library`);
  `compare_replay.py --motion-library` replays it.
- Try it in simulation first: `tools/sim_check.py run ... --motion-library <folder> --insert side_left@2.0`.
- **Try the other program too**, before the robot:
  - in step with a simulated episode: `sim_check.run_episode(..., companion=<object>)` gives it every
    frame of the simulated Motive and the state after every control tick, and takes its requests; it can
    put rigid bodies of its own in the stream. Repeatable, and many episodes run side by side;
  - as the separate process it is on the robot: `check_deploy_on_dds_sim.py --mocap --other-body <paths.npz>
    --move-at 3 10 -- --motion-library <folder> --mocap-forward 1522`, with the program started beside it.
    The file holds paths of one more rigid body (`MotiveStandIn` in `unitree_dds_sim.py` has the format).

It works with every config here: the released checkpoint, the official actor and the four above.

## PD targets that ask for more than the effort

The policies were trained with every joint's torque cut at its effort: 50 N·m in the ankles. The robot's
motors give more, up to 72 N·m in an ankle in the second robot session. The robot program therefore moves
a target towards the joint until the PD law asks for the effort at the present position and speed
(`mimic2real.deploy.joint_limits.cap_torque`; `cap_torque=False` in the environment's config turns it
off). The torque can still pass the effort by a few N·m between two control ticks. The rule for the joint
limits below is applied after it.

## PD targets beyond the joint limits

A policy that sends position targets gets torque by moving the target away from the joint: 30 N·m at an
ankle is a target 1 rad off, often beyond the joint's range although the joint is nowhere near its
limit. In training nothing stops such targets. The robot program cuts them at the limit
(`Clamped Unitree PD targets` in the log), which also takes away the torque.
[results.md](results.md#torque-lost-to-the-joint-limit-clamp) has how much that was on the robot, and what it
costs in simulation.

| `--joint-targets` | a target beyond the limit |
|---|---|
| `clamp` (default) | is cut at the limit |
| `approach` | may lie beyond it by 4 times the room the joint still has to its limit, so the pull towards the limit fades out on the way and is gone where the joint reaches it |

`approach` has not been on the robot. Try it on the gantry first, with a motion that already works with
`clamp`. `tools/sim_check.py` takes the same option, and `free` for no limit at all, as in training.

## Simulation check

`tools/sim_check.py` plays reference clips with one or more policy configs in RoboJuDo's MuJoCo
simulation, headless, under named disturbances: sensor noise and bias, 15 ms latency, gain errors,
extra mass, low floor friction, dry friction in the joints, pushes, and the pelvis pose from a
simulated Motive through this repository's own estimator, as on the robot. The simulated stream has
the rate, latency and network pauses measured on the robot, noise, a rigid body off its calibration
and occlusions; `lost<S>` adds an occlusion of S seconds, `turn<N>` turns the rigid body's axes N
degrees about the vertical, and `ahead<X>,<Y>` places the reference X cm ahead and Y cm to the left
of where the robot stands. `strong_motors` lets the motors give more than the effort, as the robot's do.
`--starts FILE` starts the episodes from given poses instead of the default one, such as those in which the
policy took over on the robot. Each episode reports a fall
(the training failure test), the joint tracking error and the pelvis drift from the reference.
`--help` lists the conditions.

```bash
.venv-deploy/bin/python tools/sim_check.py sweep --out outputs/sim_check/<name> \
  --policy official:g1_official_supermimic_motion:policies/official_supermimic \
  --policy released:g1_supermimic_motion \
  --motion data/motions/<clip>.npz --condition nominal --condition realistic --condition harsh \
  --seeds 5 --jobs 12
```

The sweep resumes from `episodes.jsonl` and writes `summary.md` per policy and condition, and per
policy, clip and condition. Policies that do not read the pelvis position behave the same with and
without the motion-capture disturbances.

## Other motions

`--motion` takes a LAFAN1 clip name or a `.npz` path.

```bash
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7 --motion dance2_subject5
# walk 3.5 m forward, then stand
.venv/bin/python tools/make_hold_clip.py walk1_subject1 --end 12
# squats, or a sideways weight shift, written to data/motions/synthetic_<mode>.npz
.venv/bin/python tools/make_synthetic_clip.py sway
```

## What was added for macOS

Both `run_robot.py` and supermimic_deploy talk to the robot over DDS with unitree_sdk2_python.
RoboJuDo-Plus's C++ backend `UnitreeCppEnv` does not build on macOS, and its Python backend lacks
the safety checks. RoboJuDo-Plus itself stays unmodified: mimic2real registers its own environment
and configs.

| where | change | reason |
|---|---|---|
| `patches/unitree_sdk2_python-macos.patch` | `RecurrentThread` falls back to a deadline loop with sliced sleeps | the timerfd module is Linux-only, so the import fails |
| same | CRC computed with zlib (same result) | the per-bit Python loop takes 1.1 ms per message, zlib takes 3.4 µs |
| `mimic2real/deploy/unitree_env.py` | RoboJuDo-Plus's `UnitreeEnv` rewritten to follow `UnitreeCppEnv`: PD targets kept [within the efforts](#pd-targets-that-ask-for-more-than-the-effort) and [the joint limits](#pd-targets-beyond-the-joint-limits), writer thread at the control rate, passive / damping / position command modes, command watchdog, stale-state and non-finite checks, LowState CRC check, `mode_machine` from LowState, motion-switcher release | the upstream Python env lacks the four-mode pipeline API and every safety check; its clamp is commented out |
| `tools/run_robot.py` | RoboJuDo-Plus's `scripts/run_pipeline.py` with sliced sleep in the main loop; `gc.freeze()` after building the pipeline; `--net-if`; `--motion`; per-tick record, `--record-dir`, `--no-record` | `time.sleep` wakes up to 25 ms late; full garbage collections paused the command writer for 20 to 70 ms |
| `mimic2real/deploy/tick_recorder.py` | the [per-tick record](#per-tick-record); `UnitreeSdkEnv` keeps the LowState message `update()` read, update and step counters and the unclamped target of `step()` for it | the log held events only, so tracking could not be compared with simulation tick by tick |
| `mimic2real/deploy/g1_supermimic_cfg.py` | `g1_supermimic_motion_real`: released checkpoint, four-mode remote mapping, 100 ms command and state timeouts | real-robot config for the Python env |
| same | `g1_supermimic_motion_mac`, `g1_supermimic_motion_real_mac`: the same configs with the checkpoint trained on the Mac | |
| `mimic2real/mocap/`, `unitree_env.py`, `run_robot.py` | [motion capture](#motion-capture) as a fourth odometry source (`odometry_type="MOCAP"`, `--mocap-*`); `tools/watch_mocap.py`, `tools/natnet_relay.py` | RoboJuDo-Plus knows ZED and Unitree's own odometry only |
| `tools/run_robot.py` | SIGTERM, SIGHUP and SIGINT damp the robot, hold the damping `--stop-hold` seconds (2) and exit; an error in the loop damps too | a stop from another machine (or a dropped SSH session) must not leave the robot without commands mid-motion |
| `tools/robot_remote.py`, `tools/install_robot_env.sh`, `tools/robot_requirements.txt` | run the program on the robot's own computer: copy the code, build its environment there (CycloneDDS from source, CPU torch), start it in tmux, stop it with SIGINT, pull the records | a cable to a laptop dropped the link in four of six runs on 2026-12-15; on the robot the program does not depend on the network |

## The simulated robot

`tools/unitree_dds_sim.py` replaces the robot on the loopback interface, so the deployment programs
run unchanged. It publishes LowState at 500 Hz with a valid CRC, applies each LowCmd as motor-side
PD at every physics step, answers the motion switcher and holds the torso on a gantry rope until
`band_off`. The model is unitree_mujoco's, not the training scene, so a run is also a sim-to-sim
check.

```bash
# terminal 1: the robot; type remote buttons and gantry actions, one per line
.venv-deploy/bin/python tools/unitree_dds_sim.py --duration 600 --stdin-events
#   y   x   band_off   l1+r1+a   quit
# terminal 2: the controller, as on the robot
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if lo0
```

At exit it prints a JSON report: fall time, command rate and the longest gap per command kind, CRC
rejects and motion-switcher calls.

`tools/check_deploy_on_dds_sim.py` runs both programs with a scripted operator (start, default
pose, policy, gantry release, stop) and writes its logs to `outputs/sim_runs/`.
`tools/check_unitree_env_safety.py` checks every command mode and watchdog of the macOS robot
environment.

## A robot run beside its reference and a simulated run

`tools/summarize_run.py` prints one line per run, for use between runs: how far the pelvis was from the
reference's, the tilt, the torque the joint-limit rule took from the ankles, the longest loss of motion
capture and the rigid body's remaining turn. On the robot, for the newest record:

```bash
.venv-deploy/bin/python tools/summarize_run.py
```

`tools/compare_replay.py` puts a robot run's tick record, the motion file it played and any number
of simulated runs (`tools/sim_check.py run --trace`) in one MuJoCo scene, each robot in its own
colour, all at the same reference frame, and writes a video or opens a window:

```bash
.venv-deploy/bin/python tools/sim_check.py run -c g1_supermimic_motion --motion data/motions/<clip>.npz \
  --trace outputs/replays/<clip>_simulation.npz > /dev/null
.venv-deploy/bin/python tools/compare_replay.py --record outputs/robot_logs/<run> \
  --motion data/motions/<clip>.npz --sim simulation=outputs/replays/<clip>_simulation.npz \
  --video outputs/replays/<run>.mp4          # or .gif; --view opens a window (mjpython on macOS)
```

Each robot is put on the reference's pose at the moment its policy took over, as the policy places
the reference. The real robot's joints are the encoders', its pelvis position and heading come from
motion capture and its tilt from the IMU; the rigid body's turn on the pelvis is measured from the
record. It prints how far each pelvis strayed from the reference's. A headless machine needs
`MUJOCO_GL=egl`; an `.mp4` needs `imageio` and `imageio-ffmpeg`, a `.gif` only Pillow.
