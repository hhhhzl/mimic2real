# First robot session: composite motions with three policies

The robot plays one set of composite reference motions with three policies, while motion
capture tracks its pelvis:

| policy | config | reads the pelvis position |
|---|---|---|
| the released supermimic_mjlab checkpoint | `g1_supermimic_motion_real` | no |
| the official SuperMimic actor with the root-position goal, 100k training iterations | `g1_official_supermimic_motion_real` | yes, from motion capture |
| the same actor after 50k iterations | `g1_official_supermimic_motion_real` | yes |

The session answers two questions: how the three track the composites on the robot, and
what the motion capture really gives (noise, latency, occlusions, the rigid body's offset
from the pelvis). The next training run takes its position-error ranges from these
measurements.

Run everything from the repository root on the Mac, with `.venv-deploy` installed as in the
[README](../README.md#3-sim2real). The remote's buttons are in
[deployment.md](deployment.md#remote-buttons-of-run_robotpy).

## What the simulation predicts

`tools/sim_check.py` played eleven of these composites (three seeds, up to 30 s each) in
RoboJuDo's MuJoCo under robot-like disturbances ([deployment.md](deployment.md#simulation-check)).
Falls out of 33 episodes, and the farthest the pelvis ended from the reference:

| condition | falls 50k / 100k / released | farthest end (m) 50k / 100k / released |
|---|---|---|
| nominal | 0 / 0 / 0 | 2.65 / 1.07 / 1.47 |
| realistic (sensor noise, 15 ms latency, gain errors, motion capture) | 0 / 0 / 1 | 3.40 / 4.84 / 2.84 |
| harsh motion capture only (3 mm, 30 ms, 3 cm and 3° calibration error, a 1 s occlusion) | 6 / 16 / 0 | 6.55 / 5.58 / 1.47 |

- The official actor tracks joints better than the released checkpoint in every condition,
  and in most episodes it ends within a few centimetres of the reference, where the released
  checkpoint ends 0.1–1.5 m off.
- It can walk away: after a dodge, when the reference steps back to its start, it may fall into
  a forward walk and not stop, 2–6 m in 30 s. Its training rewards the pelvis position only
  within about 0.6 m.
- It falls when the motion-capture pose is held through a long occlusion: the goal is then
  computed from a stale position.

So the official actor runs only on the gantry, with `--mocap-stop-on-loss`, and with the
rigid body's offset measured (step 3).

## Files

On the GPU server, after training:

| what | where | goes to (on the Mac) |
|---|---|---|
| 50k export | `<outputs>/onboard_sensors/001/portable_policy/` | `policies/official_supermimic_50k/` |
| 100k export | `<outputs>/onboard_sensors/002/portable_policy/` | `policies/official_supermimic_100k/` |
| composite motions | `<outputs>/robot_motions/first_session/` | `data/motions/first_session/` |

Each export holds `policy_manifest.json`, `policy_weights.npz` (about 45 MB) and
`native_policy_oracle.npz`. Loading checks the weights' SHA-256 and that the network gives the
trainer's recorded actions (`native_policy_oracle.npz`), so a damaged copy stops at once.
`policies/` and `data/` are not tracked.

The composite folder holds 15 `.npz` motions and `index.json` (each file's SHA-256, segments,
event frames and kinematic checks). Copy the whole folder. Every motion starts at RoboJuDo's
default pose (Y puts the robot there, X starts tracking frame 0 with no blend), holds it 1 s,
blends to the start pose in 2 s, and ends holding its last frame.

| group | motions |
|---|---|
| hold | `stand_home` |
| one program from standing | `stand_duck_shallow`, `stand_retreat`, `stand_side_right`, `stand_side_left` |
| phase rate | `stand_side_left_rate_1.2`, `stand_side_left_rate_1.6` (`_1.0` equals `stand_side_left`) |
| joint residual edits | `stand_side_left_joint_edit_0.05`, `stand_side_left_joint_edit_0.10` |
| switch to another program halfway | `stand_retreat_then_duck_shallow`, `stand_side_left_then_side_right` |
| a program inside a walk, then the walk resumes | `walk_duck_shallow`, `walk_side_left` |
| simulation only | `stand_duck_deep`: its left knee reaches 123 % of the speed limit |

## 0. Before the session, on the Mac

1. Update the repository (`onnx` and `onnxruntime`, which the official actor runs on, come with
   RoboJuDo-Plus's requirements):

   ```bash
   git pull
   ```

2. Copy the files. Set the server's SSH login and the folder that holds the training outputs
   once per shell:

   ```bash
   SERVER=<user>@<server address>
   OUTPUTS=<outputs folder on the server>
   mkdir -p policies data/motions
   rsync -av -e ssh $SERVER:$OUTPUTS/onboard_sensors/001/portable_policy/ policies/official_supermimic_50k/
   rsync -av -e ssh $SERVER:$OUTPUTS/onboard_sensors/002/portable_policy/ policies/official_supermimic_100k/
   rsync -av -e ssh $SERVER:$OUTPUTS/robot_motions/first_session/ data/motions/first_session/
   ```

   Without rsync, `scp -r $SERVER:<folder> <new local folder>` does the same; the local folder
   must not exist yet.

3. Run each policy once against the simulated robot. This is the real-time check: the GPU
   server is too slow and too loaded to run the robot program at 50 Hz, the Mac is not.
   `check_deploy_on_dds_sim.py` uses `policies/official_supermimic`, so point that link at the
   export under test:

   ```bash
   M=data/motions/first_session/stand_side_left.npz
   ln -sfn official_supermimic_100k policies/official_supermimic
   .venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo -c g1_official_supermimic_motion_real --motion $M --mocap
   ln -sfn official_supermimic_50k policies/official_supermimic
   .venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo -c g1_official_supermimic_motion_real --motion $M --mocap
   .venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo -c g1_supermimic_motion_real --motion $M --mocap
   ```

   In each printed summary: `fell_under_policy` false, few `frame_drops` with a small
   `max_overrun_ms`, and `mocap.ok` true. If the official actor drops many more frames than the
   released checkpoint, the Mac cannot run it in time: stop there.

## 1. Motion capture, robot still

1. In Motive, put three or more markers on a rigid part of the pelvis, not in a line, at
   distances that all differ. Stand the robot straight facing Motive's +x, select the markers,
   right-click → Create Rigid Body, and note its Streaming ID. Streaming on, Up Axis Z, meters,
   Rigid Bodies on.
2. Check the stream:

   ```bash
   .venv-deploy/bin/python tools/watch_mocap.py --body <ID> --server <Motive's address>
   ```

   The frame rate is steady, few skipped frames, and the yaw reads about 0 facing +x. If the Mac
   cannot reach Motive's network, run `tools/natnet_relay.py` on a machine that can and use
   `--relayed` here and `--mocap-relayed` below
   ([deployment.md](deployment.md#motion-capture)).
3. Measure with a tape the pelvis centre's offset from the rigid body's origin (the markers'
   centre): X forward, Y left, in metres. Z comes from the first run.

## 2. The robot on the gantry

```bash
.venv-deploy/bin/python tools/watch_robot_state.py --interface en7
```

Check the message rate, gaps, motor temperatures and joints at their limits. `en7` stands for
the wired interface; use yours below too.

## 3. The released checkpoint (its first run also measures the mount height)

Mark the start position on the floor with tape. Floor space: 1.5 m around the standing motions;
5 m ahead and 1 m to each side for the walks.

```bash
mkdir -p outputs/robot_runs
caffeinate -i -s .venv-deploy/bin/python -u tools/run_robot.py -c g1_supermimic_motion_real --net-if en7 \
  --motion data/motions/first_session/stand_home.npz \
  --mocap-body <ID> --mocap-server <Motive's address> --mocap-mount <X> <Y> 0 \
  2>&1 | tee -i outputs/robot_runs/$(date +%H%M%S)-released-stand_home.log
```

Buttons: Y (default pose), X once it is reached (tracking), B (damping) after the motion ends,
L1+R1+A (exit). Each run writes its per-tick record to `outputs/robot_logs/<UTC time>_<config>/`.

The mount height: in `stand_home` the reference pelvis stands at 0.773 m from frame 200 to 600.
With Z = 0 the record holds the rigid body's height, so

```bash
.venv-deploy/bin/python - outputs/robot_logs/<that run's folder> <<'EOF'
import sys
import numpy as np
from mimic2real.deploy.tick_recorder import load_record
r = load_record(sys.argv[1])
ok = (r["odom_source"] == 6) & (r["ref_frame"] >= 200) & (r["ref_frame"] < 600)
print("mount Z =", round(0.773 - float(np.median(r["mocap_pos"][ok, 2])), 3))
EOF
```

From here on every run passes `--mocap-mount <X> <Y> <Z>`. The official actor's goal uses the
pelvis height directly, and with the rigid body 10 cm above the pelvis a 20° lean moves the
tracked point 3 cm sideways unless Z is right.

Then play the motions in this order, with the same command and `--motion` changed:

1. `stand_home`
2. `stand_duck_shallow`, `stand_retreat`, `stand_side_right`, `stand_side_left`
3. `stand_side_left_rate_1.2`, `stand_side_left_rate_1.6`
4. `stand_side_left_joint_edit_0.05`, `stand_side_left_joint_edit_0.10`
5. `stand_retreat_then_duck_shallow`, `stand_side_left_then_side_right`
6. `walk_duck_shallow`, `walk_side_left`

The released checkpoint does not read the position, so it is expected to end away from the tape:
in simulation 0.1–1.5 m.

## 4. The official actor: 100k, then 50k, on the gantry only

```bash
caffeinate -i -s .venv-deploy/bin/python -u tools/run_robot.py -c g1_official_supermimic_motion_real --net-if en7 \
  --policy-dir policies/official_supermimic_100k --motion data/motions/first_session/<motion>.npz \
  --mocap-body <ID> --mocap-server <Motive's address> --mocap-mount <X> <Y> <Z> --mocap-stop-on-loss \
  2>&1 | tee -i outputs/robot_runs/$(date +%H%M%S)-100k-<motion>.log
```

- The program does not start without `--mocap-body`, and the policy stops if a tick comes without
  the motion-capture pose. With `--mocap-stop-on-loss`, 0.1 s without a tracked pose damps the
  robot; in simulation both exports fall when a lost pose is held instead.
- Order: `stand_home`, `stand_side_right`, `stand_side_left`, `stand_duck_shallow`,
  `stand_retreat` (the one that walks away most often in simulation),
  `stand_side_left_then_side_right`, then the rates and the edits. The walks only after the
  standing motions come back to the tape.
- Press B when the reference has stopped (the hold after a program) and the robot keeps stepping
  away, more than 0.5 m from the tape: that is the walk-away seen in simulation. If the log says
  `Odometry has no fresh pose`, check the markers before the next run.
- Expected from simulation: the standing motions end within a few centimetres of the tape.
- Repeat with `--policy-dir policies/official_supermimic_50k` and `50k` in the log name.

## 5. After the session

Copy the records and logs back to the server:

```bash
rsync -av -e ssh outputs/robot_logs outputs/robot_runs $SERVER:<session folder on the server>/
```

Each record has, per tick, the joints, the commands, the timing, the motion-capture pose
(`mocap_pos`, `mocap_quat_wxyz`), its age and Motive's frame number, whether a tracked pose was
fresh (`odom_source` 6) and the reference frame the policy tracked (`ref_frame`); the manifest
holds the motion file's SHA-256, its segments and event frames, Motive's latency and skipped
frames. From these come the motion capture's noise, latency, occlusions and calibration offset,
each policy's drift from the reference on the robot, and a replay in simulation for comparison.
