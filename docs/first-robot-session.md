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

The robot program runs on the robot's own computer (the G1's Jetson Orin), and everything is
driven from the GPU server over the robot's WiFi with `tools/robot_remote.py`. That tool copies
the code and files there, starts and stops the program, and pulls the records back. Commands
below run on the server from the repository root. The remote's buttons are in
[deployment.md](deployment.md#remote-buttons-of-run_robotpy). The Ethernet flow from a Mac in
the [README](../README.md#run-on-the-robot) still works.

## Safety

- The remote is the emergency stop. Someone holds it whenever the robot moves. B (damping) works
  whatever the network does, because the program runs on the robot itself.
- New policies run with the robot hanging on the gantry.
- The program runs in a tmux session on the robot, so a dropped SSH or WiFi connection does not
  end it.
- `robot_remote.py stop` sends SIGINT. `run_robot.py` then damps the robot, holds the damping
  2 s and exits; SIGTERM and SIGHUP do the same. Nothing in this flow kills the program. If stop
  times out, press B. Never `kill -9` it: the robot would stop getting commands mid-motion.
- Starting and stopping over the network is not an emergency stop.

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

| what | where | goes to (in the robot's checkout) |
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

## 0. Before the session, on the server

1. Log in to the robot with a key, once (it asks for the robot's password one time):

   ```bash
   ssh-copy-id unitree@<robot address>
   ```

   Then, in every shell:

   ```bash
   export MIMIC2REAL_ROBOT=unitree@<robot address>
   export MIMIC2REAL_ROBOT_DIR=<our folder>/mimic2real   # the checkout on the robot, under its home folder
   R="python3 tools/robot_remote.py"
   OUTPUTS=<outputs folder on the server>
   ```

   The robot is shared: keep everything of ours in one folder there. The robot needs tmux
   (`sudo apt install tmux`); `start` refuses without it, since the program would then end with
   the SSH connection.

2. The upstream code the robot needs, once (the patch is the CRC speed-up of the Unitree SDK):

   ```bash
   git submodule update --init --checkout third_party/RoboJuDo-Plus third_party/unitree_sdk2_python third_party/supermimic_mjlab
   git submodule update --init --checkout --depth 1 third_party/cyclonedds
   git -C third_party/unitree_sdk2_python switch -c mac 814556d15970dd2ecf1c9984e845ca02ab07e206
   git -C third_party/unitree_sdk2_python apply "$PWD/patches/unitree_sdk2_python-macos.patch"
   ```

3. Copy the code and build the robot's environment:

   ```bash
   $R push-code
   $R shell -- bash tools/install_robot_env.sh
   ```

   `push-code` copies this checkout's files (tracked, and new ones git does not ignore) plus the
   robot's share of `third_party/` (RoboJuDo-Plus's code and G1 model, the patched SDK, the
   CycloneDDS source and the released checkpoint), about 110 MB, into that folder on the robot.
   It also writes the commits it
   copied to `DEPLOYED` there. Run it again after every code change.
   `tools/install_robot_env.sh` needs internet on the robot and no sudo. It builds CycloneDDS,
   then `.venv-deploy` with Python 3.12 and `tools/robot_requirements.txt` (torch from PyTorch's
   CPU index), and ends by printing `imports ok`; about 1.5 GB in all. uv, its Python and its cache
   stay inside the checkout too (`.uv/`), so deleting the folder removes everything. Run it again
   only when the requirements change or after moving the folder.

4. Copy the policies and the motions:

   ```bash
   $R push $OUTPUTS/onboard_sensors/001/portable_policy policies/official_supermimic_50k
   $R push $OUTPUTS/onboard_sensors/002/portable_policy policies/official_supermimic_100k
   $R push $OUTPUTS/robot_motions/first_session data/motions/first_session
   ```

5. Time the official actor on the robot's computer:

   ```bash
   $R shell -- .venv-deploy/bin/python tools/time_official_actor.py policies/official_supermimic_100k
   ```

   Loading checks the copy against the trainer's actions. The control loop runs at 50 Hz, so the
   call must stay far below 20 ms, also at the 99th percentile. On the G1's Orin both exports
   take 4.0 ms (99th percentile 4.1 ms, the slowest of 2,000 calls 4.5 ms). The first run in
   step 3 records every tick's timing too.

## 1. Motion capture, robot still

1. In Motive, put three or more markers on a rigid part of the pelvis, not in a line, at
   distances that all differ. Stand the robot straight facing Motive's +x, select the markers,
   right-click → Create Rigid Body, and note its Streaming ID. Streaming on, Up Axis Z, meters,
   Rigid Bodies on.
2. Send Motive's stream to the robot. On a machine on Motive's network (Motive's own PC works),
   run the relay, a single standard-library file
   ([deployment.md](deployment.md#motion-capture)):

   ```bash
   python natnet_relay.py --motive <Motive's address> --to <robot address>:1511
   ```

3. Check the stream on the robot:

   ```bash
   $R shell -- .venv-deploy/bin/python tools/watch_mocap.py --body <ID> --relayed --seconds 20
   ```

   The frame rate is steady, few skipped frames, and the yaw reads about 0 facing +x. Compare
   the frames it misses with the relay's own report: the difference is what the WiFi loses.
4. Measure with a tape the pelvis centre's offset from the rigid body's origin (the markers'
   centre): X forward, Y left, in metres. Z comes from the first run.

## 2. The robot on the gantry

```bash
$R shell -- .venv-deploy/bin/python tools/watch_robot_state.py --interface eth0 --seconds 20
```

Check the message rate, gaps, motor temperatures and joints at their limits. This G1 publishes
LowState at 1 kHz; about 5 % of the messages arrive twice with the same tick (counted under
`tick_step` "other"), which does no harm: the program reads the latest state. `eth0` is the
Orin's interface to the robot's internal network, the configs' default; `$R shell -- ip -br addr`
lists the interfaces if it differs (then pass `--net-if` below).

## 3. The released checkpoint (its first run also measures the mount height)

Mark the start position on the floor with tape. Floor space: 1.5 m around the standing motions;
5 m ahead and 1 m to each side for the walks.

```bash
$R start --label released-stand_home -- -c g1_supermimic_motion_real \
  --motion data/motions/first_session/stand_home.npz \
  --mocap-body <ID> --mocap-relayed --mocap-mount <X> <Y> 0
```

`start` asks before it starts the program, which releases the robot's own motion service: the
joints go limp. Then on the remote: Y (default pose), X once it is reached (tracking), B
(damping) after the motion ends, L1+R1+A (exit). From the server, `$R stop` ends the program at
any point (damping first), `$R status` and `$R log --follow` show its console, and `$R attach`
opens the tmux session (detach with Ctrl+B, then D). Only one program runs at a time: `start`
refuses while the session exists. Each run writes its per-tick record to
`outputs/robot_logs/<UTC time>_<config>/` and its console to `outputs/robot_runs/` on the robot;
`$R pull` copies both into the same folders here.

The mount height: in `stand_home` the reference pelvis stands at 0.773 m from frame 200 to 600.
With Z = 0 the record holds the rigid body's height, so after `$R pull`, with any environment
that has numpy and this repository:

```bash
.venv/bin/python - outputs/robot_logs/<that run's folder> <<'EOF'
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

Then play the motions in this order, with the same command, `--motion` and `--label` changed:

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
$R start --label 100k-<motion> -- -c g1_official_supermimic_motion_real \
  --policy-dir policies/official_supermimic_100k --motion data/motions/first_session/<motion>.npz \
  --mocap-body <ID> --mocap-relayed --mocap-mount <X> <Y> <Z> --mocap-stop-on-loss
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
- Repeat with `--policy-dir policies/official_supermimic_50k` and `50k` in the label.

## 5. After the session

Copy the records and console logs back to the server:

```bash
$R pull
```

Each record has, per tick, the joints, the commands, the timing, the motion-capture pose
(`mocap_pos`, `mocap_quat_wxyz`), its age and Motive's frame number, whether a tracked pose was
fresh (`odom_source` 6) and the reference frame the policy tracked (`ref_frame`); the manifest
holds the motion file's SHA-256, its segments and event frames, Motive's latency and skipped
frames. From these come the motion capture's noise, latency, occlusions and calibration offset,
each policy's drift from the reference on the robot, and a replay in simulation for comparison.
