# Results and measurements

Everything here was measured on a MacBook Pro M2 (10-core GPU, 16 GB) and a 29-DoF Unitree G1.
"Released" is supermimic_mjlab's `checkpoints/best/policy_best.pt`. "Mac" is the checkpoint trained
with this repository (`outputs/supermimic/m2_aligned`, best at iteration 14,000). The two sections on
the joint-limit clamp and on four more trackers are from the first session with the composite motions
(2026-12-24, the program on the robot's own computer) and from a Linux server.

## Robot session of 2026-12-15

The gantry rope was attached in every run. Logs are in `outputs/robot_runs/` (not tracked).

Runs that reached the policy:

| log | policy | motion | time under the policy | ended by |
|---|---|---|---|---|
| `163557` | Kyrie, iteration 180,000 | walk1_subject1 | 16.8 s (840 frames) | operator pressed B |
| `164316` | released | walk1_subject1 | 61.7 s | link dropped, damping |
| `170225` | released | walk1_subject1 for 12 s, then stand | 41.4 s | link dropped, damping |
| `170815` | Mac | walk1_subject1 for 12 s, then stand | 78.7 s | operator pressed B |
| `171851` | Mac | dance2_subject5 | 52.1 s | link dropped, damping |
| `172627` | Mac | dance2_subject3 | 65.3 s | link dropped, damping |

Runs that did not:

| log | what happened |
|---|---|
| `162443` | released checkpoint loaded; default-pose test only |
| `162921` | Kyrie: start refused, left shoulder roll 0.534 rad from the first frame (limit 0.150) |
| `163251`, `163546`, `164006`, `164020`, `170752` | the network interface could not be opened |
| `171138`, `171227` | Mac, dance2_subject5: link dropped in the default pose, before the policy started |

Kyrie's run used `--skip-start-pose-check`. The synthetic squat and sway clips have not been run on
the robot.

## Sim-to-real gap

The robot logs hold events, not joint states. The only per-step signal they keep is the
`Clamped Unitree PD targets` warning, so robot and simulation are compared by how often and how far
PD targets exceed the joint limits, with the same checkpoint, clip and length.

| motion | robot | simulation |
|---|---|---|
| walking (walk1, 61.7 s) | 50.6 warnings/min; largest overshoot per 10 s 0.1 to 0.43 rad | 49.6 to 50.6 per min; 0.14 to 0.46 rad |
| standing after walk1's first 12 s | clamping goes on for about 8 s (released, ankle pitch up to 0.84 rad beyond the limit) and about 40 s (Mac, a steady right ankle roll at −0.31 for 12 s) | stops within 2 s |
| dance2_subject3, 40 to 65 s | 1.07 to 1.34 rad | 0.53 to 0.61 rad unclamped, 0.65 to 1.25 rad clamped |

Walking matches. Standing still and dancing show a gap, mostly at the ankles. The gantry rope may
have contributed to the standing result; these logs cannot separate the two. None of the simulated
replays falls, clamped or not. Training's position actuators have no control limits, so clamping
exists only in deployment; the next section has what it costs.

## Torque lost to the joint-limit clamp

A PD target cut at the joint limit gives less torque than the policy asked for, even when the joint is
far from the limit ([deployment.md](deployment.md#pd-targets-beyond-the-joint-limits)).

**On the robot**, from the tick records of 2026-12-24 (target before and after the clamp, measured
joints, commanded gains; torques cut at the motors' limits):

| policy | motions | ticks with a target cut | the ankles' lost torque |
|---|---|---|---|
| released | ducks, retreats and side steps from a stand (10 runs) | 5 to 16% | 4 to 12 N·m on average where cut, at most 31 of 50 |
| released | walks with a dodge (3 runs) | 30 to 66% | 9 to 11 N·m, at most 30 |
| official SuperMimic, 50k and 100k iterations | side steps and a walk (5 runs) | 17 to 72% | 7 to 11 N·m, at most 45 |

The ankle pitch lost the most, and in at most 2% of its cut ticks was the joint itself within 0.03 rad of its
limit. (The official policies ran with a rigid body turned 46° on the pelvis, which made them push harder.)

**In simulation**, `tools/sim_check.py` on 11 motions (stand, dodges, walks with a dodge, a LAFAN1 walk and a
dance, up to 30 s), 3 seeds each, `--joint-targets clamp` → `approach`. Drift is the pelvis's horizontal
distance from the reference, its largest in an episode:

| policy | condition | falls of 33 | joint error (rad) | drift (m), median / worst |
|---|---|---|---|---|
| released supermimic_mjlab | nominal | 0 → 0 | 0.089 → 0.082 | 0.36 / 1.5 → 0.28 / 0.6 |
|  | realistic | 1 → 2 | 0.094 → 0.086 | 0.52 / 2.9 → 0.36 / 1.0 |
|  | harsh | 10 → 9 | 0.098 → 0.091 | 0.76 / 2.8 → 0.60 / 1.6 |
| official SuperMimic, 100k iterations | nominal | 0 → 0 | 0.065 → 0.055 | 0.38 / 2.1 → 0.18 / 0.4 |
|  | realistic | 0 → 0 | 0.067 → 0.059 | 0.32 / 5.4 → 0.25 / 0.5 |
|  | harsh | 4 → 1 | 0.087 → 0.064 | 0.95 / 5.4 → 0.46 / 1.2 |
| MimicNow | nominal | 0 → 0 | 0.051 → 0.048 | 0.42 / 1.7 → 0.23 / 0.4 |
|  | realistic | 0 → 0 | 0.055 → 0.050 | 0.56 / 2.0 → 0.33 / 0.6 |
|  | harsh | 6 → 3 | 0.064 → 0.056 | 0.99 / 3.4 → 0.52 / 2.4 |
| BlinkMimic 2 | nominal | 0 → 0 | 0.051 → 0.050 | 0.46 / 2.0 → 0.32 / 0.8 |
|  | realistic | 0 → 0 | 0.053 → 0.050 | 0.50 / 3.1 → 0.41 / 1.3 |
|  | harsh | 13 → 1 | 0.064 → 0.055 | 0.84 / 3.2 → 0.59 / 1.9 |
| PartyMimic | nominal | 0 → 0 | 0.025 → 0.022 | 1.30 / 3.8 → 0.39 / 0.9 |
|  | realistic | 0 → 0 | 0.028 → 0.023 | 0.98 / 7.1 → 0.51 / 0.9 |
|  | harsh | 14 → 5 | 0.043 → 0.029 | 1.53 / 5.3 → 0.92 / 2.7 |

- Every policy tracks better and strays less with `approach`; the runs that wandered off 2 to 7 m under the
  clamp are gone except in `harsh`. The released checkpoint gains least, in falls nothing.
- Joints spend less time at their limits, not more (within 0.01 rad, share of the ticks, 11 motions, one seed):
  released 4.0 → 0.6%, official 0.8 → 0.7%, PartyMimic 0.6 → 0.4%; under `harsh` 8.0 → 3.5%, 4.7 → 1.3%,
  4.1 → 1.7%. `approach` still cuts 0.1 to 2% of the ticks, the clamp 28 to 56%.
- Without any limit (`free`) one side step gave the same numbers as `approach`: the pull towards a limit only
  matters when the joint arrives there.
- The official policy also stands a wrongly calibrated rigid body better: turned 46° as in the first session, the
  dodges from a stand end 0.06 m from the reference (median) instead of 1.1 m. Walks still end 1.7 m off (2.6 m).
- Not yet tried on the robot. There the motors' own limits and the ankles' temperature have to be watched.

## Four more trackers in simulation

The table above has the public policies of MimicNow (`mimicnow_seed0.pt`), PartyMimic (`g1_mlp.pt`) and
BlinkMimic 2 (`blinkmimic2_seed1.pt`) beside the released checkpoint and an official SuperMimic policy that
also reads the pelvis position. With `approach`:

- **Nobody falls** without disturbances, and only the released checkpoint under `realistic` (2 of 33). Under
  `harsh` BlinkMimic 2 and the official policy fall once, MimicNow 3 times, PartyMimic 5, the released
  checkpoint 9.
- **Joints:** PartyMimic is closest by far, 0.022 rad against 0.048 to 0.082.
- **Position:** the four policies that do not read where they are end 0.14 to 0.34 m (median) from the
  reference without disturbances, the official one 0.03 m.
- One seed of each method's weights, and motions none of them was selected for; the differences between
  MimicNow and BlinkMimic 2 are small.

## Simulation, all 40 LAFAN1 clips

Same evaluator for both: supermimic_mjlab's `evaluate_supermimic.py` with `--env-backend mujoco-cpu`.

| | released | Mac |
|---|---|---|
| clips completed | 40/40 | 39/40 |
| normalized return | 0.849 (supermimic_mjlab reports 0.851) | 0.825 |
| body position error | 3.81 cm | 4.35 cm |
| body orientation error | 0.139 rad | 0.176 rad |

Mac is better on 9 clips and worse on 31, median −0.013. It falls in dance1_subject1 at step 5,353;
the largest losses are the fallAndGetUp clips (−0.07 to −0.14).

## Policies in RoboJuDo-Plus's simulator

RoboJuDo's G1 model is not the training scene, so this is a sim-to-sim check. Full-length clips;
ONNX on the CPU takes 2.0 ms per control step.

| clip | released | Mac |
|---|---|---|
| walk1_subject1 | completes | completes |
| jumps1_subject2 | completes | completes |
| dance1_subject1 (131 s) | completes | falls at step 1,578 |
| run1_subject2 | falls at step 2,641 | falls at step 3,281 |
| fallAndGetUp1_subject1 | falls at step 4,501 | falls at step 486 |
| synthetic squat (3 × 0.10 m, 60 s) | completes; pelvis down to 0.69 m (reference 0.66 m) | completes; 0.70 m |
| synthetic sway (2 × ±0.05 m, 72 s) | completes | completes |

In the squat the tilt stays below 8.6°, in the sway below 2.2°. In the sway the pelvis moves 0.10 m
sideways against 0.12 m in the reference. Neither clip makes the robot step: feet lift at most 4 mm
and slide 3 to 4 cm over the whole clip.

## Real-robot programs on the simulated robot

60 s of walk1_subject1 after the gantry is released, unless noted.

| program | result |
|---|---|
| `run_robot.py`, released (6 runs) | no fall; 83 to 90 Hz commands, 0 CRC rejects. Longest gap under the policy 34 to 79 ms, each run's longest at the same moment as a 24 to 67 ms stall of the simulator itself. Controller loop overran by at most 26 ms; its 100 ms watchdog never fired |
| `run_robot.py`, Mac (4 runs, 2 released runs alongside) | no fall; 89.5 to 90.4 Hz commands, 0 CRC rejects, no warnings. Longest gap 36 to 46 ms (released 39 to 40 ms that day). Pelvis never below 0.61 m. Ankle targets are clamped to RoboJuDo's ±0.52 / ±0.26 rad limits about once a second with either checkpoint |
| `run_robot.py`, Mac, synthetic squat, 25 s | no fall; pelvis down to 0.68 m; 92.5 Hz commands, no warnings. Ankle targets clamped 3 times in the first 2 s after release, not during the squats |
| supermimic_deploy (Kyrie) | no fall; 498 Hz commands, longest gap 38 ms |
| `check_unitree_env_safety.py` | 16/16 pass; stale command → damping after 80 to 88 ms (timeout 100 ms); stale state detected after 25 to 31 ms |

## Training on the Mac

| run | result |
|---|---|
| README command, 15,000 iterations (`m2_aligned`) | 33.9 h wall clock, 7.9 s per iteration on average, at most 7.63 GiB on MPS; 92 iterations over 15 s, mostly checkpoint saves. Evaluation: 22/40 clips at 1,000, 34/40 at 6,000, 39/40 from 12,000; best at 14,000 |
| the same, when timed beforehand | 8.4 s per iteration: world model 3.0 s, actor and critic 4.8 s, collection 1.0 s every second iteration; 7.6 GiB on MPS |
| world model 1024×3, actor 1024-512-256-128, no torso anchor, timed only | 5.3 s per iteration (1.5 s, 3.3 s, 1.0 s); 5.9 GiB on MPS |
| short run: 256 environments, small networks, 200 iterations | all metrics finite, world-model loss 5.7 → 0.55, 0.83 s per iteration, 2.4 GiB on MPS |
| synthetic learner benchmark, full widths, batch 1024 | policy update 1.55 s, world-model batch 0.20 s; bare networks only, real training is about 2x slower |

## CPU simulator against MuJoCo Warp

| check | result |
|---|---|
| released policy in the original environment, 4 clips × 500 steps | all complete, normalized return 0.89 to 0.97; deterministic run to run |
| open-loop drift, C MuJoCo against Warp, 50 control steps | ≤ 1.1e-4 rad joint position (Warp runs float32) |
| CPU environment, kinematic replay, 40 clips × 256 frames | largest error: position 9.5e-7 m, quaternion 1.2e-7, linear velocity 9.5e-7 m/s, angular velocity 1.9e-6 rad/s |
| CPU environment against the Warp recordings, 50 control steps, open loop | joint position drift 1.1e-4 rad (run1), 1.1e-5 to 2.2e-5 (walk1, fallAndGetUp1, dance1) |
| released policy in the CPU environment, all 40 clips | 130 s with tensors on CPU, 156 s on MPS, per-clip returns within 0.0024 of each other |
| CPU MuJoCo, 1024 worlds | 8.9k / 33.8k / 38.8k control steps/s at 1 / 4 / 8 threads |
| CPU environment, 1024 worlds, training settings, random actions | 23.6k steps/s with tensors on CPU, 16.4k on MPS; physics 33 ms per step, MPS adds 19 ms of small-operation overhead |
| supermimic_mjlab's own tests on CPU, with the patch | 243 passed, 25 skipped, as without it |
