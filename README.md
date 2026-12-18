# mimic2real

Sim2real for humanoid motion-imitation policies: training, simulation checks and deployment on
the robot. It currently covers [supermimic_mjlab](https://github.com/Breezewrf/supermimic_mjlab)
motion trackers on a Unitree G1 29-DoF, trained on an Apple-silicon Mac and deployed through
[RoboJuDo-Plus](https://github.com/chifongip/RoboJuDo-Plus/tree/supermimic).

The checkpoint format is the contract: a model trained here has the same observation,
reference, action and network layout as supermimic_mjlab's, so RoboJuDo-Plus loads it unchanged.
Only the simulator is replaced. Physics runs on CPU MuJoCo threads
(`mimic2real.backends.mujoco_cpu`), using the exact model that mjlab compiles. The learner runs
on torch MPS.

## Layout

```
mimic2real/
  mimic2real/          Python package
    upstream.py            third_party locations and import access to supermimic_mjlab
    backends/mujoco_cpu/   training simulator: model export, batched CPU MuJoCo, SuperMimicEnv on it
    deploy/                RoboJuDo-Plus additions: robot environment for macOS, G1 SuperMimic configs
  tools/               command-line tools: data, parity checks, benchmarks, deployment checks
  tests/               pytest checks of the CPU environment and the learner on MPS
  patches/             local changes to two of the third-party checkouts
  assets/              exported training model (<robot>_supermimic.mjb, .json)
  data/                LAFAN1 CSVs, generated clips, parity recordings (not tracked)
  outputs/             robot logs, DDS simulator runs, comparisons (not tracked)
  third_party/         upstream checkouts as git submodules (see .gitmodules)
    supermimic_mjlab/      training code; local branch `mac` with patches/supermimic_mjlab-mac.patch
    RoboJuDo-Plus/         deployment framework, unmodified
    supermimic_deploy/     reference 29-DoF hardware deployment
    unitree_sdk2_python/   robot DDS SDK; local branch `mac` with patches/unitree_sdk2_python-macos.patch
    unitree_mujoco/        G1 29-DoF robot model for the DDS simulator
    cyclonedds/            CycloneDDS 0.10.2 source
    cyclonedds-install/    CycloneDDS built by tools/install_dds_macos.sh (not tracked)
  .venv/               training environment (uv, pyproject.toml)
  .venv-deploy/        deployment environment (RoboJuDo-Plus requirements)
```

Each submodule points at the upstream commit below. supermimic_mjlab and unitree_sdk2_python need
changes inside their own code. These are not committed in the checkouts: they live in `patches/` and
are applied on a local branch `mac` during setup. `.gitmodules` sets `ignore = dirty` for both, so
`git status` here does not list them. After editing either checkout, run `python tools/save_patches.py`;
`tests/test_patches.py` fails while a patch is out of date. The other checkouts stay unmodified.

| checkout | source | commit |
|---|---|---|
| supermimic_mjlab | Breezewrf/supermimic_mjlab `main` | `9e65cb0a7db4` |
| RoboJuDo-Plus | chifongip/RoboJuDo-Plus `supermimic` | `bc8652a11584` |
| supermimic_deploy | KyrieYoung926/supermimic_deploy `main` | `7e63e3bbd515` |
| unitree_sdk2_python | unitreerobotics/unitree_sdk2_python `master` | `814556d15970` |
| unitree_mujoco | unitreerobotics/unitree_mujoco `main` | `1eb6642e3f3f` |
| cyclonedds | eclipse-cyclonedds/cyclonedds tag `0.10.2` | `9995905bce6c` |

## Setup

```bash
# upstream checkouts (third_party/), then the local training changes on a branch `mac`
git submodule update --init
git -C third_party/supermimic_mjlab switch -c mac
git -C third_party/supermimic_mjlab apply ../../patches/supermimic_mjlab-mac.patch
# macOS only: upstream has terrain.STL and terrain.stl, and the disk can hold just one of them
git -C third_party/unitree_mujoco update-index --skip-worktree unitree_robots/go2w/assets/terrain.STL

# training environment; environments sit in *.nosync folders behind symlinks (see Notes)
uv venv .venv.nosync --python 3.12 && ln -s .venv.nosync .venv
uv sync --python 3.12

# LAFAN1 retargeted to G1 (40 clips), converted to supermimic_mjlab's 50 Hz NPZ format
.venv/bin/python tools/download_lafan.py
(cd third_party/supermimic_mjlab && ../../.venv/bin/python scripts/data/convert_lafan_to_npz.py \
  --robot g1_29dof --input-dir ../../data/lafan1/g1 \
  --output-dir src/assets/motions/g1/lafan1_npz --input-fps 30 --output-fps 50)

# exact training model for the CPU simulator, plus reference trajectories from the original one
.venv/bin/python -m mimic2real.backends.mujoco_cpu.export_model
.venv/bin/python tools/record_parity_baseline.py

# deployment environment
git -C third_party/RoboJuDo-Plus submodule update --init --depth 1 third_party/mujoco_viewer
git -C third_party/RoboJuDo-Plus/third_party/mujoco_viewer apply ../patches/mujoco_viewer.patch
uv venv .venv-deploy.nosync --python 3.12 && ln -s .venv-deploy.nosync .venv-deploy
VIRTUAL_ENV=.venv-deploy uv pip install -r third_party/RoboJuDo-Plus/requirements.txt mujoco==4.1.0 torch==2.15.0
VIRTUAL_ENV=.venv-deploy uv pip install -e third_party/RoboJuDo-Plus -e third_party/RoboJuDo-Plus/third_party/mujoco_viewer
VIRTUAL_ENV=.venv-deploy uv pip install --no-deps -e .

# robot communication: CycloneDDS 0.10.2 from source, unitree_sdk2_python with the macOS patch
tools/install_dds_macos.sh

# reference deployment assets: policy.onnx from the Drive folder linked in its README, then
(cd third_party/supermimic_deploy && ../../.venv-deploy/bin/python scripts/prepare_motions.py \
  --input-dir ../../data/lafan1/g1 --assets assets)
```

The released checkpoint `third_party/supermimic_mjlab/checkpoints/best/policy_best.pt` is part
of the supermimic_mjlab checkout. Do not use `git submodule update --recursive`: it would also
clone RoboJuDo-Plus's C++ packages, which are not used here. After moving a checkout, reinstall
the editable packages of `.venv-deploy` (the `uv pip install ... -e` lines above and
`tools/install_dds_macos.sh`, which rebuilds the CycloneDDS binding for the new location).

## Tools

| command | what it does |
|---|---|
| `python tools/download_lafan.py` | fetch the G1 LAFAN1 retargeting CSVs into `data/lafan1/g1` |
| `python -m mimic2real.backends.mujoco_cpu.export_model` | compile the training scene with mjlab, save it as `.mjb` with joint/actuator mapping and robot constants in `.json`, verify the round trip |
| `python tools/record_parity_baseline.py` | run a policy in the original SuperMimicEnv (Warp on CPU) and save per-step trajectories to `data/parity` |
| `python tools/check_open_loop_parity.py` | replay those actions in C MuJoCo on the exported model and report drift |
| `python tools/bench_sim_throughput.py` | batched CPU MuJoCo control steps per second on the exported model |
| `python tools/bench_learner.py` | synthetic timing of bare MLP updates on MPS; underestimates real training about 2x (see below) |
| `python tools/check_env_replay.py` | write library frames into the CPU environment and compare the tracked bodies it reports (pass: < 1e-4) |
| `python tools/check_env_parity.py` | replay the recorded actions through the CPU environment's own action path and report drift from Warp |
| `python tools/bench_env_throughput.py --device mps\|cpu` | environment steps per second with training settings, physics vs task-math split |
| `.venv/bin/python -m pytest tests` | environment, MPS learner, sliced actor update and saved-patch checks (about 1 min) |
| `.venv-deploy/bin/python tools/robojudo_headless_sim.py -c <config> [--checkpoint <pt>] [--motion <clip>] [--steps N]` | run a RoboJuDo-Plus simulation config without a window; prints a JSON report on stdout (checkpoint iteration, reference width, actor widths, fall step, tracking error, pelvis and foot travel against the reference, PD targets beyond the joint limits sampled the way the robot log samples them, step time) and exits 1 on a fall, with the training failure test. `--clamp-targets` clamps PD targets to the joint limits as `UnitreeSdkEnv` does on the robot; training and RoboJuDo's MuJoCo sim do not |
| `tools/install_dds_macos.sh` | build CycloneDDS, install unitree_sdk2_python with the macOS patch into `.venv-deploy`, verify both |
| `.venv-deploy/bin/python tools/unitree_dds_sim.py` | headless G1 that speaks the robot's low-level DDS interface on `lo0` (see below) |
| `.venv-deploy/bin/python tools/watch_robot_state.py --interface <if>` | read-only first check on the robot: subscribes to LowState, never sends LowCmd; prints rate, gaps, CRC rejects, mode_machine, IMU, motor temperatures and errors, joints at their limits, remote buttons and the motion-switcher mode |
| `.venv/bin/python tools/make_hold_clip.py <clip> --end <s> [--hold <s>]` | cut a reference clip where it stands still and hold that frame, so a run can stop partway (e.g. `walk1_subject1 --end 12`: 3.5 m forward, then standing) |
| `.venv/bin/python tools/make_synthetic_clip.py squat\|sway [--reps N] [--depth m] [--shift m]` | build an in-place clip that LAFAN1 lacks: squats, or a sideways weight shift; feet fixed and flat, centre of mass over the feet, starting and ending in the deploy default pose; writes `data/motions/synthetic_<mode>.npz` and prints foot drift, joint-limit margin and support margin |
| `.venv-deploy/bin/python tools/run_robot.py -c <config> --net-if <if> [--motion <clip>]` | run a RoboJuDo-Plus pipeline on the robot or the DDS simulator (see "Controlling the robot from this Mac") |
| `python tools/save_patches.py [--check]` | save the local changes of supermimic_mjlab and unitree_sdk2_python to `patches/`, or check that they are saved |
| `.venv-deploy/bin/python tools/check_unitree_env_safety.py` | drive `UnitreeSdkEnv` against the DDS simulator and check every command mode and watchdog (16 checks) |
| `.venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo\|kyrie` | run a whole real-robot program against the DDS simulator with a scripted operator: start, default pose, policy, gantry release, stop. Logs and JSON summary in `outputs/sim_runs/` |

## Reference measurements (MacBook Pro M2, 10-core GPU, 16 GB)

| check | result |
|---|---|
| released policy in the original env, 4 clips × 500 steps | all complete, normalized return 0.89 to 0.97; deterministic run to run |
| open-loop drift, C MuJoCo vs Warp, 50 control steps | ≤ 1.1e-4 rad joint position (Warp runs float32) |
| CPU MuJoCo, 1024 worlds | 8.9k / 33.8k / 38.8k control steps/s at 1 / 4 / 8 threads |
| synthetic learner benchmark, full widths, batch 1024 | policy update 1.55 s, world-model batch 0.20 s (bare MLPs only; real training is slower, see "Training on this Mac") |
| CPU environment, kinematic replay, 40 clips × 256 frames | largest error: position 9.5e-7 m, quaternion 1.2e-7, linear velocity 9.5e-7 m/s, angular velocity 1.9e-6 rad/s |
| CPU environment against the Warp recordings, 50 control steps, open loop | joint position drift 1.1e-4 rad (run1), 1.1e-5 to 2.2e-5 (walk1, fallAndGetUp1, dance1) |
| released policy in the CPU environment, all 40 clips | 40/40 succeed, normalized return 0.849 (supermimic_mjlab reports 0.851); 130 s with tensors on CPU, 156 s on MPS, per-clip returns within 0.0024 of each other |
| CPU environment, 1024 worlds, training settings, random actions | 23.6k steps/s with tensors on CPU, 16.4k on MPS; physics 33 ms per step, MPS adds 19 ms of small-operation overhead |
| supermimic_mjlab's own tests on CPU, with the patch | 243 passed, 25 skipped, as without it |
| short training run on MPS: 256 environments, small networks, 200 iterations | all metrics finite, world-model loss 5.7 → 0.55, 0.83 s per iteration, 2.4 GiB on MPS |
| training command above (full widths) | 8.4 s per iteration: world model 3.0 s, actor and critic 4.8 s, collection 1.0 s every second iteration; 7.6 GiB on MPS; about 35 h for 15,000 iterations |
| same with world 1024×3, actor 1024-512-256-128, no torso anchor | 5.3 s per iteration (1.5 s, 3.3 s, 1.0 s); 5.9 GiB on MPS; about 22 h for 15,000 iterations |
| released policy in RoboJuDo-Plus sim, dance1_subject1 (131 s) | no fall; 2.0 ms per control step (ONNX CPU) |
| `check_unitree_env_safety.py` | 16/16 pass; stale command → damping after 80 to 88 ms (timeout 100 ms); stale state detected after 25 to 31 ms |
| RoboJuDo-Plus real-robot config on the DDS simulator, walk1_subject1, 60 s after release (6 runs) | no fall; 83 to 90 Hz commands, 0 CRC rejects; longest gap the simulator saw under the policy 34 to 79 ms, each run's longest at the same moment as a 24 to 67 ms stall of the simulator itself; controller loop overran by at most 26 ms; its 100 ms command watchdog never fired |
| supermimic_deploy on the DDS simulator, walk1_subject1, 60 s after release | no fall; 498 Hz commands, longest gap 38 ms |
| training command above, 15,000 iterations (`outputs/supermimic/m2_aligned`) | 33.9 h wall clock, 7.9 s per iteration on average, at most 7.63 GiB on MPS; 92 iterations over 15 s, mostly checkpoint saves. Evaluation: 22/40 succeed at 1,000, 34/40 at 6,000, 39/40 from 12,000; best at 14,000 (normalized return 0.825) |
| same evaluator, all 40 clips: Mac iteration 14,000 vs released checkpoint | Mac 39/40, return 0.825 (released 40/40, 0.849); Mac better on 9 clips, worse on 31, median −0.013; body position error 4.35 vs 3.81 cm, orientation 0.176 vs 0.139 rad. Mac falls in dance1_subject1 at step 5,353; the largest losses are the fallAndGetUp clips (−0.07 to −0.14) |
| both checkpoints in RoboJuDo-Plus sim (`g1_supermimic_motion[_mac]`), 5 clips, full length | both load unchanged: reference 2680 wide, actor 2048-1024-512-256, ONNX CPU, 2.0 ms per control step. walk1_subject1 and jumps1_subject2: both complete. run1_subject2: both fall (Mac at step 3,281, released at 2,641). fallAndGetUp1_subject1: both fall (Mac at 486, released at 4,501). dance1_subject1: Mac falls at 1,578, released completes. RoboJuDo's G1 model is not the training scene; the released checkpoint, 40/40 in training, falls in 2 of these 5 clips |
| Mac checkpoint on the DDS simulator (`g1_supermimic_motion_real_mac`), walk1_subject1, 60 s after release (4 runs, 2 released runs alongside) | no fall; 89.5 to 90.4 Hz commands, 0 CRC rejects, no warnings; longest gap under the policy 36 to 46 ms (released 39 to 40 ms that day); pelvis never below 0.61 m. Ankle targets are clamped to RoboJuDo's ±0.52 / ±0.26 rad limits about once a second with either checkpoint |
| synthetic clips (`make_synthetic_clip.py`, defaults) in RoboJuDo-Plus sim, both checkpoints, full length | squat (3 reps, 0.10 m, 60 s): no fall; pelvis down to 0.69 (released) / 0.70 m (Mac) against 0.66 m in the reference; tilt ≤ 8.6°. sway (2 reps, centre of mass ±0.05 m, 72 s): no fall; pelvis moves 0.10 m sideways against 0.12 m; tilt ≤ 2.2°. Neither steps: feet lift ≤ 4 mm and slide 3 to 4 cm over the whole clip |
| Mac checkpoint on the DDS simulator, `synthetic_squat`, 25 s after release | no fall; pelvis down to 0.68 m; 92.5 Hz commands, no warnings; ankle targets clamped 3 times in the first 2 s after release, not during the squats |
| robot runs of 2026-12-15 against sim replays (same checkpoint, clip and length), by the `Clamped Unitree PD targets` lines, the only per-step signal the robot logs keep | walking: the same rate and size on the robot as in sim (walk1, 61.7 s: 50.6 lines/min against 49.6 to 50.6, largest overshoot per 10 s 0.1 to 0.43 rad against 0.14 to 0.46). Standing still after walk1's first 12 s: the sim stops clamping within 2 s; the robot kept clamping for about 8 s (released, ankle pitch up to 0.84 rad beyond the limit) and about 40 s (Mac, a steady right ankle roll at -0.31 for 12 s). Dances: the robot's targets exceed sim's unclamped replay (dance2_subject3 40 to 65 s: 1.07 to 1.34 rad against 0.53 to 0.61) and come close to the clamped replay (0.65 to 1.25). No replay falls, clamped or not. Training's position actuators have no control limits, so clamping is a deployment-only difference |

## Training on this Mac

supermimic_mjlab's own scripts train and evaluate. `--env-backend mujoco-cpu` replaces its
SuperMimicEnv with `mimic2real/backends/mujoco_cpu/supermimic_env.py`: the same task code (copied line by line;
a test fails when the upstream files change), stepping the exported mjlab model on C MuJoCo
threads. The learner runs on MPS with only the float64 workarounds listed below.

```bash
cd third_party/supermimic_mjlab
# quit Docker Desktop, browsers and other large apps first; power from the wall
PYTHONPATH=../.. PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 caffeinate -i -s \
../../.venv/bin/python scripts/train_supermimic.py --robot g1_29dof --device mps --env-backend mujoco-cpu \
  --manifest src/assets/motions/g1/lafan1_npz/manifest.json \
  --reference-dim 2680 --world-prediction state_delta \
  --actor-input-normalization --critic-input-normalization --world-model-normalization \
  --motion-anchor-ori-b --amp none --no-compile --seed 0 \
  --num-envs 1024 --capacity 1000 --warmup-steps 32 --wm-only-iters 0 \
  --collect-steps 5 --updates-per-collect 2 --wm-batches 10 --wm-batch-size 1024 \
  --policy-batch-size 1024 --policy-microbatch-size 256 --horizon 32 \
  --critic-epochs 5 --critic-minibatches 4 --learning-rate 2e-4 \
  --world-dims 2048 2048 2048 --actor-dims 2048 1024 512 256 --critic-dims 256 128 \
  --iterations 15000 --eval-interval 1000 --checkpoint-interval 500 \
  --output outputs/supermimic/m2_aligned

# after an interruption: same environment variables, then
../../.venv/bin/python scripts/train_supermimic.py --device mps --env-backend mujoco-cpu \
  --manifest src/assets/motions/g1/lafan1_npz/manifest.json --policy-microbatch-size 256 \
  --resume outputs/supermimic/m2_aligned/last.pt --iterations 15000 \
  --eval-interval 1000 --checkpoint-interval 500   # not saved in the checkpoint; the defaults are 100

# all 40 clips, as the trainer's periodic evaluation does
../../.venv/bin/python scripts/evaluate_supermimic.py --env-backend mujoco-cpu --device mps \
  --manifest src/assets/motions/g1/lafan1_npz/manifest.json --checkpoint <run>/policy_best.pt
```

This is supermimic_mjlab's reference recipe with 1024 instead of 4096 environments, a policy
batch of 1024 instead of 4096 and a world-model batch of 1024 instead of 2048. Network widths,
horizon, replay capacity per environment, iterations, observation and reference stay the same,
so the checkpoint loads in RoboJuDo-Plus like the released one: same kind, schema, reference
schema (`full_body_268`, 2680 wide), torso-anchor input, actor widths, and 30 actor tensors with
the same names, shapes and dtypes. The run took 33.9 h; results are in "Reference
measurements". The configs `g1_supermimic_motion_mac` (simulation) and
`g1_supermimic_motion_real_mac` (robot) use its `policy_best.pt`. The run's `config.json` records
the manifest's absolute path from before the checkout moved into `third_party/`; the commands
above pass `--manifest` explicitly.

Changes to supermimic_mjlab (branch `mac`, saved as `patches/supermimic_mjlab-mac.patch`):

| where | change | reason |
|---|---|---|
| `src/tasks/supermimic/env_backend.py` (new) | `--env-backend mjlab\|mujoco-cpu`, `--sim-threads`, `make_env` | choose the simulator; `mjlab` stays the default |
| `scripts/train_supermimic.py`, `scripts/evaluate_supermimic.py` | build environments through `make_env`, periodic evaluation included; `physics_backend` in `config.json`; MPS availability check | |
| `scripts/train_supermimic.py`, `rl/online_training.py` | `--policy-microbatch-size`: the actor update imagines the policy batch in slices and adds up their gradients before one clipped optimizer step | the 1024-trajectory graph needs more than 9.3 GiB; slices give the same update (`tests/test_policy_microbatch.py`) |
| `models/normalization.py` | on MPS, RunningNorm keeps mean, var and count on the CPU and normalizes with an FP32 device copy of the mean | MPS has no float64; statistics and checkpoints stay bit-identical to CPU |
| `rl/imagination.py` | on MPS, the critic loss divides by the largest error before squaring | upstream sums the squares in float64 to avoid FP32 overflow |
| `rl/online_training.py` | MPS generator in the saved RNG state; the rare float64 gradient-norm path uses host copies; `mps_driver_memory_gib` in the metrics | exact resume; float64; memory watch |
| `rl/evaluation.py` | float64 evaluation sums stay on the CPU in MPS runs | float64 |

The CPU environment differs from mjlab's only where it touches the simulator. Physics runs in
float64 C MuJoCo on the exported model. The startup randomization (foot friction, torso COM,
with `mj_setConst` per world as mjlab's `set_const` does) and the encoder bias drawn at every
reset come from the same distributions and the same generators. Diverged physics raises
`FloatingPointError`. Two shortcuts only save work: a reset computes observations for the reset
worlds only, and a reset inside `step()` skips the policy inputs that `step()` rebuilds anyway.

Memory and time on this Mac (16 GB):

- Imagining all 1024 trajectories at once at full widths needs more than 9.3 GiB on MPS. It
  fails at the watermark, or the Mac swaps. With `--policy-microbatch-size 256` the run uses
  7.6 GiB on MPS (2.6 GiB of it is the replay buffer) plus about 3 GB on the CPU side.
  Slices of 512 are no faster and pushed the Mac into swap.
- The watermark variables turn an oversized configuration into an MPS out-of-memory error
  instead of swapping. Other apps can still push the system into swap: Docker Desktop's VM grew
  to 2 GB during these measurements. Watch `sysctl vm.swapusage` and the Pageouts line of
  `vm_stat`; iteration times of 15 s and more mean the Mac is swapping.
- An iteration is GPU compute. Per 256-trajectory slice, imagination takes 0.44 s forward, and
  the backward pass plus the 20 critic updates take 0.75 s. One world-model batch takes 0.31 s.
  Collection takes 6% of the iteration.

## Controlling the robot from this Mac

Both `UnitreeSdkEnv` (`mimic2real/deploy/unitree_env.py`) and supermimic_deploy talk to the robot
over DDS with unitree_sdk2_python. RoboJuDo-Plus's C++ backend `UnitreeCppEnv` does not build on macOS.

```bash
# robot connected by Ethernet; find the interface that has the 192.168.123.x address
ifconfig | grep -B4 192.168.123
# RoboJuDo-Plus remote: A passive, B damping, Y default pose, X policy, L1+R1+A stop
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7
# another reference clip: a LAFAN1 name or a .npz path
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7 --motion dance2_subject5
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real_mac --net-if en7 --motion data/motions/synthetic_sway.npz
```

Before running on the robot:

- The robot hangs on the gantry. With `act` (the env default), starting the program releases
  the robot's sport mode through the motion switcher, and the joints go passive.
- Power the Mac from the wall and run nothing else on it. On battery, macOS timers wake
  late by up to 10 ms even with the sliced sleeps below, and up to 25 ms without them.
- Even on wall power, with the simulator also running, this Mac paused all processes at once
  for 25 to 65 ms a few times a minute (garbage collection ruled out). That stays inside the
  100 ms command timeout. Measure it again with only the controller running, during the
  read-only state test on the robot.
- Use a wired interface. `--net-if` overrides the config's `eth0`.
- Every LAFAN1 clip starts in a T-pose. supermimic_deploy refuses to start when a joint is
  more than 0.15 rad from the first frame, and the raised arms sag about 0.4 rad under PD,
  so expect it to refuse unless `--skip-start-pose-check` is given.

What was added or changed for macOS, with the reason for each:

| where | change | reason |
|---|---|---|
| `patches/unitree_sdk2_python-macos.patch` | `RecurrentThread` falls back to a deadline loop with sliced sleeps | the timerfd module is Linux-only, so the import fails |
| same | CRC computed with zlib (same result) | the per-bit Python loop takes 1.1 ms per message, zlib takes 3.4 µs |
| `mimic2real/deploy/unitree_env.py` | RoboJuDo-Plus's `UnitreeEnv` rewritten to follow `UnitreeCppEnv`: PD targets clamped to the joint limits, writer thread at the control rate, passive / damping / position command modes, command watchdog, stale-state and non-finite checks, LowState CRC check, `mode_machine` from LowState, motion-switcher release | the upstream Python env lacks the four-mode pipeline API and every safety check; its clamp is commented out |
| `tools/run_robot.py` | RoboJuDo-Plus's `scripts/run_pipeline.py` with sliced sleep in the main loop; `gc.freeze()` after building the pipeline; `--net-if`; `--motion` | `time.sleep` wakes up to 25 ms late; full garbage collections paused the command writer for 20 to 70 ms |
| `mimic2real/deploy/g1_supermimic_cfg.py` | `g1_supermimic_motion_real`: released checkpoint, four-mode remote mapping, 100 ms command and state timeouts | real-robot config for the Python env |
| same | `g1_supermimic_motion_mac`, `g1_supermimic_motion_real_mac`: the same configs with the checkpoint trained on this Mac | |

### The DDS simulator

`tools/unitree_dds_sim.py` replaces the robot on the loopback interface, so the deployment
programs run unchanged. It publishes LowState at 500 Hz with a valid CRC, applies each LowCmd as
motor-side PD at every physics step, answers the motion switcher and holds the torso on a
gantry rope until `band_off`. The model is unitree_mujoco's, not the training scene, so a run is
also a sim-to-sim check.

```bash
# terminal 1: the robot; type remote buttons and gantry actions, one per line
.venv-deploy/bin/python tools/unitree_dds_sim.py --duration 600 --stdin-events
#   y   x   band_off   l1+r1+a   quit
# terminal 2: the controller, as on the robot
.venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if lo0
```

At exit it prints a JSON report: fall time, command rate and the longest gap per command kind,
CRC rejects and motion-switcher calls.

## Notes

- The virtual environments live in `.venv.nosync` and `.venv-deploy.nosync`, with `.venv` and
  `.venv-deploy` as symlinks. This folder is on the iCloud-synced Desktop, and iCloud sets the
  macOS hidden flag on every file inside a folder whose name starts with a dot, within about 15 s.
  Python 3.12 skips `.pth` files with that flag, so editable installs (`mimic2real`,
  `robojudo`, `mujoco_viewer`, `unitree_sdk2py`) stopped importing with `ModuleNotFoundError`
  and `chflags nohidden` was undone within seconds. iCloud leaves `*.nosync` folders alone, and
  their contents are not uploaded. When creating an environment, create the `.nosync` folder and
  the symlink first, then `chflags -R nohidden` it if it was ever under a dot name.
- Compiled model names carry mjlab's `robot/` prefix. Actuators are not in joint order, so map
  joint-ordered targets with `actuator_of_joint` from the JSON file.
- mjlab state vectors give every velocity in the world frame, but a MuJoCo free joint stores its
  angular velocity in the body frame. `mimic2real/backends/mujoco_cpu/robot_model.py` converts between the two.
- PD target = `default_q + action_scale * action - encoder_bias`, as in mjlab's
  JointPositionAction. Training gains, effort limits, action scale and default pose equal
  RoboJuDo-Plus's G1 SuperMimic deployment presets.
