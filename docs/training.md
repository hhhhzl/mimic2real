# Training

The training commands are in the [README](../README.md#2-train). This page covers resuming,
evaluating, the limits of a 16 GB Mac, training on several GPUs, what was changed in
supermimic_mjlab, and how this training differs from the official SuperMimic.

## Resume and evaluate

Run both from `third_party/supermimic_mjlab`, with the environment variables of the README command.

```bash
# continue after an interruption
../../.venv/bin/python scripts/train_supermimic.py --device mps --env-backend mujoco-cpu \
  --manifest src/assets/motions/g1/lafan1_npz/manifest.json --policy-microbatch-size 256 \
  --resume outputs/supermimic/m2_aligned/last.pt --iterations 15000 \
  --eval-interval 1000 --checkpoint-interval 500   # not saved in the checkpoint; the defaults are 100

# all 40 clips, as the trainer's periodic evaluation does
../../.venv/bin/python scripts/evaluate_supermimic.py --env-backend mujoco-cpu --device mps \
  --manifest src/assets/motions/g1/lafan1_npz/manifest.json --checkpoint <run>/policy_best.pt \
  --output <run>/evaluation.json
```

The deployment configs `g1_supermimic_motion_mac` (simulation) and `g1_supermimic_motion_real_mac`
(robot) load `outputs/supermimic/m2_aligned/policy_best.pt`.

## What the Mac run changes

It is supermimic_mjlab's reference recipe with smaller batches and another simulator:

| | reference recipe (GPU) | Mac run |
|---|---|---|
| environments | 4096 | 1024 |
| policy batch | 4096 | 1024, computed in slices of 256 |
| world-model batch | 2048 | 1024 |
| physics | MuJoCo Warp on the GPU | C MuJoCo on CPU threads, stepping the model that mjlab compiles |
| learner | CUDA | PyTorch MPS |

Network widths, horizon, replay capacity per environment, iterations, observation and reference
stay the same. The checkpoint therefore has the same kind, schema, reference layout
(`full_body_268`, 2680 wide), torso-anchor input and actor tensors, and RoboJuDo-Plus loads it
unchanged.

The CPU environment (`mimic2real/backends/mujoco_cpu/supermimic_env.py`) is the same task code,
copied line by line; a test fails when the upstream files change. It differs only where it touches
the simulator:

- Physics runs in float64 C MuJoCo on the exported model.
- The startup randomization (foot friction, torso center of mass, with `mj_setConst` per world as
  mjlab's `set_const` does) and the encoder bias drawn at every reset come from the same
  distributions and the same generators.
- Diverged physics raises `FloatingPointError`.
- Two shortcuts only save work: a reset computes observations for the reset worlds only, and a
  reset inside `step()` skips the policy inputs that `step()` rebuilds anyway.

## Memory and time on a 16 GB M2

- Imagining all 1024 trajectories at once at full widths needs more than 9.3 GiB on MPS. It fails
  at the watermark, or the Mac swaps. With `--policy-microbatch-size 256` the run uses 7.6 GiB on
  MPS (2.6 GiB of it is the replay buffer) plus about 3 GB on the CPU side. Slices of 512 are no
  faster and pushed the Mac into swap.
- The watermark variables turn an oversized configuration into an MPS out-of-memory error instead
  of swapping. Other apps can still push the system into swap: Docker Desktop's VM grew to 2 GB
  during these measurements. Watch `sysctl vm.swapusage` and the Pageouts line of `vm_stat`;
  iteration times of 15 s and more mean the Mac is swapping.
- An iteration is GPU compute. Per 256-trajectory slice, imagination takes 0.44 s forward, and the
  backward pass plus the 20 critic updates take 0.75 s. One world-model batch takes 0.31 s.
  Collection takes 6% of the iteration.
- A smaller configuration (world model 1024×3, actor 1024-512-256-128, no torso anchor) takes 5.3 s
  per iteration instead of 8.4 s, about 22 h for 15,000 iterations. It was only timed, not trained
  to the end.

## Several GPUs in one machine

The patched `train_supermimic.py` runs as several processes under torchrun, one per GPU. The
README has [the command](../README.md#on-an-nvidia-gpu).

**What is shared and what is not.** Each process runs its own simulator, replay buffer and reset
sampler, with its own seed. The world model, actor and critic are the same in every process:

- they start from process 0's weights;
- each optimizer step averages the gradients over the processes, then clips them;
- the running input statistics count the samples of every process.

Process 0 writes the logs, runs the evaluations and saves the inference weights. The metrics
cover all processes: collected transitions and failures are added up, losses are averaged.

**Settings are per process.** `--num-envs`, `--wm-batch-size` and `--policy-batch-size` apply to
each GPU. Divide them by the number of GPUs, and N processes take the same update as one process
with the whole batch, so the learning rate stays. `--capacity` is in steps per environment, so
the replay memory per GPU shrinks with `--num-envs`. Each reset sampler learns only from its own
process's episodes.

**Memory on 16 GB cards.** With 1024 environments per GPU, the replay buffer takes 2.4 GiB. On the
Mac, the full-width networks with `--policy-microbatch-size 256` took 7.6 GiB in total, replay
included. The MuJoCo Warp simulation needs more on top of that. None of this has been measured on
an NVIDIA card.

**Files and resuming.** Every process saves its own resumable state: `last.pt` for process 0,
`last.rank1.pt` and so on for the others, and the same for `iteration_*.pt`. To resume, run the
same torchrun command with `--resume <run>/last.pt`; it needs the same number of processes. The
simulator logs and any failure reports are kept per process as well (`simulator.rank1.log`).

**Waiting for evaluations.** While process 0 evaluates or saves, the other processes wait.
`--distributed-timeout-minutes` (default 120) must be longer than the longest evaluation, or the
run stops.

**Status.** `tests/test_multi_process_training.py` checks this with two CPU processes (gloo):

- two processes that each take half the batch make the same update as one process with the
  whole batch, gradient clipping included;
- after a short training run and a resume, both processes hold identical networks, optimizer
  states and statistics, and different replay data.

The functions live in `mimic2real/distributed.py` (`tests/test_distributed.py` checks them on
their own with two gloo processes); the patched trainer's `src/tasks/supermimic/distributed.py`
re-exports them, so another trainer can use the same code. `narrow_to_local_gpu()` makes each
process see only its own GPU, as cuda:0, which avoids MuJoCo Warp placing work on the first
visible GPU; the patched trainer does not call it yet.

NVIDIA GPUs use NCCL instead, and that path has not been run yet. On the first run, check with
`nvidia-smi` that each process sits on its own GPU. On a Mac, `torchrun --standalone` can hang while
it resolves the computer's `.local` name; pass `--master-addr 127.0.0.1` instead.

## Changes to supermimic_mjlab

They live on the local branch `mac` and are saved as `patches/supermimic_mjlab-mac.patch`.

| where | change | reason |
|---|---|---|
| `src/tasks/supermimic/env_backend.py` (new) | `--env-backend mjlab\|mujoco-cpu`, `--sim-threads`, `make_env` | choose the simulator; `mjlab` stays the default |
| `scripts/train_supermimic.py`, `scripts/evaluate_supermimic.py` | build environments through `make_env`, periodic evaluation included; `physics_backend` in `config.json`; MPS availability check | use the chosen simulator everywhere and record it |
| `scripts/train_supermimic.py`, `rl/online_training.py` | `--policy-microbatch-size`: the actor update imagines the policy batch in slices and adds up their gradients before one clipped optimizer step | the 1024-trajectory graph needs more than 9.3 GiB; slices give the same update (`tests/test_policy_microbatch.py`) |
| `models/normalization.py` | on MPS, RunningNorm keeps mean, var and count on the CPU and normalizes with an FP32 device copy of the mean | MPS has no float64; statistics and checkpoints stay bit-identical to CPU |
| `rl/imagination.py` | on MPS, the critic loss divides by the largest error before squaring | upstream sums the squares in float64 to avoid FP32 overflow |
| `rl/online_training.py` | MPS generator in the saved RNG state; the rare float64 gradient-norm path uses host copies; `mps_driver_memory_gib` in the metrics | exact resume; float64; memory watch |
| `rl/evaluation.py` | float64 evaluation sums stay on the CPU in MPS runs | float64 |
| `src/tasks/supermimic/distributed.py` (new), `scripts/train_supermimic.py`, `rl/online_training.py`, `rl/training_runner.py`, `models/normalization.py` | training on several GPUs with torchrun: per-process seeds and checkpoints, averaged gradients, merged running statistics, process 0 logs and evaluates | upstream trains on one GPU only ([above](#several-gpus-in-one-machine)) |

The patched code has not been run on CUDA.

## Differences from the official SuperMimic

supermimic_mjlab is an independent reimplementation of SuperMimic, not a copy of
[the official code](https://github.com/HybridRobotics/supermimic). The method is the same. The
training setup is not, and checkpoints cannot be exchanged. Compared here: official commit
`278681ec` with its default configuration, and supermimic_mjlab `9e65cb0a7db4` with its reference
recipe.

**The same**

- A world model trained on 8-step windows; an actor trained by backpropagating through 32-step
  imagined rollouts, with survival masking and a critic bootstrap.
- Discount 0.99, GAE 0.95, learning rate 2e-4, 4096 environments, policy batch 4096, ten
  world-model batches of 2048 per update, network widths.
- The BeyondMimic reward terms and weights, the failure thresholds (0.25 height, 0.8 tilt),
  return-based reset sampling, and the three randomizations (foot friction, torso center of mass,
  encoder bias).
- mjlab with MuJoCo Warp as the simulator.

**Different**

| | official SuperMimic | supermimic_mjlab |
|---|---|---|
| world model predicts | 35 velocity increments; pose is integrated analytically | 70 pose and velocity increments |
| termination during imagination | computed from the predicted state, softened | learned network |
| actor observation | one 68-D state that includes root height and linear velocity | 10 frames × 99-D of onboard sensor signals and the torso orientation error |
| reference window | 10 frames spaced 5 steps: 0.9 s ahead, 640-D | 10 consecutive full-body frames: 0.18 s ahead, 2680-D |
| optimizer | Muon on hidden layers plus Adam, per-element gradient clipping | Adam with a cosine learning-rate schedule |
| network details | LayerNorm and GELU | ELU actor with input normalization |
| exploration noise while collecting | none | 0.1 on actions |
| precision | bf16 with CUDA graphs | fp32 |
| policies per network | several encoders (motion, velocity) sharing one decoder | one encoder per checkpoint |

**What it means for the robot.** The official default actor reads root height and linear velocity.
A G1 does not measure these, so that actor needs a state estimator. The official code has a
sensor-only mode for hardware (`--runner.actor-obs proprio`), and exports ONNX only in that mode.
supermimic_mjlab uses onboard signals from the start, which is why its checkpoints run on the robot
without odometry.
