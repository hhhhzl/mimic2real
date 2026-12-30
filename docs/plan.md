# Plan: a sim2real tool for humanoid whole-body controllers

Survey date: 2026-12-18. Numbers marked "reported" come from each project's own documentation and
were not reproduced here. Numbers marked "measured" were measured in this repository.

## 1. Goal

Anyone with a whole-body controller (WBC) for a humanoid should be able to reach a real robot
through the same few steps, whether the policy was trained here or somewhere else.

| user | wants to | gets |
|---|---|---|
| has motion data, no pipeline | train a WBC on an NVIDIA GPU or a Mac | a training recipe that ends in a deployable policy |
| has their own training pipeline | put their policy on a robot | an import step, checks that find mismatches, and the robot runtime |
| wants a released controller (SONIC, BlinkMimic, ...) | try it on their robot | an importer for that format |

**First scope:** motion-tracking policies on the 29-DoF Unitree G1, with joint position targets at
50 Hz. **Later:** velocity commands, teleoperation, other robots, running on the robot's onboard
computer.

**Not planned:** a training framework of our own, a retargeting tool, or copies of upstream
trainers. Good ones exist, and they change every few weeks.

## 2. The main decision: share the policy format, not the training code

Training code cannot be shared across these projects. supermimic_mjlab needs mjlab 1.2.0 and
BlinkMimic needs 1.6.0 or newer. SONIC trains in Isaac Lab, XMimic in JAX, the fast Mac trainers in
MLX. What they produce is nearly identical: a small network that reads joint and IMU signals plus a
reference motion, and outputs 29 joint targets 50 times a second.

So the fixed point of this project is the exported policy. We call it a **policy bundle**: a folder
with the network and a description of exactly what goes in and what comes out.

```
 trained here                                trained elsewhere
 supermimic_mjlab   BlinkMimic   MLX (Mac)   BeyondMimic   SONIC   your pipeline
        │               │            │            │          │           │
        └──── export ───┴────────────┘            └───────── import ─────┘
                        │                                    │
                        └───────────► policy bundle ◄────────┘
                                            │
              check ──► simulate ──► simulated robot ──► real robot ──► compare with sim
```

Everything to the right of the bundle is written once. Adding a method means writing one importer.

## 3. Where we are

| part | today | missing |
|---|---|---|
| Training on a Mac | supermimic_mjlab on CPU MuJoCo and MPS; 39/40 clips in 33.9 h on an M2 16 GB (measured) | a faster trainer; others reach similar scores in well under an hour on bigger Macs |
| Training on NVIDIA | upstream's command; several GPUs of one machine with our patch | the patch has run only on the CPU, the multi-GPU part as two processes |
| Policies on the robot | released supermimic_mjlab, Mac-trained, Kyrie, official SuperMimic; MimicNow, PartyMimic, BlinkMimic and XMimic load too, not yet run on the robot | each format needs its own loader and config; Kyrie's uses a separate program |
| Robot control from a Mac | working: safety checks, watchdogs, remote control | per-step recording, a stable network link |
| Checks before the robot | headless simulation, simulated robot over DDS | a test that a policy's inputs are built as in training |
| Robot results | 6 runs, no falls; 4 ended when the link dropped | joint-level comparison with simulation |

## 4. Survey

### 4.1 Trainers and policies

| project | trains on | reported training time | weights | real robot | code license | role here |
|---|---|---|---|---|---|---|
| [supermimic_mjlab](https://github.com/Breezewrf/supermimic_mjlab) | NVIDIA; Mac with our patch | 4 h, RTX A6000 | yes | G1 23-DoF by its authors, 29-DoF here | Apache-2.0 | in use |
| [SuperMimic](https://github.com/HybridRobotics/supermimic) (official) | NVIDIA | – | – | – | Apache-2.0 | import its ONNX |
| [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) | NVIDIA | about 3 min, RTX 4090 | no | not reported | MIT | its checkpoints load; first new NVIDIA recipe |
| [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) | NVIDIA | 15 min, RTX 5090 | – | G1, seven segments | MIT | same export format as BlinkMimic |
| [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) | NVIDIA | 15.5 min, RTX 4090, 129,491 clips | yes, non-commercial | not reported | MIT | loads: one policy for many motions |
| [MimicNow](https://github.com/wangyenjen/MimicNow) | NVIDIA | 15 min, RTX 5090, 129,514 clips | yes | – | Apache-2.0 | loads: one policy for many motions |
| [PartyMimic](https://github.com/Roboparty/PartyMimic) | NVIDIA | about 30 min, RTX 4090, 41 h of motion | yes, partly non-commercial data | – | MIT | loads |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | NVIDIA | 58 s, H100, 129,514 clips | no | – | MIT | its checkpoints load |
| [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) | NVIDIA, Isaac Lab | – | – | yes | MIT | import; its ONNX layout is the most common one |
| [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) | NVIDIA, Isaac Lab; 64+ GPUs recommended even for fine-tuning | – | yes, NVIDIA Open Model License | yes | Apache-2.0 | import the released model, do not train |
| [ProtoMotions](https://github.com/NVlabs/ProtoMotions) | NVIDIA | – | – | yes | Apache-2.0 | RoboJuDo-Plus already loads it |
| [MacMimic](https://github.com/air23zj/macmimic) | Mac, MLX | 21.6 min to target, M4 Pro 48 GB | – | no | MIT | candidate for fast Mac training |
| [MacMimic-Lite](https://github.com/chantsss/MacMimic-Lite) | Mac, MLX fp16 | 22.3 min to target, M1 Max 64 GB | – | no | MIT | first candidate: 5.6 GiB GPU peak |
| [MorphMimic](https://github.com/lzyang2000/morphmimic) | NVIDIA | – | yes | G1 | Apache-2.0 | reference for a bundle with a parity check |

A dash means we did not find or did not check the value. "Target" in the two MLX rows is a
normalized return of 0.82 with no failed clip, three evaluations in a row.

Our Mac run scored 0.825 and 39/40 in 33.9 h. MacMimic-Lite reports 0.848 to 0.852 and 40/40 after
30 to 35 minutes on an M1 Max with the same 40 clips. The evaluators are related but not the same
code, and that Mac has a much larger GPU, so this is an indication and not a benchmark. It is still
the largest improvement available to Mac users.

### 4.2 Deployment frameworks

| project | good at | why it does not replace this project |
|---|---|---|
| [Holosoma](https://github.com/amazon-far/holosoma) | the closest match: training, retargeting and a C++ inference engine for G1 and T1 | policies are presets inside the framework; its robot SDK packages are not available for macOS |
| [RoboJuDo](https://github.com/HansZ8/RoboJuDo) / [RoboJuDo-Plus](https://github.com/chifongip/RoboJuDo-Plus/tree/supermimic) | many policy types, mode switching, simulation and robot behind one interface | one Python class and config per policy format. We build on it |
| SONIC's own deployment | the reference for SONIC, with teleoperation | C++ with TensorRT on Linux, one model family |
| [supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy) | small and readable | one policy |

What mimic2real adds: policies from different trainers through one format, a test that catches wrong
inputs before the robot moves, and training and robot control from a Mac. Someone on Linux who is
happy with Holosoma's trainers should use Holosoma.

### 4.3 Why a loader cannot guess the input format

These are the actual input formats found in the source code:

| | supermimic_mjlab | BlinkMimic, InstantTrack | Kyrie | SONIC |
|---|---|---|---|---|
| file | PyTorch checkpoint | one ONNX per clip | ONNX and JSON | encoder ONNX, decoder ONNX, YAML |
| history | 10 × 99 | 10 × 99 | 10 × 93 | 10 × 93 |
| flattened | frame by frame | frame by frame | signal by signal | signal by signal |
| last signals in a frame | orientation error, previous action | previous action, orientation error | gravity, previous action | previous action, gravity |
| orientation error measured at | torso | pelvis | not used | pelvis; part of the encoder input, not of the history |
| reference window | 10 frames from the current one | 10 frames from the next one | 10 frames from the current one | every 5th frame, 10 in all, from the current one |
| reference stored | outside the network | inside the ONNX | outside | outside |
| joint order | MuJoCo | MuJoCo, in metadata | in JSON | Isaac Lab |
| gains | not in the file; RoboJuDo-Plus config | ONNX metadata | JSON | C++ header |

supermimic_mjlab and BlinkMimic both use a 10 × 99 history, but two signals are swapped, one is
measured on another body, and the reference window is one frame apart. Every shape check would pass
with the wrong one; the robot would not track. SONIC's PD gains match SuperMimic's
everywhere except hip pitch (99.1 against 40.2). The format must therefore state names, order and
timing, and the gains must travel with the policy.

## 5. Design

### 5.1 Policy bundle

```
bundles/supermimic_mac/
  bundle.yaml       what the network expects and produces
  policy.onnx       one or more networks
  golden.npz        recorded robot states, network inputs and actions from the trainer
```

```yaml
format: 1
name: supermimic_mac
robot: g1_29dof
control_hz: 50

joints:                       # in the policy's own order, matched to the robot by name
  names: [left_hip_pitch_joint, left_hip_roll_joint, ...]
  default_pos: [...]
  kp: [...]
  kd: [...]

action:
  target: default_pos + scale * action
  scale: [...]

networks:
  - {name: encoder, file: encoder.onnx, inputs: [reference], output: latent}
  - {name: decoder, file: decoder.onnx, inputs: [history, latent], output: action}

inputs:
  history:
    shape: [10, 99]
    flatten: by_frame         # or by_signal
    order: oldest_first
    signals:
      - joint_pos_rel
      - joint_vel
      - base_ang_vel
      - projected_gravity
      - {name: anchor_orientation_error, body: torso_link, rotation: 6d_rows}
      - last_action
  reference:
    source: clip              # or "network" when the motion is inside the ONNX
    frames: {count: 10, first: 0, step: 1}
    signals: [supermimic_full_body_268]

requires: []                  # e.g. [base_lin_vel] for policies that need a state estimator

origin:
  trainer: supermimic_mjlab@9e65cb0a7db4
  command: "scripts/train_supermimic.py --robot g1_29dof ..."
  iteration: 14000
  training_data: LAFAN1
  license: research only
  sha256: {encoder.onnx: ..., decoder.onnx: ...}
```

Rules:

- **Normalization stays inside the network.** Inputs are raw physical values in SI units.
- **Names, never positions.** Joints, bodies and signals are matched by name.
- **Robot limits belong to the robot.** Joint, torque, speed and temperature limits come from a
  robot profile. A bundle cannot loosen them.
- **Missing sensors are an error.** A policy that needs linear velocity or root height is refused
  unless an estimator is configured.
- **No code in a bundle.** New signals are Python functions in an installed package, so a downloaded
  bundle cannot run anything.

### 5.2 Signals

A registry of small functions, each with a name, a width and a definition:

```python
@signal("projected_gravity", width=3)
def projected_gravity(robot, reference):
    return rotate_inverse(robot.base_quat, GRAVITY_DIRECTION)
```

The first set covers every format in 4.3: joint position and velocity, angular velocity, gravity,
previous action, orientation error against a chosen body, and the reference features of each
family. SONIC already names its inputs this way (`motion_joint_positions_10frame_step5`), so its
YAML maps onto this directly.

### 5.3 Runtime

One policy class, `BundlePolicy`, replaces the per-format loaders. It registers with RoboJuDo-Plus
from outside (`policy_registry.add`), as our robot environment already does, so RoboJuDo-Plus stays
unmodified. It builds the inputs, runs the networks with ONNX Runtime and returns joint targets.
When an encoder reads only the reference motion, its output is computed for the whole clip before
the start, as the current SuperMimic loader does.

### 5.4 Motions

Keep the current `.npz` format: 50 Hz, wxyz quaternions, joint and body names, positions and
velocities. Importers convert to it. Policies with the motion inside the ONNX are supported, but
exporters should leave it outside, so one policy can play any clip.

### 5.5 Importers

| format | covers | work |
|---|---|---|
| supermimic_mjlab `.pt` | released and Mac-trained policies | export encoder and decoder; compare with the current loader |
| mjlab / BeyondMimic ONNX | BeyondMimic, official SuperMimic, many forks | read the metadata; add history. RoboJuDo-Plus's loader accepts only a fixed signal list without history |
| BlinkMimic ONNX | BlinkMimic, InstantTrack, MacMimic once it can export | `obs_history` input, pelvis orientation, motion inside |
| Kyrie | supermimic_deploy | read `config.json`; 68-value reference |
| SONIC | the three released variants | two networks, Isaac Lab joint order, gains taken from the C++ header |

### 5.6 Training recipes

A recipe is a short file that says how to run an upstream trainer. It does not wrap its options.

```yaml
name: blinkmimic
source: third_party/blinkmimic     # pinned submodule with its own environment
backends:
  cuda: {setup: "...", train: "...", evaluate: "..."}
export: {format: blinkmimic_onnx, command: "python tools/export_onnx.py ..."}
```

| hardware | recipe | state |
|---|---|---|
| NVIDIA | supermimic_mjlab | upstream's command, or several GPUs of one machine with our patch; to be run on NVIDIA hardware |
| NVIDIA | BlinkMimic | to add |
| Mac | supermimic_mjlab on CPU MuJoCo and MPS | works on 16 GB, 33.9 h |
| Mac | MacMimic-Lite or MacMimic (MLX) | to add: an ONNX exporter, and a memory test on 16 GB |

### 5.7 Commands

```bash
mimic2real train blinkmimic --backend cuda --output runs/my_run
mimic2real import mjlab policy.onnx --output bundles/my_policy
mimic2real check bundles/my_policy
mimic2real sim bundles/my_policy --motion walk1_subject1          # --robot-protocol for DDS
mimic2real robot bundles/my_policy --motion walk1_subject1 --net-if en7
mimic2real compare outputs/robot_runs/<run>                       # robot against simulation
```

### 5.8 Checks before and on the robot

| step | finds | passes when |
|---|---|---|
| 1. Format | missing fields, unknown signals, missing sensors | the bundle loads |
| 2. Golden test | wrong order, frame, sign, joint mapping or timing | rebuilding inputs from recorded robot states gives the trainer's inputs and actions within 1e-4 (1e-3 for formats that round their metadata) |
| 3. Simulation | a policy that falls or overshoots joint limits | the full clip completes, and the error is close to the trainer's own evaluation |
| 4. Simulated robot | timing, mode switching, stopping | two runs of 60 s without a fall; no watchdog stop |
| 5. Robot, read only | bad link, hot motors, wrong robot version | 10 minutes at 500 Hz without a gap above 100 ms |
| 6. Robot on the gantry | the real gap | default pose, then stand, then walk, then dance; each recorded |

Step 2 is the important one, and nothing like it exists here today. The recording covers at least 50
consecutive steps, so the history is filled with real data. It contains the raw robot state, not
only the network input.

Safety measures from [NJU's G1 deployment](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)
to adopt after checking them on our robot: stop on motor temperature (their waist roll motor passed
80 °C), on joint speed above 80% of the limit and on tilt error above 20°; respect the coupled waist
limit `|roll| + 1.4 |pitch| ≤ 0.95`; and flag clips that spin faster than the pelvis gyro can
measure (500°/s).

### 5.9 Package layout

```
mimic2real/
  bundle/        format, loader, golden test
  signals/       signal and reference functions
  importers/     one file per format
  motion/        clip format and converters
  deploy/        BundlePolicy, robot environment, robot profiles, recording
  backends/      the CPU MuJoCo simulator (as today)
  cli.py
recipes/         one file per trainer
```

## 6. Bringing your own pipeline

**If your trainer already exports a known format** (mjlab, BeyondMimic, BlinkMimic):
`mimic2real import`, then `check`, `sim` and `robot`.

**Otherwise:**

1. Export the actor to ONNX with normalization inside.
2. Write `bundle.yaml`: joints, gains, action scale, and the signals in order.
3. Record the golden sample in your training environment:

   ```python
   recorder = GoldenRecorder("my_policy/golden.npz")
   for step in range(100):
       recorder.add(joint_pos=..., joint_vel=..., base_quat=..., base_ang_vel=...,
                    clip="walk1_subject1", frame=..., network_input=obs, action=action)
   ```

   `GoldenRecorder` is one file that needs only NumPy, so it can be copied into any environment.
4. Run `mimic2real check`. On a mismatch it names the first signal, joint and step that differ.
5. If you use a signal we do not have, register one function in your own package.

Your training code does not move, and you do not need our environment to train.

## 7. SONIC

Deploy the released model; do not train it.

- **First target:** the `g1` encoder mode, which follows a reference motion on the robot's own
  joints. It uses joint positions, joint velocities and anchor orientation over 10 frames spaced 5
  steps. The other encoder inputs are zero. Teleoperation and SMPL input come later.
- **Speed on the Mac (measured):** encoder and decoder together take 2.2 ms (median) and 4.2 ms
  (99th percentile) on the M2 CPU, with random inputs. The budget is 20 ms. The slowest of 1,000 calls
  took 48.5 ms, so timing must be checked again in the full loop.
- **Work:** Isaac Lab joint order, its heading convention, its own gains, a two-network chain.
- **Main risk:** the golden sample. Official deployment runs on Linux with TensorRT, so recording it
  needs a Linux machine with an NVIDIA GPU once. Without it we can only check the behavior in
  simulation.
- **Weights:** users download them from Hugging Face under NVIDIA's license. We do not ship them.

## 8. Order of work

Each step is useful on its own and has a test that says when it is done.

| | step | done when | needs |
|---|---|---|---|
| 1 | **Record robot runs.** Save joint states, targets, timing and mode at every step; compare a run with simulation | one recorded walk with a per-joint comparison; recording adds less than 1 ms per step; the link holds for 10 minutes | robot |
| 2 | **Bundle and runtime, with SuperMimic.** Format, signals, golden test, `BundlePolicy`, importers for supermimic_mjlab and Kyrie | actions equal the current loaders' within 1e-4 over all of walk1; both policies pass the simulated robot; one walk on the robot | robot for the last part |
| 3 | **Command line.** The commands in 5.7 replace today's separate tools | a fresh checkout reaches the simulated robot by following only the README, on macOS and on Linux | Linux machine |
| 4 | **BlinkMimic and BeyondMimic.** Recipe for BlinkMimic, importers for both ONNX layouts | a policy trained with upstream's own command passes the golden test, completes walk1 in simulation and walks on the robot | NVIDIA GPU, robot |
| 5 | **Fast Mac training.** Measure MacMimic-Lite and MacMimic on the M2 16 GB, then write an exporter for the better one | memory, time and clips completed are recorded next to our 33.9 h run with the same evaluator; the policy walks on the robot | robot for the last part |
| 6 | **SONIC**, `g1` mode | tracks a walk and a dance in simulation; 99.9% of control steps stay under 20 ms; walks on the robot | NVIDIA GPU once, robot |
| 7 | **Someone else's pipeline** | a person who did not work on this repository brings their policy to the simulated robot using only the documentation | a volunteer |

Steps 1 and 2 come first; 4, 5 and 6 depend only on step 2 and can go in any order. Step 7 needs 3
and 4.

**Later:** velocity and teleoperation commands, switching between policies, a common evaluation of
all policies on all 40 clips, a C++ runtime for the onboard computer, other robots (Holosoma covers
the T1; MorphMimic covers the G1, X2 and T2).

## 9. Risks

| risk | effect | response |
|---|---|---|
| The network link drops during a run | the robot receives no commands, not even damping; 4 of 6 runs ended this way | fix the cable first; require step 5 of the checks; keep the gantry; later run on the onboard computer |
| A bundle describes its inputs wrongly | a policy that looks fine and falls | golden test is mandatory for `mimic2real robot`, with an explicit override |
| Upstream projects change quickly | importers break | pin commits; keep one small sample file per format in the tests |
| MLX trainers do not fit in 16 GB | no fast training on small Macs | keep the current recipe; document the smallest Mac that works |
| Simulation and robot differ when standing and dancing | falls on harder motions | use the recordings of step 1 before training changes |
| Licenses | the project cannot be published as is | see below |

**Licenses to settle before publishing:**

- This repository has no license file yet.
- RoboJuDo-Plus's license file says CC BY 4.0, its README badge says CC BY-NC 4.0. Our robot
  environment is adapted from it, so ask the author.
- LAFAN1 is CC BY-NC-ND 4.0. Do not publish converted clips, and treat policies trained on it as
  research only.
- BlinkMimic 2's weights are CC BY-NC 4.0, and its BONES-SEED data needs an agreement.
- SONIC's weights use the NVIDIA Open Model License.

## 10. Decisions to make

1. **Is an NVIDIA machine available?** Steps 4 and 6 need one. If not, do step 5 right after step 2.
2. **Public or private?** Recommended: private until the licenses above are settled.
3. **Start with step 1 or step 2?** Recommended: step 1, if the robot is available soon. Every later
   robot run then leaves data we can use.
4. **Which robot comes second?** Recommended: decide after step 4. Until then, keep G1 values in the
   robot profile and out of the code.

## 11. Sources

- SuperMimic: [official code](https://github.com/HybridRobotics/supermimic),
  [supermimic_mjlab](https://github.com/Breezewrf/supermimic_mjlab),
  [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced),
  [supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy),
  [NJU sim2real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real),
  [list of related projects](https://github.com/miao-org/awesome-supermimic)
- Fast trainers: [BlinkMimic](https://github.com/fuyichen0725/blinkmimic),
  [BlinkMimic 2](https://github.com/jyl681/blinkmimic2),
  [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack),
  [MorphMimic](https://github.com/lzyang2000/morphmimic)
- Mac trainers: [MacMimic](https://github.com/air23zj/macmimic),
  [MacMimic-Lite](https://github.com/chantsss/MacMimic-Lite),
  [macmimic on PyTorch](https://github.com/yusenthebot/macmimic)
- SONIC: [code](https://github.com/NVlabs/GR00T-WholeBodyControl),
  [weights](https://huggingface.co/nvidia/GEAR-SONIC),
  [model variants](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/download_models.html)
- BeyondMimic: [code](https://github.com/HybridRobotics/whole_body_tracking),
  [paper](https://arxiv.org/pdf/2508.08241)
- Deployment: [Holosoma](https://github.com/amazon-far/holosoma),
  [RoboJuDo](https://github.com/HansZ8/RoboJuDo),
  [RoboJuDo-Plus](https://github.com/chifongip/RoboJuDo-Plus/tree/supermimic),
  [ProtoMotions on the G1](https://nvlabs.github.io/ProtoMotions/tutorials/workflows/g1_deployment.html)
