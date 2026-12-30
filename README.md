# mimic2real

Train a humanoid motion-tracking policy, check it in simulation and run it on a real robot.

Today it covers SuperMimic policies on a 29-DoF Unitree G1, and plays policies of MimicNow, PartyMimic,
BlinkMimic and XMimic on it. You can train on an Apple-silicon Mac
or on an NVIDIA GPU, and control the robot from the Mac over Ethernet. Where the project is going,
including other trackers such as SONIC, is in [docs/plan.md](docs/plan.md).

**Tested on the real G1 29-DoF:**

| policy | trained on | on the robot |
|---|---|---|
| [supermimic_mjlab](https://github.com/Breezewrf/supermimic_mjlab), released checkpoint | RTX A6000, about 4 h | walked 62 s |
| [supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy) by Kyrie | by its author, with [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) | walked 17 s |
| supermimic_mjlab, trained with this repository | MacBook Pro M2 16 GB, 33.9 h | walked and stood 79 s, danced 52 s and 65 s |

Details are in [Results](#results).

## 1. Install

These steps are for macOS on Apple silicon with [uv](https://docs.astral.sh/uv/) and CMake.
For NVIDIA training, see [Train on an NVIDIA GPU](#on-an-nvidia-gpu).

**Upstream code**

```bash
git submodule update --init --checkout   # not --recursive; --checkout also takes the robot checkouts
git -C third_party/supermimic_mjlab switch -c mac
git -C third_party/supermimic_mjlab apply ../../patches/supermimic_mjlab-mac.patch
git -C third_party/unitree_mujoco update-index --skip-worktree unitree_robots/go2w/assets/terrain.STL
```

**Training environment and motion data** (40 LAFAN1 clips retargeted to the G1)

```bash
uv venv .venv.nosync --python 3.12 && ln -s .venv.nosync .venv
uv sync --python 3.12
.venv/bin/python tools/download_lafan.py
(cd third_party/supermimic_mjlab && ../../.venv/bin/python scripts/data/convert_lafan_to_npz.py \
  --robot g1_29dof --input-dir ../../data/lafan1/g1 \
  --output-dir src/assets/motions/g1/lafan1_npz --input-fps 30 --output-fps 50)
.venv/bin/python -m mimic2real.backends.mujoco_cpu.export_model
.venv/bin/python tools/record_parity_baseline.py
.venv/bin/python -m pytest tests
```

**Robot environment**

```bash
git -C third_party/RoboJuDo-Plus submodule update --init --depth 1 third_party/mujoco_viewer
git -C third_party/RoboJuDo-Plus/third_party/mujoco_viewer apply ../patches/mujoco_viewer.patch
uv venv .venv-deploy.nosync --python 3.12 && ln -s .venv-deploy.nosync .venv-deploy
VIRTUAL_ENV=.venv-deploy uv pip install -r third_party/RoboJuDo-Plus/requirements.txt mujoco==4.1.0 torch==2.15.0
VIRTUAL_ENV=.venv-deploy uv pip install -e third_party/RoboJuDo-Plus -e third_party/RoboJuDo-Plus/third_party/mujoco_viewer
VIRTUAL_ENV=.venv-deploy uv pip install --no-deps -e .
tools/install_dds_macos.sh
```

**Kyrie's policy (optional).** Download `policy.onnx` from the Drive folder linked in
[supermimic_deploy's README](https://github.com/KyrieYoung926/supermimic_deploy#2-get-the-deployment-assets)
into `third_party/supermimic_deploy/assets/`, then convert its clips:

```bash
(cd third_party/supermimic_deploy && ../../.venv-deploy/bin/python scripts/prepare_motions.py \
  --input-dir ../../data/lafan1/g1 --assets assets)
```

Why the steps look this way (patches, `.nosync` folders) is explained in
[docs/development.md](docs/development.md).

## 2. Train

Skip this section to use the released checkpoint. It is already in the checkout:
`third_party/supermimic_mjlab/checkpoints/best/policy_best.pt`.

Both paths below train the same networks with the same algorithm, and either checkpoint runs on
the robot unchanged.

### On a Mac

Physics runs on CPU MuJoCo threads and learning on the GPU through PyTorch MPS. On an M2 with
16 GB the full run takes about 34 hours. Plug the Mac in and quit other large apps first.

```bash
cd third_party/supermimic_mjlab
export PYTHONPATH=../.. PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6
caffeinate -i -s ../../.venv/bin/python scripts/train_supermimic.py \
  --robot g1_29dof --device mps --env-backend mujoco-cpu \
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
```

The best checkpoint is saved as `policy_best.pt` in the output folder. Resuming, evaluating and
memory limits are covered in [docs/training.md](docs/training.md).

### On an NVIDIA GPU

On Linux, supermimic_mjlab's own environment is enough; skip the install section above.

```bash
git submodule update --init third_party/supermimic_mjlab
cd third_party/supermimic_mjlab && uv sync
uvx --from huggingface_hub hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset \
  --include "g1/*.csv" --local-dir ../../data/lafan1
.venv/bin/python scripts/data/convert_lafan_to_npz.py --robot g1_29dof --input-dir ../../data/lafan1/g1 \
  --output-dir src/assets/motions/g1/lafan1_npz --input-fps 30 --output-fps 50

.venv/bin/python scripts/train_supermimic.py --robot g1_29dof --device cuda:0 \
  --reference-dim 2680 --world-prediction state_delta \
  --actor-input-normalization --critic-input-normalization --world-model-normalization \
  --motion-anchor-ori-b --amp none --no-compile --seed 0 \
  --num-envs 4096 --capacity 1000 --warmup-steps 32 --wm-only-iters 0 \
  --collect-steps 5 --updates-per-collect 2 --wm-batches 10 --wm-batch-size 2048 \
  --policy-batch-size 4096 --horizon 32 \
  --critic-epochs 5 --critic-minibatches 4 --learning-rate 2e-4 \
  --world-dims 2048 2048 2048 --actor-dims 2048 1024 512 256 --critic-dims 256 128 \
  --iterations 15000 --eval-interval 1000 --checkpoint-interval 1000 \
  --output outputs/supermimic/run
```

This is the upstream training command. Its authors report about 4 hours on an RTX A6000 (48 GB);
we have not run it ourselves. To deploy the result, copy its `policy_best.pt` to the Mac and point
`MAC_POLICY` in [g1_supermimic_cfg.py](mimic2real/deploy/g1_supermimic_cfg.py) at it.

**Several GPUs in one machine.** Our patch adds this, with one process per GPU. Apply it, then
start the same run through torchrun. The environment count and batch sizes are per GPU, so for
four GPUs divide them by four. The total is then the same as the single-GPU command, and the
learning rate stays.

```bash
git switch -c mac && git apply ../../patches/supermimic_mjlab-mac.patch
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/torchrun --standalone --nproc-per-node 4 \
  scripts/train_supermimic.py --robot g1_29dof --device cuda \
  --reference-dim 2680 --world-prediction state_delta \
  --actor-input-normalization --critic-input-normalization --world-model-normalization \
  --motion-anchor-ori-b --amp none --no-compile --seed 0 \
  --num-envs 1024 --capacity 1000 --warmup-steps 32 --wm-only-iters 0 \
  --collect-steps 5 --updates-per-collect 2 --wm-batches 10 --wm-batch-size 512 \
  --policy-batch-size 1024 --horizon 32 \
  --critic-epochs 5 --critic-minibatches 4 --learning-rate 2e-4 \
  --world-dims 2048 2048 2048 --actor-dims 2048 1024 512 256 --critic-dims 256 128 \
  --iterations 15000 --eval-interval 1000 --checkpoint-interval 1000 \
  --output outputs/supermimic/run_4gpu
```

On 16 GB cards, add `--policy-microbatch-size 256`. This has been tested only with two CPU
processes, not yet on NVIDIA GPUs. How it works, and how to resume, is in
[docs/training.md](docs/training.md#several-gpus-in-one-machine).

## 3. Sim2real

Ready to use:

| checkpoint | simulation | robot |
|---|---|---|
| released supermimic_mjlab | `g1_supermimic_motion` | `g1_supermimic_motion_real` |
| your own training run (`outputs/supermimic/m2_aligned`) | `g1_supermimic_motion_mac` | `g1_supermimic_motion_real_mac` |
| [MimicNow, PartyMimic, BlinkMimic 2](docs/deployment.md#mimicnow-partymimic-blinkmimic-and-xmimic), after `tools/download_trackers.py` (not yet tried on the robot) | `g1_mimicnow_motion`, `g1_partymimic_motion`, `g1_blinkmimic_motion` | the same with `_real` |

### Check in simulation first

```bash
# MuJoCo, no window: tracking error, falls, joint-limit violations
.venv-deploy/bin/python tools/robojudo_headless_sim.py -c g1_supermimic_motion --motion walk1_subject1

# the real-robot program against a simulated G1 that speaks the robot's own protocol
.venv-deploy/bin/python tools/check_deploy_on_dds_sim.py --stack robojudo -c g1_supermimic_motion_real
```

### Run on the robot

> [!WARNING]
> Keep the robot on a gantry with an operator at the remote. Starting the program releases the
> robot's own motion service and the joints go limp. Read the
> [checklist](docs/deployment.md#before-running-on-the-robot) before the first run.

1. Connect the robot by Ethernet and give the Mac an address on its network, for example
   `192.168.123.222/24`. Find the interface name; it is `en7` in the commands below.

   ```bash
   ifconfig | grep -B4 192.168.123
   ```

2. Check the link. This only reads from the robot.

   ```bash
   .venv-deploy/bin/python tools/watch_robot_state.py --interface en7
   ```

3. Start a policy.

   ```bash
   # released supermimic_mjlab checkpoint
   .venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real --net-if en7 --motion walk1_subject1

   # trained on the Mac
   .venv-deploy/bin/python tools/run_robot.py -c g1_supermimic_motion_real_mac --net-if en7 --motion walk1_subject1

   # Kyrie's policy
   .venv-deploy/bin/python third_party/supermimic_deploy/deploy_real.py --interface en7 \
     --robot g1-29dof --motion walk1_subject1 --skip-start-pose-check
   ```

4. Drive it with the Unitree remote. The two programs use **different buttons**:

   | | get ready | start the policy | stop (damping) | shut down |
   |---|---|---|---|---|
   | `run_robot.py` | Y | X | B | L1+R1+A |
   | `deploy_real.py` (Kyrie) | Start | A | B | Ctrl+C in the terminal |

`--motion` takes a LAFAN1 clip name or a `.npz` file. `tools/make_hold_clip.py` cuts a clip so the
robot stops and stands partway; `tools/make_synthetic_clip.py` makes squats and a side-to-side sway.
With OptiTrack Motive tracking the pelvis, `--mocap-body <ID> --mocap-server <Motive's address>`
reads and records it every tick; check the stream first with `tools/watch_mocap.py`
([motion capture](docs/deployment.md#motion-capture)).

The program can also run on the robot's own computer, started and stopped over WiFi from another
machine with `tools/robot_remote.py`; then no cable can drop the link. The steps are in
[docs/first-robot-session.md](docs/first-robot-session.md).

## Results

**Real robot**, G1 29-DoF, 2026-12-15, controlled from the MacBook Pro M2. The gantry rope stayed
attached.

| policy | motion | time under the policy | ended by |
|---|---|---|---|
| Kyrie | walk1_subject1 | 16.8 s | operator |
| released supermimic_mjlab | walk1_subject1 | 61.7 s | network link dropped |
| released supermimic_mjlab | walk 12 s, then stand | 41.4 s | network link dropped |
| Mac-trained | walk 12 s, then stand | 78.7 s | operator |
| Mac-trained | dance2_subject5 | 52.1 s | network link dropped |
| Mac-trained | dance2_subject3 | 65.3 s | network link dropped |

No run ended in a fall. The link drops came from the Ethernet cable or adapter; the program then
switches to damping. These runs are too few and too different in length to rank the
policies.

**Simulation**, all 40 LAFAN1 clips at full length, same evaluator:

| policy | clips completed | normalized return | body position error |
|---|---|---|---|
| released supermimic_mjlab | 40/40 | 0.849 | 3.8 cm |
| Mac-trained | 39/40 | 0.825 | 4.4 cm |

Kyrie's policy uses another checkpoint format, so this evaluator cannot score it. All three
policies walked for 60 s without a fall in the simulated-robot check. The sim-to-real comparison
and every measurement are in [docs/results.md](docs/results.md).

## More

| document | contents |
|---|---|
| [docs/training.md](docs/training.md) | resume, evaluate, memory and time on a Mac, several GPUs, differences from the official SuperMimic |
| [docs/deployment.md](docs/deployment.md) | robot checklist, motion capture, MimicNow and the other trackers, motions on request, macOS changes, the simulated robot |
| [docs/first-robot-session.md](docs/first-robot-session.md) | the first session's steps: composite motions with the released and the official policies, motion capture, the program on the robot's own computer driven over WiFi |
| [docs/results.md](docs/results.md) | robot log by log, sim-to-real gap, reference measurements |
| [docs/development.md](docs/development.md) | repository layout, all tools, upstream versions and patches |
| [docs/plan.md](docs/plan.md) | plan for more policies, trainers and robots |

Built on [supermimic_mjlab](https://github.com/Breezewrf/supermimic_mjlab),
[RoboJuDo-Plus](https://github.com/chifongip/RoboJuDo-Plus/tree/supermimic),
[supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy),
[mjlab](https://github.com/mujocolab/mjlab) and the original
[SuperMimic](https://github.com/HybridRobotics/supermimic).
