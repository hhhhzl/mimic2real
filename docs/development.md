# Development

## Layout

```
mimic2real/
  mimic2real/          Python package
    upstream.py            third_party locations and import access to supermimic_mjlab
    backends/mujoco_cpu/   training simulator: model export, batched CPU MuJoCo, SuperMimicEnv on it
    deploy/                RoboJuDo-Plus additions: robot environment for macOS, G1 configs, policies, tick record
  tools/               command-line tools: data, parity checks, benchmarks, deployment checks
  tests/               pytest checks of the CPU environment and the learner on MPS
  patches/             local changes to two of the third-party checkouts
  assets/              exported training model (<robot>_supermimic.mjb, .json)
  docs/                documentation
  data/                LAFAN1 CSVs, generated clips, parity recordings (not tracked)
  policies/            downloaded and exported policies (not tracked)
  outputs/             robot logs, simulated-robot runs, comparisons (not tracked)
  third_party/         upstream checkouts as git submodules (see .gitmodules)
    supermimic_mjlab/      training code; local branch `mac` with patches/supermimic_mjlab-mac.patch
    RoboJuDo-Plus/         deployment framework, unmodified
    supermimic_deploy/     reference 29-DoF hardware deployment
    unitree_sdk2_python/   robot DDS SDK; local branch `mac` with patches/unitree_sdk2_python-macos.patch
    unitree_mujoco/        G1 29-DoF robot model for the simulated robot
    cyclonedds/            CycloneDDS 0.10.2 source
    cyclonedds-install/    CycloneDDS built by tools/install_dds_macos.sh (not tracked)
  .venv/               training environment (uv, pyproject.toml)
  .venv-deploy/        deployment environment (RoboJuDo-Plus requirements)
```

## Upstream checkouts

| checkout | source | commit |
|---|---|---|
| supermimic_mjlab | Breezewrf/supermimic_mjlab `main` | `9e65cb0a7db4` |
| RoboJuDo-Plus | chifongip/RoboJuDo-Plus `supermimic` | `bc8652a11584` |
| supermimic_deploy | KyrieYoung926/supermimic_deploy `main` | `7e63e3bbd515` |
| unitree_sdk2_python | unitreerobotics/unitree_sdk2_python `master` | `814556d15970` |
| unitree_mujoco | unitreerobotics/unitree_mujoco `main` | `1eb6642e3f3f` |
| cyclonedds | eclipse-cyclonedds/cyclonedds tag `0.10.2` | `9995905bce6c` |

supermimic_mjlab and unitree_sdk2_python need changes inside their own code. These are not committed
in the checkouts: they live in `patches/` and are applied on a local branch `mac` during setup.
`.gitmodules` sets `ignore = dirty` for both, so `git status` does not list them. After editing
either checkout, run `python tools/save_patches.py`; `tests/test_patches.py` fails while a patch is
out of date. The other checkouts stay unmodified.

- Do not use `git submodule update --recursive`: it would also clone RoboJuDo-Plus's C++ packages,
  which are not used here.
- `.gitmodules` sets `update = none` for the five robot checkouts (RoboJuDo-Plus, supermimic_deploy,
  unitree_sdk2_python, unitree_mujoco, cyclonedds). A plain `git submodule update --init`, and a
  recursive clone of a repository that has mimic2real as its own submodule, then take only
  supermimic_mjlab, the part a training machine needs. `--checkout` overrides it, as the install
  command in the README does.
- unitree_mujoco has both `terrain.STL` and `terrain.stl`, and a default macOS disk can hold just
  one of them. The `--skip-worktree` line of the setup keeps git from reporting the other as
  changed.
- After moving a checkout, reinstall the editable packages of `.venv-deploy` (the
  `uv pip install ... -e` lines of the setup) and run `tools/install_dds_macos.sh` again, which
  rebuilds the CycloneDDS binding for the new location.
- The training run's `config.json` records the manifest's absolute path from before the checkout
  moved into `third_party/`; the commands in the docs pass `--manifest` explicitly.

## Tools

Tools marked "deploy" run with `.venv-deploy/bin/python`, the others with `.venv/bin/python`.

**Data and model**

| command | what it does |
|---|---|
| `tools/download_lafan.py` | fetch the G1 LAFAN1 retargeting CSVs into `data/lafan1/g1` |
| `-m mimic2real.backends.mujoco_cpu.export_model` | compile the training scene with mjlab, save it as `.mjb` with joint/actuator mapping and robot constants in `.json`, verify the round trip |
| `tools/download_trackers.py [mimicnow] [partymimic] [blinkmimic]` | fetch the public weights of these methods into `policies/`, checked by SHA-256 ([licences](deployment.md#mimicnow-partymimic-blinkmimic-and-xmimic)) |
| `tools/make_hold_clip.py <clip> --end <s> [--hold <s>]` | cut a reference clip where it stands still and hold that frame, so a run can stop partway (e.g. `walk1_subject1 --end 12`: 3.5 m forward, then standing) |
| `tools/make_synthetic_clip.py squat\|sway [--reps N] [--depth m] [--shift m]` | build an in-place clip that LAFAN1 lacks; feet fixed and flat, center of mass over the feet, starting and ending in the deploy default pose; prints foot drift, joint-limit margin and support margin |

**Checks of the CPU simulator**

| command | what it does |
|---|---|
| `tools/record_parity_baseline.py` | run a policy in the original SuperMimicEnv (Warp on CPU) and save per-step trajectories to `data/parity` |
| `tools/check_open_loop_parity.py` | replay those actions in C MuJoCo on the exported model and report drift |
| `tools/check_env_replay.py` | write library frames into the CPU environment and compare the tracked bodies it reports (pass: < 1e-4) |
| `tools/check_env_parity.py` | replay the recorded actions through the CPU environment's own action path and report drift from Warp |
| `-m pytest tests` | environment, MPS learner, sliced actor update, multi-process training and saved-patch checks (about 1 min) |

**Benchmarks**

| command | what it does |
|---|---|
| `tools/bench_sim_throughput.py` | batched CPU MuJoCo control steps per second on the exported model |
| `tools/bench_learner.py` | synthetic timing of bare MLP updates on MPS; underestimates real training about 2x |
| `tools/bench_env_throughput.py --device mps\|cpu` | environment steps per second with training settings, physics vs task-math split |

**Deployment** (deploy)

| command | what it does |
|---|---|
| `tools/robojudo_headless_sim.py -c <config> [--checkpoint <pt>] [--motion <clip>] [--steps N]` | run a RoboJuDo-Plus simulation config without a window; prints a JSON report (checkpoint iteration, reference width, actor widths, fall step, tracking error, pelvis and foot travel against the reference, PD targets beyond the joint limits sampled as the robot log samples them, step time) and exits 1 on a fall, with the training failure test. `--clamp-targets` clamps PD targets to the joint limits as `UnitreeSdkEnv` does on the robot; training and RoboJuDo's MuJoCo sim do not |
| `tools/run_robot.py -c <config> --net-if <if> [--motion <clip>] [--record-dir <dir> \| --no-record]` | run a RoboJuDo-Plus pipeline on the robot or the simulated robot; records every tick to `outputs/robot_logs/` unless `--no-record` ([deployment.md](deployment.md#per-tick-record)) |
| `tools/watch_robot_state.py --interface <if>` | read-only first check on the robot: subscribes to LowState, never sends LowCmd; prints rate, gaps, CRC rejects, mode_machine, IMU, motor temperatures and errors, joints at their limits, remote buttons and the motion-switcher mode |
| `tools/unitree_dds_sim.py` | headless G1 that speaks the robot's low-level DDS interface on `lo0` (see [deployment.md](deployment.md#the-simulated-robot)) |
| `tools/check_unitree_env_safety.py` | drive `UnitreeSdkEnv` against the simulated robot and check every command mode, watchdog and rule for the joint limits (17 checks) |
| `tools/check_deploy_on_dds_sim.py --stack robojudo\|kyrie` | run a whole real-robot program against the simulated robot with a scripted operator: start, default pose, policy, gantry release, stop. Logs and JSON summary in `outputs/sim_runs/` |
| `tools/robot_remote.py push-code\|push\|start\|stop\|status\|log\|attach\|pull\|shell` | from another machine over SSH (`MIMIC2REAL_ROBOT=user@host`): copy the code and files to the robot's computer, run `run_robot.py` there in tmux, stop it with SIGINT (damping first, never killed), pull the records back ([first-robot-session.md](first-robot-session.md)). Standard library only |
| `tools/mocap_mount_height.py <record>` | height of the pelvis above the motion-capture rigid body (the Z of `--mocap-mount`) from a standing run's tick record: the pelvis height the joint angles give with the feet flat, minus the rigid body's height; also the value from the reference height |
| `tools/mocap_mount_rotation.py <record> ...` | how the motion-capture rigid body is turned on the pelvis, from the tilt the IMU and the captured pose show over a run; prints the `--mocap-mount-rotation` argument |
| `tools/compare_replay.py --record <record> --motion <clip> --sim <trace>` | a robot run, its reference and simulated runs in one MuJoCo scene, as a video or in a window |
| `tools/check_residual_tracker.py --help` | compare a MimicNow, PartyMimic or BlinkMimic checkpoint in this repository with a checkout of its authors' code: observation, goal and action over a motion |
| `tools/time_official_actor.py <policy dir>` | load an exported official actor (checked against the trainer's actions) and time single calls on this machine |

**Setup**

| command | what it does |
|---|---|
| `tools/install_dds_macos.sh` | build CycloneDDS, install unitree_sdk2_python with the macOS patch into `.venv-deploy`, verify both |
| `tools/install_robot_env.sh` | on the robot's computer (Linux, aarch64): build CycloneDDS, then `.venv-deploy` with Python 3.12, `tools/robot_requirements.txt`, the cyclonedds binding and the editable packages; no sudo |
| `tools/save_patches.py [--check]` | save the local changes of supermimic_mjlab and unitree_sdk2_python to `patches/`, or check that they are saved |

## Notes

- **Virtual environments** live in `.venv.nosync` and `.venv-deploy.nosync`, with `.venv` and
  `.venv-deploy` as symlinks. In an iCloud-synced folder such as the Desktop, iCloud sets the macOS
  hidden flag on every file inside a folder whose name starts with a dot, within about 15 s. Python
  3.12 skips `.pth` files with that flag, so editable installs (`mimic2real`, `robojudo`,
  `mujoco_viewer`, `unitree_sdk2py`) stopped importing with `ModuleNotFoundError`, and
  `chflags nohidden` was undone within seconds. iCloud leaves `*.nosync` folders alone, and their
  contents are not uploaded. When creating an environment, create the `.nosync` folder and the
  symlink first, then `chflags -R nohidden` it if it was ever under a dot name.
- **Joint and actuator order.** Compiled model names carry mjlab's `robot/` prefix. Actuators are
  not in joint order, so map joint-ordered targets with `actuator_of_joint` from the JSON file.
- **Velocity frames.** mjlab state vectors give every velocity in the world frame, but a MuJoCo free
  joint stores its angular velocity in the body frame.
  `mimic2real/backends/mujoco_cpu/robot_model.py` converts between the two.
- **Actions.** PD target = `default_q + action_scale * action - encoder_bias`, as in mjlab's
  JointPositionAction. Training gains, effort limits, action scale and default pose equal
  RoboJuDo-Plus's G1 SuperMimic deployment presets.
