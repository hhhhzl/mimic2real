# Deployment

The robot commands are in the [README](../README.md#3-sim2real). This page has the checklist to go
through first, what was changed to control the robot from macOS, and how the simulated robot works.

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

The log holds events and warnings only. Joint states are not recorded yet.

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
| `mimic2real/deploy/unitree_env.py` | RoboJuDo-Plus's `UnitreeEnv` rewritten to follow `UnitreeCppEnv`: PD targets clamped to the joint limits, writer thread at the control rate, passive / damping / position command modes, command watchdog, stale-state and non-finite checks, LowState CRC check, `mode_machine` from LowState, motion-switcher release | the upstream Python env lacks the four-mode pipeline API and every safety check; its clamp is commented out |
| `tools/run_robot.py` | RoboJuDo-Plus's `scripts/run_pipeline.py` with sliced sleep in the main loop; `gc.freeze()` after building the pipeline; `--net-if`; `--motion` | `time.sleep` wakes up to 25 ms late; full garbage collections paused the command writer for 20 to 70 ms |
| `mimic2real/deploy/g1_supermimic_cfg.py` | `g1_supermimic_motion_real`: released checkpoint, four-mode remote mapping, 100 ms command and state timeouts | real-robot config for the Python env |
| same | `g1_supermimic_motion_mac`, `g1_supermimic_motion_real_mac`: the same configs with the checkpoint trained on the Mac | |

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
