# Design review (December 2026) and status

Review of commit `b56f673` against the CRISP stack (ASU-FR3 `tools/safety_gate.py`, `config/lab_config.py`,
`tools/vr_teleop.py`, `tools/vr_gripper.py`, `launch/stack.launch.py`). Status: ✅ fixed and covered by tests,
📝 documented / decision needed, ⏳ open.

## Safety-critical
| # | Finding | Status |
|---|---|---|
| 1 | Default model `lerobot/smolvla_base` (SO-100, 6-D) — its outputs were padded with the current state and sent as FR3 joint radians | ✅ no default model; non-8-D checkpoints refused or published to a debug topic only |
| 2 | Bridge had no speed limit and no check against the measured joints; joint clamp at the hard limit | ✅ limiter (lunge rejection on raw output, margin 0.15 rad, 0.25 × vmax ramp from the executing reference), all inside the gate |
| 3 | `--realsense` silently fell back to fake images + fake frozen `/joint_states` + forced `VLA_ACTIVE` | ✅ the supervisor chooses robot / cameras / policy explicitly (`--robot`, `--cameras`, `--policy`); a missing device is a warning (the policy waits, saying "no publisher on <topic>"), never a silent substitute; fake devices are not started next to real publishers |
| 4 | Supervisor gate defaulted to `VLA_ACTIVE` | ✅ default `IDLE`, latched `vla mode on/off`; bridge cancels goals on `IDLE` |
| 5 | Bridge published `/target_joint` in trajectory mode (gate trips on a second publisher there) | ✅ only in stream mode; preview on `/vla/target_preview` |

## Correctness
| # | Finding | Status |
|---|---|---|
| 6 | Image staleness check measured time since the main loop drained the queue, not message age | ✅ latch in a background executor |
| 7 | Joint-state age never checked; arm state accepted with 6 arm joints + finger | ✅ |
| 8 | `/joint_states` (Isaac mode: no fingers) overwrote the gripper value with 0 | ✅ arm and gripper cached separately |
| 9 | Cameras mapped to policy inputs by position | ✅ by name, `--camera-map` otherwise |
| 10 | Malformed chunk crashed the bridge | ✅ validated message contract |
| 11 | `target_joint` mode sent one setpoint per chunk (5 Hz staircase) | ✅ 100 Hz interpolated stream |
| 12 | Gripper threshold 0.015 m (wrong for the fin-ray range), no hysteresis; sim (−0.0215..0.0185) and real (0..0.04) units differed | ✅ normalized opening everywhere, hysteresis |
| 13 | Recorder: action source decided at save time (mixed labels), no timestamps, frames silently dropped, default task label, 256x256 stretched images, Ctrl+C-only episodes | ✅ raw timestamped format, labels at conversion, session control topic, outcome metadata, 424x240 (16:9, full sensor width) |
| 14 | Isaac sim-time stamps replaced by processing time; float32 time-of-day header broke at midnight | ✅ plausibility-checked stamps, JointTrajectory with full-precision stamp |
| 15 | RTC step count measured from inference start, not observation time | ✅ |
| 16 | bf16 autocast forced even without a GPU (fake CPU fallback) | ✅ dtype chosen per device |

## Reproducibility / operations
| # | Finding | Status |
|---|---|---|
| 17 | Unpinned `lerobot[smolvla]` then pinned `0.6.1`; resolver-dependent torch | ✅ single pinned install |
| 18 | Binary patch of `librmw_fastrtps_cpp.so` with no stated reason | 📝 kept, documented, `PATCH_DISCOVERY=0` to test without |
| 19 | Isaac scenes need git-ignored `isaac_scene/src/` and an absolute path of the author's home | 📝 README; ⏳ ship or document the assets |
| 20 | rosbridge and Rerun both on port 9090 | ✅ Rerun on 9091 |
| 21 | Hard-coded `/home/moaz-elhawwary` and `/root` paths | ✅ (container mount paths kept where they are container-side) |
| 22 | No tests | ✅ 45 tests (unit, rules, camera tuner, 11 end-to-end scenarios), no GPU |
| 23 | Host GPU: "Driver/library version mismatch" | 📝 dev laptop only; target is RTX 4070 / AWS |

## Open
- ⏳ Gazebo visualization (plan in `GPU_TRAINING_AND_GAZEBO.md`).
- ⏳ Episode start/stop on Quest buttons (small node next to `vr_gripper.py`).
- ⏳ Which checkpoint will be fine-tuned: data recorded here has 8-D state/action, cameras `overhead`/`wrist`, normalized
  gripper. A checkpoint trained on the old recordings (raw finger metres, 256x256 stretched images) is not compatible.
- ⏳ First lab session: confirm the D435/D405 848x480 profiles and lock exposure / gain / white balance with `vla cam-tune`.
- ⏳ Supervisor heartbeat: if the supervisor process is killed hard, the policy and bridge keep their last mode. A
  heartbeat in the bridge closes this (`SUPERVISOR.pdf` section 8).
- ⏳ ASU-FR3's VR home and gate recovery pose are its own `READY_Q` (old pose). Our ready pose is reached with `vla home`.
  ASU-FR3 is not modified.
- ⏳ First run against ASU-FR3's live stack: `AWS_TESTING.md` section 3.
- 📝 Stream mode (`--bridge stream`) showed speed spikes of 0.36-0.49 x vmax under CPU load. Trajectory mode is the
  default.

## Added after the review (December 2026)
| # | Change | Status |
|---|---|---|
| 24 | Supervisor node: the only owner of `/supervisor/mode`, with readiness checks before ON, a watchdog (stale inputs, silent policy or bridge, rejected chunks) and an operator page on :8080 (localhost) | ✅ rules unit-tested, node tested end-to-end over HTTP; `SUPERVISOR.pdf` |
| 25 | `vla instruct` / `vla mode` lost latched messages: they published as soon as *one* subscriber matched, then exited | ✅ `publish_latched_once`: waits until every discovered subscriber matches |
| 26 | ROS domains: 0 on our side vs 100/101 on ASU-FR3 | ✅ `./start-vla.sh mujoco\|isaac` = 100, `real` = 101, `standalone` = 102; launcher warns on a mismatch; Fast DDS default (`RMW=cyclone` optional) |
| 27 | Ready pose: team value `[0, -0.1521, 0, -2.4724, 0, 2.3288, 0.7853]`, TCP (0.460, 0, 0.230) pointing down, gripper 0.06 m (checked with ASU-FR3's MuJoCo model) | ✅ `vla home` through the gate; recorder refuses episodes starting elsewhere and stores the start deviation |
| 28 | Isaac overhead camera used the D455 lens: 90.5° wide vs 69.6° for the real D435 (objects 1.45x smaller) | ✅ D435 lens on the D455 asset; set `focalLength` from the lab `camera_info` |
| 29 | Camera settings were automatic (exposure, white balance), the D405 profile was silently ignored | ✅ versioned YAML, every automatic step pinned, `vla cam-tune` locks the values (`CAMERAS.md`) |
| 30 | No 3-D view without Isaac | ✅ `scripts/sim/mujoco_viewer.py`: ASU-FR3's MuJoCo arm mirrors `/joint_states`, with the bridge target as a ghost |
