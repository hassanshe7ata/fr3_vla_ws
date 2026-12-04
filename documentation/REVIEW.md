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
| 13 | Recorder: action source decided at save time (mixed labels), no timestamps, frames silently dropped, default task label, 256x256 stretched images, Ctrl+C-only episodes | ✅ raw timestamped format, labels at conversion, session control topic, outcome metadata, letterboxed 320x240 |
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
| 22 | No tests | ✅ 23 unit + 9 end-to-end scenarios, no GPU |
| 23 | Host GPU: "Driver/library version mismatch" | 📝 dev laptop only; target is RTX 4070 / AWS |

## Open
- ⏳ Gazebo visualization (plan in `GPU_TRAINING_AND_GAZEBO.md`).
- ⏳ Episode start/stop on Quest buttons (small node next to `vr_gripper.py`).
- ⏳ Which checkpoint will be fine-tuned: data recorded here has 8-D state/action, cameras `overhead`/`wrist`, normalized
  gripper. A checkpoint trained on the old recordings (raw finger metres, 256x256 stretched images) is not compatible.
- ⏳ First lab session: confirm the D435/D405 640x480 profiles and the fixed exposure on the real devices.
