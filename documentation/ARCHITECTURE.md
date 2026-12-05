# FR3 VLA system architecture

## 1. Processes and data flow

```
 RealSense D435 (overhead) ──┐                                  ┌──────────── CRISP stack (ASU-FR3) ────────────┐
 RealSense D405 (wrist)   ───┤ /camera/*/color/image_raw         │                                                │
 (or Isaac Sim / fake cams)  │                                   │  safety_gate ── joint_trajectory_controller    │
                             ▼                                   │      ▲  ▲          joint_impedance_controller  │
 /joint_states ──────► local_vla_node ── /vla/action_chunk ──► vla_bridge_node ── FollowJointTrajectory goal ──┘  │
 /isaac_joint_states    (policy)        (JointTrajectory,       (delay comp,     /safety_gate/follow_joint_trajectory
 /vla/instruction  ─┐    5 Hz max        stamp = obs time)       blend, limit)   or /target_joint (stream mode)
 /supervisor/mode  ─┴──────────────────────────────────────────►  gripper ──► /gripper/gripper_position_controller/commands
                                                                                                                │
 dataset_recorder_node  ◄── same inputs + gripper commands (franka_gripper actions, CRISP topic, Isaac) ──────────┘
   raw episodes (.npz + .json)  ──►  vla convert (validate, label)  ──►  LeRobotDataset v3.0  ──►  fine-tune SmolVLA
```

| Process | File | Executor | Role |
|---|---|---|---|
| Policy | `scripts/nodes/local_vla_node.py` | latch in a background single-threaded executor; inference in the main thread | snapshot → policy backend → chunk |
| Bridge | `scripts/nodes/vla_bridge_node.py` | single-threaded | chunk → safe trajectory → CRISP |
| Recorder | `scripts/nodes/dataset_recorder_node.py` | single-threaded (exact 30 Hz, measured) | lab sessions → raw episodes |
| Supervisor | `scripts/nodes/supervisor_node.py` (+ `supervisor_ui.html`, rules in `fr3_vla_core/supervision.py`) | single-threaded ROS + HTTP threads | owns `/supervisor/mode`: readiness checks before ON, watchdog stop, UI on :8080 (localhost) |
| Fake FR3 | `scripts/sim/fake_fr3.py` | multi-threaded (blocking action server) | CRISP-gate-like action server, JTC-like execution, `/joint_states`, VR-teleop emulation |
| Fake cameras | `scripts/sim/fake_cameras.py` | single-threaded | 848x480 images rendered from the joint state |

All shared logic lives in **`fr3_vla_core/`** (`config.py` constants, `motion.py` bridge maths, `episode.py`
recording format and labelling, `imaging.py`, `policy.py` backends, `ros_io.py` ROS glue). Nodes and tools never
re-declare joint names, limits, topics or image preprocessing.

### Choosing hardware
`run_integrated_system.sh` / `vla rb` take `--robot crisp|fake`, `--cameras realsense|fake|external`,
`--policy smolvla|mock` (presets `--crisp`, `--realsense`, `--sim`). Nothing is substituted silently: a camera that
is not plugged in is a start-up warning, and the policy node keeps waiting with
`missing wrist camera: no publisher on /camera/d405/...` (or `... has 1 publisher(s) but no recent message` when a
driver is up but silent). A fake robot or fake cameras are not started if real publishers already exist; real robot +
fake cameras starts with a prominent warning.

## 2. Contracts

**State / action layout (everywhere):** `[fr3_joint1..7 (rad), gripper_opening]`. The gripper opening is
**normalized: 0 = closed, 1 = open**. The calibration that converts finger joint metres into it is chosen per topic
(`/isaac_joint_states` → Isaac fin-ray USD −0.0215..0.0185 m, `/joint_states` → Franka Hand 0..0.04 m), so sim and real
data share one meaning. The CRISP gripper adapter uses the same convention (> 0.5 opens).

**`/vla/action_chunk`** — `trajectory_msgs/JointTrajectory`:
`header.stamp` = observation time (full precision), `header.frame_id` = `vla_chunk/<id>`,
`joint_names` = the 8 names above (validated **by name**), `points[k].time_from_start = k / 30 s`.
Replaces the previous `Float32MultiArray` with a float32 time-of-day header (broke at midnight, positional).

**Latched topics** (transient-local): `/vla/instruction`, `/supervisor/mode`. The policy and the bridge start in
`IDLE` and move the arm **only** after an explicit `VLA_ACTIVE`. The supervisor node owns the mode: it publishes
`VLA_ACTIVE` only when its readiness checks pass, forces `IDLE` on a watchdog fault, and adopts (or refuses) an external
`vla mode on|off`. The value lives as long as its publisher: a restarted node falls back to `IDLE` (fail-safe).
Details: `documentation/SUPERVISOR.pdf`.

**Camera roles:** `overhead` (D435) and `wrist` (D405) → dataset features `observation.images.overhead` / `.wrist`.
The policy node maps cameras to policy inputs **by name**; anything else needs an explicit `--camera-map`.

**Time base:** wall clock (`time.time()`) on one host. Camera header stamps are used when plausible (RealSense);
Isaac sim-time stamps are replaced by reception time. Policy and bridge must run on the same host (or with chrony).

## 3. Safety layers (outer to inner)

1. **Supervisor gate** — no policy inference and no bridge dispatch unless `VLA_ACTIVE`; on withdrawal the bridge
   cancels the trajectory goal (controller holds) or freezes the stream target at the measured joints.
2. **Policy node** — refuses checkpoints whose state/action is not 8-D FR3 (e.g. `smolvla_base`, SO-100 6-D);
   `--allow-dim-mismatch` publishes to `/vla/action_chunk_debug`, which nothing executes. Stale images (>0.2 s),
   stale joints (>0.1 s), missing gripper state or instruction → no inference.
3. **Bridge** (`fr3_vla_core.motion`), per chunk:
   - malformed / non-finite / wrong spacing → rejected;
   - rows older than now + 1/f dropped (never execute the past); too old → whole chunk dropped;
   - **lunge check on the raw policy output**: first executed point > 0.25 rad from the measured joints → rejected
     (checked before blending, which would otherwise hide it — found by the e2e fault test);
   - cosine seam blend with the previous trajectory at the same absolute times;
   - clamp to joint range − 0.15 rad; rate limit to 0.25 × vmax (j1–4: 0.65 rad/s) starting from the reference the
     controller is executing (hand-over) when it is close to the measured joints, else from the measured joints;
   - gripper: hysteresis (close < 0.35, open > 0.65, ≥ 0.5 s between toggles).
4. **CRISP safety gate** (ASU-FR3) — re-checks the whole path (range − 0.10 rad, speed ≤ 0.70 × vmax from the joints
   now, TCP workspace), trips on force/torque, a second publisher on a target topic, or a bypass. Every bridge limit
   is tighter, so the gate should never have to refuse a VLA trajectory (asserted by the e2e tests).
5. Franka reflexes.

**Why `/target_joint` is not published in trajectory mode:** the gate trips on a second publisher there, and while the
joint trajectory controller is active it does not forward `/target_joint` anyway. Visualisation uses
`/vla/target_preview`.

### Bridge limits: are they logical?
The original bridge only clamped to the **hard** joint range (no margin, at the point where the robot's own reflex
fires) and had **no speed limit**; delay-compensated chunks often start 0.05–0.15 rad from the arm, which the gate
would refuse (0.7 × vmax over 33 ms = 0.06 rad). New defaults (all CLI-overridable, but never looser than the gate):

| Limit | Value | Reason |
|---|---|---|
| joint margin | 0.15 rad | gate uses 0.10; extra room for interpolation overshoot |
| speed | 0.25 × vmax (0.65 rad/s on j1–4, 1.3 on j5/j7) | gate trips at 0.70; teleop demos rarely exceed this |
| start deviation | 0.25 rad | = gate `max_joint_lead`; larger means the model predicts from a wrong state |
| joint-state age | 0.1 s | `/joint_states` runs at 1 kHz on the real robot |

Not covered by the bridge (left to the gate): Cartesian workspace, acceleration, collisions.

## 4. Tests (`vla test`, no GPU, ~80 s)

`tests/test_core.py` (23 unit tests: limiter, blending, timing, hysteresis, images, labelling, message contract,
joint-state merging) and `tests/test_pipeline_e2e.py` (9 closed-loop scenarios, real node processes on an isolated
ROS domain): IDLE gating and stop, CRISP-like gate never refuses, slow 0.9 s inference, injected lunge / NaN /
limit-drift faults, stream mode with Isaac sim-time stamps, camera loss stops policy and arm, recorder session →
valid labelled episode → `vla convert --dry-run`.

Bugs these tests found during the revision (all fixed): lunge hidden by blending; float-precision gap at the end of a
trajectory (stream mode stopped holding); stream mode backward jumps at chunk seams; `rclpy` MultiThreadedExecutor
jitter (recorder at ~22 Hz with 0.5 s gaps); recorder ignored the start task without `/vla/instruction`; recorder hang
on Ctrl+C; `vla mode` exiting before discovery so the mode never arrived.

## 5. Known limits / next steps
- Gazebo/RViz visualization of the closed loop (see `GPU_TRAINING_AND_GAZEBO.md`).
- VR demonstrations run through the **Cartesian impedance** controller; the policy is executed by the **joint
  trajectory** controller. Labels are measured joints (what the arm actually did), which keeps them executable, but the
  compliance differs; compare a few replayed demos in the lab.
- Episode start/stop is on a topic; binding it to Quest buttons (e.g. A = start/stop) is a small node in ASU-FR3.
