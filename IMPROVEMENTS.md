# What changed: fr3_vla_ws now vs the original stack

Baseline: the initial commit `b56f673` ("Initial commit: FR3 SmolVLA workspace", 3 Dec 2026, 28 files).
Now: `main` on 8 Dec 2026 (45 commits; 77 files changed, +5,444 / -1,299 lines).
The branch `revision/vla-pipeline-hardening` (4-5 Dec) is a separate line that was never merged into main; it is not part of this comparison.

**In short:** the original was a working skeleton. It could run an untrained SmolVLA base on cameras and send joint trajectories, but
it had no way to produce training data, no training, no simulation it could be evaluated in, and several defaults that were unsafe on a
real arm. The stack now covers the whole loop (record in a digital twin, train, evaluate closed loop, run in the lab), keeps training
and live inference consistent, controls the arm through a compliant Cartesian controller, and starts paused behind a supervisor.
The policy itself does not solve the task yet (0 of 6 closed-loop successes so far); see "Honest status" at the end.

---

## 1. Safety and operation

| | original | now |
|---|---|---|
| Policy at start | `VLA_ACTIVE`: moves the arm as soon as inputs arrive | starts **PAUSED**; only the dashboard can activate it, after readiness checks |
| Model | default `lerobot/smolvla_base` (untrained for this robot), loaded silently | `VLA_MODEL` must be given; the node and launcher refuse to start without it |
| Missing cameras | launcher fell back to fake cameras | `--realsense` aborts if the cameras are missing; it never fakes inputs |
| Speed | joint position limits only | joint-speed limiter (`VLA_SPEED_LIMIT_FRAC`, 0.6 by default in the container) on top of the ASU-FR3 safety gate |
| Supervisor | a mode topic with no owner (dashboard defaulted to `VLA_ACTIVE`) | the dashboard owns `/supervisor/mode`: PAUSED / VLA_ACTIVE / TELEOP, activation rules, auto-pause |
| Auto-pause | none | on gate trip, stale policy inputs (>1 s), a second publisher on `/target_pose`, or the policy node disappearing |
| Gate interplay | bridge published continuously | bridge holds `/target_pose` only while streaming, so VR tele-op can run beside it without tripping the gate's two-publisher check |

## 2. Control: from joint trajectories to Cartesian impedance

Original: `FollowJointTrajectory` goals to the stiff `joint_trajectory_controller` (or raw `/target_joint`), with cosine blending of chunk seams.

Now: `--mode cartesian` by default (the trajectory and target_joint modes remain):
* **Forward kinematics in the bridge** (`vla_core/kinematics.py`): a NumPy FK chain read from `/robot_description` (`base` to `fr3_hand_tcp`).
  Each 50-step joint chunk becomes a TCP pose stream for CRISP's `cartesian_impedance_controller`. The joints go along as a nullspace reference.
* **30 Hz streaming with a 5 Hz low-pass**, a 1 s hold timeout, and a **seam fade** (0.4 s quintic) so a late or disagreeing chunk causes no
  hand or wrist-camera jump.
* **Controller watchdog:** switches back to the Cartesian controller after a twin or stack reset (which starts the trajectory controller).
* **Measured on noisy chunks:** tracking error **4.6 mm vs 11.9 mm** and jitter **0.33 mm vs 2.12 mm** (Cartesian vs trajectory mode).
  Live on the twin: the controller switch worked after every reset, with 0 refused commands and 0 gate trips.
* **Gripper:** through the Franka `GripperCommand` action (works on the twin and the real hand), with hysteresis sized for 40 mm parts.
  The original wrote 0/1 to a position-controller topic that did nothing on the twin.

## 3. Inference: fast and consistent with training

| | original | now |
|---|---|---|
| Image preprocessing | camera frame stretched to the checkpoint's shape (aspect ratio distorted) | one shared **512x512 letterbox** (`vla_core/preprocess.resize_rgb`), identical to SmolVLA's own resize (±0.5 px), used by both recorders and the live node |
| Joint state paired with pictures | the newest joint state, whatever its age | the joint state **at the picture's timestamp** (1 kHz history, interpolated): 20/20 snapshots matched, 0 ms error |
| Input reception | sensor callbacks drained between inferences in the inference loop | the input latch spins in **its own thread**; the main loop only runs inference |
| Image decoding | rclpy message conversion (limits a Python node to 9-24 Hz with two cameras) | raw CDR parsing with NumPy (`vla_core/fastimage.py`): one memcpy per frame |
| Latency | ~300 ms per chunk | **~53-145 ms** with `torch.compile` (CUDA graphs) and a persistent compile cache; flow-matching steps adjustable (`--num-steps`) |
| RTC | on/off switch | delay now measured honestly (picture age + preprocessing + inference). Benchmarked: RTC needs autograd, so it runs eager at 550-750 ms; for that reason it is off by default |
| Observability | log lines | `/vla/input_status` (1 Hz JSON: mode, input ages and rates, joint history, gripper) and 2 Hz 512x512 previews |

## 4. Data: a digital twin and a real recording pipeline

Original: a live recorder writing `.npz` at 30 Hz from the latest messages (action = `/isaac_joint_commands`), then a separate converter.
There was no simulation that could produce demonstrations.

Now:
* **Digital twin** (separate repository, `mujoco-isaac-integeration`): MuJoCo physics with the same CRISP controllers as the real arm, and
  Isaac Sim rendering the D435 and D405 cameras. The VLA container joins it on its own ROS domain (89, CycloneDDS loopback).
* **Two-stage recording:** physics first (scripted demonstrations, states only), then a lockstep **replay render** of every frame.
  Camera frames and joint states are exactly synchronized, which a live recording at 6.7 Hz camera rate cannot be.
  Output goes straight to a **LeRobot v3.0 dataset**.
* **Unattended batches** (`run_batch.sh`, `generate_episodes.sh`) with timeouts, status monitors and a pause point before rendering.
* **Automatic verification** of every episode: contact sheet, preview video, report (`vla verify`).
* **Sub-task labels** (approaching, grabbing, ...), a live step tracker, and per-episode instructions from the twin.
* **Correction episodes** (run 4): demonstrations that recover from errors, beside the clean ones.
* **Lab recording** (`reality/`): a command-driven recorder (`/recorder/command`: start / stop / discard) that writes a LeRobot dataset
  resampled onto an **exact 30 fps grid** (action = next state) and reports the achieved rate.
  **VR tele-op:** the Quest left controller's buttons (record, discard, pause) are relayed into the supervisor.

## 5. Training (absent in the original)

* `core/train/finetune_smolvla.py`: a wrapper around LeRobot training with a config fix, local bases (Arangol18 Franka base), profiles,
  and the standard SmolVLA recipe (action expert trained, VLM frozen). LoRA and merge tools were tried in runs 1-3 and then removed.
* `check_checkpoint.py`: reads camera names and shapes from a checkpoint before it is used.
* Chained runs (render, train, evaluate) that run overnight without supervision.

## 6. Evaluation (absent in the original)

* `sim/tools/eval_closed_loop.sh` + `eval_driver.py`: closed-loop attempts on the twin with seeds, resets through the supervisor, gate-trip
  detection and reasons, real-time attempt videos, honest refusal counts, and fallbacks (RTC off if RTC yields no chunks).
* Offline checks: training-episode error vs a hold-still baseline, and the same on held-out episodes.

## 7. Infrastructure

* **Layout:** `core/` (shared), `sim/` (twin), `reality/` (lab), with a shared `vla_core` package (schema, preprocessing, dataset writer,
  kinematics, pose stream, image parsing, QoS, previews). The original kept everything in `scripts/`.
* **Networks:** `VLA_NET=lab` (ASU-FR3's domain 101, CycloneDDS on the default-route network card); twin mode on domain 89 / loopback.
  The original used Fast DDS on domain 0.
* **Docker:** CycloneDDS added; transformers pinned to 5.4-5.5 (newer versions break SmolVLA at `past_key_values.crop`).
* **CLI:** `vla` gained state recording, replay, verification and lab recording commands; `start-vla.sh` passes commands, names, the model
  and the network.
* **Tests** (none in the original beyond a synthetic pipeline check): dataset schema, FK vs `/current_pose`, image parser vs rclpy,
  latch synchronization, pose stream, bridge modes, twin bridge, step tracker, and a 21-check supervisor stack on fake sensors.
* **Documentation:** `USER_GUIDE.md` (17 sections: install, recording, training, evaluation, lab, safety, troubleshooting, results),
  a new README, and `LAB_SETUP.md` in the lab bundle.

## 8. Bugs found and fixed along the way

* Training on 256x256 squashed images while the live node fed 480x640 stretched ones (the model never saw at run time what it trained on).
* RTC chunks arriving ~1.1 s late caused speed trips: measured, explained, RTC off by default.
* Pictures paired with the newest joint state instead of the one at their timestamp.
* A deadlock between the evaluation driver and the paused start.
* Gate trips from two bridges publishing on `/target_pose`; the watchdog stuck busy after a restart.
* Evaluation videos at a fixed 8 fps that looked sped up.

## Honest status (8 Dec 2026)

* **No closed-loop success yet:** 0 of 6 in every run so far. Run 3 reaches the red peg but does not grasp. In Cartesian mode it hovers about 5 cm
  above the peg (cause not yet investigated).
* **Offline:** run 3 fits its training episodes well (0.0028 rad vs 0.0174 for holding still) but generalizes only barely (0.0139 vs 0.0162 on held-out episodes).
  More demonstrations (run 4: 60, on the lab's CAD parts) is the current lever.
* The lab code (supervisor, recorder, VR relay, Cartesian bridge) has been tested on the twin and fake sensors only, not on the real arm.
* Run 3, the lab checkpoint, was trained on the old parts (red peg, blue block), not the lab's CAD pegs and plate.
