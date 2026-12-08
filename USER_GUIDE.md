# FR3 SmolVLA stack: user guide

How to run, record, train, evaluate and deploy the SmolVLA policy for the Franka Research 3 (FR3) peg-in-hole task, in the
digital twin and in the lab. Written 7 December 2026 for `fr3_vla_ws` commit `7978fdb` and later.

The twin itself (MuJoCo + CRISP physics, Isaac Sim rendering) has its own documents in the twin repository
[mujoco-isaac-integeration](https://github.com/hassanshe7ata/mujoco-isaac-integeration): `RUNBOOK.md` (start here),
`docs/BEGINNERS_GUIDE.md`, `docs/COMPLETE_GUIDE.md`, `docs/ROS_INTERFACES.md`, `docs/CAMERAS.md` and `contract/twin_contract.yaml`.

## Contents

1. [What the system is](#1-what-the-system-is)
2. [Install](#2-install)
3. [Five-minute check](#3-five-minute-check)
4. [The interface the policy sees](#4-the-interface-the-policy-sees)
5. [Record demonstrations (two-stage)](#5-record-demonstrations-two-stage)
6. [Sub-task labels (optional)](#6-sub-task-labels-optional)
7. [Train](#7-train)
8. [Check a checkpoint offline](#8-check-a-checkpoint-offline)
9. [Run the policy closed-loop in the twin](#9-run-the-policy-closed-loop-in-the-twin)
10. [Run on the real robot](#10-run-on-the-real-robot)
11. [Safety gate](#11-safety-gate)
12. [Monitoring unattended runs](#12-monitoring-unattended-runs)
13. [Data, checkpoints and exports](#13-data-checkpoints-and-exports)
14. [The `vla` command line](#14-the-vla-command-line)
15. [Troubleshooting](#15-troubleshooting)
16. [Results so far and known limits](#16-results-so-far-and-known-limits)
17. [File map](#17-file-map)

---

## 1. What the system is

```
                 digital twin (mujoco-isaac-integeration)                          VLA stack (this repo, container fr3_vla)
 ┌──────────────────────────────────────────────────────────┐      ┌───────────────────────────────────────────────────────┐
 │ MuJoCo physics + CRISP controllers + safety gate (ASU-FR3)│      │ local_vla_node.py   SmolVLA, 5 Hz, chunk (50, 8)      │
 │   /joint_states, /current_pose, /twin/* services          │─────▶│   inputs: 2 cameras + 8 joint values + instruction    │
 │ Isaac Sim: draws the scene, renders the two cameras       │      │ vla_bridge_node.py  chunk -> safety gate -> CRISP     │
 │   /camera/d405/color/image_raw  (wrist, 848x480)          │◀─────│   gripper -> GripperCommand action                    │
 │   /camera/d435/color/image_raw  (overhead, 640x480)       │      │ recorders, training, evaluation tools                 │
 └──────────────────────────────────────────────────────────┘      └───────────────────────────────────────────────────────┘
          ROS 2 Jazzy, domain 89, CycloneDDS on loopback (config/cyclone_lo.xml of the twin)
```

* **Task:** "pick up the red peg and insert it into the blue hole". Spare yellow and green pegs are distractors. Each seed is a
  different layout (seed 0 = nominal).
* **Policy:** SmolVLA (LeRobot 0.6.1), fine-tuned from `Arangol18/franka-lift-bottle-smolvla-base-60k` (Franka, joint space) with the
  standard SmolVLA recipe (action expert trains, VLM and vision encoder frozen). Runs 1-3 used LoRA; LoRA was removed on 8 Dec 2026.
* **State and action:** 8 values, the 7 arm joints and `fr3_finger_joint1` (both fingers move together). The action at frame t is the
  state at frame t+1 (absolute joint positions). The policy outputs a chunk of 50 actions (1.67 s at 30 Hz).
* **Cameras:** D405 on the wrist, D435 overhead. Both are letterboxed to 512x512 before the policy sees them (section 4).
* **Repository layout:** `core/` is shared by sim and lab (schema, preprocessing, dataset writer, nodes, training). `sim/` is twin-only
  (recorders, evaluation). `reality/` is lab-only (RealSense, live recorder). `vla_lib/` is the `vla` command line.

**Rule:** anything that defines the policy's inputs or outputs lives once, in `core/vla_core/` (`schema.py`, `preprocess.py`,
`dataset.py`). Never copy a constant or a resize into another file; import it.

## 2. Install

Tested on one machine: AWS g5.2xlarge (NVIDIA A10G 24 GB, 8 vCPU, 32 GB RAM), Ubuntu, Docker with the NVIDIA container toolkit.

1. **Twin.** Clone `mujoco-isaac-integeration` to `~/Desktop/mujoco-isaac-integeration` (or set `TWIN_DIR`) and follow its
   `RUNBOOK.md`: `scripts/setup.sh` fetches ASU-FR3 at the pinned commit, `cd build/asu && ./fr3 build` builds the image
   `asu-fr3:0.1.0-dev`, and Isaac Sim 6.2 must be in `~/isaacsim`.
2. **VLA image.** In this repo:
   ```bash
   docker build -t fr3_vla:jazzy -f docker/Dockerfile .
   ```
   The current image has transformers 5.22, which breaks SmolVLA in LeRobot 0.6.1. Until the image is rebuilt with the pinned
   Dockerfile, a git-ignored overlay `.pylib/` supplies transformers 5.5.4 and tokenizers 0.22.2. Recreate it if missing:
   ```bash
   ./start-vla.sh bash -c "pip install --no-deps --target .pylib 'transformers>=5.4,<5.6' 'tokenizers>=0.22,<=0.23' peft"
   ```
3. **Model files.** The Hugging Face cache lives on the host at `~/docker/vla/hf_cache` (`HF_CACHE_DIR`). The base model and the
   SmolVLM2-500M backbone download on first use, or copy them from an export zip (section 13).
4. **Optional:** `mkdir -p ~/.local/bin && ln -sf "$(pwd)/vla_lib/vla" ~/.local/bin/vla` to use `vla` from host terminals.

**Container launcher.** `./start-vla.sh` starts the container `fr3_vla` on the twin's ROS network and mounts this repo at
`/root/fr3_vla_ws`. With arguments it runs one command and exits:
```bash
./start-vla.sh                               # interactive shell
./start-vla.sh bash -c "python3 core/tools/test_dataset_schema.py"
VLA_NAME=fr3_vla_2 ./start-vla.sh            # a second container (names must differ)
```
Environment it sets: `ROS_DOMAIN_ID=89`, CycloneDDS loopback, `VLA_IMAGE_QOS=reliable`, `VLA_COMPILE=reduce-overhead`,
`VLA_SPEED_LIMIT_FRAC=0.6`, caches in `.cache/` (torch.compile, so later starts are fast).

`data/` is written by the container and is owned by root on the host. Read it freely; to delete or edit, use the container or `sudo`.

## 3. Five-minute check

```bash
# terminal 1, twin repo: the twin as a service (headless physics + /twin/* interface)
cd ~/Desktop/mujoco-isaac-integeration && scripts/serve.sh 0
./run.sh conform                               # contract checker: every topic and service as promised

# terminal 2, twin repo: live cameras for closed-loop use (headless Isaac, ~6.7 Hz)
./run.sh cameras --subframes 1

# terminal 3, this repo
./start-vla.sh
python3 -c "from twin_client import TwinClient as T; print(T().status())"   # state READY, gripper_mm ~60
vla in --once                                  # both cameras, joint states, instruction, supervisor mode
python3 core/tools/test_dataset_schema.py      # dataset writer round trip
python3 sim/tools/test_twin_bridge.py --mode cartesian   # bridge moves the arm and the gripper in the twin
python3 core/tools/test_fk.py --seconds 5      # forward kinematics vs the stack's measured TCP pose
```

Twin lifecycle from Python (inside the container):
```python
from twin_client import TwinClient
t = TwinClient()
t.reset(7)               # new layout, seed 7; returns when READY (the stack restarts, ~14-30 s)
t.status()               # {state, seed, gate, gripper_mm, layout, ...}
t.episode_result()       # {success, depth_mm, tilt_deg, radial_mm, ...} judged from the true peg pose
```

## 4. The interface the policy sees

All values come from `core/vla_core/schema.py`.

| item | value |
|---|---|
| state / action | 8 floats: `fr3_joint1..7`, `fr3_finger_joint1` (metres per finger, 0 closed, 0.04 fully open) |
| action meaning | absolute joint positions; `action[t] = state[t+1]` |
| chunk | (50, 8) at 30 Hz |
| wrist camera | `/camera/d405/color/image_raw` (the lab D405 may publish `.../image_rect_raw`, both accepted) |
| overhead camera | `/camera/d435/color/image_raw` |
| image preprocessing | `vla_core.preprocess.resize_rgb`: keep the aspect ratio, resize to fit 512x512, black padding on top and left |
| dataset camera keys | `observation.images.overhead`, `observation.images.wrist` (mapped to the base model's `frontview`, `wrist_camera` in training) |
| instruction | `/vla/instruction` (std_msgs/String) |
| supervisor | `/supervisor/mode`: the node only infers in `VLA_ACTIVE`; it starts `PAUSED` (since 8 Dec 2026) |
| output | `/vla/action_chunk` (Float32MultiArray: 5 header values + 400), `/vla/metrics` |

**Why the letterbox matters.** SmolVLA internally resizes every image to 512x512 with padding (`resize_imgs_with_padding`).
The recorders and the live node both call `resize_rgb`, so the picture is identical in training and at run time and the model's own
resize changes nothing. Before 7 Dec 2026 the dataset stored 256x256 squashed squares while the live node fed 480x640 images; a model
trained on one and run on the other sees different pictures. Datasets or checkpoints from before that date (`*_256`, runs 1 and 2)
do not work with the current preprocessing.

## 5. Record demonstrations (two-stage)

**Scene (since 8 Dec 2026):** the lab's CAD parts, `assets/parts_v2` in the twin: four pegs (red 25, blue 30, grey 36, orange 20 mm
diameter, 30-41 mm tall) and a red plate with one 18 mm blind hole per peg. Each seed picks the target peg and the instruction,
e.g. "put the orange peg in its hole"; the other pegs are distractors. The demonstrator holds the peg by its top 12 mm, inserts it as
deep as the fin-ray fingertips allow (8-17 mm), releases it, and it settles to the bottom. **Correction episodes** (seeds 500-599) make
one scripted mistake and recover in the same episode: `missed_grasp`, `high_grasp`, `beside_hole`, `overshoot`. The recorder stores the
twin's instruction and layout per episode. Hole clearance is 0.5 mm radial in simulation (the CAD fits are 0.1-0.4 mm).

Live camera recording is disabled against the twin (`vla rec` refuses while the twin is up). Recording is split so the physics run
stays fast and the pictures are exact:

1. **Stage 1, states.** The twin resets to a seed, the scripted demonstrator (CRISP Cartesian impedance) does the task, and the VLA
   stack records joint states, finger width and part poses at 30 Hz into `data/states/episode_NNNN.npz` (format `twin_episode_v1`,
   see the twin's `twin/episode_format.md`), with the twin's success verdict and a gate-trip flag.
2. **Stage 2, render.** Isaac Sim replays every successful episode with no physics, renders both cameras for each recorded row and
   publishes them in lockstep (it waits for an acknowledgement per row).
3. **Stage 3, write.** `replay_recorder_node.py` stores one frame per row straight into the LeRobot dataset `data/lerobot_dataset`
   (mp4 video, 30 fps) and verifies the episode: `data/verify/<episode>/contact_sheet.jpg` (8 moments, both cameras),
   `preview.mp4`, `report.json` (PASS/WARN/FAIL).

**Unattended batch (recommended).** One command brings the twin up, records every seed, stops the twin, renders and writes:
```bash
setsid nohup sim/tools/run_batch.sh --seeds "25 26 27 28 29 30" > logs/batch_nohup.log 2>&1 < /dev/null &
sim/tools/batch_status.sh                     # progress
```
Timing on the A10G: stage 1 about 1.3 min per seed; stages 2-3 about 6 min per episode at 512x512 (Isaac renders ~5 frames/s).
Failed or gate-tripped demonstrations are skipped. `data/rendered.json` lists what is already in the dataset; dataset episode i is
its i-th entry.

**Parts of it by hand.**
```bash
sim/tools/generate_episodes.sh --seeds "1 2 3" --stage1-only    # twin up: record states only
sim/tools/generate_episodes.sh --stage2-only                     # twin stopped: render everything not yet in the dataset
vla rec-states --seconds 75                                      # stage 1 for whatever the arm does now (e.g. manual control)
vla rec-replay                 # stage 3 listener; then in the twin repo: ./run.sh replay /path/episode_0001.npz --publish
vla verify --episode 4         # re-verify one dataset episode
python3 /root/twin/episode_check.py data/states/episode_0001.npz # check a states file
```

**Re-render with other camera settings.** Keep `data/states/`; move `data/lerobot_dataset`, `data/rendered.json` and
`data/verify` aside and run `generate_episodes.sh --stage2-only`. No new demonstrations are needed.

**Remove a bad episode.** In-place deletion fails on LeRobot 0.6.1. Write a new dataset and swap the folders:
```bash
lerobot-edit-dataset --repo_id hassan/fr3_peg_in_hole --root data/lerobot_dataset --new_root data/lerobot_dataset_new \
  --operation.type delete_episodes --operation.episode_indices "[5]"
```

## 6. Sub-task labels (optional)

Labels name the phase of each frame with one word: approaching, grabbing, lifting, carrying, aligning, inserting, releasing,
retracting. They come from rules on the recorded states (finger width, peg height, peg distance to the hole), exact in sim.
```bash
python3 sim/tools/label_rules.py                     # data/states -> data/labels/<episode>.json (checks order, no empty phase)
python3 sim/tools/relabel_dataset.py --dst /root/fr3_vla_ws/data/lerobot_dataset_steps   # task becomes "<task>. Step: <word>"
python3 sim/tools/test_step_tracker.py               # the live tracker agrees with the offline labels
```
A policy trained on labelled data must be told the current step at run time: `eval_closed_loop.sh --steps` runs
`sim/nodes/step_tracker.py` (an oracle using the true peg pose in sim). In the lab a step source does not exist yet.
Run 2 used labels on the old 256 data; run 3 (current) uses the plain instruction.

## 7. Train

```bash
./start-vla.sh bash -c "python3 core/train/finetune_smolvla.py \
  --base /root/fr3_vla_ws/data/bases/arangol18 --profile Arangol18/franka-lift-bottle-smolvla-base-60k \
  --steps 25000 --batch-size 32 --save-freq 12500 --output-dir /root/fr3_vla_ws/data/outputs/MY_RUN" > logs/train_MY_RUN.log 2>&1
```

What the wrapper does: runs `lerobot-train` with the standard SmolVLA recipe: the action expert (about 100 M parameters) and the
state/action projections train, the VLM and the vision encoder stay frozen (`train_expert_only`, `freeze_vision_encoder`), AdamW,
cosine decay with warmup. It maps our cameras to the chosen base's camera names, sets the decay length to the run length, and fixes
the saved `config.json` state shape to 8. The checkpoint for inference is `checkpoints/N/pretrained_model` (standalone).
LoRA training and the merge tools were removed on 8 Dec 2026; the LoRA runs 1-3 keep their `pretrained_model_merged` folders.

| option | meaning |
|---|---|
| `--root` | dataset folder (default `data/lerobot_dataset`) |
| `--base`, `--profile` | starting checkpoint and the camera mapping for it (`vla_core.schema.BASES`) |
| `--steps`, `--batch-size`, `--save-freq` | ~1 s per step at batch 32 on the A10G; each saved checkpoint is ~1.3 GB |
| `--lr`, `--warmup` | peak learning rate (1e-4) and warmup steps (1000), the SmolVLA recipe values |
| `--eval-split F` | hold out a fraction of episodes for an eval loss (use with 20+ episodes) |
| after `--` | any `lerobot-train` option, e.g. `--dataset.episodes=[...]` |

**Schedule rule.** The decay always spans the whole run (runs 1 and 2 stopped at 4,000 of SmolVLA's default 30,000 decay steps, at
near-peak learning rate).

**Unattended chain:** `sim/tools/run_v4.sh` records 30 clean + 30 correction episodes, trains, runs the offline check and the
closed-loop evaluation. Copy it for new experiments; do not edit a chain script while it runs (bash reads it as it goes; replace a
script with `mv` of a new file instead). A file `logs/HOLD_STAGE2` pauses a batch between physics recording and rendering.

## 8. Check a checkpoint offline

```bash
python3 core/train/check_checkpoint.py data/outputs/MY_RUN/checkpoints/last/pretrained_model --episode 20 --frames 40
```
It checks the config dimensions (8/8), predicts chunks on dataset frames and prints the mean chunk error next to a hold-still baseline
(predicting "stay where you are"). Compare a training episode with a held-out one: if the held-out error is not clearly below its
hold-still baseline, the policy does not generalise yet and a closed-loop run will mostly drift.

## 9. Run the policy closed-loop in the twin

**Evaluation with videos (recommended):**
```bash
sim/tools/eval_closed_loop.sh --model /root/fr3_vla_ws/data/outputs/MY_RUN/checkpoints/last/pretrained_model_merged \
  --seeds "19 20 21 22 3 12" --name MY_RUN --seconds 60 --speed-limit 0.6 --no-rtc          # bridge mode cartesian (default)
```
It starts the twin, the live cameras and one container with the bridge, the policy node and the driver. Per seed: pause the policy,
reset the twin, set `VLA_ACTIVE`, publish the instruction, record the attempt, stop after 60 s or 3 s of continuous gate trip.

| option | meaning |
|---|---|
| `--no-rtc` | compiled inference, ~145 ms per chunk. **Use this.** Without it the script runs RTC (see below) |
| `--bridge-mode M` | `cartesian` (default: compliant, FK, see "Controller" below), `trajectory`, `target_joint` |
| `--num-steps N` | flow-matching denoising steps (checkpoint default 10; RTC mode defaults to 5) |
| `--speed-limit F` | the bridge stretches chunk timing so no joint exceeds F x its speed limit (instead of the gate refusing it) |
| `--steps` | send "task. Step: word" from the live tracker (checkpoints trained on labels) |
| `--compile MODE` | torch.compile mode (default from `VLA_COMPILE`) |

Output: `data/demos/NAME/seed_NN/attempt.mp4` (wrist | overhead, real time), `contact_sheet.jpg`, `result.json`,
`data/demos/NAME/results.json`, `logs/eval_NAME_summary.md`, and the node, bridge and driver logs in `logs/eval_NAME_*.log`.
Outcome classes, best that happened: SUCCESS (peg in the hole), NEAR_HOLE (within 3 cm of the hole axis), LIFTED (> 2 cm),
GRASPED_OR_MOVED (> 1 cm), REACHED (hand within 5 cm of the peg), NO_CONTACT.

**Real-time chunking (RTC).** RTC guides each new chunk to agree with the part of the previous one still running. It needs autograd, so
it cannot use the compiled model: inference rose to 600-750 ms with Isaac sharing the GPU, chunks arrived ~1.1 s late, and the arm
jumped and tripped the gate on speed (run 3: 5 of 6 attempts). Keep it off on this machine. Benchmark: `core/tools/bench_rtc.py MODEL`.

**Manual closed loop** (for watching or debugging):
```bash
# twin repo: scripts/serve.sh 3   and   ./run.sh cameras --subframes 1
# this repo, inside ./start-vla.sh:
python3 core/nodes/vla_bridge_node.py --mode cartesian --speed-limit-frac 0.6 &
python3 core/nodes/local_vla_node.py --model-id /root/fr3_vla_ws/data/outputs/MY_RUN/checkpoints/last/pretrained_model_merged --max-image-age 0.35 &
ros2 topic pub --once /supervisor/mode std_msgs/String "{data: VLA_ACTIVE}"
vla instruct "pick up the red peg and insert it into the blue hole"
vla chunks                                     # live chunk rate and latency
```

Node options (`local_vla_node.py`): `--model-id`, `--rate-hz` (5), `--compile MODE|off`, `--max-image-age` (seconds; 0.35 for the twin's
cameras, which are ~130 ms old when they arrive), `--rtc`, `--rtc-exec-horizon`, `--rtc-guidance-weight`, `--num-steps`.
Bridge options (`vla_bridge_node.py`): `--mode cartesian|trajectory|target_joint`, `--pose-filter-hz` (5), `--hold-timeout` (1 s), `--speed-limit-frac`, `--blend-steps` (8),
`--grip-close-below` / `--grip-open-above` (per-finger metres, 0.023 / 0.027 with a dead zone in between), `--gripper actions|crisp`.

**How chunks are executed.** The bridge receives a chunk ~0.5 s after its pictures were taken (picture age, waiting for a fresh
picture, inference), skips the actions whose time has passed, blends the seam with the running chunk and executes the rest (cartesian mode: as a
`/target_pose` stream, see below; trajectory mode: as a `FollowJointTrajectory` goal to `/safety_gate/follow_joint_trajectory`).
A new chunk replaces the running one (~2-5 per second).
The gripper value is turned into open or close with hysteresis and sent as a `GripperCommand` action.

**Controller: Cartesian impedance through forward kinematics (default since 8 Dec 2026).** The policy stays in joint space; the
bridge's `--mode cartesian` executes it on CRISP's compliant `cartesian_impedance_controller`, the controller the demonstrations were
recorded with:

1. Each chunk is delay-compensated and seam-blended in joint space as before, then time-stretched by `--speed-limit-frac`.
2. Forward kinematics (`core/vla_core/kinematics.py`, numpy, from the URDF the stack publishes on `/robot_description`) turns every
   step into a TCP pose: frame `fr3_hand_tcp` in `base`, exactly what the controller regulates and the gate checks. Checked against
   the stack's measured pose while the arm moved 40 cm: median 0.000 mm, max 0.33 mm, rotation max 0.009 deg (`core/tools/test_fk.py`).
3. A 30 Hz timer streams the pose for "now" (interpolated, through a one-pole low-pass, `--pose-filter-hz`, default 5) to
   `/target_pose`, and the joints to `/target_joint` as the controller's weak nullspace reference (stiffness 2). The safety gate then
   ramps speed and limits the lead (5 cm) as for every Cartesian target.
4. No chunk for `--hold-timeout` (1 s): the bridge stops publishing and the controller holds its last target, so a paused policy or a
   reset never receives a stale target.
5. A watchdog checks the active controller every second and switches back to Cartesian impedance (holding the measured pose first):
   a twin reset restarts the stack with `joint_trajectory_controller` active.

Same noisy policy-like input (0.01 rad per joint per step, new chunk every 0.2 s), `sim/tools/test_bridge_modes.py`:

| mode | tracking error (median) | TCP jitter | max joint speed |
|---|---|---|---|
| `trajectory` (stiff `joint_trajectory_controller`) | 11.9 mm | 2.12 mm | 1.39 rad/s |
| `cartesian` | 4.6 mm | 0.33 mm | 0.24 rad/s |
| `cartesian`, noise 0.02 rad | 7.3 mm | 0.60 mm | 0.34 rad/s |

Other modes: `--mode trajectory` (the gate requires `joint_trajectory_controller` to be active), `--mode target_joint` (`/target_joint`
only, for `joint_impedance_controller`). Only one node may publish `/target_pose`: the gate trips on two publishers.
Twin stack: ASU-FR3 pinned at `fac2878` (main of 4 Dec 2026).

## 10. Run on the real robot

### 10.1 What runs where

| machine / container | what | how |
|---|---|---|
| ASU-FR3 container (lab PC) | FR3 driver, CRISP controllers, safety gate, VR tele-op | `./fr3 up real` (domain 101), `./fr3 vr` for tele-op |
| ASU-FR3 container | left-controller relay -> supervisor commands | `reality/launch/vr_buttons.sh` (pipes the script in; nothing is installed there) |
| fr3_vla container | cameras, supervisor (web page), policy, bridge, recorder | `VLA_NET=lab ./start-vla.sh`, then the commands below |

`VLA_NET=lab` puts the container on the lab stack's network: ROS domain 101, CycloneDDS multicast on the network card of the default
route (`config/cyclone_lab.xml`, identical to ASU's `cyclone_config.xml`). Set `ROS_NETWORK_INTERFACE` or `ROS_DOMAIN_ID` if the lab
stack was started with other values.

### 10.2 The dashboard (supervisor)

`core/nodes/camera_web_dashboard.py`, the web page at **http://localhost:8080**, is the only node that decides who may move the arm. It
publishes `/supervisor/mode` (2 Hz) and the task on `/vla/instruction` (1 Hz):

| mode | meaning |
|---|---|
| `PAUSED` (start) | the policy infers nothing; the bridge holds no publishers |
| `VLA_ACTIVE` | the policy drives the arm. **Refused** while the gate is TRIPPED, another node publishes `/target_pose` (VR tele-op), no policy node runs, or cameras / joints are stale (> 1 s) |
| `TELEOP` | the VR tele-op drives the arm; the VLA stack stays silent |

It drops `VLA_ACTIVE` to `PAUSED` by itself when the gate trips, a second `/target_pose` publisher appears, or data go stale. The page
shows the mode, gate state and reason, the active controller, who publishes `/target_pose`, the policy's camera and joint ages and
rates, chunk rate / inference time / picture age, joints, gripper, the recorder and an event log.

**Lowest priority by design.** The dashboard subscribes to no camera, joint-state or pose stream. Its pictures are 512x512 JPEG previews
at most 2 per second (`/vla/preview/wrist`, `/vla/preview/overhead`, `vla_core/preview.py`): from the policy node the exact pictures the
model was given (encoded in a background thread after the chunk is published), from the recorder the recorded or latest pictures
(letterboxed in that thread). Camera and joint health come from the policy node's and the recorder's own 1 Hz report
(`/vla/input_status`: ages, rates, joints, gripper), i.e. from the inputs the policy actually uses. `--display-only` shows without
publishing a mode (used by `run_integrated_system.sh --test`). Buttons: **PAUSE** (also the space bar), Activate VLA,
Tele-op mode, Record, Stop & save, Discard, Reset gate, and the task. The same commands come from the VR left controller or a script:
`ros2 topic pub --once /supervisor/command std_msgs/String "{data: activate}"` (`pause`, `activate`, `teleop`, `record_toggle`,
`record_start`, `record_stop`, `record_discard`, `reset_gate`, `task:<text>`).

Why the bridge matters here: the safety gate trips when two nodes publish `/target_pose` or `/target_joint`. The Cartesian bridge
therefore creates its publishers only while chunks arrive and releases them 1 s after the last one, so an idle VLA stack and the VR
tele-op can run side by side.

### 10.3 Policy roll-outs on the real arm

```bash
# lab PC, ASU-FR3:   FR3_TCP_XYZ="-0.00135 0 0.12012" ./fr3 up real      (custom gripper TCP; see ASU docs)
VLA_NET=lab VLA_MODEL=/root/fr3_vla_ws/data/outputs/<run>/checkpoints/last/pretrained_model_merged ./start-vla.sh
# inside:
vla rb realsense          # cameras + supervisor + bridge (cartesian) + policy; everything starts PAUSED
# open http://localhost:8080, check cameras / gate / "ready to activate", set the task, press Activate VLA; PAUSE (space) any time
```
`vla rb` refuses to start without `VLA_MODEL` (no silent fallback to the untrained `smolvla_base`) and aborts when the RealSense
cameras are not plugged in (no simulated pictures next to a real arm). It also aborts (exit 4) when a camera's aspect ratio differs
from training (wrist D405 848x480, overhead D435 640x480: the letterbox bands would differ), printing the launch parameter to fix;
`launch_realsense_cameras.sh` (used for recording) does the same, so lab datasets match sim datasets. Check alone:
`python3 core/tools/check_cameras.py`; override with `VLA_CAM_CHECK=off`, or `VLA_WRIST_RES=WxH` / `VLA_OVERHEAD_RES=WxH` after
re-rendering with other cameras. Start with `VLA_SPEED_LIMIT_FRAC=0.6` (the default), a person at
the emergency stop, and activate only after the chunks look sane on the page.

### 10.4 Recording demonstrations with the VR tele-op

```bash
# 1. ASU-FR3: ./fr3 up real ; activate cartesian_impedance_controller (./fr3 run real 15 --activate) ; ./fr3 vr
# 2. this repo, lab container:
VLA_NET=lab ./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; \
  bash reality/launch/launch_realsense_cameras.sh & python3 core/nodes/camera_web_dashboard.py & vla rec --commands"
# 3. host: reality/launch/vr_buttons.sh       (left controller -> supervisor)
# 4. page: Tele-op mode, set the task. Left X = start / stop+save an episode, left Y = discard, left grip = PAUSE.
```
The recorder (`reality/nodes/dataset_recorder_node.py`) writes each episode straight into `data/lerobot_dataset_lab` with the same
schema as the sim dataset: 512x512 letterboxed cameras, 8-value state at the pictures' stamp, `action[t] = state[t+1]`, the task shown on
the page when the episode started (it warns if no task was set). Frames keep their picture stamps and every episode is resampled onto
an exact 30 fps grid, so dataset time equals real time; the save message reports the achieved picture rate and warns below 24 fps.
Episodes are written in the background (video encoding), so the next one can start at once. `vla rec` without `--commands` records at
once and Ctrl+C saves (one episode).

### 10.5 Checks without the robot

```bash
ROS_DOMAIN_ID=77 ./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; python3 core/tools/test_supervisor_stack.py --urdf FR3_URDF"
python3 core/tools/test_fastimage.py
```
`test_supervisor_stack.py` runs the dashboard, recorder and bridge on fake cameras, joints and gate in a private ROS domain and checks
21 behaviours (start PAUSED, previews only, no camera subscription in the dashboard, activation rules, auto-pause on VR and on a gate trip,
bridge publishers only while streaming, task, record / save / discard into a 512x512 dataset). `test_latch_sync.py` checks the policy's
picture/state pairing with 1 kHz joints and 150 ms old pictures while the main thread is busy (20/20 at the stamp, 0 ms error). Both
passed 8 Dec 2026. Not yet verified on the real robot: everything in this section.

**Synchronization in the policy node.** The observation latch runs in its own thread and receives continuously, also during inference
(before 8 Dec 2026 it was drained only between inferences, so the 1 kHz joint history held a few samples and the state at the pictures'
stamp was usually missing). Each inference uses the newest pictures and the joint state at their stamp.

**Image reception.** Python nodes receive camera images serialized (`raw=True`) and parse them with NumPy (`vla_core/fastimage.py`):
rclpy's own conversion of 1 MB images limited a node to ~9-24 pictures/s. Same pixels (checked against rclpy's deserializer).

## 11. Safety gate

Every command passes the ASU-FR3 safety gate (`build/asu/tools/safety_gate.py` in the twin, unmodified; values in
`build/asu/config/lab_config.py`, `GATE`). It refuses a trajectory that is too fast or leads too far ahead, and trips (freezes the arm)
on measured events:

| check | value |
|---|---|
| joint speed | 0.70 x the Franka limit (2.62 rad/s joints 1-4, 5.26 / 4.18 / 5.26 joints 5-7) |
| external force / torque | trip at 15 N per axis / 15 N·m (the real arm's own reflex: ~20 N) |
| lead of the command over the measured joints | 0.25 rad |
| hand linear speed | 0.45 m/s |

Owner's rule: any loosened threshold must stay below the Franka limit divided by 1.1 (speed fraction at most 0.909, force and
torque at most 18.2). Check a profile with the twin's `tools/check_gate_profile.py` (read-only). Runtime parameters can only lower the
limits. A trip clears with `/safety_gate/reset` once the arm is at rest; the twin's `/twin/reset` restarts everything.

## 12. Monitoring unattended runs

| script | shows |
|---|---|
| `sim/tools/batch_status.sh` | recording batch: seeds done, dataset size, verify verdicts |
| `sim/tools/render_status.sh [--once]` | re-render, training step / time left / loss, chain state (refreshes every 30 s) |
| `sim/tools/chain_status.sh` | the older two-run experiment chain |
| `tail -f logs/<chain>.log` | any chain's one-line-per-step log |

Long jobs are started with `setsid nohup ... &` so they survive a closed terminal; they do not survive a reboot or sleep.

## 13. Data, checkpoints and exports

Everything below is in `data/` (git-ignored, root-owned).

| path | content |
|---|---|
| `lerobot_dataset/`, `states/`, `verify/`, `rendered.json` | run 4 data, new scene (CAD pegs and plate), in progress on 8 Dec 2026 |
| `lerobot_dataset_v1_512/`, `states_v1/`, `labels_v1/`, `verify_v1/`, `rendered_v1.json` | run 3 data, old scene (red peg, blue block): 23 episodes, 512x512 |
| `bases/arangol18/` | starting checkpoint (local copy with the tokenizer fix) |
| `outputs/lora_v3_512/checkpoints/last/pretrained_model_merged` | **lab checkpoint today** (run 3; old scene; joint space, 512 letterbox) |
| `outputs/run4_expert/` | run 4 (new scene, standard recipe), when trained |
| `demos/<run>/` | evaluation videos and results |
| `*_256`, `lerobot_dataset_steps`, `outputs/lora_v1_plain`, `outputs/lora_v2_steps` | old 256 data and runs, incompatible with the current preprocessing |

**Exports** (in `~/Desktop/VLA_stack/`):
* `fr3_vla_export_run3.zip` (4.1 GB): the dataset, states, labels, verify reports, base model, run-3 checkpoint, SmolVLM2-500M backbone,
  run-3 demos and logs, with `MANIFEST.md`. To use it on another machine, put `models/SmolVLM2-500M-Video-Instruct/` into the
  Hugging Face cache as `hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/4cde9d208e19519c36917aa170fffc7e381aa0ad/`.
* `domainrandomizationtrial1data-256data.zip`: backup of the first (256) dataset.

## 14. The `vla` command line

Inside the container (or from the host with the symlink of section 2). Full table: [vla_lib/README.md](vla_lib/README.md).

| command | what |
|---|---|
| `vla in [--once]`, `vla in png` | watch the inputs (cameras, joints, instruction, mode), save camera PNGs |
| `vla chunks [--once]` | watch `/vla/action_chunk` and `/vla/metrics` |
| `vla instruct "<text>"` | publish the instruction |
| `vla gripper open\|close\|grasp\|move M` | drive the gripper through the GripperCommand action |
| `vla rec-states`, `vla rec-replay`, `vla verify` | twin recording (section 5) |
| `vla rec [--commands]` | lab recording into `data/lerobot_dataset_lab` (section 10.4) |
| `vla conv`, `vla vd` | legacy `.npz` conversion, Rerun viewer |
| `vla rb [crisp\|realsense]`, `vla rr` | integrated launcher: supervisor + bridge + policy (needs `VLA_MODEL`), starts PAUSED |

## 15. Troubleshooting

| symptom | cause and fix |
|---|---|
| `VLA waiting: Stale D435 overhead image` | live cameras ~6.7 Hz, pictures ~130 ms old: use `--max-image-age 0.35`; check `./run.sh cameras` is running |
| no images arrive in the container | images need reliable QoS over loopback: `VLA_IMAGE_QOS=reliable` (set by `start-vla.sh`) |
| `past_key_values.crop` error | transformers too new: the `.pylib` overlay is missing (section 2) |
| `[CAMERA FAIL] D405 wrist: 640x480 ... trained on 848x480` | the D405 runs at another aspect ratio than training: add `rgb_camera.color_profile:=848x480x30` (some librealsense versions: `depth_module.color_profile`) to its `rs_launch.py` line in `reality/launch/launch_realsense_cameras.sh` and `core/launch/run_integrated_system.sh` |
| first node start takes minutes | torch.compile builds CUDA graphs once per image shape; later starts use `.cache/` |
| `Conflict. The container name "/fr3_vla" is already in use` | another container is running: `docker exec` into it, or start with `VLA_NAME=other` |
| all chunks refused, gate TRIPPED | a trip blocks everything except homing: reset the twin (`TwinClient().reset(seed)`) or call `/safety_gate/reset` at rest |
| eval resets time out | the policy was commanding during the reset; the driver pauses it (`/supervisor/mode PAUSED`) around resets |
| arm jerks, speed trips, chunk `skipped d=30+` in the bridge log | chunks arrive too late: turn RTC off, keep the GPU free of other jobs |
| eval video looks fast or stuttering | videos before 7 Dec 2026 were written at a fixed 8 fps; the driver now writes real-time video |
| eval video looks jerky (steps) | the twin's live cameras render ~6.6 pictures/s, each held until the next; the arm itself moves smoothly. Training data is 30 fps (checked: no out-of-order frames; image jumps only where the gripper closes). The policy uses one picture per chunk, so the rate only limits reaction time |
| picture and joint state from different times | fixed 8 Dec 2026: `local_vla_node` pairs the pictures with the joint state at the pictures' stamp (as in training), not the newest one; the chunk log prints `picture age` and `state at stamp` |
| `Permission denied` on `data/` from the host | root-owned (written by the container): use the container or `sudo` |
| policy picks the wrong peg / squashed-looking images | a 256-era checkpoint or dataset with the current preprocessing; retrain on the 512 dataset |

## 16. Results so far and known limits

| run | data | training | closed loop (6 seeds, 60 s) |
|---|---|---|---|
| v1 plain | 19 demos, 256 squashed | LoRA r16, 4k steps, LR never decayed | 0/6, no grasp |
| v2 steps | same, one-word labels | same | 0/6, touched a peg once |
| **v3 512** | 19 demos, 512 letterbox | LoRA r64, 25k steps, LR 2e-4 cosine | 0/6; RTC off: no speed trips, seed 3 put the peg between the fingers then opened, seed 20 reached the red peg, others drifted; Cartesian mode: hovers ~5 cm above the peg |
| v4 (in progress) | new scene: 30 clean + 30 correction demos, one named peg of four | standard recipe (expert), 25k steps, batch 32 | paused for the lab on 8 Dec 2026 after physics recording; rendering, training and eval resume with `rm logs/HOLD_STAGE2` |

Offline (run 3): training episode error 0.0028 rad vs hold-still 0.0174 (fits well); held-out 0.0139 vs 0.0162 (barely better than
standing still). Known limits:
* **Run 3 (the lab checkpoint on 8 Dec) was trained on the OLD parts** (red peg, blue block). In the lab with the CAD pegs and plate expect it to approach but not to solve the task; run 4 is trained on the new parts.
* **Too few demonstrations for new layouts.** More seeds (50-100) is the next lever; `run_batch.sh` makes them unattended.
* **No grasp yet.** The policy approaches but does not close at the right moment.
* **Execution controller:** runs 1-3 were evaluated on the stiff `joint_trajectory_controller`; the compliant Cartesian mode
  (section 9) is the default from 8 Dec 2026.
* **Camera rate** 6.7 Hz with two cameras on one GPU limits how fast the policy can react.
* Parts' sizes, masses and friction are assumed values; the D435 intrinsics are assumed.

## 17. File map

| path | role |
|---|---|
| `start-vla.sh` | container launcher on the twin's ROS network |
| `docker/Dockerfile` | image `fr3_vla:jazzy` (ROS 2 Jazzy, LeRobot 0.6.1, pinned transformers) |
| `core/vla_core/schema.py` | joint order, topics, image size, dataset keys, bases, gripper thresholds: **single source of truth** |
| `core/vla_core/preprocess.py` | ROS image to RGB, the 512 letterbox (`resize_rgb`) |
| `core/vla_core/dataset.py` | LeRobot dataset writer shared by all recorders |
| `core/vla_core/qos.py` | image QoS (reliable on loopback) |
| `core/vla_core/kinematics.py` | forward kinematics from the URDF (TCP pose for the Cartesian bridge mode) |
| `core/nodes/local_vla_node.py` | SmolVLA inference node |
| `core/nodes/vla_bridge_node.py` | chunk execution through the safety gate, gripper |
| `core/nodes/camera_web_dashboard.py` | dashboard and supervisor: mode owner + web page (http://localhost:8080), section 10.2 |
| `core/vla_core/preview.py` | low-rate 512x512 JPEG previews for the dashboard, off the control path |
| `core/vla_core/fastimage.py` | fast Image parsing (raw subscriptions) |
| `core/launch/run_integrated_system.sh` | node + bridge launcher (`--crisp`, `--realsense`, `--test`) |
| `core/train/finetune_smolvla.py` | fine-tuning wrapper (standard SmolVLA recipe); `check_checkpoint.py` |
| `core/vla_core/pose_stream.py` | seam-free switching between chunks in the Cartesian bridge (`core/tools/test_pose_stream.py`) |
| `core/tools/` | benchmarks (`bench_smolvla*.py`, `bench_rtc.py`) and tests (`test_dataset_schema.py`, `test_vla_pipeline.py`) |
| `sim/nodes/state_recorder_node.py` | stage 1 recorder |
| `sim/nodes/replay_recorder_node.py` | stage 3 recorder (into the dataset) |
| `sim/nodes/episode_verify.py` | contact sheet, preview, checks |
| `sim/nodes/step_tracker.py` | live one-word sub-task tracker |
| `sim/tools/run_batch.sh`, `generate_episodes.sh` | unattended recording |
| `sim/tools/label_rules.py`, `relabel_dataset.py`, `test_step_tracker.py` | sub-task labels |
| `sim/tools/eval_closed_loop.sh`, `eval_driver.py` | closed-loop evaluation with videos |
| `sim/tools/run_train512.sh`, `run_experiments.sh` | example unattended chains |
| `sim/tools/*_status.sh` | monitors |
| `sim/tools/test_twin_bridge.py`, `test_bridge_modes.py` | bridge tests against the twin (arm + gripper; noisy chunks, mode comparison, reset watchdog) |
| `core/tools/test_fk.py` | FK vs the measured TCP pose |
| `sim/PLAN_after_render.md`, `sim/PLAN_subtask_labeling.md` | design notes of the training and labelling plans |
| `reality/nodes/dataset_recorder_node.py`, `reality/launch/launch_realsense_cameras.sh` | lab recording (command-driven, LeRobot) and cameras |
| `reality/tools/vr_buttons_relay.py`, `reality/launch/vr_buttons.sh` | VR left controller -> supervisor commands (runs in the ASU container) |
| `config/cyclone_lab.xml` | DDS settings for `VLA_NET=lab` |
| `core/tools/test_supervisor_stack.py`, `test_fastimage.py`, `test_latch_sync.py` | lab control path on fake sensors; image parser; picture/state pairing |
| `reality/isaac_scene/` | legacy Isaac-physics scenes (domain 0, FastDDS), not used with the twin |
| `vla_lib/` | the `vla` command line and its reference |
| `data/`, `logs/`, `.cache/`, `.pylib/` | git-ignored: data and models, logs, compile caches, the transformers overlay |
