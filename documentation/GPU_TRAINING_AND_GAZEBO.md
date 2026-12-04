# GPUs (RTX 4070 / AWS), fine-tuning from an FR3 checkpoint, Gazebo

## 1. Where inference should run

**Recommended: on the RTX 4070 (8 GB) in the robot PC, next to the bridge.**

- SmolVLA has ~450 M parameters: ~0.9 GB in bf16. 8 GB VRAM is plenty for inference. The node picks bf16
  automatically on Ampere and newer (the 4070 is sm_89).
- Same host as the bridge = one clock, DDS on localhost, no network jitter in the control loop.
- Measure before the first lab run, then pick `--rate-hz` slightly below what the GPU sustains:
  ```bash
  python3 scripts/tools/bench_smolvla.py --model-id <fr3 checkpoint> --num-steps 10 5
  VLA_MODEL_ID=<fr3 checkpoint> VLA_POLICY_ARGS="--rate-hz 5" vla rb crisp trajectory
  ```

**Inference on an AWS instance while the robot is in the lab: not with the current transport.**
ROS 2 DDS across the internet is not viable (discovery, NAT, 50–150 ms round trips with jitter). If it is ever needed,
keep the observation latch, the timestamps and the bridge on the robot PC and send only the observation to a remote
policy server (LeRobot ships an async inference server/client over gRPC). Because the chunk is stamped with the
observation time taken **locally**, the bridge's delay compensation still works and the clocks of the two machines do
not need to agree. The e2e test with 0.9 s per chunk shows the loop tolerates that kind of latency.

## 2. Training on AWS

- Fine-tuning SmolVLA fits comfortably on a 24 GB GPU (AWS g5 = A10G, g6 = L4) or larger (g6e = L40S 48 GB,
  p4d/p5 = A100/H100 for faster runs). The 4070's 8 GB can fine-tune only with small batches; use it for inference.
- Copy the **converted** dataset (`vla convert` output, a LeRobotDataset v3.0 folder) or push it to a private
  Hugging Face dataset repo; keep `data/raw` as the backup of record.
- Build the same image there (`docker build ... docker/Dockerfile`): the pinned LeRobot version must match between
  training and the robot PC, or the saved pre/post-processors may not load.

## 3. Fine-tuning from an existing FR3 SmolVLA checkpoint

Starting from a checkpoint already trained on FR3 data is better than starting from `lerobot/smolvla_base`
(SO-100 arm, 6-D). It only helps if its interface matches what this repository records. Check before training:

| Property | This repository records | Check in the checkpoint's `config.json` / dataset card |
|---|---|---|
| state / action | 8-D: `fr3_joint1..7` [rad], `gripper_opening` [0 closed .. 1 open] | same size and meaning? 7-D (no gripper), 9-D (two fingers), end-effector poses, or deltas instead of absolute joints need an adapter |
| cameras | `observation.images.overhead` (D435), `observation.images.wrist` (D405) | names: map with `--camera-map` at inference, `rename_map` at training. Viewpoint: different camera poses mean a visual domain gap that needs more demos |
| image size | 320x240 stored, letterboxed | any size works; the same preprocessing is used for training and inference here |
| rate / chunk | 30 Hz, 50-step chunks (1.67 s) | a checkpoint trained at another fps executes at the wrong speed |
| gripper | normalized opening | a checkpoint trained on finger metres (0..0.04) has the same direction; normalization statistics are recomputed from your dataset when fine-tuning |

If the checkpoint's layout differs, the converter can write that layout instead (state/action are produced in one
place: `fr3_vla_core/episode.py::label_episode`), so the decision belongs at conversion time, not in the lab.
The policy node refuses checkpoints whose state/action is not 8-D, so a mismatch is caught before the arm moves.

## 4. Gazebo visualization (not done yet)

The closed loop is verified headless with `scripts/sim/fake_fr3.py` and `scripts/sim/fake_cameras.py` (`vla sim`).
A Gazebo Harmonic version would replace these two nodes:
1. FR3 + hand from `franka_description` with `gz_ros2_control`, `joint_state_broadcaster` (`/joint_states`) and
   `joint_trajectory_controller`.
2. A tabletop world with peg and hole, a camera at the overhead pose of `LAB_RECORDING.md` and one on the hand;
   `ros_gz_image` to `/camera/d435/color/image_raw` and `/camera/d405/color/image_raw`.
3. An action relay `/safety_gate/follow_joint_trajectory` → the controller, with the same checks as the fake gate
   (or ASU-FR3's real `safety_gate.py`), so the bridge runs unchanged.
4. `vla rb crisp` with the mock policy or a checkpoint drives the Gazebo arm; RViz shows `/vla/target_preview`.
