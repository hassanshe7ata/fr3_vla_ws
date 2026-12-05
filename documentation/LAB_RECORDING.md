# Lab data collection with VR teleop

Goal: demonstrations that a SmolVLA fine-tune can learn from **and** that the VLA bridge can execute.

## 1. Camera placement

### Environment camera (D435, role `overhead`)

**Recommended: fixed, front-oblique ("over the table, facing the robot") view.**

```
          side view                                   top view
                    D435                       ┌──────────────── table ───────────────┐
                    ◣  ~1.0 m above table      │        FR3 base ■                     │
                     ╲  pitched 45-55° down    │            ╲                          │
                      ╲                        │             ╲  task area (peg, hole)  │
   FR3 ■━━━━━┓         ╲                       │              ○ ○                      │
        base  ┗━━ ○ ○   ╲                      │                     ◣ D435            │
   ═══════════ table ════════                  │   (0.8-1.0 m from task centre,        │
                                               │    30-45° off the robot's x-axis)     │
                                               └──────────────────────────────────────┘
```

| Choice | Recommendation | Why |
|---|---|---|
| Position | opposite the robot base, 30–45° off the robot's forward axis; 0.8–1.0 m from the task centre | the arm does not occlude the task (it would from behind the robot); the side offset gives parallax between peg and hole |
| Height / pitch | ~1.0 m above the table, 45–55° down | oblique views keep height information that a straight top-down view loses (insertion depth, peg above vs in the hole) |
| Framing | the whole reachable task area (the CRISP `WORKSPACE` box at table height) + the gripper at all times + part of the robot base | the policy needs the robot's own configuration in view; objects at the edge must not leave the frame |
| Exclude | the VR operator, people walking, monitors, windows | anything that moves or changes and is not the task is noise the policy may latch onto |
| Mount | rigid clamp / aluminium profile bolted to the table, never a free tripod | a few mm or a degree of drift between sessions changes every pixel; the policy is only valid for the pose it was trained on |
| Image | 848x480 @ 30 Hz (full 16:9 field of view), auto-exposure and auto-white-balance **off**, fixed values | auto settings change colours between sessions and during an episode |
| Lighting | diffuse, constant; no direct sunlight | shadows of the operator and time of day become spurious features |

Make it reproducible:
1. Mark the mount with tape and photograph it; write the pose (approx. xyz/rpy in the robot `base` frame) into the
   session notes (or calibrate with a ChArUco board in the gripper).
2. At the start of every session save a reference image: `vla in png data/session_YYYYMMDD` and compare it with the
   previous session (overlay); re-align before recording if it moved.
3. Use the **same** camera pose and settings when the trained policy is deployed.

Camera settings (profile, fixed exposure / gain / white balance, serial numbers) live in
`config/realsense/d435_overhead.yaml` and `d405_wrist.yaml`; tune them once under the lab light
([CAMERAS.md](CAMERAS.md) section 3), commit them, and never change them during a data collection. Every episode
stores the camera intrinsics and a hash of both files.

### Wrist camera (D405, role `wrist`)
848x480 @ 30 Hz via `depth_module.color_profile` (on the D405 the colour stream belongs to the depth module), recorded at 424x240. The fingertips
must be visible at the image bottom edge; the D405 focuses from ~7 cm, ideal for the last centimetres of insertion.
Route the cable along the arm with slack at every joint; a pulled cable shifts the view.

## 2. Before each session (checklist)

- [ ] Robot, CRISP stack, gate, VR teleop and `vr_gripper` running; `./fr3 gate reset` if tripped.
- [ ] `fr3_vla` container: `FR3_SETUP=real_lab FR3_OPERATOR=<name> ./start-vla.sh real` (ROS domain 101, the same as ASU-FR3's real stack)
- [ ] Cameras: `bash scripts/launch/launch_realsense_cameras.sh` (or `run_integrated_system.sh --realsense` later).
- [ ] `vla in --once`: both cameras **LIVE** ~30 FPS, joints **LIVE**, gripper opening moves 0 ↔ 1 when you open/close.
- [ ] Reference image saved and compared (camera pose unchanged).
- [ ] Everything (cameras, CRISP, recorder) on **one PC**, or clocks synced with chrony.
- [ ] Free disk and RAM: ~18 MB/s while recording (2 x 424x240 RGB at 30 Hz, uncompressed); 1 h of episodes ≈ 66 GB.
      An episode is held in RAM until saved: 60 s ≈ 1.1 GB (auto-stop at 120 s).
- [ ] `export FR3_D435_SERIAL=... FR3_D405_SERIAL=...` so each camera always gets its role.

## 3. Recording

```bash
vla rec --setup real_lab                  # terminal 1: the recorder, runs for the whole session
vla rec start "insert the orange peg into the blue hole"   # terminal 2 (second person) or a VR button later
vla rec stop        # success      | vla rec fail   (kept, marked failure) | vla rec discard (dropped)
vla rec status      # frames, dropped frames, last saved file, gripper command source
```
The task text is fixed per episode; use **the same wording** for the same task in every episode and at deployment.

Demonstration rules (they decide whether the VLA can execute what it learns):
1. **Start every episode from the ready pose** `READY_Q = [0, -0.1521, 0, -2.4724, 0, 2.3288, 0.7853]` rad (TCP at
   0.460, 0, 0.230 m, pointing straight down; `fr3_vla_core/config.py`) with the gripper open at 0.06 m: run `vla home`
   (through ASU-FR3's safety gate; needs `joint_trajectory_controller` active), then switch back to the VR controller.
   The VR B button goes to ASU-FR3's own home, which is a different pose. The recorder refuses `vla rec start` more than
   0.05 rad away from the ready pose, and stores the start deviation in each episode's metadata.
2. Start recording right before moving, stop right after the task is done (no long idle head/tail).
3. **Move slowly and smoothly.** The bridge executes at most 0.25 × the joint speed limit (0.65 rad/s on joints 1–4,
   roughly 0.15–0.25 m/s at the hand). Faster demonstrations are learned but get slowed down at execution, which shifts
   the timing of grasp and release.
4. Pause ~0.5 s before closing and after opening the gripper (the gripper takes ~0.8 s; the label is the command).
5. Vary object positions over the whole intended area (e.g. a grid of 5–9 positions) and a few orientations;
   balance successes across positions.
6. Keep failures honest: `vla rec fail` instead of discarding, so failure rates per position can be analysed.
7. Volume guideline: ~50 successful episodes per task variant as a starting point, more for wide position ranges.

What is stored (per episode `episode_XXXXXX.npz` + `.json`): timestamps, both images, measured joints, measured gripper
opening, the gripper **command** (from franka_gripper grasp/move goals, the CRISP gripper topic or Isaac), image ages,
the gate's Cartesian target `/target_pose_safe`, task, outcome, operator, setup, git revision. Labels are made later.

## 4. After the session

```bash
vla convert --raw-dir data/raw --dry-run     # validates every episode: timing gaps, camera lag, length, labels
vla convert --raw-dir data/raw --out-root data/lerobot_dataset --repo-id local/fr3_peg_in_hole
vla vd 0 --root data/lerobot_dataset --repo-id local/fr3_peg_in_hole   # Rerun on :9091
```
Back up `data/raw` (the raw episodes are the ground truth; datasets can be regenerated with other labels).

Labels made by `vla convert`: `observation.state = [q(t), gripper_opening(t)]`,
`action = [q(t+1), commanded gripper (1 open / 0 closed)]`. Episodes with gaps > 2.5 frames, p99 camera lag > 150 ms,
or outcome failure/unknown are skipped (flags to include them exist).

## 5. Before the first real session: dry run in simulation
```bash
vla sim                                # fake FR3 + cameras (no GPU); or the Isaac Sim scene + CRISP
vla rec --setup sim_dryrun             # then start / stop a few episodes and run vla convert --dry-run
```
