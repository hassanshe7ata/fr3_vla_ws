# FR3 VLA Library (`vla_lib`)

Modular CLI library for observing, testing, and controlling the FR3 SmolVLA pipeline.
Works from both **any host terminal** (`~/.local/bin/vla`, auto-executes inside the running `fr3_vla` container) and **directly inside `~/start-vla.sh`** (`/usr/local/bin/vla`).

## Commands Table

| Command                                          | Alias            | Description                                                                                                          |
| ------------------------------------------------ | ---------------- | -------------------------------------------------------------------------------------------------------------------- |
| `vla inputs`                                     | `vla in`         | Live observer for D435 overhead, D405 wrist, `/vla/instruction`, `/supervisor/mode`, and `/joint_states`.            |
| `vla inputs --once`                              | `vla in --once ` | One-shot snapshot of all VLA inputs.                                                                                 |
| `vla inputs png [DIR]`                           | `vla in png`     | One-shot snapshot + save `d435_latest.png` and `d405_latest.png` (default: `/root/fr3_vla_ws/data/input_snapshots`). |
| `vla chunks [--once]`                            | —                | Live observer for `/vla/action_chunk` (`50×8`) and `/vla/metrics`.                                                   |
| `vla instruct "<text>"`                          | —                | Publish a language instruction to `/vla/instruction`.                                                                |
| `vla gripper <open\|close\|grasp\|move M>`       | —                | Open, smooth close, slow auto-grasp (stops on contact), or move the FR3 gripper (Isaac Sim + CRISP).                 |
| `vla rec-states [--seconds N] [--task T] [--no-trim]` | `vla rs` | Digital twin, stage 1: record robot states only (`data/states/`, `twin_episode_v1`). |
| `vla verify [--episode N]` | `vla vf` | Contact sheet + preview mp4 + checks for an episode in the LeRobot dataset (automatic after each replay). |
| `vla rec-replay [--root DIR] [--repo-id ID]` | `vla rp` | Digital twin, stage 3: record the twin's lockstep replay into a LeRobot dataset (start before the replay). |
| `vla record [--demo] [--out-dir DIR] [--fps HZ]` | `vla rec`        | Record 30 Hz synchronized FR3 episodes (`.npz`; `--demo` saves to `learning_demo/raw_npz`).                          |
| `vla convert [--demo] [--overwrite]`             | `vla conv`       | Convert recorded `.npz` episodes into a local `LeRobotDataset` v3.0 (`--demo` builds `learning_demo/dataset`).       |
| `vla viz-demo [EP] [--port 9090]`                | `vla vd`         | Open `moaz/learning_demo` in Rerun web viewer (`http://localhost:9090`, learning demo only).                         |
| `vla test-inputs [--offline]`                    | —                | Fixed-seed 3-input sensitivity test proving chunks change with D455, D405, and instruction.                          |
| `vla run-blend [SRC] [BRIDGE_MODE]`              | `vla rb`         | Launch integrated VLA stack with **Bridge Cosine Blending** (`--blend-steps 8`, `<0.1ms` CPU; defaults: `crisp cartesian`). |
| `vla run-rtc [SRC] [BRIDGE_MODE]`                | `vla rr`         | Launch integrated VLA stack with **Native LeRobot Inference-Time RTC Inpainting** (`--rtc`, `--blend-steps 0`; defaults: `crisp cartesian`). |
| `vla table`                                      | —                | Print the formatted command table in the terminal.                                                                   |
| `vla doc`                                        | —                | Display this Markdown reference (`vla_lib/README.md`).                                                               |
| `vla help`                                       | —                | Show detailed CLI help.                                                                                              |

## Quick Examples

```bash
# Show tabulated command list
vla table

# Observe live inputs or save camera PNGs
vla inputs
vla inputs png

# Send a language instruction to SmolVLA
vla instruct "pick up the orange peg and insert it into the blue hole"

# Observe live SmolVLA action chunks & latency
vla chunks

# Control the FR3 gripper directly (Isaac Sim & CRISP)
vla gripper open
vla gripper grasp           # slow smooth close, auto-stops on peg contact with 3 mm grip preload
vla gripper close           # slow smooth full close to 0 mm gap
vla gripper move 0.0        # move to a specific per-finger position [-0.0215..0.0185] m

# Record 30 Hz synchronized FR3 episodes (.npz)
vla rec --demo          # saves to learning_demo/raw_npz (30 Hz)
vla record --fps 30     # saves to ~/fr3_vla_ws/data (30 Hz)

# Convert .npz episodes into a local LeRobotDataset v3.0
vla conv --demo         # learning_demo/raw_npz -> learning_demo/dataset (moaz/learning_demo)

# Visualize learning_demo in Rerun web viewer (http://localhost:9090)
vla vd                  # episode 0
vla viz-demo 1          # episode 1

# Launch integrated VLA + Bridge stack in either continuity mode:
vla rb                          # Bridge Cosine Blending (crisp + cartesian impedance via FK)
vla rb crisp target_joint       # Bridge Cosine Blending (crisp + joint_impedance_controller)
vla rr                          # Native LeRobot RTC Inpainting (crisp + cartesian impedance via FK)
vla rr crisp target_joint       # Native LeRobot RTC Inpainting (crisp + joint_impedance_controller)
```

## End-to-End Flow: Isaac Sim → CRISP Teleop → Record → Convert → Rerun (`learning_demo`)

1. **Terminal 1 — Isaac Sim:**
   - Open `/home/moaz-elhawwary/fr3_vla_ws/reality/isaac_scene/fr3_moveit_scene2.usda` and click **Play**.
2. **Terminal 2 — CRISP Stack + RViz (Domain 0, FastDDS, gravity disabled in USDA):**
   ```bash
   cd ~/gp_control/ASU-FR3
   FR3_SCENE=scene_fric_gravcomp_v1.xml CONTROLLERS_FILE=controllers.yaml ROS_DOMAIN_ID=0 RMW=fastdds ./fr3 up isaac --rviz
   ```
3. **Terminal 3 — CRISP `09` Interactive Hand Control:**
   ```bash
   cd ~/gp_control/ASU-FR3
   ROS_DOMAIN_ID=0 RMW=fastdds ./fr3 run isaac 09
   ```
4. **Terminal 4 — `fr3_vla` Container (Verify → Instruct → Record → Convert → Visualize):**
   ```bash
   ~/start-vla.sh

   # 1) Verify cameras (D435/D405) + 8-DOF /isaac_joint_states are [LIVE]
   vla in --once

   # 2) Set task instruction
   vla instruct "learning demo move arm and close gripper"

   # 3) Record episode (drag RViz marker + optional `vla gripper close/open`, then press Ctrl+C ONCE and wait for "Saved episode...")
   vla rec --demo

   # 4) Convert valid .npz episodes into local LeRobotDataset v3.0 (moaz/learning_demo)
   vla conv --demo

   # 5) Visualize in Rerun web viewer (open the printed http://localhost:9090/?url=...&renderer=webgl link)
   vla vd          # episode 0 (or `vla vd 1`, `vla vd 2`, ...)
   ```
