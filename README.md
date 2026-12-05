# FR3 SmolVLA workspace (`fr3_vla_ws`)

ROS 2 Jazzy + LeRobot SmolVLA for the Franka Research 3, integrated with the CRISP control stack (ASU-FR3), Isaac Sim,
and RealSense D435 (overhead) + D405 (wrist) cameras: **record VR-teleop demonstrations → convert to LeRobot →
fine-tune SmolVLA → execute the policy safely through the CRISP safety gate.**

Documentation:
- [documentation/ARCHITECTURE.md](documentation/ARCHITECTURE.md): nodes, message contracts, safety layers, tests
- [documentation/LAB_RECORDING.md](documentation/LAB_RECORDING.md): lab protocol, **environment camera placement**, checklists
- [documentation/CAMERAS.md](documentation/CAMERAS.md): RealSense SDK configuration, before/after, lab tuning steps
- [documentation/GPU_TRAINING_AND_GAZEBO.md](documentation/GPU_TRAINING_AND_GAZEBO.md): RTX 4070 / AWS, fine-tuning from an FR3 checkpoint, Gazebo plan
- [documentation/SUPERVISOR.pdf](documentation/SUPERVISOR.pdf): supervisor node: design, system diagram, code walkthrough
- [documentation/AWS_TESTING.md](documentation/AWS_TESTING.md): test runbook on AWS (alone, against ASU-FR3's MuJoCo stack, real policy)
- [documentation/REVIEW.md](documentation/REVIEW.md): the design review behind this version

## Layout

```text
fr3_vla_core/        ROS-free shared logic: config (limits, topics, gripper calibration), motion (delay compensation,
                     blending, safety limiter), episode (raw format, labelling), imaging, policy backends, ros_io
scripts/nodes/       local_vla_node.py (policy), vla_bridge_node.py (to CRISP), dataset_recorder_node.py, supervisor_node.py (+ supervisor_ui.html)
scripts/sim/         fake_fr3.py (CRISP-gate-like FR3), fake_cameras.py: GPU-free closed loop; mujoco_viewer.py: 3-D view
scripts/launch/      run_integrated_system.sh, launch_realsense_cameras.sh, start_realsense.sh (one camera + its config)
config/realsense/    d435_overhead.yaml, d405_wrist.yaml: versioned camera settings
scripts/tools/       bench_smolvla.py (latency per GPU / dtype / denoising steps)
vla_lib/             `vla` CLI (vla help)
tests/               unit + end-to-end tests (no GPU): `vla test`
docker/, start-vla.sh, config/fastdds_udp.xml (+ cyclone_vla.xml), isaac_scene/
```

## Setup

```bash
docker build -t fr3_vla:jazzy -f docker/Dockerfile .      # RTX 4070 locally or an AWS GPU instance
./start-vla.sh standalone                                 # our fake sim only            ROS_DOMAIN_ID 102
./start-vla.sh mujoco                                     # with ASU-FR3 `./fr3 up mujoco` ROS_DOMAIN_ID 100 (also: isaac)
./start-vla.sh real                                       # with ASU-FR3 `./fr3 up real`   ROS_DOMAIN_ID 101
# RMW: Fast DDS (default). Both stacks must match: start ASU-FR3 with RMW=fastdds (./fr3 defaults to Cyclone).
# RMW=cyclone ./start-vla.sh ... uses config/cyclone_vla.xml instead (ASU-FR3 then with CYCLONE_CONFIG=cyclone_isaac.xml).
mkdir -p ~/.local/bin && ln -sf "$(pwd)/vla_lib/vla" ~/.local/bin/vla   # optional: `vla` from host terminals
```
The Isaac scenes reference `isaac_scene/src/` (robot / gripper USDs, git-ignored) and, in `fr3_moveit_scene.usda`,
an absolute path of the original author's machine: copy those assets in before opening the scenes.

## Quick start

```bash
# 0. No robot, no GPU: the whole loop against a simulated FR3 (also: VLA_HOST=1 vla sim on a host with ROS 2 Jazzy)
vla sim
vla instruct "insert the orange peg into the blue hole"
vla sup            # supervisor UI http://localhost:8080: VLA ON / STOP (Space) / health; or: vla mode on
vla chunks         # chunks, latency, bridge decisions;   vla mode off  stops the arm
# see it in 3-D: ASU-FR3's MuJoCo arm mirrors /joint_states (no physics), the bridge target as a blue ghost
python3 -m venv --system-site-packages .venv-mujoco && .venv-mujoco/bin/pip install mujoco==3.2.6   # once
.venv-mujoco/bin/python scripts/sim/mujoco_viewer.py      # --scene <ASU-FR3>/models/<scene>.xml (FR3_MJCF)

# 1. ASU-FR3 running (MuJoCo physics, Isaac only renders the cameras; or the real FR3)
export VLA_MODEL_ID=<your FR3 fine-tuned SmolVLA checkpoint>
vla rb crisp trajectory            # or: vla rb realsense ... ; vla rr ... for RTC
# choose every piece explicitly (missing devices are reported as warnings, the rest keeps running):
vla rb --robot crisp|fake --cameras realsense|fake|external --policy smolvla|mock [--bridge trajectory|stream]
vla instruct "..." && vla mode on

# 2. Record demonstrations (VR teleop) -> dataset
vla rec --setup real_lab           # session; then: vla rec start "<task>" | stop | fail | discard
vla convert --dry-run && vla convert

# tests (no GPU, ~2.5 min)
vla test
```

`lerobot/smolvla_base` is **not** an FR3 policy (SO-100 arm, 6-D state/action); the policy node refuses it unless
`--allow-dim-mismatch`, and then nothing is executed. Fine-tune on FR3 data recorded here first.
Supervisor: http://localhost:8080 (`vla sup`) · rosbridge: ws://localhost:9090 · Rerun (`vla vd`): http://localhost:9091
