# Testing on AWS: VLA stack + ASU-FR3 (MuJoCo physics)

What this checks, from cheapest to most expensive:
1. our pipeline alone, without a GPU;
2. our bridge, supervisor and `vla home` against MohamedMSamy's real CRISP controllers and safety gate (MuJoCo physics,
   mock policy);
3. the real SmolVLA checkpoint on the GPU.

Nothing in ASU-FR3 is modified. Both stacks run in Docker on one instance, with ROS domain 100 and Fast DDS on both sides.

## 0. Instance
GPU instance with Ubuntu 24.04, NVIDIA driver, Docker and the NVIDIA container toolkit (for example g5.xlarge/g6.xlarge,
or a Deep Learning AMI). Your user must be in the `docker` group (`sudo usermod -aG docker $USER`, then log in again).
The supervisor page listens on the instance's localhost only. Open it from your PC through SSH:
```bash
ssh -L 8080:localhost:8080 ubuntu@<instance>          # then http://localhost:8080 on your PC
```

## 1. Get both stacks
```bash
git clone -b revision/vla-pipeline-hardening https://github.com/hassanshe7ata/fr3_vla_ws.git
git clone https://github.com/MohamedMSamy/ASU-FR3.git
cd ASU-FR3 && ./fr3 build && cd ..                          # his image, pinned (30-60 min the first time)
cd fr3_vla_ws && docker build -t fr3_vla:jazzy -f docker/Dockerfile . && cd ..
```

## 2. Our pipeline alone (no GPU, no ASU-FR3)
```bash
cd fr3_vla_ws && ./start-vla.sh standalone                  # container on ROS domain 102
vla test                                                    # in the container: 45 tests, about 2.5 min
vla sim                                                     # fake FR3 + fake cameras + mock policy + supervisor
```
On your PC, open http://localhost:8080. Type an instruction, press Send, then VLA ON. Chunks should flow with 0 stale
and 0 rejected. Space stops the arm.

The end-to-end tests check timing. On an instance with fewer than 4 vCPUs, or a busy one, they can fail with
"gap of N ms". Rerun before reading anything into it.

## 3. Against ASU-FR3: real controllers + safety gate, MuJoCo physics, mock policy
Terminal 1, his stack (domain 100, Fast DDS so both sides talk):
```bash
cd ASU-FR3 && RMW=fastdds ./fr3 up mujoco
```
Terminal 2, our container on the same domain:
```bash
cd fr3_vla_ws && ./start-vla.sh mujoco                      # ROS domain 100, Fast DDS
vla home                                                    # arm to the VLA ready pose through his gate, gripper 0.06 m
vla rb --robot crisp --cameras fake --policy mock           # bridge + mock policy + fake cameras + supervisor
```
In the supervisor (http://localhost:8080 through the tunnel), send an instruction, then press VLA ON.

Pass criteria:
- the readiness list turns green, which shows that his `/joint_states` reach us;
- after VLA ON, chunks are dispatched and the arm moves (joint table in the supervisor);
- "refused by gate" stays 0, and his gate log (`data/logs/gate_*.csv` in ASU-FR3) shows no refusal or trip;
- STOP or Space stops the arm, and `vla stop` does the same;
- `vla home` reports "arm at the ready pose" and "gripper: open at 0.060 m".

`joint_trajectory_controller` is active when his stack starts, which our bridge and `vla home` need. After a VR
session, switch back to it:
`ros2 control switch_controllers --activate joint_trajectory_controller --deactivate cartesian_impedance_controller`.

Optional, to watch it in 3-D: the instance has no screen. Use `ssh -X`, or a VNC/NICE DCV desktop, and run
`python3 scripts/sim/mujoco_viewer.py --scene <ASU-FR3>/models/scene_fric_gravcomp_v8f.xml` with `ROS_DOMAIN_ID=100`
(needs `pip install mujoco==3.2.6`). His `./fr3 up mujoco` also accepts RViz.

## 4. The real policy (GPU)
```bash
export VLA_MODEL_ID=<FR3 SmolVLA checkpoint>                # 8-D state/action, cameras overhead/wrist
python3 scripts/tools/bench_smolvla.py --model-id "$VLA_MODEL_ID"   # latency per dtype / denoising steps
vla rb --robot crisp --cameras fake --policy smolvla        # pipeline check only: fake images, meaningless actions
```
With fake cameras the policy's actions mean nothing. This step only checks loading, latency and the 8-D contract. A
checkpoint whose state/action is not 8-D is refused (`--allow-dim-mismatch` publishes it to a debug topic only).
Meaningful closed-loop behaviour needs the Isaac renderer (MuJoCo physics, Isaac only drawing the cameras) or the real
cameras.

## 5. Not covered yet
- The Isaac renderer side: Isaac following `/joint_states` and `/tf` with physics off, and publishing the two cameras.
  See `CAMERAS.md` section 4 for the camera lens and pose.
- The real arm (`./fr3 up real`, ROS domain 101, `./start-vla.sh real`).
