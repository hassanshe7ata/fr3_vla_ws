# fr3_vla_ws: SmolVLA for the Franka FR3, in the digital twin and the lab

ROS 2 Jazzy + LeRobot SmolVLA workspace for a Franka Research 3 peg-in-hole task ("pick up the red peg and insert it into the blue
hole"). It records demonstrations from the digital twin, trains SmolVLA with LoRA, and runs the policy closed-loop through the
ASU-FR3 CRISP control stack and its safety gate, in simulation or on the real arm.

**Documentation: [USER_GUIDE.md](USER_GUIDE.md)** (install, recording, training, evaluation, lab use, safety, troubleshooting,
results). Command line: [vla_lib/README.md](vla_lib/README.md). Earlier development notes: [NOTES_2026-12.md](NOTES_2026-12.md). Changes since the
original stack: [IMPROVEMENTS.md](IMPROVEMENTS.md).

The digital twin (MuJoCo + CRISP physics, Isaac Sim cameras) is a separate repository:
[mujoco-isaac-integeration](https://github.com/hassanshe7ata/mujoco-isaac-integeration).

## Quick start

```bash
docker build -t fr3_vla:jazzy -f docker/Dockerfile .                     # once
# twin repo: scripts/serve.sh 0   and   ./run.sh cameras --subframes 1
./start-vla.sh                                                            # container on the twin's ROS network
vla in --once                                                             # cameras, joints, instruction
```

Record 6 new demonstrations unattended, train, evaluate:
```bash
setsid nohup sim/tools/run_batch.sh --seeds "25 26 27 28 29 30" > logs/batch_nohup.log 2>&1 < /dev/null &
./start-vla.sh bash -c "python3 core/train/finetune_smolvla.py --base /root/fr3_vla_ws/data/bases/arangol18 \
  --profile Arangol18/franka-lift-bottle-smolvla-base-60k --steps 25000 --batch-size 32 --output-dir /root/fr3_vla_ws/data/outputs/MY_RUN"
sim/tools/eval_closed_loop.sh --model /root/fr3_vla_ws/data/outputs/MY_RUN/checkpoints/last/pretrained_model \
  --seeds "40 41 42 43" --name MY_RUN --no-rtc
```

## In the lab

Checkpoint for the lab on 8 Dec 2026: run 3 (trained on the OLD red peg and blue block; expect approaching, not solving; task text
"pick up the red peg and insert it into the blue hole"). It is not in git (0.9 GB): it ships as `fr3_vla_lab_run3.zip` (checkpoint
+ SmolVLM2 backbone + `pylib/` transformers 5.5 overlay + LAB_SETUP.md). Build the image on the lab PC, copy the checkpoint to
`data/outputs/run3_lora_v3_512`, as LAB_SETUP.md describes. A fresh build pins transformers 5.5 (Dockerfile); copy `pylib/` to
`.pylib` only for an image built before 7 Dec 2026 (transformers 5.22 breaks SmolVLA). For the first runs: `VLA_SPEED_LIMIT_FRAC=0.2` and `ros2 param set /safety_gate max_lin_speed 0.10`.

`VLA_NET=lab VLA_MODEL=/root/fr3_vla_ws/data/outputs/run3_lora_v3_512 ./start-vla.sh`, then `vla rb realsense`: cameras, the dashboard (http://localhost:8080, starts
PAUSED, the only way to activate the policy), the Cartesian bridge and the policy. VR tele-op recording: `vla rec --commands` with the
supervisor and `reality/launch/vr_buttons.sh`. USER_GUIDE.md section 10.

## Layout

| folder | content |
|---|---|
| `core/` | shared by sim and lab: `vla_core/` (schema, image preprocessing, dataset writer), nodes, training, tools |
| `sim/` | digital-twin recording (two-stage), labels, closed-loop evaluation, monitors |
| `reality/` | RealSense cameras and live recording in the lab |
| `vla_lib/` | the `vla` command line |
| `data/`, `logs/` | git-ignored: datasets, checkpoints, demos, logs |

## Status (8 Dec 2026)

Run 3 (19 demonstrations, 512x512 letterboxed images, LoRA rank 64, 25k steps) reaches the red peg in the twin but does not grasp
yet; 0 of 6 closed-loop successes. Run 4 (the lab's CAD pegs and plate, 30 clean + 30 correction demos, standard recipe without LoRA)
has its physics recordings done and is paused for the lab; it resumes with `rm logs/HOLD_STAGE2`. Details: USER_GUIDE.md section 16.
