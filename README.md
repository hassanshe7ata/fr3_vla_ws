# FR3 Local SmolVLA Workspace (`fr3_vla_ws`)

Self-contained **ROS 2 Jazzy + LeRobot SmolVLA** workspace for the **Franka Research 3 (FR3)** robot, integrated with the **CRISP Control Stack**, **NVIDIA Isaac Sim**, and **Intel RealSense D405 (Wrist) & D435 (Overhead)** cameras.

---

## Key Features

- **Local 5 Hz GPU SmolVLA Inference (`local_vla_node.py`)**: Asynchronous `ObservationLatch` + `VlaExecutor` running `bfloat16` inference with dual-camera RGB + 8-DOF proprioception + live language instructions.
- **Delay-Compensated CRISP Bridge (`vla_bridge_node.py`)**: Supports both **Bridge Cosine Blending** (`vla rb`, `<0.1 ms` CPU) and **Native LeRobot Real-Time Chunking (RTC) Inpainting** (`vla rr`), with safety clamping and trajectory / joint impedance modes.
- **Modular `vla` CLI (`vla_lib/`)**: Single-command workflows for inspecting inputs/chunks, sending instructions, controlling the FR3 gripper, recording 30 Hz synchronized episodes, converting to `LeRobotDataset v3.0`, and visualizing in Rerun.
- **Live Camera & Telemetry Dashboard (`camera_web_dashboard.py`)**: HTTP MJPEG dual-camera feed + live telemetry at `http://localhost:8080`.

---

## Repository Structure

One repo, three parts. **A policy trained in sim must see exactly what it sees in the lab, so anything that defines the policy's
inputs and outputs lives once, in `core/vla_core`.**

```text
fr3_vla_ws/
├── start-vla.sh               # container launcher (joins the twin network: domain 89, Cyclone; mounts twin client)
├── docker/ config/            # image (fr3_vla:jazzy) and the legacy FastDDS profile
├── core/                      # shared by sim and reality
│   ├── vla_core/              # schema.py (joint order, topics, image size, dataset keys), preprocess.py, dataset.py (LeRobot writer)
│   ├── nodes/                 # local_vla_node.py (SmolVLA 5 Hz), vla_bridge_node.py (to CRISP), camera_web_dashboard.py
│   ├── launch/                # run_integrated_system.sh (vla rb / vla rr)
│   └── tools/                 # bench_smolvla.py, test_vla_pipeline.py, test_dataset_schema.py
├── sim/                       # digital twin (mujoco-isaac-integeration): two-stage recording, tests
│   ├── nodes/                 # state_recorder_node.py (stage 1), replay_recorder_node.py (stage 3 -> LeRobot)
│   └── tools/                 # test_twin_bridge.py
├── reality/                   # lab demos, real cameras, live recording (VR teleop recorder goes here)
│   ├── nodes/                 # dataset_recorder_node.py (live 30 Hz recorder)
│   ├── launch/                # launch_realsense_cameras.sh
│   └── isaac_scene/           # legacy Isaac-physics scenes
└── vla_lib/                   # the `vla` CLI (entry point + commands; sim and reality commands call into sim/ and reality/)
```

Rules: never copy a constant or preprocessing step into `sim/` or `reality/`; import it from `vla_core`. Both recorders write the
same LeRobot schema through `vla_core.dataset` (test: `python3 core/tools/test_dataset_schema.py`). Sim-only behaviour
(`vla rec` refusing live recording while the twin is up, resets) stays in `sim/` and the CLI guards, never in `core/`.

> **Note:** Large runtime artifacts (`data/`, `learning_demo/`, `outputs/`, `reality/isaac_scene/src/`, checkpoints, and `.npz` recordings) are excluded via `.gitignore`.

---

## Setup & Installation

### 1. Prerequisites
- Ubuntu with NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Docker
- NVIDIA Isaac Sim (for simulation) and the CRISP Control Stack (`ASU-FR3`)

### 2. Build the Docker Image
```bash
cd fr3_vla_ws
docker build -t fr3_vla:jazzy -f docker/Dockerfile .
```

### 3. Launch the Container
Run the included portable launcher. It joins the digital twin's ROS network (domain 89, CycloneDDS on loopback) and mounts the repo, the twin's `config/cyclone_lo.xml` and `twin/` client (from `TWIN_DIR`, default `~/Desktop/mujoco-isaac-integeration`), the `vla` CLI and the HuggingFace cache:
```bash
./start-vla.sh
```
*(Optional: symlink `vla_lib/vla` to `~/.local/bin/vla` on the host so `vla` commands work from any host terminal: `mkdir -p ~/.local/bin && ln -sf "$(pwd)/vla_lib/vla" ~/.local/bin/vla`.)*

---

## Quick Start

### Simulation on the digital twin (MuJoCo + CRISP, Isaac Sim renders)

1. In the twin project: `scripts/serve.sh [seed]` (headless stack, `/twin/*` interface). Check it: `./run.sh conform`.
2. `./start-vla.sh` here, then in the container: `python3 -c "from twin_client import TwinClient as T; print(T().status())"`.
3. New layout: `T().reset(seed)`; success of an episode: `T().episode_result()`.
4. Recording is three steps (live camera recording is **disabled** against the twin: `vla rec` refuses):
   - `vla rec-states [--seconds N] [--task T]` records **states only** (`twin_episode_v1`) to `data/states/`, idle head/tail trimmed,
     with the twin's success verdict and a gate-trip flag. Check a file: `python3 /root/twin/episode_check.py FILE`.
   - `vla rec-replay` waits for a replay and stores it in lockstep, one frame per row, straight into one LeRobot dataset
     (`data/lerobot_dataset`, mp4 videos, about 5 MB per 30 s episode, no intermediate files).
   - In the twin project: `./run.sh replay /path/to/episode_XXXX.npz --publish` (Isaac Sim renders ~5 frames/s and publishes
     `/camera/d405/color/image_raw`, `/camera/d435/color/image_raw`, `/replay/joint_states`, `/replay/status`; waits for `/replay/ack`).
   - After every replay the recorder verifies the episode by itself and writes `data/verify/<episode>/`: `contact_sheet.jpg` (8 moments,
     both cameras: open this one image), `preview.mp4`, `report.json` (PASS/WARN/FAIL checks, twin verdict, gate-trip flag).
     Any dataset episode later: `vla verify --episode N`.
   - Live closed-loop tests (not recording): in the twin project `./run.sh cameras --subframes 1` publishes the two camera topics from the
     running twin at ~8 Hz; `start-vla.sh` sets `VLA_IMAGE_QOS=reliable` (images are 1 MB; best-effort loses UDP fragments). Then `vla in --once`.
   - **Closed loop (7 Dec 2026, first run):** twin + `./run.sh cameras --subframes 1` + `bash core/launch/run_integrated_system.sh --crisp trajectory`.
     The loop runs end to end (cameras and joints in, SmolVLA chunks 50x8 out, bridge to the safety gate). With the untrained
     `lerobot/smolvla_base` (6-DoF SO-100 head) the gate rejected all 43 chunks (joint speed 7-9 rad/s, or outside the joint range), so
     the arm never moved: expected until the policy is fine-tuned on sim data. Inference took 482 ms on an idle A10G (`core/tools/bench_smolvla.py`)
     and a median 734 ms with Isaac rendering on the same GPU, far from the 5 Hz (200 ms) in this README (that figure came from an RTX 4070).
   - **Inference speed (7 Dec 2026):** eager SmolVLA is CPU-launch-bound (~32,000 tiny kernels, 72 ms of real GPU time in a 300 ms pass).
     `torch.compile(mode="reduce-overhead")` (CUDA graphs) gives **53 ms** on an idle A10G (max chunk difference 0.037 vs eager, chunk std 0.305)
     and **100 ms median / 120 ms p95 in the live closed loop** with Isaac rendering beside it (was 734 ms); the chunk rate is then set by the 5 Hz loop,
     not the model. `local_vla_node.py --compile MODE` (default from `VLA_COMPILE`, which `start-vla.sh` sets); ignored with `--rtc`. First start compiles ~5 min,
     later starts ~100 s thanks to `.cache/` (git-ignored, 97 MB; `TORCHINDUCTOR_CACHE_DIR`). Fewer flow-matching steps also help (5 steps: 183 ms eager, 3 steps: 133 ms)
     but change the output (diff 0.09 / 0.19), so 10 steps are kept. Measure with `core/tools/bench_smolvla_profile.py`, `bench_smolvla_variants.py`, `bench_smolvla_compile.py`.
   - **Fine-tuning workflow (tested on 3 episodes):**
     1. `sim/tools/generate_episodes.sh --seeds "1 2 3 ..."` (twin up): per seed resets the twin, runs the scripted demonstrator while `vla rec-states`
        records (about 1.3 min per seed), then (or `--stage2-only` later, twin stopped) replays each SUCCESSFUL episode in Isaac and records it into
        `data/lerobot_dataset` with automatic verification (about 4-5 min per episode at ~5 frames/s). Failed or gate-tripped demos are skipped;
        `data/rendered.json` remembers what is already in the dataset. Log: `logs/generate.log`.
     2. Check the episodes: `data/verify/<episode>/contact_sheet.jpg`. Remove a bad one with `lerobot-edit-dataset ... --new_root NEW --operation.type delete_episodes
        --operation.episode_indices "[i]"` (in-place deletion fails on lerobot 0.6.1: write a new dataset and swap the folders).
     3. `python3 core/train/finetune_smolvla.py --steps N --batch-size B [--eval-split F] --output-dir DIR`: base `lerobot/smolvla_base`, only the
        100M-parameter action expert trains (~2-3 steps/s at batch 8-16 on the A10G; 1.3 GB per checkpoint, so saved only at the end). The wrapper
        maps overhead/wrist to camera1/camera2 + one empty camera and **fixes each saved config.json**: lerobot keeps the base model's 6-value
        state shape although the model trained on our 8 values, which would make the inference node slice the state to 6 against an 8-value normalizer.
     4. `python3 core/train/check_checkpoint.py DIR/checkpoints/last/pretrained_model`: config dims (8/8), predicted 50x8 chunk, and the offline
        chunk error against recorded actions next to a hold-still baseline (a 30-step smoke fine-tune is worse than hold-still, as expected).
     5. Run it: `local_vla_node.py --model-id DIR/checkpoints/last/pretrained_model`. The empty camera makes a different graph, so the first start compiles again
        (~5 min). Smoke-tested: the fine-tuned checkpoint loads in the live node, chunks 50x8, 110-130 ms.
     **LoRA:** add `--lora [--lora-rank 16 --lora-alpha 32 --lora-targets REGEX]` (LeRobot's built-in PEFT; `peft` is in the `.pylib` overlay). LeRobot's default targets
     (expert q/v + state/action projections) train only **0.74 M parameters** (vs 100 M for the plain expert fine-tune), so raise the rank or widen `--lora-targets` if it underfits.
     Training saves a small adapter; the wrapper then merges it into a standalone `checkpoints/N/pretrained_model_merged` (`core/train/merge_lora.py`), which the node and
     `check_checkpoint.py` load (an adapter alone would reload on the 6-value SO-100 config). `core/train/test_lora_merge.py` (CPU) checked merged == adapter model: max diff 0.006.
     **Other starting checkpoints:** `--base HUB_ID_OR_PATH`. Open Franka candidates found on the Hub are the LIBERO ones (`lerobot/smolvla_libero`: 0.91 GB, state 8, action 7,
     cameras camera1/camera2, n_action_steps 10) - note LIBERO actions are end-effector deltas, not joint positions, so only the backbone/expert experience transfers.
     Caveat: `--eval-split` with very few episodes holds out whole episodes (3 episodes, 0.34 -> 1 train / 2 eval) and each eval pass costs ~50 s here; use it with 20+ episodes.
   - **transformers overlay:** lerobot 0.6.1 needs `transformers<5.6`, the image has 5.22 (SmolVLA failed at `past_key_values.crop`).
     `.pylib/` (git-ignored) holds transformers 5.5.4 + tokenizers 0.22.2; `start-vla.sh` puts it first on `PYTHONPATH`. Fix permanently on the next
     image rebuild (the Dockerfile now pins it). Recreate `.pylib`: `pip install --no-deps --target .pylib "transformers>=5.4,<5.6" "tokenizers>=0.22,<=0.23"`.
   - Checks: `sim/tools/test_twin_bridge.py` (bridge arm and gripper against the twin).

### Legacy: Isaac Sim physics + CRISP + SmolVLA (domain 0, FastDDS; needs the old `fastdds_udp.xml` and a matching launcher)
1. **Start Isaac Sim**, open `reality/isaac_scene/fr3_moveit_scene2.usda`, and press **Play**.
2. **Start the CRISP Control Stack** (in your CRISP workspace):
   ```bash
   FR3_SCENE=scene_fric_gravcomp_v1.xml CONTROLLERS_FILE=controllers.yaml ROS_DOMAIN_ID=0 RMW=fastdds ./fr3 up isaac --rviz
   ```
3. **Start the `fr3_vla` container** and verify live inputs:
   ```bash
   vla in --once
   ```
4. **Launch the integrated VLA + Bridge stack** (pick one chunk-continuity mode):
   ```bash
   vla rb    # Bridge Cosine Blending (default: crisp + trajectory)
   # or
   vla rr    # Native LeRobot RTC Inpainting (default: crisp + trajectory)
   ```
5. **Send a language instruction** and monitor action chunks:
   ```bash
   vla instruct "pick up the orange peg and insert it into the blue hole"
   vla chunks
   ```
6. **Open the Live Camera & Telemetry Dashboard**: [http://localhost:8080](http://localhost:8080)

### Physical RealSense D405 & D435 Cameras
```bash
bash core/launch/run_integrated_system.sh --realsense
```

---

## Data Collection & LeRobot Fine-Tuning Workflow

```bash
# 1. Record 30 Hz synchronized episodes (.npz)
vla rec --demo

# 2. Convert episodes to LeRobotDataset v3.0
vla conv --demo

# 3. Inspect recorded episodes in Rerun web viewer (http://localhost:9090)
vla vd
```

See [vla_lib/README.md](vla_lib/README.md) for the complete `vla` CLI command table and examples.

---

## Documentation

- [VLA CLI Reference (`vla_lib/README.md`)](vla_lib/README.md)
