# Plan: what happens after the 20-episode render finishes (written 7 Dec 2026, ~02:30; render ETA ~04:15)

Nothing here runs while stage 2 renders (GPU/CPU are shared with Isaac; lockstep recording tolerates little).

## 0. Gate: is the dataset good? (15 min, no GPU)
- Count: `data/rendered.json` vs `data/states/*.npz`; list failed demos / tripped gates (skipped on purpose); expect ~20 episodes, ~20k frames, ~100-120 MB.
- Every `data/verify/<ep>/report.json` PASS; open 3-4 contact sheets (first, middle, last, any WARN).
- Dataset statistics (`meta/stats.json`): action/state ranges, gripper distribution, episode length spread. Layout diversity check: 20 seeds = 20 different peg/block placements.
- Split by episode, fixed: train = 16, validation = 4 (seeds written down in this file once chosen). No `--eval-split` rounding surprises: use explicit episode lists.
- Free disk check (>= 15 GB) before training; keep one checkpoint per run.

## 1. Candidate starting points (metadata checked 7 Dec, nothing downloaded yet)
| Start | Why | Risk |
|---|---|---|
| `lerobot/smolvla_base` (SO-100, 6-DoF) | official, apache-2.0 | state/action semantics differ; 6-value config (wrapper fixes it) |
| `Arangol18/franka-lift-bottle-smolvla-base-60k` (0.91 GB) | **Franka, 8-value state and action; action[0:7] are absolute joint angles with statistics close to ours** (joint 4 mean -2.36 vs ours -2.41, joint 6 2.18 vs 2.43); trained 60k steps | no license stated; gripper action is 0-255 (ours: finger metres 0-0.04), so that dimension is re-learned; config also lists `observation.environment_state` (8), which our dataset lacks (SmolVLA should ignore it, to be tested); cameras named frontview/wrist_camera at 480x640 (ours 256x256) |
| `lerobot/smolvla_libero` (0.91 GB) | Franka Panda, apache-2.0 | actions are end-effector deltas (7), not joints |
| `Exile051112/franka-pico4-smolvla` | Franka LoRA adapters on a real VR-teleop setup | state 17 / action 10: different layout; adapters not merged |
| `Lava8888/smolvla-omy-checkpoints` | - | ROBOTIS OMY arm, 12-value action: not Franka, skip |
| GitHub `VivekSai07/franka-vla-generalization`, `hy-0003/Running_SmolVLA` | recipes only (MuJoCo/robosuite Franka SmolVLA data-scaling study; LIBERO deployment) - code to read, no checkpoint used | none |
Provenance rule: only metadata fetched so far; weights are downloaded only for the runs below, from the Hub, into the HF cache.

## 2. Training runs (one at a time on the GPU; each ~40-60 min at 5,000 steps, batch 16, ~2 steps/s)
1. **R1 base-full**: `finetune_smolvla.py --steps 5000` (action expert, 100 M params) from `smolvla_base`.
2. **R2 base-LoRA**: same with `--lora` (r=16, 0.74 M params), then r=64 with wider targets if it underfits.
3. **R3 franka-bottle-full**: `--base Arangol18/franka-lift-bottle-smolvla-base-60k` (drop `observation.environment_state` and map our cameras to its names if the loader insists).
4. **R4 libero-full** (only if R3 is not clearly better than R1).
Fixed for all: same split, same seed, camera map, 10 flow steps. Each run ends with the config fix and `check_checkpoint.py`.

## 3. Evaluation (needs two small tools to write first: item a and b)
a. **Offline, per phase** (`core/train/eval_offline.py`, to write): chunk MAE on the 4 validation episodes against recorded actions, split by phase (approach / grasp / lift / transfer / insert) and compared with the hold-still baseline - because hold-still wins on slow phases. Cheap (~2 min per checkpoint).
b. **Closed loop** (`sim/tools/eval_closed_loop.sh`, to write): per validation seed: twin `reset(seed)` -> start `local_vla_node` with the checkpoint (`--compile`, instruction "pick up the red peg and insert it into the blue hole") + bridge -> run 60 s -> `/twin/episode_result`. Report success rate, max joint speed, gate trips. The bridge needs a **velocity clamp** first (the gate rejects chunks above 70 % of the joint speed limit), written as a safe option, off for the lab code.
c. Compare R1-R3 on (a) first; run (b) only on the best two.

## 4. Decisions to bring back to the owner
- Which checkpoint family to keep; whether a licence-less checkpoint is acceptable for the lab deliverable (it is fine for a private experiment).
- Whether to generate more episodes (with demonstrator noise for diversity) before the real training run (20k+ steps), and whether to add sub-task labels (`sim/PLAN_subtask_labeling.md`).
