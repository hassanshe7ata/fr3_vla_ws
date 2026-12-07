# Plan: what happens after the render finishes (updated 7 Dec 2026 with the owner's decisions)

Owner's rules: **LoRA only, VLM and vision encoder always frozen (only the action head is adapted), never full fine-tuning. Start from
`Arangol18/franka-lift-bottle-smolvla-base-60k`, not from `smolvla_base`. First attempt with the demos we have (22). Sub-task labels needed.
Skip non-standard evaluation.** Nothing here runs while stage 2 renders (GPU and CPU are shared with Isaac).

## 0. Gate: is the dataset good? (15 min, no GPU)
- `data/rendered.json` vs `data/states/*.npz`; failed or gate-tripped demos were skipped on purpose. Expect ~22 episodes.
- Every `data/verify/<ep>/report.json` PASS; open 3-4 contact sheets. Disk >= 15 GB free.
- `meta/stats.json`: action/state ranges, gripper distribution, episode length spread (compare with the Arangol18 normalizer: joints match, the gripper does not).
- Split by explicit episode lists (not `--eval-split`): train on ~18, keep ~4 seeds for closed-loop evaluation. Seeds written here once chosen.

## 1. Starting checkpoint: Arangol18 (metadata checked, weights not yet downloaded)
Franka, state 8, action 8, 60k steps; **action[0:7] are absolute joint angles with statistics close to ours** (joint 4 mean -2.36 vs -2.41, joint 6 2.18 vs 2.43).
Differences to handle at the first run: (a) **gripper**: the policy does not have to learn "how much" - the bridge only sends open or close (fixed 20 N, stops on the object mechanically). Every episode now starts with the hand open **60 mm** (the twin opens it after each
start and only then reports READY: new state INITIALIZING, `gripper_mm` in `/twin/status`); the scripted demonstrator opens to 60 mm only. The bridge decides open/close per finger with a dead zone built for parts up to **40 mm**:
holding a 40 mm part = 20 mm per finger, open 60 mm = 30 mm, so it closes below 23 mm, opens above 27 mm and keeps the previous command in between (`vla_core.schema.GRIP_*`; the old single threshold of 15 mm would have dropped a 40 mm part).
Noted, not fixed (owner): the bridge's open command goes to the full 80 mm, openings between 60 and 80 mm are not required. Arangol18's 0-255 gripper scale is simply re-learned;
(b) `observation.environment_state` (type ENV, 8 values) is NOT a camera: its statistics are identical to `observation.state` (the robot state stored twice) and SmolVLA's code never reads it, so it is stripped or ignored;
(c) the two cameras are `frontview` and `wrist_camera` (480x640 there; we map overhead -> frontview, wrist -> wrist_camera at 256x256). Licence: not an issue (owner). Mapping lives in `vla_core.schema.BASES`; `finetune_smolvla.py` defaults to this base.

## 2. Training (LoRA, action head only)
`finetune_smolvla.py` is LoRA-only: rank 16 on the action expert's q/v and the state/action projections (0.74 M trainable parameters with LeRobot's defaults, VLM untouched); a custom
`--lora-targets` that reaches the VLM is refused. First run: ~3,000-5,000 steps, batch 16 (~40 min). If it underfits (train loss high), raise the rank (32/64) or widen to more expert projections,
still never the VLM. Output: adapter + merged standalone checkpoint + config fix + `check_checkpoint.py`.

## 3. Evaluation: closed loop only (the standard way for VLAs)
For each held-out seed: twin `reset(seed)` -> `local_vla_node` with the merged checkpoint (compiled, instruction as in training) + bridge -> 60 s -> `/twin/episode_result`. Report success rate,
max joint speed, gate trips (`sim/tools/eval_closed_loop.sh`, to write). The per-phase offline error tool is dropped (non-standard); `check_checkpoint.py` stays as a sanity check only.

## 4. Safety clamp: understood, not removed
The gate (ASU-FR3, pinned, the same logic as on the real arm) rejects a chunk above 70 % of a joint velocity limit (2.62 rad/s for joints 1-4). A noisy policy trips it mostly through apparent speed:
chunk steps are 33 ms apart, so 0.06 rad of jitter looks like 1.8 rad/s, and a first target 0.24 rad from the current state looks like 12 rad/s at t=20 ms. Loosening the gate in the twin would make sim
behave differently from the lab and teach the policy a speed it cannot use on the real arm. Instead the bridge got `--speed-limit-frac F` (off by default; unit-checked offline: a 0.24 rad first
step now takes 0.15 s at exactly 0.6 x limit): it starts from the current joint state and stretches only the segments that are too fast, so a noisy chunk runs slower instead of being refused.
To test with the twin once the render is done (`test_twin_bridge.py`, then a closed-loop run). Also to test then: the INITIALIZING step (hand 60 mm at READY after `reset`), and the new gripper thresholds in `test_twin_bridge.py` (offline logic already checked).

## 5. Sub-task labels (needed): see `sim/PLAN_subtask_labeling.md`
Mechanism that works with stock `lerobot-train`: **per-frame task strings** (LeRobot v3 stores `task_index` per frame): task = "<global instruction>. Step: <current sub-task>".
LeRobot 0.6.1 has `subtask` language columns and a recipe renderer, but `lerobot-train` for SmolVLA does not wire them in (the batch processor drops `language_persistent`). Labels first by rule from
the recorded states (route A, exact in sim); the same rules later run live as the step tracker that supplies the current sub-task to the node. Order: (1) run the plain-instruction fine-tune on the 22 demos
(baseline), (2) relabel the dataset per frame, fine-tune again, compare closed-loop success.

## 6. For the owner
Whether to generate more varied episodes after the first result; what `--speed-limit-frac` value you want to try (0.6 suggested).
