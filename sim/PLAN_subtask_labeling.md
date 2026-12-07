# Side plan: sub-task labels for the datasets (not started; written 7 Dec 2026)

**Goal.** Every episode gets labels for the robot's motion stages (approach, grasp, lift, transfer, align, insert, release, retract),
done **offline** after recording. SmolVLA can be trained with an instruction divided into sub-instructions, so these labels
are training data, not just documentation. Applies to sim episodes now and to real (VR teleop) episodes later.

## What LeRobot 0.6.1 already provides (found in the container, `lerobot/datasets/language.py`, `lerobot/annotations/steerable_pipeline/`)
- Two extra dataset columns: `language_persistent` (styles `subtask`, `plan`, `memory`, `motion`, `task_aug`) and `language_events`
  (`interjection`, `vqa`, `trace`). Rows carry role, content, style, timestamp (+ camera for view-dependent styles).
- An annotation pipeline that runs a VLM (its own vLLM server) over timestamped **contact sheets** (default 2 frames/s, windows of
  60 frames) and writes `subtask` / `plan` / `memory` / task rephrasings into those columns (`writer.py`, `validator.py`).
- Still to verify before relying on it: exactly how SmolVLA's training and inference consume the `subtask` rows, and the GPU / disk cost
  of a local VLM (the pipeline expects the vLLM runtime image; we have 21 GB of disk).

## Three ways to label, to be compared on the same episodes
| Route | How | Cost | Strength |
|---|---|---|---|
| A. Rules on twin ground truth | Phase boundaries from the recorded states and part poses: gripper width, hand height, peg height / distance to the hole. The twin knows them exactly. | none (CPU), deterministic | exact in sim; becomes the reference to judge B and C |
| B. LeRobot annotation pipeline (VLM) | Contact sheets (we already write one per episode: `data/verify/<ep>/contact_sheet.jpg`) -> VLM -> `subtask` rows | GPU + a VLM download | works on real episodes where rules do not exist |
| C. Manual / Claude review | Open each episode's contact sheet / preview.mp4 and write the boundaries | human time | good for the first ~10 episodes and for checking A and B |

## Proposed steps
1. Define the stage vocabulary once, in `core/vla_core/schema.py` (shared by sim and reality, like the joint order).
2. Route A for sim episodes (`sim/tools/label_rules.py`): boundaries + a short instruction per stage, with a check that stages are
   contiguous, ordered and cover the episode.
3. Write them into the LeRobot dataset language columns with the library's writer; add a `vla label` command and a check to
   `vla verify` (labels present, covering, ordered).
4. Try route B on a few episodes; measure its agreement with A (boundary error in frames). Use it for real episodes only if close.
5. Training config: how SmolVLA is fed the sub-instructions (to be read from lerobot's training code, then decided).

## Open questions for the owner
- Preferred stage vocabulary and granularity (the scripted task's phases are: open, retract, grasp, lift, transfer, align, insert, release).
- Is a local VLM acceptable disk/GPU-wise, or should labelling stay rule-based in sim and manual in the lab?
