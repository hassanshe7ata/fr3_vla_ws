#!/usr/bin/env bash
# The unattended experiment chain (PLAN_after_render.md sections 2, 3, 5): wait for training run 1 (plain instruction) ->
# train run 2 on the one-word-step dataset -> closed-loop eval of both on held-out seeds with videos -> logs/experiments_summary.md.
#   setsid nohup sim/tools/run_experiments.sh > logs/experiments_nohup.log 2>&1 < /dev/null &
# Progress: logs/experiments.log. Needs: data/outputs/lora_v1_plain (training in progress or done), data/lerobot_dataset_steps.
set -uo pipefail
EVALS_ONLY=""; [ "${1:-}" = "--evals-only" ] && EVALS_ONLY=1       # training already done: only the two closed-loop evaluations and the summary
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$HERE"; mkdir -p logs
XL=logs/experiments.log; say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$XL"; }
TRAIN_EPS="[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]"
EVAL_SEEDS="19 20 21 22 3 12"            # 19-22 never trained on; 3 and 12 were in the training set
OUT=/root/fr3_vla_ws/data/outputs
say "chain start"
M1=$OUT/lora_v1_plain/checkpoints/last/pretrained_model_merged; M2=$OUT/lora_v2_steps/checkpoints/last/pretrained_model_merged
if [ -z "$EVALS_ONLY" ]; then
for _ in $(seq 400); do docker ps --format '{{.Names}}' | grep -qx fr3_vla || break; sleep 15; done          # run 1 still training?
[ -f "data/outputs/lora_v1_plain/checkpoints/last/pretrained_model_merged/model.safetensors" ] || { say "ABORT: run 1 has no merged checkpoint (see logs/train_v1.log)"; exit 1; }
say "run 1 finished; training run 2 (one-word steps)"
./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; python3 core/train/finetune_smolvla.py --base /root/fr3_vla_ws/data/bases/arangol18 --profile Arangol18/franka-lift-bottle-smolvla-base-60k --root /root/fr3_vla_ws/data/lerobot_dataset_steps --steps 4000 --batch-size 16 --output-dir $OUT/lora_v2_steps -- --dataset.episodes=$TRAIN_EPS" > logs/train_v2.log 2>&1
[ -f "data/outputs/lora_v2_steps/checkpoints/last/pretrained_model_merged/model.safetensors" ] || say "WARNING: run 2 has no merged checkpoint (see logs/train_v2.log)"
fi
say "eval run 1 (plain instruction)"
sim/tools/eval_closed_loop.sh --model "$M1" --seeds "$EVAL_SEEDS" --name lora_v1_plain --seconds 60 --speed-limit 0.6 > logs/eval_v1_nohup.log 2>&1
if [ -f "data/outputs/lora_v2_steps/checkpoints/last/pretrained_model_merged/model.safetensors" ]; then
  say "eval run 2 (one-word steps, live tracker)"
  sim/tools/eval_closed_loop.sh --model "$M2" --seeds "$EVAL_SEEDS" --name lora_v2_steps --seconds 60 --speed-limit 0.6 --steps > logs/eval_v2_nohup.log 2>&1
fi
python3 - > logs/experiments_summary.md <<'PY'
import json, os
print("# Experiments: LoRA fine-tune of Arangol18/franka-lift-bottle-smolvla-base-60k on 19 sim demos, closed-loop on the twin (60 s per seed, speed limiter 0.6)\n")
print("Seeds 19-22 were never trained on; 3 and 12 were. Success = the twin's verdict (peg in the hole). Videos: data/demos/<run>/seed_NN/attempt.mp4\n")
for run in ("lora_v1_plain", "lora_v2_steps"):
    f = f"data/demos/{run}/results.json"
    if not os.path.exists(f): print(f"## {run}: no results\n"); continue
    r = json.load(open(f))
    print(f"## {run} ({r[0].get('instruction_mode', '?')} instruction): {sum(x['success'] for x in r)} of {len(r)} successes\n")
    print("| seed | outcome | peg lifted (mm) | peg moved (mm) | closest to hole axis (mm) | chunks (refused) | max joint speed (rad/s) |\n|---|---|---|---|---|---|---|")
    for x in r: print(f"| {x['seed']} | {x['class']} | {x['peg_max_rise_mm']} | {x['peg_max_xy_move_mm']} | {x['min_peg_to_hole_radial_mm']} | {x['chunks']} ({x['chunks_refused_by_gate']}) | {x['max_joint_speed_rad_s']} |")
    print()
PY
say "ALL_DONE: logs/experiments_summary.md"
