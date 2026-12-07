#!/usr/bin/env bash
# Unattended chain after the 512 re-render (2026-12-07): wait for generate_episodes.sh --stage2-only -> train run 3 on the 512 letterboxed
# dataset with a schedule that fits its length -> offline check (training episode vs held-out) -> closed-loop eval with videos.
#   setsid nohup sim/tools/run_train512.sh > logs/train512_nohup.log 2>&1 < /dev/null &
# Progress: logs/train512_chain.log (chain), logs/train_v3.log (training), data/demos/lora_v3_512/ (videos + results).
# Run 3 vs runs 1/2: 512x512 letterboxed images (training == live), 25k steps instead of 4k, warmup 500 and cosine decay over the
# whole run (was 1000 / 30000, so LR never decayed), LoRA rank 64 instead of 16, peak LR 2e-4. Same episodes, same held-out seeds.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$HERE"; mkdir -p logs
CL=logs/train512_chain.log; say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$CL"; }
TRAIN_EPS="[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]"   # dataset episodes 19-22 = seeds 19-22, never trained on
EVAL_SEEDS="19 20 21 22 3 12"
STEPS=25000
OUT=/root/fr3_vla_ws/data/outputs; RUN=lora_v3_512
M3=$OUT/$RUN/checkpoints/last/pretrained_model_merged
say "chain start: waiting for the re-render"
while pgrep -f "[g]enerate_episodes.sh" > /dev/null; do sleep 30; done
for _ in $(seq 120); do docker ps --format '{{.Names}}' | grep -qx fr3_vla || break; sleep 10; done
N=$(python3 -c "import json;print(json.load(open('data/lerobot_dataset/meta/info.json'))['total_episodes'])" 2>/dev/null || echo 0)
FAILS=$(grep -h '"verdict"' data/verify/*/report.json 2>/dev/null | grep -vc PASS)
say "re-render finished: $N episodes in data/lerobot_dataset, $FAILS verify reports not PASS"
[ "$N" = 23 ] || { say "ABORT: expected 23 episodes (see logs/generate.log)"; exit 1; }

say "training $RUN ($STEPS steps)"
./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; python3 core/train/finetune_smolvla.py --base /root/fr3_vla_ws/data/bases/arangol18 \
  --profile Arangol18/franka-lift-bottle-smolvla-base-60k --steps $STEPS --batch-size 16 --save-freq 12500 --lora-rank 64 \
  --output-dir $OUT/$RUN -- --dataset.episodes=$TRAIN_EPS --policy.optimizer_lr=2e-4 --policy.scheduler_warmup_steps=500 \
  --policy.scheduler_decay_steps=$STEPS --policy.scheduler_decay_lr=2e-6" > logs/train_v3.log 2>&1
[ -f "data/outputs/$RUN/checkpoints/last/pretrained_model_merged/model.safetensors" ] || { say "ABORT: no merged checkpoint (see logs/train_v3.log)"; exit 1; }
say "training done; loss: $(grep -ao 'loss:[0-9.]*' logs/train_v3.log | sed -n '1p;$p' | tr '\n' ' ')"

for ep in 3 20; do
  r=$(./start-vla.sh bash -c "python3 core/train/check_checkpoint.py $M3 --episode $ep --frames 40" 2>&1 | grep -a "offline error")
  say "offline episode $ep ($([ $ep -le 18 ] && echo trained || echo held-out)): $r"
done

say "closed-loop eval $RUN"
sim/tools/eval_closed_loop.sh --model "$M3" --seeds "$EVAL_SEEDS" --name $RUN --seconds 60 --speed-limit 0.6 > logs/eval_v3_nohup.log 2>&1
python3 - >> "$CL" <<PY
import json, os
f = "data/demos/$RUN/results.json"
if not os.path.exists(f): print("no results"); raise SystemExit
r = json.load(open(f))
print(f"$RUN: {sum(x['success'] for x in r)} of {len(r)} successes")
for x in r: print(f"  seed {x['seed']}: {x['class']} | peg lifted {x['peg_max_rise_mm']} mm, moved {x['peg_max_xy_move_mm']} mm, closest to hole axis {x['min_peg_to_hole_radial_mm']} mm")
PY
say "ALL_DONE"
