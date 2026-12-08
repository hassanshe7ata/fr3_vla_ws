#!/usr/bin/env bash
# Run 4 (8 Dec 2026), unattended: new scene (4 CAD pegs + red plate, one named peg per episode) ->
#   record 30 clean demos (seeds 1-30) + 30 scripted-mistake-and-recovery demos (seeds 500-529; 502 was recorded by the pipeline test)
#   -> train SmolVLA, standard recipe (action expert, VLM frozen, no LoRA) from Arangol18
#   -> offline check -> closed-loop eval on held-out seeds 40-45 (Cartesian impedance bridge, compiled inference, no RTC), with videos.
#   setsid nohup sim/tools/run_v4.sh > logs/v4_nohup.log 2>&1 < /dev/null &
# Progress: logs/v4_chain.log (one line per step), logs/batch.log + logs/generate.log (recording), logs/train_v4.log (training).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$HERE"; mkdir -p logs
CL=logs/v4_chain.log; say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$CL"; }
CLEAN="$(seq -s ' ' 1 30)"
FIX="500 501 $(seq -s ' ' 503 529)"
STEPS=25000
OUT=/root/fr3_vla_ws/data/outputs; RUN=run4_expert
EVAL_SEEDS="40 41 42 43 44 45"            # never recorded: targets orange, red, grey, blue, grey, blue

say "chain start: recording 30 clean + 29 correction episodes (502 already in the dataset)"
sim/tools/run_batch.sh --seeds "$CLEAN $FIX" > logs/batch_v4_nohup.log 2>&1
N=$(python3 -c "import json;print(json.load(open('data/lerobot_dataset/meta/info.json'))['total_episodes'])" 2>/dev/null || echo 0)
F=$(python3 -c "import json;print(json.load(open('data/lerobot_dataset/meta/info.json'))['total_frames'])" 2>/dev/null || echo 0)
BAD=$(grep -h '"verdict"' data/verify/*/report.json 2>/dev/null | grep -vc PASS)
say "recording done: $N episodes, $F frames, $BAD verify reports not PASS (see logs/batch_summary.txt)"
[ "$N" -ge 50 ] || { say "ABORT: fewer than 50 episodes in the dataset, not training"; exit 1; }

say "training $RUN: $STEPS steps, batch 32, standard SmolVLA recipe (action expert, VLM frozen), base Arangol18"
./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; python3 core/train/finetune_smolvla.py --base /root/fr3_vla_ws/data/bases/arangol18 \
  --profile Arangol18/franka-lift-bottle-smolvla-base-60k --steps $STEPS --batch-size 32 --save-freq 12500 --output-dir $OUT/$RUN" > logs/train_v4.log 2>&1
M=$OUT/$RUN/checkpoints/last/pretrained_model
[ -f "data/outputs/$RUN/checkpoints/last/pretrained_model/model.safetensors" ] || { say "ABORT: no checkpoint (see logs/train_v4.log)"; exit 1; }
say "training done; loss: $(grep -ao 'loss:[0-9.]*' logs/train_v4.log | sed -n '1p;$p' | tr '\n' ' ')"

for ep in 0 30; do
  r=$(./start-vla.sh bash -c "python3 core/train/check_checkpoint.py $M --episode $ep --frames 40" 2>&1 | grep -a "offline error")
  say "offline episode $ep: $r"
done

say "closed-loop eval $RUN on held-out seeds $EVAL_SEEDS"
sim/tools/eval_closed_loop.sh --model "$M" --seeds "$EVAL_SEEDS" --name $RUN --seconds 90 --speed-limit 0.6 --no-rtc --bridge-mode cartesian > logs/eval_v4_nohup.log 2>&1
python3 - >> "$CL" <<PY
import json, os
f = "data/demos/$RUN/results.json"
if not os.path.exists(f): print("no results"); raise SystemExit
r = json.load(open(f))
print(f"$RUN: {sum(x['success'] for x in r)} of {len(r)} successes")
for x in r: print(f"  seed {x['seed']} ({x.get('instruction')}): {x['class']} | peg lifted {x['peg_max_rise_mm']} mm, moved {x['peg_max_xy_move_mm']} mm")
PY
say "ALL_DONE"
