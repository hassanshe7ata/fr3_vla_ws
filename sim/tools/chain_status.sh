#!/usr/bin/env bash
# One-shot status of the experiment chain (sim/tools/run_experiments.sh): phase, training progress and loss, evaluation progress, GPU, containers, disk.
#   sim/tools/chain_status.sh        or live:  watch -n 20 sim/tools/chain_status.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$HERE" || exit 1
echo "== $(date '+%F %T') =="
pgrep -f run_experiments.sh > /dev/null && echo "chain:  RUNNING" || echo "chain:  NOT RUNNING (finished or stopped)"
echo "-- milestones (logs/experiments.log)"; tail -5 logs/experiments.log 2>/dev/null | cut -c1-120
for r in v1 v2; do
  f=logs/train_$r.log; [ -f "$f" ] || continue
  line=$(tr '\r' '\n' < "$f" | grep -E "Training: +[0-9]+%" | tail -1 | sed -E 's/INFO.*//' | cut -c1-90)
  loss=$(tr '\r' '\n' < "$f" | grep -oE "step:[0-9]+ smpl:[^ ]+ ep:[^ ]+ epch:[^ ]+ loss:[0-9.]+" | tail -1 | sed -E 's/ smpl.*loss:/  loss:/')
  done_=$(grep -c "End of training" "$f")
  echo "-- training $r: ${line:-not started}  [last logged: ${loss:-none yet}]  $([ "$done_" -gt 0 ] && echo FINISHED)"
done
for n in lora_v1_plain lora_v2_steps; do
  f=logs/eval_$n.log; [ -f "$f" ] || continue
  echo "-- eval $n:"; grep -E "EVAL" "$f" | tail -4 | cut -c1-200
  nf=data/demos/$n; [ -d "$nf" ] && echo "   seeds finished: $(ls $nf | grep -c '^seed_')  (videos in $nf/seed_NN/attempt.mp4)"
done
[ -f logs/experiments_summary.md ] && echo "== DONE: logs/experiments_summary.md"
echo "-- containers:"; docker ps --format '   {{.Names}}  {{.Status}}' | grep -E "fr3_vla|peg-lab" || echo "   none"
echo "-- GPU:"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader | sed 's/^/   /'
echo "-- disk free: $(df -h / | awk 'NR==2{print $4}')"
