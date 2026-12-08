#!/usr/bin/env bash
# Closed-loop evaluation of a SmolVLA checkpoint in the digital twin, with an attempt video per seed.
#   sim/tools/eval_closed_loop.sh --model /root/fr3_vla_ws/data/outputs/RUN/checkpoints/last/pretrained_model --seeds "19 20 21 22" --name run4 [--seconds 60] [--speed-limit 0.6] [--steps]
#   --steps: tell the policy the current sub-task (for checkpoints trained on the labelled dataset)
# Brings up: twin (seed = first seed), headless live cameras, then ONE container with the bridge, the policy node and sim/tools/eval_driver.py.
# Result: data/demos/NAME/seed_NN/{attempt.mp4, contact_sheet.jpg, result.json}, logs/eval_NAME_summary.md. Log: logs/eval_NAME_*.log
# Inference defaults (2026-12-07): RTC on (eager, autograd guidance; --no-rtc = compiled plain), 5 flow-matching steps, pictures up to 0.35 s old
#   accepted (live cameras run ~6.7 Hz with ~130 ms age, 0.2 s made the node wait). The trained chunk stays (50, 8).
# --bridge-mode cartesian|trajectory|target_joint (default cartesian, 2026-12-08): cartesian = FK of the joint chunk -> /target_pose for CRISP's
#   compliant cartesian_impedance_controller (the controller the demonstrations were recorded with); trajectory = stiff joint_trajectory_controller.
# --speed-limit F: the bridge stretches chunk segments that exceed F x the gate's joint speed limit instead of having them refused (0 = off).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TWIN_DIR="${TWIN_DIR:-$HOME/Desktop/mujoco-isaac-integeration}"
ORIG_ARGS=("$@")
MODEL=""; SEEDS=""; NAME=""; SECS=60; SPEED=0.6; STEPS=""; COMPILE=""; RTC="--rtc"; NSTEPS=5; AGE=0.35; BMODE=cartesian
while [ $# -gt 0 ]; do case "$1" in
  --model) MODEL="$2"; shift 2 ;; --seeds) SEEDS="$2"; shift 2 ;; --name) NAME="$2"; shift 2 ;;
  --seconds) SECS="$2"; shift 2 ;; --steps) STEPS="--steps"; shift ;; --compile) COMPILE="--compile $2"; shift 2 ;; --speed-limit) SPEED="$2"; shift 2 ;; --no-rtc) RTC=""; NSTEPS=0; shift ;; --num-steps) NSTEPS="$2"; shift 2 ;; --bridge-mode) BMODE="$2"; shift 2 ;; *) echo "unknown option $1"; exit 2 ;; esac; done
[ -n "$MODEL" ] && [ -n "$SEEDS" ] && [ -n "$NAME" ] || { echo "need --model --seeds --name"; exit 2; }
mkdir -p "$HERE/logs"; EL="$HERE/logs/eval_${NAME}.log"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$EL"; }
stop_all() {
  touch "$TWIN_DIR/output/live/stop" 2>/dev/null
  local pid; pid="$(pgrep -f '^python3 .*twin/agent.py' | head -1)"; [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 40); do docker ps --format '{{.Names}}' | grep -q 'peg-lab' || break; sleep 3; done
}
trap stop_all EXIT
say "eval $NAME: model $MODEL seeds [$SEEDS] ${SECS}s speed-limit $SPEED"
stop_all; sleep 3
rm -f "$TWIN_DIR/output/twin/agent.json" "$TWIN_DIR/output/live/stop"
(cd "$TWIN_DIR" && setsid scripts/serve.sh "${SEEDS%% *}" > output/serve.log 2>&1 < /dev/null &)
ok=0; for _ in $(seq 100); do grep -q '"state": "UP"' "$TWIN_DIR/output/twin/agent.json" 2>/dev/null && { ok=1; break; }; sleep 3; done
[ "$ok" = 1 ] || { say "ABORT: twin did not come up"; exit 1; }
sleep 10
(cd "$TWIN_DIR" && setsid ./run.sh cameras --subframes 1 > output/cameras_run.log 2>&1 < /dev/null &)
ok=0; for _ in $(seq 60); do grep -q "LIVE_CAMERAS [0-9]" "$TWIN_DIR/output/live_cameras.log" 2>/dev/null && { ok=1; break; }; sleep 3; done
[ "$ok" = 1 ] || { say "ABORT: live cameras did not start"; exit 1; }
say "twin and cameras up; starting the policy stack and the driver"
cd "$HERE" && VLA_NAME=${VLA_NAME:-fr3_vla_eval} ./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash
python3 core/nodes/vla_bridge_node.py --mode $BMODE --speed-limit-frac $SPEED ${BRIDGE_EXTRA:-} > /root/fr3_vla_ws/logs/eval_${NAME}_bridge.log 2>&1 &
python3 core/nodes/local_vla_node.py --model-id $MODEL $COMPILE $RTC --num-steps $NSTEPS --max-image-age $AGE > /root/fr3_vla_ws/logs/eval_${NAME}_node.log 2>&1 &
python3 sim/tools/eval_driver.py --seeds '$SEEDS' --seconds $SECS $STEPS --out /root/fr3_vla_ws/data/demos/$NAME --bridge-log /root/fr3_vla_ws/logs/eval_${NAME}_bridge.log; rc=\$?
pkill -f vla_bridge_node; pkill -f local_vla_node; exit \$rc" 2>&1 | grep -E "^EVAL" | tee -a "$EL"
python3 - "$HERE/data/demos/$NAME" "$NAME" > "$HERE/logs/eval_${NAME}_summary.md" 2>/dev/null <<'PY'
import json, sys
d, name = sys.argv[1], sys.argv[2]
r = json.load(open(f"{d}/results.json"))
print(f"# Closed-loop attempts: {name}\n\n| seed | outcome | peg lifted (mm) | peg moved (mm) | closest to hole axis (mm) | chunks (refused by gate) | max joint speed (rad/s) |\n|---|---|---|---|---|---|---|")
for x in r:
    print(f"| {x['seed']} | {x['class']} | {x['peg_max_rise_mm']} | {x['peg_max_xy_move_mm']} | {x['min_peg_to_hole_radial_mm']} | {x['chunks']} ({x['chunks_refused_by_gate']}) | {x['max_joint_speed_rad_s']} |")
print(f"\nsuccess: {sum(x['success'] for x in r)} of {len(r)}")
PY
say "eval $NAME finished; see logs/eval_${NAME}_summary.md"
# Fallback (RTC was never run live before 2026-12-07): if the RTC node produced (almost) no chunks, redo the eval without RTC (compiled).
if [ -n "$RTC" ]; then
  CH=$(python3 -c "import json;print(sum(x['chunks'] for x in json.load(open('$HERE/data/demos/$NAME/results.json'))))" 2>/dev/null || echo 0)
  if [ "${CH:-0}" -lt 20 ]; then
    say "RTC eval produced $CH chunks: node failed? (see logs/eval_${NAME}_node.log); re-running WITHOUT RTC as ${NAME}_nortc"
    exec "$0" "${ORIG_ARGS[@]}" --no-rtc --name "${NAME}_nortc"
  fi
fi
