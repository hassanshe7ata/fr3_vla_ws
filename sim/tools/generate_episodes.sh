#!/usr/bin/env bash
# Generate sim demonstrations for fine-tuning, fully automatic: for each layout seed
#   stage 1: twin reset(seed) -> scripted peg-in-hole demonstrator runs while the VLA stack records STATES (vla rec-states)
#   stage 2+3: (after all seeds) Isaac replays each SUCCESSFUL episode in lockstep, the VLA recorder writes it into the LeRobot dataset
#              and verifies it (data/verify/<episode>/ contact sheet + report).
# The twin must be up (twin project: scripts/serve.sh) for stage 1; stage 2 needs the GPU, the stack may be stopped.
#
#   sim/tools/generate_episodes.sh --seeds "1 2 3 4 5"            # both parts
#   sim/tools/generate_episodes.sh --seeds "1 2 3" --stage1-only   # record states now, render later
#   sim/tools/generate_episodes.sh --stage2-only                   # replay every data/states/*.npz not yet in the dataset
# Env: TWIN_DIR (default ~/Desktop/mujoco-isaac-integeration)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TWIN_DIR="${TWIN_DIR:-$HOME/Desktop/mujoco-isaac-integeration}"
SEEDS=""; DO1=1; DO2=1
while [ $# -gt 0 ]; do
  case "$1" in
    --seeds) SEEDS="$2"; shift 2 ;;
    --stage1-only) DO2=0; shift ;;
    --stage2-only) DO1=0; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
VLA() { (cd "$HERE" && ./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; $1"); }
LOG="$HERE/logs/generate.log"; mkdir -p "$HERE/logs"    # data/ is root-owned (the container writes it)
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

if [ "$DO1" = 1 ]; then
  [ -n "$SEEDS" ] || { echo "--seeds needed for stage 1"; exit 2; }
  for seed in $SEEDS; do
    say "seed $seed: reset"
    VLA "python3 -c \"
import sys; sys.path.insert(0, '/root/twin')
from twin_client import TwinClient
t = TwinClient(); t.reset($seed); print('ready', t.status()['seed'])\"" >> "$LOG" 2>&1 || { say "seed $seed: reset FAILED, skipping"; continue; }
    sleep 5
    say "seed $seed: recording states while the demonstrator runs"
    VLA "python3 sim/nodes/state_recorder_node.py --seconds 110" >> "$LOG" 2>&1 &     # 110 s: correction episodes run ~20 s longer (idle tail trimmed)
    REC=$!
    sleep 12                                                    # recorder is subscribed before the arm moves
    (cd "$TWIN_DIR/build/stack" && FR3_PROJECT=peg-lab FR3_SCENE=scene_peg_v9f.xml CYCLONE_CONFIG=cyclone_isaac.xml ROS_NETWORK_INTERFACE=lo \
       timeout 300 ./fr3 run mujoco peg_task.py > "$TWIN_DIR/output/task_seed_$seed.log" 2>&1 < /dev/null)
    wait $REC
    say "seed $seed: $(grep -h STATE_RECORDER_OK "$LOG" | tail -1 | cut -c1-200)"
  done
fi

if [ "$DO2" = 1 ]; then
  HOLD="$HERE/logs/HOLD_STAGE2"          # a pause between stage 1 and stage 2 for live tests on the twin (removed by hand; expires after 3 h)
  if [ -e "$HOLD" ]; then
    say "stage 2 held by $HOLD (live tests); waiting up to 3 h"
    for _ in $(seq 720); do [ -e "$HOLD" ] || break; sleep 15; done
    say "stage 2 released"
  fi
  for f in $(ls "$HERE"/data/states/episode_*.npz 2>/dev/null); do
    name="$(basename "$f" .npz)"
    grep -q "\"$name\"" "$HERE/data/rendered.json" 2>/dev/null && { say "$name: already in the dataset, skipping"; continue; }
    ok="$(python3 - "$f" <<'PY'
import json, sys, numpy as np
e = np.load(sys.argv[1])
r = json.loads(str(e["result"])) if "result" in e.files else {}
print("yes" if r.get("success") and not bool(e["tripped"]) else "no")
PY
)"
    [ "$ok" = yes ] || { say "$name: demonstrator failed or gate tripped, not rendered"; continue; }
    say "$name: replay + record"
    VLA "python3 sim/nodes/replay_recorder_node.py --timeout 1500" >> "$LOG" 2>&1 &
    REC=$!
    sleep 10
    (cd "$TWIN_DIR" && timeout 1500 ./run.sh replay "$f" --publish >> "$LOG" 2>&1)
    wait $REC
    say "$name: $(grep -h 'VERIFY ' "$LOG" | tail -1 | cut -c1-160)"
  done
fi
say "done"
