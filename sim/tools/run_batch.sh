#!/usr/bin/env bash
# One unattended batch: twin up -> stage 1 for every seed -> twin down -> stage 2 (render + record + verify) -> summary.
#   setsid nohup sim/tools/run_batch.sh --seeds "3 4 5 6" > logs/batch_nohup.log 2>&1 < /dev/null &
# Progress: logs/batch.log (one line per step), logs/generate.log (detail). Result: logs/batch_summary.txt.
# Env: TWIN_DIR (default ~/Desktop/mujoco-isaac-integeration)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TWIN_DIR="${TWIN_DIR:-$HOME/Desktop/mujoco-isaac-integeration}"
SEEDS=""
while [ $# -gt 0 ]; do case "$1" in --seeds) SEEDS="$2"; shift 2 ;; *) echo "unknown option $1"; exit 2 ;; esac; done
[ -n "$SEEDS" ] || { echo "--seeds needed"; exit 2; }
mkdir -p "$HERE/logs"; BL="$HERE/logs/batch.log"; START=$(date +%s)
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$BL"; }

stop_twin() {
  local pid; pid="$(pgrep -f '^python3 .*twin/agent.py' | head -1)"
  [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 40); do docker ps --format '{{.Names}}' | grep -q 'peg-lab' || return 0; sleep 3; done
  say "WARNING: twin containers still up after 2 min"
}
trap 'stop_twin' EXIT

say "batch start: seeds [$SEEDS]"
first="${SEEDS%% *}"
stop_twin
rm -f "$TWIN_DIR/output/twin/agent.json"
(cd "$TWIN_DIR" && setsid scripts/serve.sh "$first" > output/serve.log 2>&1 < /dev/null &)
ok=0
for _ in $(seq 100); do grep -q '"state": "UP"' "$TWIN_DIR/output/twin/agent.json" 2>/dev/null && { ok=1; break; }; sleep 3; done
[ "$ok" = 1 ] || { say "ABORT: the twin did not come up (see $TWIN_DIR/output/serve.log)"; exit 1; }
sleep 10; say "twin is up"

"$HERE/sim/tools/generate_episodes.sh" --seeds "$SEEDS" --stage1-only
say "stage 1 done; stopping the twin"
stop_twin; sleep 5

"$HERE/sim/tools/generate_episodes.sh" --stage2-only
say "stage 2 done"

python3 - "$HERE" "$START" > "$HERE/logs/batch_summary.txt" <<'PY'
import glob, json, os, sys, time
here, start = sys.argv[1], int(sys.argv[2])
rows = []
for f in sorted(glob.glob(f"{here}/data/verify/episode_*/report.json")):
    r = json.load(open(f)); rows.append((os.path.basename(os.path.dirname(f)), r["verdict"], r["counts"], r.get("seed"), r.get("rows")))
states = sorted(glob.glob(f"{here}/data/states/episode_*.npz"))
info = json.load(open(f"{here}/data/lerobot_dataset/meta/info.json"))
bad = [r for r in rows if r[1] != "PASS"]
print(f"batch finished {time.strftime('%Y-%m-%d %H:%M:%S')}, elapsed {(time.time() - start) / 60:.0f} min")
print(f"dataset data/lerobot_dataset: {info.get('total_episodes')} episodes, {info.get('total_frames')} frames")
print(f"state files recorded: {len(states)}; rendered + verified: {len(rows)}; not PASS: {len(bad)}")
for r in bad: print("  CHECK:", r)
print("per-episode verdicts:")
for r in rows: print(f"  {r[0]} seed {r[3]} rows {r[4]} {r[1]} {r[2]}")
PY
say "summary written: logs/batch_summary.txt"
