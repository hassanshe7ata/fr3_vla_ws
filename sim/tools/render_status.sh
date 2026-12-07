#!/usr/bin/env bash
# Status of the 512 re-render -> run-3 training -> eval chain. Refreshes every 30 s; Ctrl-C to quit. `--once` prints once.
#   sim/tools/render_status.sh [--once]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$HERE" || exit 1
show() {
  clear 2>/dev/null
  echo "=== $(date '+%H:%M:%S') ==="
  python3 - <<'PY'
import glob, json, os, re, time
eps = json.load(open("data/lerobot_dataset/meta/info.json"))["total_episodes"] if os.path.exists("data/lerobot_dataset/meta/info.json") else 0
verd = [json.load(open(f)).get("verdict") for f in glob.glob("data/verify/*/report.json")]
print(f"render : {eps} / 23 episodes in the dataset | verify: {verd.count('PASS')} PASS, {len(verd) - verd.count('PASS')} other")
log = open("logs/generate.log", errors="ignore").read().splitlines() if os.path.exists("logs/generate.log") else []
cur = [l for l in log if "START episode" in l]
if cur: print("         current:", re.sub(r".*START ", "START ", cur[-1]))
if 0 < eps < 23 and os.path.exists("data/rendered.json"):
    t0 = os.path.getmtime("data/verify/episode_0001/report.json") if os.path.exists("data/verify/episode_0001/report.json") else None
    if t0 and eps > 1:
        per = (time.time() - t0) / (eps - 1)
        print(f"         ~{per / 60:.1f} min/episode, render ends ~{time.strftime('%H:%M', time.localtime(time.time() + per * (23 - eps)))}")
if os.path.exists("logs/train_v3.log"):
    m = re.findall(r"(\d+)/25000 \[([0-9:]+)<([0-9:]+)", open("logs/train_v3.log", errors="ignore").read()[-4000:])
    loss = re.findall(r"loss:([0-9.]+)", open("logs/train_v3.log", errors="ignore").read())
    if m: print(f"train  : step {m[-1][0]} / 25000, elapsed {m[-1][1]}, left {m[-1][2]}" + (f", loss {loss[-1]}" if loss else ""))
PY
  echo "--- chain (logs/train512_chain.log) ---"; tail -4 logs/train512_chain.log 2>/dev/null
  pgrep -f "[g]enerate_episodes.sh" >/dev/null && echo "render process: running" || echo "render process: not running"
  pgrep -f "[r]un_train512.sh" >/dev/null && echo "chain process : running" || echo "chain process : not running"
}
if [ "${1:-}" = "--once" ]; then show; exit 0; fi
while true; do show; sleep 30; done
