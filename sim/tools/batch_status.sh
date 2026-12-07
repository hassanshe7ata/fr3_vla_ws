#!/usr/bin/env bash
# Progress of the unattended episode batch (sim/tools/run_batch.sh): phase, counts, rate, ETA, warnings. Safe to run any time, read-only.
#   sim/tools/batch_status.sh            (or: watch -n 30 sim/tools/batch_status.sh)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN=NO; pgrep -f run_batch.sh > /dev/null && RUN=YES
python3 - "$HERE" "$RUN" <<'PY'
import glob, json, os, re, sys, time
here, running = sys.argv[1], sys.argv[2] == "YES"
def read(p):
    try: return open(p).read()
    except OSError: return ""
batch, gen = read(f"{here}/logs/batch.log"), read(f"{here}/logs/generate.log")
m = re.search(r"batch start: seeds \[(.*?)\]", batch)
seeds = m.group(1).split() if m else []
t0 = re.search(r"\[(\d\d-\d\d \d\d:\d\d:\d\d)\] batch start", batch)
start_hm = re.search(r"\[(\d\d:\d\d):", gen[gen.find("seed " + seeds[0] + ": reset") - 12:] if seeds and ("seed " + seeds[0] + ": reset") in gen else "")
gen_batch = gen[gen.rfind(f"seed {seeds[0]}: reset") - 12:] if seeds and f"seed {seeds[0]}: reset" in gen else gen
rec = re.findall(r"\[(\d\d:\d\d:\d\d)\] seed (\d+): STATE_RECORDER_OK (\d+) rows .*?tripped=(\w+).*?\"success\": (\w+)", gen_batch)
ok1 = [r for r in rec if r[4] == "true" and r[3] == "False"]
stage1_done = "stage 1 done" in batch
stage2_done = "stage 2 done" in batch
summary = os.path.exists(f"{here}/logs/batch_summary.txt")
rendered = json.loads(read(f"{here}/data/rendered.json") or "[]")
todo = []
try:
    import numpy as np
    for f in sorted(glob.glob(f"{here}/data/states/episode_*.npz")):
        e = np.load(f); r = json.loads(str(e["result"])) if "result" in e.files else {}
        if r.get("success") and not bool(e["tripped"]): todo.append(os.path.basename(f)[:-4])
except Exception:
    todo = [os.path.basename(f)[:-4] for f in sorted(glob.glob(f"{here}/data/states/episode_*.npz"))]
verdicts = re.findall(r"\[(\d\d:\d\d:\d\d)\] (episode_\d+): VERIFY (\w+)", gen)
phase = ("FINISHED" if summary else "STAGE 2 (render + record + verify)" if stage1_done else "STAGE 1 (record states)" if seeds else "not started")
print(f"{time.strftime('%H:%M:%S')}  process: {'RUNNING' if running else 'NOT RUNNING' + (' (finished)' if summary else ' (stopped early?)')}   phase: {phase}")
print(f"stage 1: {len(rec)}/{len(seeds)} seeds recorded ({len(ok1)} successful demos)")
def mins(ts):
    h = [int(x[:2]) * 3600 + int(x[3:5]) * 60 + int(x[6:8]) for x in ts]
    return [(b - a) / 60 for a, b in zip(h, h[1:]) if 0 < b - a < 3600]
if stage1_done or verdicts:
    left = [e for e in todo if e not in rendered]
    last = [v[0] for v in verdicts][-6:]
    per = (sum(mins(last)) / len(mins(last))) if len(mins(last)) else 4.8
    print(f"stage 2: {len(rendered)}/{len(todo)} successful episodes in the dataset, {len(left)} to go, ~{per:.1f} min each -> about {len(left) * per:.0f} min left")
    bad = [(v[1], v[2]) for v in verdicts if v[2] != "PASS"]
    print(f"verification: {len(verdicts) - len(bad)} PASS, {len(bad)} not PASS {bad if bad else ''}")
elif seeds and rec:
    h = mins([r[0] for r in rec][-6:])
    per = sum(h) / len(h) if h else 1.7
    print(f"rate: ~{per:.1f} min per seed -> stage 1 ends in about {(len(seeds) - len(rec)) * per:.0f} min, then ~{len(seeds) * 4.8:.0f} min of rendering")
fails = [l for l in (batch + gen_batch).splitlines() if re.search(r"FAILED|ABORT|WARNING|demonstrator failed", l)]
print("problems: " + ("none" if not fails else ""))
for l in fails[-5:]: print("  " + l[:150])
print("last log lines:"); [print("  " + l[:140]) for l in batch.strip().splitlines()[-2:]]
info = f"{here}/data/lerobot_dataset/meta/info.json"
if os.path.exists(info):
    i = json.load(open(info)); print(f"dataset: {i.get('total_episodes')} episodes, {i.get('total_frames')} frames")
st = os.statvfs(here); print(f"disk free: {st.f_bavail * st.f_frsize / 1e9:.0f} GB")
PY
