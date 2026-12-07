#!/usr/bin/env python3
"""Route A of sim/PLAN_subtask_labeling.md: sub-task labels from the recorded states (exact in sim, needs no VLM).

    python3 sim/tools/label_rules.py [--states data/states] [--out data/labels] [--rendered data/rendered.json]
For every SUCCESSFUL states episode (twin_episode_v1) it writes OUT/<episode>.json: contiguous, ordered segments covering every row:
  approach -> grasp -> lift -> carry -> align -> insert -> release -> retract
Cues (all from the recording): finger width (60 mm open, ~25 mm on the peg), the peg's height and its distance to the block. The block's
position is the peg's final position (a successful demo ends with the peg in the hole, within 0.5 mm).
  grasp starts when the width falls below 50 mm; lift when the peg rises 5 mm; carry when it has moved 10 mm sideways; align when it is within
  10 mm of the hole axis; insert = the final uninterrupted descent before the release; release when the width rises 3 mm above the held width;
  retract when the width is back above 55 mm.
Anything that violates order or leaves a phase empty makes the episode FAIL the check (listed, not written).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

SUBTASKS = {
    "approach": "move the hand above the red peg",
    "grasp": "grasp the red peg",
    "lift": "lift the red peg",
    "carry": "carry the peg over the blue block",
    "align": "align the peg with the hole",
    "insert": "insert the peg into the hole",
    "release": "release the peg",
    "retract": "retract the hand",
}
ORDER = list(SUBTASKS)


def label(e):
    """Returns (segments, problems). segments: list of {name, subtask, start, end(exclusive)}."""
    t = e["t"] - e["t"][0]
    n = len(t)
    names = [str(x) for x in e["part_names"]]
    peg = e["parts"][:, names.index("peg"), :3]
    f = e["fingers"]
    w = f.sum(1) if f.shape[1] == 2 else 2 * f[:, 0]
    block = peg[-1, :2]
    d = np.linalg.norm(peg[:, :2] - block, axis=1)
    move = np.linalg.norm(peg[:, :2] - peg[0, :2], axis=1)
    z = peg[:, 2]
    k = max(int(round(0.5 / max(np.median(np.diff(t)), 1e-3))), 1)           # 0.5 s window in rows
    dz = (np.roll(z, -k) - z) / (k * np.median(np.diff(t)))
    dz[-k:] = 0.0
    problems = []

    def first(mask, start=0):
        idx = np.where(mask[start:])[0]
        return None if len(idx) == 0 else start + int(idx[0])

    b = {}
    b["grasp"] = first(w < 0.050)
    b["lift"] = None if b["grasp"] is None else first(z > z[0] + 0.005, b["grasp"])
    b["carry"] = None if b["lift"] is None else first(move > 0.010, b["lift"])
    b["align"] = None if b["carry"] is None else first(d < 0.010, b["carry"])
    held = None if b["grasp"] is None else float(np.median(w[b["grasp"] + int(1.5 / np.median(np.diff(t))): b["grasp"] + int(3.0 / np.median(np.diff(t)))]))
    if b["align"] is not None and held is not None:
        b["release"] = first(w > held + 0.003, b["align"])
    else:
        b["release"] = None
    b["retract"] = None if b["release"] is None else first(w > 0.055, b["release"])
    # insert = the last uninterrupted descent before the release (walk back from the release while the peg is still sinking)
    if b["release"] is not None and b["align"] is not None:
        z_seat = z[b["release"]]                                          # where the peg rests when released
        above = np.where(z[b["align"]: b["release"]] > z_seat + 0.0015)[0]
        i = (b["align"] + int(above[-1])) if len(above) else b["release"] - 1    # the last row the peg was still above its seat
        while i > b["align"] and dz[i] < -0.002:
            i -= 1
        b["insert"] = i + 1
    else:
        b["insert"] = None
    b["approach"] = 0
    missing = [p for p in ORDER if b.get(p) is None]
    if missing:
        return None, [f"cannot find the start of: {', '.join(missing)}"]
    starts = [b[p] for p in ORDER]
    if any(starts[i] > starts[i + 1] for i in range(len(starts) - 1)):
        problems.append(f"phases out of order: {dict(zip(ORDER, starts))}")
    if any(starts[i] == starts[i + 1] for i in range(len(starts) - 1)):
        problems.append(f"an empty phase: {dict(zip(ORDER, starts))}")
    if problems:
        return None, problems
    ends = starts[1:] + [n]
    return [{"name": p, "subtask": SUBTASKS[p], "start": s, "end": en, "seconds": round(float(t[min(en, n) - 1] - t[s]), 1)}
            for p, s, en in zip(ORDER, starts, ends)], []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="/root/fr3_vla_ws/data/states")
    ap.add_argument("--out", default="/root/fr3_vla_ws/data/labels")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bad, ok = [], 0
    for fpath in sorted(glob.glob(os.path.join(a.states, "episode_*.npz"))):
        name = os.path.basename(fpath)[:-4]
        e = np.load(fpath)
        res = json.loads(str(e["result"])) if "result" in e.files else {}
        if not res.get("success") or bool(e["tripped"]):
            continue
        segs, problems = label(e)
        if segs is None:
            bad.append((name, problems))
            continue
        json.dump({"episode": name, "seed": int(e["seed"]), "rows": len(e["t"]), "segments": segs}, open(os.path.join(a.out, f"{name}.json"), "w"), indent=1)
        ok += 1
        print(name, "seed", int(e["seed"]), " ".join(f"{s['name']}:{s['seconds']}s" for s in segs))
    print(f"LABELS written: {ok}; failed the checks: {len(bad)}")
    for name, p in bad:
        print("  FAILED", name, p)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
