#!/usr/bin/env python3
"""The live StepTracker against the offline labels, frame by frame, on every labelled episode (run in the container; no ROS).
    python3 sim/tools/test_step_tracker.py"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
from step_tracker import ORDER, StepTracker   # noqa: E402

agree, total, conf = 0, 0, np.zeros((8, 8), int)
worst = []
for f in sorted(glob.glob("data/labels/*.json")):
    L = json.load(open(f))
    e = np.load("data/states/" + L["episode"] + ".npz")
    names = [str(x) for x in e["part_names"]]
    target = json.loads(str(e["layout"])).get("target", "peg") if "layout" in e.files else "peg"   # the episode's target peg
    peg = e["parts"][:, names.index(target), :3]
    w = e["fingers"].sum(1) if e["fingers"].shape[1] == 2 else 2 * e["fingers"][:, 0]
    truth = np.empty(len(w), int)
    for s in L["segments"]:
        truth[s["start"]: s["end"]] = ORDER.index(s["name"])
    tr = StepTracker(peg[-1, :2], peg[0])
    pred = np.array([ORDER.index(tr.update(w[i], peg[i])) for i in range(len(w))])
    a = float((pred == truth).mean())
    worst.append((a, L["episode"]))
    agree += int((pred == truth).sum()); total += len(w)
    np.add.at(conf, (truth, pred), 1)
print(f"frame agreement with the offline labels: {100 * agree / total:.1f} % over {total} frames, {len(worst)} episodes; worst episode {min(worst)[0] * 100:.1f} % ({min(worst)[1]})")
print("per-step recall (row = offline label, % predicted the same):")
for i, n in enumerate(ORDER):
    print(f"  {n:9s} {100 * conf[i, i] / max(conf[i].sum(), 1):5.1f} %   mostly confused with: " + ", ".join(f"{ORDER[j]} {conf[i, j]}" for j in np.argsort(-conf[i]) if j != i and conf[i, j] > 0)[:60])
sys.exit(0 if agree / total > 0.95 else 1)
