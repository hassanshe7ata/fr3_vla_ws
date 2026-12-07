#!/usr/bin/env python3
"""Write a LABELED COPY of the LeRobot dataset: every frame's task becomes "<instruction>. Step: <sub-task>" (labels from sim/tools/label_rules.py).
The original dataset is not touched. Only metadata changes (task_index per frame, meta/tasks.parquet, per-episode task lists, stats, info): no video is re-encoded.

    python3 sim/tools/relabel_dataset.py [--src data/lerobot_dataset] [--dst data/lerobot_dataset_labeled] [--labels data/labels] [--rendered data/rendered.json]
Dataset episode i is the i-th entry (sorted) of data/rendered.json: every row count is checked against the labels before anything is written.
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from vla_core.schema import DEFAULT_TASK   # noqa: E402

ORDER = ["approach", "grasp", "lift", "carry", "align", "insert", "release", "retract"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/fr3_vla_ws/data/lerobot_dataset")
    ap.add_argument("--dst", default="/root/fr3_vla_ws/data/lerobot_dataset_labeled")
    ap.add_argument("--labels", default="/root/fr3_vla_ws/data/labels")
    ap.add_argument("--rendered", default="/root/fr3_vla_ws/data/rendered.json")
    a = ap.parse_args()
    names = sorted(json.load(open(a.rendered)))
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(a.src + "/meta/episodes/chunk-*/*.parquet"))]).sort_values("episode_index")
    if len(eps) != len(names):
        sys.exit(f"dataset has {len(eps)} episodes but rendered.json lists {len(names)}")
    labels = {}
    for i, (name, length) in enumerate(zip(names, eps["length"])):
        lab = json.load(open(f"{a.labels}/{name}.json"))
        if lab["rows"] != int(length):
            sys.exit(f"episode {i} ({name}): dataset has {length} frames, labels {lab['rows']} rows")
        phase = np.empty(int(length), dtype=np.int64)
        for seg in lab["segments"]:
            phase[seg["start"]: seg["end"]] = ORDER.index(seg["name"])
        labels[i] = (name, phase, lab["segments"])
    subtask = {s["name"]: s["subtask"] for s in labels[0][2]}
    tasks = [f"{DEFAULT_TASK}. Step: {subtask[p]}" for p in ORDER]
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists; refusing to overwrite")
    shutil.copytree(a.src, a.dst)
    pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(f"{a.dst}/meta/tasks.parquet")
    all_idx = []
    for f in sorted(glob.glob(a.dst + "/data/chunk-*/*.parquet")):
        d = pd.read_parquet(f)
        ti = np.empty(len(d), dtype=np.int64)
        for k, (ep, fr) in enumerate(zip(d["episode_index"].to_numpy(), d["frame_index"].to_numpy())):
            ti[k] = labels[int(ep)][1][int(fr)]
        d["task_index"] = ti
        d.to_parquet(f)
        all_idx.append(ti)
    for f in sorted(glob.glob(a.dst + "/meta/episodes/chunk-*/*.parquet")):
        e = pd.read_parquet(f)
        e["tasks"] = [np.array(tasks, dtype=object) for _ in range(len(e))]
        e.to_parquet(f)
    ti = np.concatenate(all_idx).astype(float)
    st = json.load(open(f"{a.dst}/meta/stats.json"))
    st["task_index"] = {"min": [float(ti.min())], "max": [float(ti.max())], "mean": [float(ti.mean())], "std": [float(ti.std())], "count": [int(len(ti))]}
    json.dump(st, open(f"{a.dst}/meta/stats.json", "w"), indent=4)
    info = json.load(open(f"{a.dst}/meta/info.json"))
    info["total_tasks"] = len(tasks)
    json.dump(info, open(f"{a.dst}/meta/info.json", "w"), indent=4)
    print(f"RELABELED {len(names)} episodes, {len(ti)} frames, {len(tasks)} tasks -> {a.dst}")
    for t, c in zip(tasks, np.bincount(ti.astype(int), minlength=len(tasks))):
        print(f"  {c:6d} frames  {t}")


if __name__ == "__main__":
    main()
