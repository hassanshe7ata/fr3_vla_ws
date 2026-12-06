#!/usr/bin/env python3
"""vla verify [--episode N] [--root DIR] -- contact sheet, preview mp4 and checks for an episode already in the LeRobot dataset.
(The replay recorder does this automatically for every new episode.) Output: data/verify/dataset_episode_NNNN/."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/fr3_vla_ws/sim/nodes")
sys.path.insert(0, "/root/fr3_vla_ws/core")
from episode_verify import verify_episode   # noqa: E402
from vla_core.schema import FPS, REPO_ID, VIDEO_KEYS   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--root", default="/root/fr3_vla_ws/data/lerobot_dataset")
    ap.add_argument("--repo-id", default=REPO_ID)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(a.repo_id, root=a.root)
    ep = ds.meta.episodes[a.episode]
    lo, hi = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
    items = [ds[i] for i in range(lo, hi)]
    to_u8 = lambda x: (x.numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)   # noqa: E731
    states = np.stack([it["observation.state"].numpy() for it in items])
    actions = np.stack([it["action"].numpy() for it in items])
    wrist = np.stack([to_u8(it[VIDEO_KEYS["wrist"]]) for it in items])
    overhead = np.stack([to_u8(it[VIDEO_KEYS["overhead"]]) for it in items])
    t = np.arange(len(items)) / FPS                                  # dataset stores nominal timestamps, not the recorded stamps
    info = {"episode": f"dataset_episode_{a.episode:04d}", "task": items[0]["task"]}
    out = Path(a.root).parent / "verify" / info["episode"]
    report = verify_episode(out, states, actions, overhead, wrist, t, info)
    for r in report["checks"]:
        print(f"{r['level']:4} {r['check']}  {r['detail']}")
    print(f"VERIFY {report['verdict']} {report['counts']} -> {out}")
    return 0 if report["verdict"] != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
