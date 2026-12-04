#!/usr/bin/env python3
"""vla convert -- raw recorder episodes (.npz + .json) -> local LeRobotDataset v3.0.

Every episode is validated (timestamps, gaps, length) and labelled with fr3_vla_core.episode.label_episode:
  observation.state = [q_arm (7), gripper_opening]          action = [q_arm(t+1) (7), commanded gripper]
  observation.images.overhead / observation.images.wrist   (the names the policy node maps cameras by)
Failed / unknown-outcome episodes are skipped unless --include-failed / --include-unknown.

  vla conv --demo                               learning_demo/raw -> learning_demo/dataset
  vla convert --raw-dir data/raw --out-root data/lerobot --repo-id local/fr3_peg_in_hole
  vla convert --dry-run                         validate + label + report, no LeRobot needed
"""

import argparse
import glob
import os
import shutil
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

from fr3_vla_core.config import ACTION_NAMES, GRIPPER_CALIBRATIONS  # noqa: E402
from fr3_vla_core.episode import label_episode, load_raw_episode, validate_episode  # noqa: E402


def collect(raw_dir, args):
    episodes = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.npz"))):
        name = os.path.basename(path)
        try:
            arrays, meta = load_raw_episode(path, args.legacy_calibration)
        except Exception as e:
            print(f"[skip] {name}: unreadable ({type(e).__name__}: {e})")
            continue
        fps = float(meta.get("fps", args.fps))
        outcome = meta.get("outcome", "unknown")
        if outcome == "failure" and not args.include_failed or outcome == "unknown" and not args.include_unknown:
            print(f"[skip] {name}: outcome={outcome}")
            continue
        problems = validate_episode(arrays["t"], fps, args.max_gap_frames, args.min_frames)
        if problems:
            print(f"[skip] {name}: " + "; ".join(problems))
            continue
        age99 = float(np.percentile(arrays["img_age"], 99)) if arrays["img_age"].size else 0.0
        if age99 > args.max_image_age:
            print(f"[skip] {name}: 99th percentile image age {age99 * 1e3:.0f} ms > {args.max_image_age * 1e3:.0f} ms (camera lag)")
            continue
        state, action, gsrc = label_episode(arrays, args.action_offset)
        m = len(state)
        print(f"[ok]   {name}: {m} frames @ {fps:.0f} Hz, task='{meta.get('task', '?')}', gripper labels from {gsrc}, "
              f"closed {100 * float(np.mean(action[:, 7] < 0.5)):.0f}% of the time")
        episodes.append(dict(name=name, arrays=arrays, meta=meta, fps=fps, state=state, action=action, m=m))
    return episodes


def main():
    p = argparse.ArgumentParser(description="Convert raw FR3 episodes to a LeRobotDataset v3.0")
    p.add_argument("--demo", action="store_true", help="learning_demo/raw -> learning_demo/dataset (overwrites)")
    p.add_argument("--raw-dir", default=None)
    p.add_argument("--out-root", default=None)
    p.add_argument("--repo-id", default=None)
    p.add_argument("--fps", type=float, default=30.0, help="fps for episodes without metadata")
    p.add_argument("--min-frames", type=int, default=30)
    p.add_argument("--max-gap-frames", type=float, default=2.5)
    p.add_argument("--max-image-age", type=float, default=0.15, help="s; skip episodes whose cameras lagged more (p99)")
    p.add_argument("--action-offset", type=int, default=1)
    p.add_argument("--include-failed", action="store_true")
    p.add_argument("--include-unknown", action="store_true")
    p.add_argument("--legacy-calibration", default="isaac_finray", choices=list(GRIPPER_CALIBRATIONS))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    base = os.path.join(REPO, "learning_demo" if args.demo else "data")
    raw_dir = args.raw_dir or os.path.join(base, "raw")
    out_root = args.out_root or os.path.join(base, "dataset" if args.demo else "lerobot_dataset")
    repo_id = args.repo_id or ("local/learning_demo" if args.demo else "local/fr3_peg_in_hole")

    episodes = collect(raw_dir, args)
    if not episodes:
        sys.exit(f"[convert] no usable episodes in {raw_dir}")
    fps_set = {round(e["fps"]) for e in episodes}
    shapes = {(e["arrays"]["overhead"].shape[1:], e["arrays"]["wrist"].shape[1:]) for e in episodes}
    if len(fps_set) != 1 or len(shapes) != 1:
        sys.exit(f"[convert] episodes disagree on fps {fps_set} or image shapes {shapes}; convert them separately")
    fps = fps_set.pop()
    (ov_shape, wr_shape), = shapes
    total = sum(e["m"] for e in episodes)
    print(f"\n[convert] {len(episodes)} episodes, {total} frames ({total / fps / 60:.1f} min), images {ov_shape} / {wr_shape}")
    if args.dry_run:
        print("[convert] dry run: nothing written")
        return

    if os.path.exists(out_root):
        if not (args.overwrite or args.demo):
            sys.exit(f"[convert] {out_root} exists (pass --overwrite)")
        shutil.rmtree(out_root)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.state": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)},
        "action": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)},
        "observation.images.overhead": {"dtype": "video", "shape": tuple(ov_shape), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": tuple(wr_shape), "names": ["height", "width", "channels"]},
    }
    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, root=out_root, robot_type="fr3", features=features, use_videos=True)
    for e in episodes:
        a = e["arrays"]
        task = e["meta"].get("task", "unknown task")
        for t in range(e["m"]):
            ds.add_frame({
                "observation.state": e["state"][t].astype(np.float32),
                "action": e["action"][t].astype(np.float32),
                "observation.images.overhead": a["overhead"][t],
                "observation.images.wrist": a["wrist"][t],
                "task": task,
            })
        ds.save_episode()
    if hasattr(ds, "finalize"):
        ds.finalize()
    print(f"\n[done] {len(episodes)} episodes -> {out_root} ({repo_id})")
    print(f"Inspect: vla vd --root {out_root} --repo-id {repo_id}")


if __name__ == "__main__":
    main()
