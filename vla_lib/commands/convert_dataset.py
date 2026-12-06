#!/usr/bin/env python3
"""
vla convert -- Convert recorded FR3 .npz episodes into a local LeRobotDataset v3.0.

Usage:
  vla conv --demo                          # learning_demo/raw_npz -> learning_demo/dataset (moaz/learning_demo)
  vla convert --npz-dir ... --out-root ... --repo-id moaz/fr3_pig_in_hole_GP
"""

import argparse
import glob
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
from vla_core.schema import VIDEO_KEYS  # noqa: E402  (feature names shared with the sim recorder)


def main():
    parser = argparse.ArgumentParser(
        description="Convert FR3 .npz episodes to a local LeRobotDataset v3.0."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Convert /root/fr3_vla_ws/learning_demo/raw_npz -> /root/fr3_vla_ws/learning_demo/dataset (moaz/learning_demo)",
    )
    parser.add_argument(
        "--npz-dir",
        type=str,
        default=None,
        help="Directory containing episode_XXXX.npz files",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=None,
        help="Output root directory for the LeRobotDataset v3.0",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="LeRobot repo_id (e.g. moaz/learning_demo or moaz/fr3_pig_in_hole_GP)",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=15,
        help="Skip episodes shorter than this many frames (default: 15)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing --out-root directory if it already exists",
    )
    args = parser.parse_args()

    if args.demo:
        npz_dir = args.npz_dir or "/root/fr3_vla_ws/learning_demo/raw_npz"
        out_root = args.out_root or "/root/fr3_vla_ws/learning_demo/dataset"
        repo_id = args.repo_id or "moaz/learning_demo"
    else:
        npz_dir = args.npz_dir or "/root/fr3_vla_ws/data"
        out_root = args.out_root or "/root/fr3_vla_ws/data/lerobot_dataset"
        repo_id = args.repo_id or "moaz/fr3_pig_in_hole_GP"

    npz_files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not npz_files:
        print(f"[convert] No .npz files found in {npz_dir}", file=sys.stderr)
        sys.exit(1)

    valid_episodes = []
    for path in npz_files:
        name = os.path.basename(path)
        try:
            d = np.load(path, allow_pickle=True)
            n_frames = len(d["state"])
            if n_frames < args.min_frames:
                print(f"[skip] {name}: only {n_frames} frames (< {args.min_frames})")
                continue
            valid_episodes.append((path, d))
            print(f"[ok]   {name}: {n_frames} frames @ {float(d['fps']):.0f} Hz")
        except Exception as e:
            print(f"[skip] {name}: corrupted ({type(e).__name__}: {e})")

    if not valid_episodes:
        print("[convert] No valid episodes to convert.", file=sys.stderr)
        sys.exit(1)

    if os.path.exists(out_root):
        if args.overwrite or args.demo:
            shutil.rmtree(out_root)
        else:
            print(
                f"[convert] Output directory already exists: {out_root} (pass --overwrite to replace)",
                file=sys.stderr,
            )
            sys.exit(1)

    first_d = valid_episodes[0][1]
    fps = int(round(float(first_d["fps"])))
    cam1_shape = tuple(first_d["camera1"].shape[1:])  # (H, W, 3)
    cam2_shape = tuple(first_d["camera2"].shape[1:])  # (H, W, 3)
    joint_names = (
        [str(x) for x in first_d["joint_names"]]
        if "joint_names" in first_d
        else [f"joint_{i}" for i in range(first_d["state"].shape[1])]
    )
    state_dim = first_d["state"].shape[1]

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": joint_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": joint_names,
        },
        VIDEO_KEYS["overhead"]: {
            "dtype": "video",
            "shape": cam1_shape,
            "names": ["height", "width", "channels"],
        },
        VIDEO_KEYS["wrist"]: {
            "dtype": "video",
            "shape": cam2_shape,
            "names": ["height", "width", "channels"],
        },
    }

    print(f"\n[convert] Creating LeRobotDataset v3.0 '{repo_id}' at {out_root} (fps={fps})...")
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=out_root,
        robot_type="fr3",
        features=features,
        use_videos=True,
    )

    for idx, (path, d) in enumerate(valid_episodes):
        states = d["state"].astype(np.float32)
        actions = d["action"].astype(np.float32)
        cam1 = d["camera1"]  # D435 overhead
        cam2 = d["camera2"]  # D405 wrist
        tasks = d["task"]
        n_frames = len(states)
        print(f"[convert] Adding episode {idx} from {os.path.basename(path)} ({n_frames} frames)...")
        for t in range(n_frames):
            task_str = str(tasks[t]) if t < len(tasks) else "perform task"
            dataset.add_frame(
                {
                    "observation.state": states[t],
                    "action": actions[t],
                    VIDEO_KEYS["overhead"]: cam1[t],
                    VIDEO_KEYS["wrist"]: cam2[t],
                    "task": task_str,
                }
            )
        dataset.save_episode()

    if hasattr(dataset, "finalize"):
        dataset.finalize()

    print(f"\n[done] Converted {len(valid_episodes)} episode(s) -> {out_root}")
    print("Visualize locally with:")
    print(f"  lerobot-dataset-viz --repo-id {repo_id} --root {out_root} --episode-index 0 --mode distant --web-port 9090")


if __name__ == "__main__":
    main()
