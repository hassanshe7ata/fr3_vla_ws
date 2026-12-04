#!/usr/bin/env python3
"""
vla viz-demo -- Launch Rerun web viewer (lerobot-dataset-viz) for learning_demo only.

Usage:
  vla viz-demo [EPISODE_INDEX] [--port 9090]
  vla vd [EPISODE_INDEX]
"""

import argparse
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEMO_REPO_ID = "local/learning_demo"
DEMO_ROOT = os.path.join(REPO, "learning_demo", "dataset")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize a converted LeRobot dataset in Rerun web viewer."
    )
    parser.add_argument(
        "episode",
        nargs="?",
        type=int,
        default=0,
        help="Episode index to visualize (default: 0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9091,
        help="Web viewer port (default: 9091; 9090 is rosbridge)",
    )
    parser.add_argument("--root", default=DEMO_ROOT)
    parser.add_argument("--repo-id", default=DEMO_REPO_ID)
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        print(
            f"[viz-demo] Dataset not found at {args.root}. Run 'vla conv --demo' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [
        "lerobot-dataset-viz",
        "--repo-id",
        args.repo_id,
        "--root",
        args.root,
        "--episode-index",
        str(args.episode),
        "--mode",
        "distant",
        "--web-port",
        str(args.port),
    ]
    print(
        f"[viz-demo] Opening {args.repo_id} (episode {args.episode}) -> "
        f"http://localhost:{args.port}/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy&renderer=webgl"
    )
    print("[viz-demo] Press Ctrl+C to stop.")
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
