#!/usr/bin/env python3
"""vla rec-replay -- stage 3: record the twin's lockstep replay straight into a LeRobot dataset.
Start this first, then in the twin project: ./run.sh replay EPISODE.npz --publish. Wraps scripts/nodes/replay_recorder_node.py."""
import sys

sys.path.insert(0, "/root/fr3_vla_ws/scripts/nodes")
sys.exit(__import__("replay_recorder_node").main())
