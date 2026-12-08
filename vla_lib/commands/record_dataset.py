#!/usr/bin/env python3
"""
vla record -- Record 30 Hz synchronized FR3 episodes in the lab, straight into a LeRobot dataset (same schema as the sim dataset).
  vla rec                 record now, Ctrl+C saves the episode
  vla rec --commands      wait for /recorder/command start | stop | discard | toggle (supervisor buttons, VR left controller); many episodes
  vla rec --root DIR --repo-id ID --fps 30

Wraps /root/fr3_vla_ws/reality/nodes/dataset_recorder_node.py so it can be run
cleanly from either any host terminal (`vla rec --demo`) or inside `~/start-vla.sh`.
"""

import argparse
import os
import sys
import time

NODES_DIR = "/root/fr3_vla_ws/reality/nodes"
if NODES_DIR not in sys.path:
    sys.path.insert(0, NODES_DIR)

import rclpy
from dataset_recorder_node import DatasetRecorder


def main():
    parser = argparse.ArgumentParser(description="Record 30 Hz synchronized FR3 episodes into a LeRobot dataset (lab).")
    parser.add_argument("--root", default=None, help="dataset folder (default data/lerobot_dataset_lab)")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--commands", action="store_true", help="wait for /recorder/command instead of recording at once")
    args, ros_args = parser.parse_known_args()

    import dataset_recorder_node as R
    rclpy.init(args=ros_args)
    # Live camera recording is disabled against the digital twin: the twin renders cameras only in stage 2 (see `vla rec-states`).
    probe = rclpy.create_node("twin_probe")
    time.sleep(1.5)                                                    # DDS discovery
    twin_up = bool(probe.get_publishers_info_by_topic("/twin/status"))
    probe.destroy_node()
    if twin_up:
        print("vla rec: live camera recording is DISABLED in simulation (the digital twin is up).\n"
              "  Stage 1: vla rec-states      (states only)\n"
              "  Stage 2: in the twin project  ./run.sh replay EPISODE.npz --publish   (Isaac renders the cameras)\n"
              "  Stage 3: vla rec-replay       (records the replay, converts to LeRobot)", file=sys.stderr)
        rclpy.shutdown()
        sys.exit(2)
    rec = R.DatasetRecorder(root=args.root or R.DEFAULT_ROOT, repo_id=args.repo_id or R.DEFAULT_REPO, fps=args.fps)
    if not args.commands:
        rec.create_timer(1.0, lambda: rec.start() if not rec.recording and rec.task is None else None)
    try:
        from rclpy.executors import MultiThreadedExecutor
        rclpy.spin(rec, executor=MultiThreadedExecutor(num_threads=3))
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rec.shutdown(save_open=True)
        rec.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
