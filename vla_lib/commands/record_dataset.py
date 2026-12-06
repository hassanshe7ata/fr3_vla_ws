#!/usr/bin/env python3
"""
vla record -- Record 30 Hz synchronized FR3 demonstration episodes (.npz).

Wraps /root/fr3_vla_ws/scripts/nodes/dataset_recorder_node.py so it can be run
cleanly from either any host terminal (`vla rec --demo`) or inside `~/start-vla.sh`.
"""

import argparse
import os
import sys
import time

NODES_DIR = "/root/fr3_vla_ws/scripts/nodes"
if NODES_DIR not in sys.path:
    sys.path.insert(0, NODES_DIR)

import rclpy
from dataset_recorder_node import DatasetRecorder


def main():
    parser = argparse.ArgumentParser(
        description="Record 30 Hz synchronized FR3 demonstration episodes (.npz)."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Save to /root/fr3_vla_ws/learning_demo/raw_npz instead of /root/fr3_vla_ws/data",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Custom output directory (overrides --demo and default /root/fr3_vla_ws/data)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Recording frequency in Hz (default: 30.0)",
    )
    args, ros_args = parser.parse_known_args()

    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.demo:
        out_dir = "/root/fr3_vla_ws/learning_demo/raw_npz"
    else:
        out_dir = "/root/fr3_vla_ws/data"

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
    recorder = DatasetRecorder(out_dir=out_dir, fps=args.fps)

    try:
        rclpy.spin(recorder)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        recorder.save_episode()
        recorder.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
