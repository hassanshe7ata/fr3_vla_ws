#!/usr/bin/env python3
"""vla record -- run the lab recorder, or control a running one.

  vla rec                       start the recorder (session); --demo writes to learning_demo/raw
  vla rec start "<task>"        begin an episode         vla rec stop      save (success)
  vla rec fail                  save (failure)           vla rec discard   drop the episode
  vla rec status                print the recorder status once
"""

import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "nodes"))

CONTROL = ("start", "stop", "fail", "discard", "status")


def control(cmd, arg):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    from fr3_vla_core.config import TOPIC_RECORDER_CONTROL, TOPIC_RECORDER_STATUS

    rclpy.init()
    node = Node("vla_rec_ctl")
    status = {}
    node.create_subscription(String, TOPIC_RECORDER_STATUS, lambda m: status.update(json.loads(m.data)), 10)
    pub = node.create_publisher(String, TOPIC_RECORDER_CONTROL, 10)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3.0 and (pub.get_subscription_count() == 0 or not status):
        rclpy.spin_once(node, timeout_sec=0.05)
    if pub.get_subscription_count() == 0:
        print("vla rec: no recorder running (start one with `vla rec`)", file=sys.stderr)
        sys.exit(1)
    if cmd != "status":
        m = String()
        m.data = f"{cmd} {arg}".strip()
        pub.publish(m)
        t1 = time.monotonic()
        while time.monotonic() - t1 < 1.0:  # let the status reflect the command
            rclpy.spin_once(node, timeout_sec=0.05)
    print(json.dumps(status, indent=2))
    node.destroy_node()
    rclpy.shutdown()


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in CONTROL:
        return control(argv[0], " ".join(argv[1:]))
    if "--demo" in argv:
        argv.remove("--demo")
        if "--out-dir" not in argv:
            argv += ["--out-dir", os.path.join(REPO, "learning_demo", "raw")]
    from dataset_recorder_node import main as recorder_main

    recorder_main(argv)


if __name__ == "__main__":
    main()
