#!/usr/bin/env python3
"""vla mode on|off|<MODE> -- publish the supervisor mode (latched). Only VLA_ACTIVE lets the policy move the arm."""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from fr3_vla_core.config import TOPIC_SUPERVISOR  # noqa: E402
from fr3_vla_core.ros_io import LATCHED_QOS  # noqa: E402


def main():
    arg = (sys.argv[1] if len(sys.argv) > 1 else "").strip()
    mode = {"on": "VLA_ACTIVE", "off": "IDLE"}.get(arg.lower(), arg.upper())
    if not mode:
        sys.exit("usage: vla mode on|off|<MODE>")
    rclpy.init()
    node = Node("vla_mode_cmd")
    pub = node.create_publisher(String, TOPIC_SUPERVISOR, LATCHED_QOS)
    # The latched sample lives only as long as this process: wait for discovery of the policy node AND the
    # bridge (both subscribe) before publishing, then linger so reliable delivery completes.
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5.0 and pub.get_subscription_count() < 2:
        rclpy.spin_once(node, timeout_sec=0.05)
    n = pub.get_subscription_count()
    pub.publish(String(data=mode))
    t1 = time.monotonic()
    while time.monotonic() - t1 < 1.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()
    print(f"{TOPIC_SUPERVISOR} = {mode} (delivered to {n} subscribers)")
    if n == 0:
        sys.exit("vla mode: no subscriber (policy node / bridge) found within 5 s; is the stack running on this ROS_DOMAIN_ID?")


if __name__ == "__main__":
    main()
