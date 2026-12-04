#!/usr/bin/env python3
"""
vla instruct "<text>" -- Publish a language instruction to /vla/instruction.
Waits briefly for ROS 2 DDS discovery and publishes multiple times to ensure delivery.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from fr3_vla_core.ros_io import LATCHED_QOS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Send a language instruction to /vla/instruction")
    parser.add_argument("text", nargs="+", help='Instruction text, e.g. "go to pick the pig"')
    parser.add_argument("--repeats", type=int, default=5, help="Number of publish repeats for reliable DDS delivery (default: 5)")
    args, ros_args = parser.parse_known_args()

    instruction = " ".join(args.text).strip()
    if not instruction:
        print("Error: instruction text cannot be empty.")
        raise SystemExit(1)

    rclpy.init(args=ros_args)
    node = Node("vla_instruction_sender")
    pub = node.create_publisher(String, "/vla/instruction", LATCHED_QOS)  # latched: the policy node requires it

    try:
        # Wait up to 1.5s for at least one subscriber (e.g., local_vla_node) to discover this publisher
        t0 = time.monotonic()
        while rclpy.ok() and pub.get_subscription_count() == 0 and (time.monotonic() - t0) < 1.5:
            rclpy.spin_once(node, timeout_sec=0.05)

        subs = pub.get_subscription_count()
        msg = String()
        msg.data = instruction
        for _ in range(max(1, args.repeats)):
            pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.05)

        print(f'Published to /vla/instruction: "{instruction}" (subscribers matched: {subs})')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
