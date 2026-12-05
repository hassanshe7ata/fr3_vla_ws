#!/usr/bin/env python3
"""
vla instruct "<text>" -- Publish a language instruction to /vla/instruction.
Waits until every discovered subscriber is matched, publishes once (latched), lingers for delivery.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from fr3_vla_core.ros_io import LATCHED_QOS, publish_latched_once  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Send a language instruction to /vla/instruction")
    parser.add_argument("text", nargs="+", help='Instruction text, e.g. "go to pick the pig"')
    args, ros_args = parser.parse_known_args()

    instruction = " ".join(args.text).strip()
    if not instruction:
        print("Error: instruction text cannot be empty.")
        raise SystemExit(1)

    rclpy.init(args=ros_args)
    node = Node("vla_instruction_sender")
    pub = node.create_publisher(String, "/vla/instruction", LATCHED_QOS)  # latched: the policy node requires it

    try:
        msg = String()
        msg.data = instruction
        # wait until every discovered subscriber (policy node, recorder, dashboard) is matched, then publish once
        subs = publish_latched_once(node, pub, msg, min_subs=1)
        print(f'Published to /vla/instruction: "{instruction}" (subscribers matched: {subs})')
        if subs == 0:
            print("vla instruct: no subscriber (policy node / recorder) found within 5 s; "
                  "is the stack running on this ROS_DOMAIN_ID?", file=sys.stderr)
            raise SystemExit(1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
