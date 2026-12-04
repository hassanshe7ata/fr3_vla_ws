#!/usr/bin/env python3
"""Print the number of publishers on each given topic, after waiting for DDS discovery.

  topic_publishers.py /joint_states /camera/d435/color/image_raw   ->  "1 0"
Used by the launcher to avoid starting a fake device next to a real one. (`ros2 topic info` through a freshly
started daemon often answers before discovery has finished and reports 0.)
"""

import sys
import time

import rclpy
from rclpy.node import Node


def main():
    topics = [a for a in sys.argv[1:] if a.startswith("/")]
    wait = 2.0
    rclpy.init()
    node = Node("topic_publishers_probe")
    t0 = time.monotonic()
    counts = [0] * len(topics)
    while time.monotonic() - t0 < wait:
        rclpy.spin_once(node, timeout_sec=0.1)
        counts = [node.count_publishers(t) for t in topics]
        if all(counts):
            break
    print(" ".join(str(c) for c in counts))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
