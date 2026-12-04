#!/usr/bin/env python3
"""Fake D435 (overhead) + D405 (wrist) cameras for GPU-free tests: 848x480 rgb8 at 30 Hz, rendered from /joint_states.

Separate process with a single-threaded executor, like the real camera drivers: inside the fake robot process
the images arrived at only 10-23 Hz (GIL starvation by its multi-threaded executor).
--stamps sim   stamps images with "simulation time" (seconds since start) like Isaac Sim does.
--drop-after S stop publishing after S seconds (camera unplugged), to test stale-input handling.
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image, JointState  # noqa: E402

from fr3_vla_core.config import ARM_JOINT_NAMES, FINGER_JOINT_NAMES, GRIPPER_CALIBRATIONS, READY_Q  # noqa: E402
from fr3_vla_core.ros_io import s_to_stamp  # noqa: E402

CAL = GRIPPER_CALIBRATIONS["franka_hand"]


def render(role, q, g, h=480, w=848):
    """Cheap state-dependent picture: a planar stick arm (overhead) / gripper view (wrist)."""
    img = np.full((h, w, 3), 40, np.uint8)
    if role == "overhead":
        x, y, a = w // 2, h - 40, -math.pi / 2
        for j, L in zip((0, 1, 3, 5), (90, 120, 100, 60)):
            a += q[j] * (1 if j % 2 else -1) * 0.6
            nx, ny = int(x + L * math.cos(a)), int(y + L * math.sin(a))
            cv2.line(img, (x, y), (nx, ny), (230, 180, 60), 12)
            x, y = nx, ny
        cv2.circle(img, (x, y), int(8 + 14 * g), (60, 200, 90), -1)
    else:
        gap = int(20 + 200 * g)
        c = (w // 2, h // 2)
        for s in (-1, 1):
            dx, dy = int(s * gap * math.cos(q[6])), int(s * gap * math.sin(q[6]))
            cv2.rectangle(img, (c[0] + dx - 15, c[1] + dy - 60), (c[0] + dx + 15, c[1] + dy + 60), (200, 200, 220), -1)
        cv2.circle(img, (int(w / 2 + 150 * math.sin(q[0])), int(h / 2 + 100 * math.sin(q[3] + 2.356))), 25, (230, 120, 40), -1)
    return img


class FakeCameras(Node):
    def __init__(self, stamps="wall", drop_after=None, fps=30.0):
        super().__init__("fake_cameras")
        self.q, self.g = READY_Q.copy(), 1.0
        self.stamps = stamps
        self.drop_after = drop_after
        self.t0 = time.time()
        self.pub = {r: self.create_publisher(Image, f"/camera/{c}/color/image_raw", qos_profile_sensor_data)
                    for r, c in (("overhead", "d435"), ("wrist", "d405"))}
        self.create_subscription(JointState, "/joint_states", self.on_js, qos_profile_sensor_data)
        self.create_timer(1.0 / fps, self.publish)

    def on_js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in ARM_JOINT_NAMES):
            self.q = np.array([m.position[idx[n]] for n in ARM_JOINT_NAMES])
        if FINGER_JOINT_NAMES[0] in idx:
            self.g = CAL.normalize(m.position[idx[FINGER_JOINT_NAMES[0]]])

    def publish(self):
        now = time.time()
        if self.drop_after is not None and now - self.t0 > self.drop_after:
            return
        stamp = s_to_stamp(now - self.t0 if self.stamps == "sim" else now)
        for role, pub in self.pub.items():
            img = render(role, self.q, self.g)
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = f"{role}_color_optical_frame"
            msg.height, msg.width, msg.encoding, msg.step = img.shape[0], img.shape[1], "rgb8", img.shape[1] * 3
            msg.data = img.tobytes()
            pub.publish(msg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stamps", choices=["wall", "sim"], default="wall")
    p.add_argument("--drop-after", type=float, default=None)
    args, ros_args = p.parse_known_args()
    rclpy.init(args=ros_args)
    node = FakeCameras(args.stamps, args.drop_after)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
