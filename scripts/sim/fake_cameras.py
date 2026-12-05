#!/usr/bin/env python3
"""Fake D435 (overhead) + D405 (wrist) cameras for GPU-free tests: 848x480 rgb8 at 30 Hz, rendered from /joint_states.

Separate process with a single-threaded executor, like the real camera drivers: inside the fake robot process
the images arrived at only 10-23 Hz (GIL starvation by its multi-threaded executor).
--stamps sim   stamps images with "simulation time" (seconds since start) like Isaac Sim does.
--drop-after S stop publishing after S seconds (camera unplugged), to test stale-input handling.

Photometric model (for tests of scripts/tools/tune_cameras.py): the node exposes the same driver parameters as the
real cameras (rgb_camera.* for the D435 view, depth_module.* for the D405 view), so the tuner can be run against
--node /fake_cameras. Brightness scales with light x exposure x gain and clips at 255; the D435 view gets a colour
cast when rgb_camera.white_balance differs from the scene colour temperature. A grey card sits at x,y 40..160.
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

from fr3_vla_core.config import ARM_JOINT_NAMES, FINGER_JOINT_NAMES, GRIPPER_CALIBRATIONS, READY_GRIPPER_WIDTH, READY_Q  # noqa: E402
from fr3_vla_core.ros_io import s_to_stamp  # noqa: E402

CAL = GRIPPER_CALIBRATIONS["franka_hand"]


def render(role, q, g, h=480, w=848):
    """Cheap state-dependent picture: a planar stick arm (overhead) / gripper view (wrist)."""
    img = np.full((h, w, 3), 40, np.uint8)
    img[40:160, 40:160] = 128  # grey card (white-balance reference)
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
    def __init__(self, stamps="wall", drop_after=None, fps=30.0, light=1.0, kelvin=5200.0):
        super().__init__("fake_cameras")
        self.light, self.kelvin = light, kelvin
        self._luts = {}
        for name, default in (("rgb_camera.enable_auto_exposure", True), ("rgb_camera.exposure", 166), ("rgb_camera.gain", 64),
                              ("rgb_camera.enable_auto_white_balance", True), ("rgb_camera.white_balance", 4600.0),
                              ("depth_module.enable_auto_exposure", True), ("depth_module.exposure", 8500),
                              ("depth_module.gain", 16)):
            self.declare_parameter(name, default)
        self.q, self.g = READY_Q.copy(), GRIPPER_CALIBRATIONS["franka_hand"].normalize(READY_GRIPPER_WIDTH / 2)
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

    def expose(self, role, img):
        """Sensor model: defaults (16.6 ms, gain 64 / 8.5 ms, gain 16) reproduce the rendered image at light 1.
        Applied through a cached per-channel lookup table (cv2.LUT): float maths on two 848x480 frames at 30 Hz
        slowed the publisher enough to trip the recorder's camera-lag check."""
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        if role == "overhead":
            key = (role, p("rgb_camera.exposure"), p("rgb_camera.gain"), float(p("rgb_camera.white_balance")))
        else:
            key = (role, p("depth_module.exposure"), p("depth_module.gain"))
        lut = self._luts.get(key)
        if lut is None:
            if role == "overhead":
                scale = self.light * (key[1] * 0.1 / 16.6) * ((key[2] + 16) / 80.0)
                gains = np.array([(key[3] / self.kelvin) ** 0.8, 1.0, (self.kelvin / key[3]) ** 0.8]) * scale
            else:
                gains = np.full(3, self.light * (key[1] / 8500.0) * (key[2] / 16.0))
            ramp = np.arange(256, dtype=np.float64)
            lut = np.clip(np.stack([ramp * gc for gc in gains], axis=-1), 0, 255).astype(np.uint8).reshape(1, 256, 3)
            self._luts[key] = lut
        return cv2.LUT(img, lut)

    def publish(self):
        now = time.time()
        if self.drop_after is not None and now - self.t0 > self.drop_after:
            return
        stamp = s_to_stamp(now - self.t0 if self.stamps == "sim" else now)
        for role, pub in self.pub.items():
            img = self.expose(role, render(role, self.q, self.g))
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
    p.add_argument("--light", type=float, default=1.0, help="scene illumination factor (photometric model)")
    p.add_argument("--kelvin", type=float, default=5200.0, help="scene colour temperature (photometric model)")
    args, ros_args = p.parse_known_args()
    rclpy.init(args=ros_args)
    node = FakeCameras(args.stamps, args.drop_after, light=args.light, kelvin=args.kelvin)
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
