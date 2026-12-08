#!/usr/bin/env python3
"""Check that the live cameras deliver what the policy was trained on, before anything uses them.

Training pictures come from the digital twin: wrist D405 848x480 (16:9), overhead D435 640x480 (4:3) (twin config/scene.yaml).
Both are letterboxed to 512x512 (vla_core.preprocess.resize_rgb); the black bands depend only on the aspect ratio, so a camera with
another aspect ratio feeds the policy a differently framed picture than it learned from. This waits for frames on both topics and
checks: frames arrive, encoding is usable, aspect ratio within 1 % of training (a different size with the same aspect only gives a note).

    python3 core/tools/check_cameras.py [--timeout 10]          exit 0 = OK, 1 = mismatch, 2 = no frames
Override the expected sizes with VLA_WRIST_RES=WxH / VLA_OVERHEAD_RES=WxH (e.g. after re-rendering with other cameras).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.fastimage import parse_image   # noqa: E402

TRAINED = {"wrist": "848x480", "overhead": "640x480"}
TOPICS = {"wrist": ["/camera/d405/color/image_rect_raw", "/camera/d405/color/image_raw"],
          "overhead": ["/camera/d435/color/image_raw"]}
NAMES = {"wrist": "D405 wrist", "overhead": "D435 overhead"}
HINT = {"wrist": "D405: add  rgb_camera.color_profile:=848x480x30  (on some librealsense versions: depth_module.color_profile)",
        "overhead": "D435: rgb_camera.color_profile:=640x480x30"}


def wh(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    want = {k: wh(os.environ.get(f"VLA_{k.upper()}_RES", v)) for k, v in TRAINED.items()}

    rclpy.init()
    node = rclpy.create_node("camera_check")
    seen, errors = {}, {}

    def cb(cam, topic):
        def f(raw):
            try:
                img = parse_image(raw)
                seen[cam] = (img.width, img.height, img.encoding, topic)
            except ValueError as e:                      # unsupported encoding
                errors[cam] = f"{topic}: {e}"
        return f

    for cam, topics in TOPICS.items():
        for t in topics:
            node.create_subscription(Image, t, cb(cam, t), qos_profile_sensor_data, raw=True)
    end = time.time() + a.timeout
    while time.time() < end and len(seen) + len(errors) < len(TOPICS):
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    code = 0
    for cam in TOPICS:
        ww, hh = want[cam]
        if cam in errors:
            print(f"  [CAMERA FAIL] {NAMES[cam]}: {errors[cam]}")
            code = max(code, 1)
        elif cam not in seen:
            print(f"  [CAMERA FAIL] {NAMES[cam]}: no frames within {a.timeout:.0f} s on {' or '.join(TOPICS[cam])}")
            code = 2
        else:
            w, h, enc, topic = seen[cam]
            if abs((w / h) / (ww / hh) - 1.0) > 0.01:
                print(f"  [CAMERA FAIL] {NAMES[cam]}: {w}x{h} on {topic}, trained on {ww}x{hh} (aspect {w / h:.3f} vs {ww / hh:.3f}): the"
                      f" letterboxed picture would be framed differently than in training.\n                Fix: {HINT[cam]}")
                code = max(code, 1)
            elif (w, h) != (ww, hh):
                print(f"  [CAMERA OK]   {NAMES[cam]}: {w}x{h} {enc} (same aspect as the trained {ww}x{hh}; only sharpness differs)")
            else:
                print(f"  [CAMERA OK]   {NAMES[cam]}: {w}x{h} {enc}, as trained")
    return code


if __name__ == "__main__":
    sys.exit(main())
