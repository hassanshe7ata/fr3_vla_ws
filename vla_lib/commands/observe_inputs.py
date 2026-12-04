#!/usr/bin/env python3
"""
vla inputs -- Live Observer for SmolVLA Inputs:
  1. Camera 1 (Overhead D435): /camera/d435/color/image_raw (+ image_rect_raw)
  2. Camera 2 (Wrist D405):    /camera/d405/color/image_raw (+ image_rect_raw)
  3. Language Instruction:     /vla/instruction
  4. Supervisor Mode:          /supervisor/mode
  5. Proprioception (Joints):  /joint_states & /isaac_joint_states
"""

import argparse
import os
import sys
import threading
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

from fr3_vla_core.config import ACTIVE_MODES, CAMERA_TOPICS
from fr3_vla_core.imaging import imgmsg_to_rgb as _decode
from fr3_vla_core.ros_io import LATCHED_QOS, JointStateCache, wall_now


FR3_JOINT_NAMES = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
    "fr3_finger_joint1",
]

DEFAULT_INSTRUCTION = "(none: vla instruct \"...\")"
DEFAULT_MODE = "IDLE"
MAX_IMAGE_AGE_SEC = 0.2


def imgmsg_to_rgb(msg: Image) -> np.ndarray:
    return _decode(msg.height, msg.width, msg.encoding, msg.data, msg.step)


class InputsObserver(Node):
    def __init__(self):
        super().__init__("vla_inputs_observer")
        self._lock = threading.Lock()

        self.cams = {
            "d435": {
                "label": "Camera 1 — D435 Overhead",
                "topic": "",
                "count": 0,
                "times": deque(maxlen=60),
                "last_recv": None,
                "width": 0,
                "height": 0,
                "encoding": "-",
                "mean": 0.0,
                "std": 0.0,
                "stamp": (0, 0),
                "frame": None,
            },
            "d405": {
                "label": "Camera 2 — D405 Wrist",
                "topic": "",
                "count": 0,
                "times": deque(maxlen=60),
                "last_recv": None,
                "width": 0,
                "height": 0,
                "encoding": "-",
                "mean": 0.0,
                "std": 0.0,
                "stamp": (0, 0),
                "frame": None,
            },
        }

        self.instruction = DEFAULT_INSTRUCTION
        self.instruction_from_topic = False
        self.instruction_count = 0
        self.instruction_last_recv = None

        self.mode = DEFAULT_MODE
        self.mode_from_topic = False

        self.q = None
        self.q_count = 0
        self.q_last_recv = None
        self.q_source = "-"

        # Camera subscriptions (matching local_vla_node.py)
        for topic in CAMERA_TOPICS["overhead"]:
            self.create_subscription(
                Image, topic, lambda m, t=topic: self._on_cam("d435", t, m), qos_profile_sensor_data
            )
        for topic in CAMERA_TOPICS["wrist"]:
            self.create_subscription(
                Image, topic, lambda m, t=topic: self._on_cam("d405", t, m), qos_profile_sensor_data
            )

        # Instruction & Supervisor Mode
        self.create_subscription(String, "/vla/instruction", self._on_instruction, LATCHED_QOS)
        self.create_subscription(String, "/supervisor/mode", self._on_mode, LATCHED_QOS)
        self.joints = JointStateCache()

        # Joint States
        self.create_subscription(
            JointState, "/joint_states", lambda m: self._on_js("/joint_states", m), qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, "/isaac_joint_states", lambda m: self._on_js("/isaac_joint_states", m), qos_profile_sensor_data
        )

    def _on_cam(self, key: str, topic: str, msg: Image):
        now = time.monotonic()
        rgb = imgmsg_to_rgb(msg)
        mean_val = float(rgb.mean())
        std_val = float(rgb.std())
        with self._lock:
            c = self.cams[key]
            c["topic"] = topic
            c["count"] += 1
            c["times"].append(now)
            c["last_recv"] = now
            c["width"] = int(msg.width)
            c["height"] = int(msg.height)
            c["encoding"] = msg.encoding
            c["mean"] = mean_val
            c["std"] = std_val
            c["stamp"] = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
            c["frame"] = rgb

    def _on_instruction(self, msg: String):
        text = msg.data.strip()
        if text:
            with self._lock:
                self.instruction = text
                self.instruction_from_topic = True
                self.instruction_count += 1
                self.instruction_last_recv = time.monotonic()

    def _on_mode(self, msg: String):
        mode = msg.data.strip().upper()
        if mode:
            with self._lock:
                self.mode = mode
                self.mode_from_topic = True

    def _on_js(self, source: str, msg: JointState):
        self.joints.update(source, msg, wall_now())
        idx = {n: i for i, n in enumerate(msg.name)}
        q = np.zeros(len(FR3_JOINT_NAMES), dtype=np.float32)
        found = 0
        for out_i, jname in enumerate(FR3_JOINT_NAMES):
            if jname in idx:
                q[out_i] = float(msg.position[idx[jname]])
                found += 1
        if not all(n in idx for n in FR3_JOINT_NAMES[:7]):
            return
        with self._lock:
            self.q = q
            self.q_count += 1
            self.q_last_recv = time.monotonic()
            self.q_source = source

    def _calc_fps(self, times: deque) -> float:
        if len(times) < 2:
            return 0.0
        dt = times[-1] - times[0]
        return (len(times) - 1) / dt if dt > 1e-6 else 0.0

    def render_report(self) -> str:
        now = time.monotonic()
        lines = []
        lines.append("=" * 78)
        lines.append("  VLA INPUTS OBSERVER  (2 Cameras + Instruction + Proprioception)")
        lines.append("=" * 78)

        with self._lock:
            all_cams_ok = True
            for key in ("d435", "d405"):
                c = self.cams[key]
                if c["last_recv"] is None:
                    status = "MISSING"
                    all_cams_ok = False
                    age_s = "n/a"
                    fps = 0.0
                else:
                    age = now - c["last_recv"]
                    age_s = f"{age * 1000.0:5.1f} ms"
                    fps = self._calc_fps(c["times"])
                    if age <= MAX_IMAGE_AGE_SEC:
                        status = "LIVE"
                    else:
                        status = "STALE"
                        all_cams_ok = False

                lines.append(f"\n[{status:7s}] {c['label']}")
                lines.append(f"  Topic   : {c['topic'] or 'waiting...'}")
                lines.append(
                    f"  Stream  : {c['width']}x{c['height']} ({c['encoding']}) | "
                    f"FPS: {fps:5.1f} | Frames: {c['count']} | Age: {age_s}"
                )
                lines.append(
                    f"  Pixels  : mean={c['mean']:6.2f}  std={c['std']:6.2f}  "
                    f"stamp={c['stamp'][0]}.{c['stamp'][1]:09d}"
                )

            # Input 3: Instruction
            src_tag = f"TOPIC (/vla/instruction, msgs={self.instruction_count})" if self.instruction_from_topic else "DEFAULT (no /vla/instruction msg yet)"
            instr_age = f"{now - self.instruction_last_recv:.1f}s ago" if self.instruction_last_recv else "n/a"
            lines.append(f"\n[INPUT 3] Language Instruction")
            lines.append(f"  Text    : \"{self.instruction}\"")
            lines.append(f"  Source  : {src_tag} | Last update: {instr_age}")

            # Supervisor Mode
            mode_src = "TOPIC (/supervisor/mode)" if self.mode_from_topic else "DEFAULT"
            lines.append(f"\n[MODE   ] Supervisor: {self.mode}  ({mode_src})")

            # Proprioception (Joint States)
            if self.q is None:
                lines.append("\n[MISSING] Joint States (/joint_states)")
            else:
                q_age_ms = (now - self.q_last_recv) * 1000.0
                arm_deg = np.degrees(self.q[:7])
                _, _, grip, _ = self.joints.get()
                lines.append(f"\n[LIVE   ] Joint States ({self.q_source} | msgs={self.q_count} | age={q_age_ms:.1f} ms)")
                j_str = "  ".join(f"j{i+1}:{arm_deg[i]:+6.1f}°" for i in range(7))
                lines.append(f"  Arm     : {j_str}")
                lines.append(f"  Gripper : opening {grip if grip is not None else float('nan'):.2f} (0 closed .. 1 open, normalized)")

            ready = all_cams_ok and (self.q is not None) and self.instruction_from_topic and (self.mode in ACTIVE_MODES)
            lines.append("\n" + "-" * 78)
            lines.append(f"  VLA Latch Readiness: {'READY' if ready else 'WAITING'}")
            lines.append("=" * 78)

        return "\n".join(lines)

    def save_frames(self, out_dir: str) -> list[str]:
        import cv2

        os.makedirs(out_dir, exist_ok=True)
        saved = []
        with self._lock:
            for key in ("d435", "d405"):
                frame = self.cams[key]["frame"]
                if frame is not None:
                    path = os.path.join(out_dir, f"{key}_latest.png")
                    cv2.imwrite(path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    saved.append(path)
        return saved


def main():
    parser = argparse.ArgumentParser(description="Observe live SmolVLA inputs (D435, D405, instruction, joints)")
    parser.add_argument("--once", action="store_true", help="Collect a snapshot (waits up to --timeout s for both cameras), print once, and exit")
    parser.add_argument("--timeout", type=float, default=4.0, help="Max wait in seconds for --once mode (default: 4.0)")
    parser.add_argument("--rate", type=float, default=2.0, help="Refresh rate in Hz for live mode (default: 2.0)")
    parser.add_argument("--save-frames", type=str, default=None, help="Directory to save latest D435/D405 PNGs")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = InputsObserver()

    try:
        if args.once:
            t_start = time.monotonic()
            # Spin until we have at least 3 frames from both cameras (so FPS is accurate) or timeout
            while rclpy.ok() and (time.monotonic() - t_start) < args.timeout:
                rclpy.spin_once(node, timeout_sec=0.05)
                elapsed = time.monotonic() - t_start
                with node._lock:
                    got_cams = node.cams["d435"]["count"] >= 3 and node.cams["d405"]["count"] >= 3
                    got_q = node.q is not None
                if elapsed >= 1.0 and got_cams and got_q:
                    break
            print(node.render_report())
            if args.save_frames:
                saved = node.save_frames(args.save_frames)
                print(f"Saved frames: {saved}")
        else:
            period = 1.0 / max(args.rate, 0.2)
            is_tty = sys.stdout.isatty()
            last_draw = 0.0
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                now = time.monotonic()
                if now - last_draw >= period:
                    if is_tty:
                        sys.stdout.write("\033[2J\033[H")
                    sys.stdout.write(node.render_report() + "\n")
                    sys.stdout.write("Press Ctrl+C to exit.\n")
                    sys.stdout.flush()
                    last_draw = now
    except KeyboardInterrupt:
        pass
    finally:
        if args.save_frames and not args.once:
            saved = node.save_frames(args.save_frames)
            print(f"\nSaved frames: {saved}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
