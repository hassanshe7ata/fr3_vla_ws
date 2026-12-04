#!/usr/bin/env python3
"""vla chunks -- live view of /vla/action_chunk (JointTrajectory), /vla/metrics and /vla/bridge_status."""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float32MultiArray, String  # noqa: E402
from trajectory_msgs.msg import JointTrajectory  # noqa: E402

from fr3_vla_core.config import (JOINT_LOWER, JOINT_UPPER, TOPIC_ACTION_CHUNK, TOPIC_ACTION_CHUNK_DEBUG,  # noqa: E402
                                 TOPIC_BRIDGE_STATUS, TOPIC_INSTRUCTION, TOPIC_JOINT_STATES, TOPIC_METRICS,
                                 SafetyLimits)
from fr3_vla_core.ros_io import JointStateCache, msg_to_chunk, wall_now  # noqa: E402

L = SafetyLimits()


class ChunksObserver(Node):
    def __init__(self, debug=False):
        super().__init__("vla_chunks_observer")
        self.joints = JointStateCache()
        self.instruction = "(none)"
        self.metrics = None
        self.bridge = {}
        self.chunk = None
        self.count = 0
        self.error = ""
        for t in TOPIC_JOINT_STATES:
            self.create_subscription(JointState, t, lambda m, t=t: self.joints.update(t, m, wall_now()), qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_INSTRUCTION, lambda m: setattr(self, "instruction", m.data), 10)
        self.create_subscription(Float32MultiArray, TOPIC_METRICS, lambda m: setattr(self, "metrics", list(m.data)), 10)
        self.create_subscription(String, TOPIC_BRIDGE_STATUS, lambda m: self.bridge.update(json.loads(m.data)), 10)
        self.create_subscription(JointTrajectory, TOPIC_ACTION_CHUNK_DEBUG if debug else TOPIC_ACTION_CHUNK, self.on_chunk, 10)

    def on_chunk(self, msg):
        try:
            self.chunk = msg_to_chunk(msg)
            self.error = ""
        except ValueError as e:
            self.error = str(e)
        self.count += 1

    def render(self) -> str:
        out = ["=" * 96, f'  VLA CHUNKS | instruction: "{self.instruction}"']
        if self.metrics:
            cid, age, inf, tot, n = self.metrics[:5]
            out.append(f"  policy: chunk #{int(cid)} | image age {age:.0f} ms | inference {inf:.0f} ms | obs->publish {tot:.0f} ms")
        if self.bridge:
            b = self.bridge
            out.append(f"  bridge [{b.get('mode')}, supervisor {b.get('supervisor')}]: dispatched {b.get('dispatched')} | "
                       f"rejected {b.get('rejected')} | stale {b.get('stale')} | gate refused {b.get('refused_by_gate')} | "
                       f"rate-limited {b.get('rate_limited')} | clamped {b.get('clamped')}")
            if b.get("last_reason"):
                out.append(f"  last problem: {b['last_reason']}")
        out.append("=" * 96)
        if self.error:
            out.append(f"  MALFORMED CHUNK: {self.error}")
        if self.chunk is None:
            out.append("  waiting for chunks ...")
            return "\n".join(out)
        cid, t_obs, dt, c = self.chunk
        q, _, g, _ = self.joints.get()
        h = len(c)
        out.append(f"  chunk #{cid}: {h} x {c.shape[1]} @ {1 / dt:.0f} Hz, age at receipt {(wall_now() - t_obs) * 1e3:.0f} ms | "
                   f"gripper opening {c[0, 7]:.2f} -> {c[-1, 7]:.2f} (measured {g if g is not None else float('nan'):.2f})")
        out.append("  joint   measured   step0    mid      last    step0-meas   max speed      range [deg]        flags")
        deg = np.degrees
        speed = np.max(np.abs(np.diff(c[:, :7], axis=0)), axis=0) / dt / L.vmax
        for i in range(7):
            cur = f"{deg(q[i]):+8.2f}" if q is not None else "     n/a"
            dl = f"{deg(c[0, i] - q[i]):+8.2f}" if q is not None else "     n/a"
            flags = []
            if np.any(c[:, i] < JOINT_LOWER[i] + L.joint_margin) or np.any(c[:, i] > JOINT_UPPER[i] - L.joint_margin):
                flags.append("WILL-CLAMP")
            if speed[i] > L.speed_fraction:
                flags.append("WILL-RATE-LIMIT")
            out.append(f"  j{i + 1}    {cur}  {deg(c[0, i]):+8.2f} {deg(c[h // 2, i]):+8.2f} {deg(c[-1, i]):+8.2f}   {dl}"
                       f"     {speed[i]:5.2f} vmax  [{deg(JOINT_LOWER[i]):+7.1f},{deg(JOINT_UPPER[i]):+7.1f}]  {' '.join(flags)}")
        return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description="Observe /vla/action_chunk")
    p.add_argument("--once", action="store_true")
    p.add_argument("--timeout", type=float, default=6.0)
    p.add_argument("--debug", action="store_true", help="watch /vla/action_chunk_debug (dimension-mismatch checkpoints)")
    args, ros_args = p.parse_known_args()
    rclpy.init(args=ros_args)
    node = ChunksObserver(args.debug)
    try:
        if args.once:
            t0 = time.monotonic()
            while rclpy.ok() and node.chunk is None and time.monotonic() - t0 < args.timeout:
                rclpy.spin_once(node, timeout_sec=0.05)
            print(node.render())
        else:
            last = -1
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                if node.count != last:
                    if sys.stdout.isatty():
                        sys.stdout.write("\033[2J\033[H")
                    sys.stdout.write(node.render() + "\nCtrl+C to exit\n")
                    sys.stdout.flush()
                    last = node.count
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
