#!/usr/bin/env python3
"""Check the VLA bridge against the running digital twin: synthetic action chunks in, arm and gripper must move.

Run inside the fr3_vla container (twin up):  ./start-vla.sh python3 sim/tools/test_twin_bridge.py [--mode trajectory|cartesian]
Starts core/nodes/vla_bridge_node.py itself. Chunk 1: joint 1 +0.15 rad over 50 steps, gripper open. Chunk 2: gripper closed. Each must show in the joint states.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray

BRIDGE = Path(__file__).resolve().parents[2] / "core" / "nodes" / "vla_bridge_node.py"
ARM = [f"fr3_joint{i}" for i in range(1, 8)]
cur = {"q": None, "f": None}


def spin(node, seconds):
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.02)


def chunk(q0, dq1, grip, cid):
    horizon = 50
    arm = np.tile(q0, (horizon, 1))
    arm[:, 0] += np.linspace(0, dq1, horizon)
    g = np.full((horizon, 1), grip)
    now = time.time_ns()
    head = [cid, (now // 10**9) % 86400, (now % 10**9) / 1e6, horizon, 8]
    return Float32MultiArray(data=[float(x) for x in head] + np.hstack([arm, g]).astype(np.float32).ravel().tolist())


def main():
    rclpy.init()
    node = rclpy.create_node("twin_bridge_test")
    best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)

    def on_arm(m):
        i = {n: k for k, n in enumerate(m.name)}
        if all(n in i for n in ARM):
            cur["q"] = np.array([m.position[i[n]] for n in ARM])

    node.create_subscription(JointState, "/franka/joint_states", on_arm, best)
    node.create_subscription(JointState, "/franka_gripper/joint_states", lambda m: cur.__setitem__("f", float(sum(m.position[:2]))), best)
    pub = node.create_publisher(Float32MultiArray, "/vla/action_chunk", 10)
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "trajectory"
    bridge = subprocess.Popen([sys.executable, str(BRIDGE), "--mode", mode], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    ok = []
    try:
        end = time.time() + 15
        while (cur["q"] is None or cur["f"] is None) and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        q0, f0 = cur["q"].copy(), cur["f"]
        print(f"start: q1={q0[0]:.3f} rad, opening={f0 * 1000:.1f} mm", flush=True)
        spin(node, 8 if mode == 'cartesian' else 3)            # bridge discovers the action server (cartesian: robot description, controller)
        pub.publish(chunk(q0, 0.15, 0.04, 1))
        spin(node, 4)
        dq = cur["q"][0] - q0[0]
        ok.append(dq > 0.05)
        print(f"{'PASS' if ok[-1] else 'FAIL'} arm moved: joint 1 changed {dq:+.3f} rad (asked +0.15 over 1.7 s)", flush=True)
        f1 = cur["f"]
        ok.append(f1 > f0 + 0.01 or f0 > 0.05)               # asked open: opens (unless it already was)
        print(f"{'PASS' if ok[-1] else 'FAIL'} gripper open command: opening {f0 * 1000:.1f} -> {f1 * 1000:.1f} mm", flush=True)
        q1 = cur["q"].copy()
        pub.publish(chunk(q1, 0.0, 0.0, 2))
        spin(node, 6)
        ok.append(cur["f"] < f1 - 0.01 or f1 < 0.002)
        print(f"{'PASS' if ok[-1] else 'FAIL'} gripper close command: opening {f1 * 1000:.1f} -> {cur['f'] * 1000:.1f} mm", flush=True)
    finally:
        bridge.terminate()
        rclpy.shutdown()
    print("BRIDGE_TEST", "OK" if all(ok) else "FAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
