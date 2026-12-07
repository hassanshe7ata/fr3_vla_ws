#!/usr/bin/env python3
"""Bridge execution test against the running twin, with policy-like NOISY chunks: compares bridge modes on the same input.

Run inside the fr3_vla container (twin up, arm at rest):  python3 sim/tools/test_bridge_modes.py [--mode cartesian] [--noise 0.01]
Starts core/nodes/vla_bridge_node.py itself. For --seconds it publishes a chunk every 0.2 s (as local_vla_node does): the nominal path is
joint 1 swinging +-0.15 rad (period 6 s) from the start pose, plus independent Gaussian noise (--noise rad, every joint, every step) on
each chunk, gripper open. Measured: TCP tracking error against the nominal path's TCP (FK), TCP jitter (std of the 2nd difference of the
measured TCP at 30 Hz, mm), max joint speed, gate state. Then it stops sending and (cartesian) checks that the bridge stops streaming.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, String

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from vla_core.kinematics import ARM_JOINTS, UrdfChain, robot_description  # noqa: E402

BRIDGE = Path(__file__).resolve().parents[2] / "core" / "nodes" / "vla_bridge_node.py"
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="cartesian", choices=["cartesian", "trajectory"])
ap.add_argument("--noise", type=float, default=0.01, help="rad, std of the per-step noise on every joint")
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--speed-limit-frac", type=float, default=0.6)
ap.add_argument("--reset", type=int, default=None, help="reset the twin to this seed after the bridge started (tests the controller watchdog)")
a = ap.parse_args()

rclpy.init()
node = rclpy.create_node("bridge_mode_test")
chain = UrdfChain(robot_description(node))
st = {"q": None, "dq": None, "tcp": [], "gate": "?", "targets": []}


def on_js(m):
    i = {n: k for k, n in enumerate(m.name)}
    if all(n in i for n in ARM_JOINTS):
        st["q"] = np.array([m.position[i[n]] for n in ARM_JOINTS])
        if len(m.velocity) == len(m.name):
            v = np.abs([m.velocity[i[n]] for n in ARM_JOINTS])
            st["dq"] = v if st["dq"] is None else np.maximum(st["dq"], v)


node.create_subscription(JointState, "/joint_states", on_js, 50)
node.create_subscription(PoseStamped, "/current_pose", lambda m: st["tcp"].append((time.time(), np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z]))), qos_profile_sensor_data)
node.create_subscription(PoseStamped, "/target_pose", lambda m: st["targets"].append(time.time()), 10)
node.create_subscription(String, "/twin/status", lambda m: st.__setitem__("gate", json.loads(m.data).get("gate", "?")),
                         QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=1))
pub = node.create_publisher(Float32MultiArray, "/vla/action_chunk", 10)


def spin(sec):
    end = time.time() + sec
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.01)


spin(3)
if st["q"] is None:
    sys.exit("BRIDGE_MODES_FAILED no joint states")
q0 = st["q"].copy()
log = open("/root/fr3_vla_ws/logs/test_bridge_modes_bridge.log", "w")
bridge = subprocess.Popen([sys.executable, str(BRIDGE), "--mode", a.mode, "--speed-limit-frac", str(a.speed_limit_frac)], stdout=log, stderr=subprocess.STDOUT)
spin(8)                                                    # robot description, controller check, action servers
if a.reset is not None:
    sys.path.insert(0, "/root/twin")
    from twin_client import TwinClient
    TwinClient().reset(a.reset)
    print(f"twin reset to seed {a.reset}", flush=True)
    spin(6)                                                # the watchdog switches back within ~1-5 s
    q0 = st["q"].copy()
rng = np.random.default_rng(0)
nominal = lambda t: q0 + np.array([0.15 * np.sin(2 * np.pi * t / 6.0), 0, 0, 0, 0, 0, 0])   # noqa: E731
st["tcp"].clear()
st["dq"] = None
t0, cid, gates = time.time(), 0, set()
while time.time() - t0 < a.seconds:
    now = time.time() - t0
    steps = now + np.arange(50) / 30.0
    arm = np.array([nominal(s) for s in steps]) + rng.normal(0, a.noise, (50, 7))
    ns = time.time_ns()
    head = [cid, (ns // 10**9) % 86400, (ns % 10**9) / 1e6, 50, 8]
    pub.publish(Float32MultiArray(data=[float(x) for x in head] + np.hstack([arm, np.full((50, 1), 0.03)]).astype(np.float32).ravel().tolist()))
    cid += 1
    spin(0.2)
    gates.add(st["gate"])
tcp = st["tcp"]
err = []
for t, p in tcp:
    if t - t0 > 1.5:                                       # after the start-up transient
        err.append(1000 * np.linalg.norm(p - chain.fk(nominal(t - t0 - 0.3))[:3, 3]))   # ~0.3 s pipeline lag allowed
P = np.array([p for t, p in tcp])
if len(P) > 10:
    T = np.array([t for t, p in tcp])
    grid = np.arange(T[0], T[-1], 1 / 30.0)
    Pg = np.stack([np.interp(grid, T, P[:, k]) for k in range(3)], 1)
    jitter = 1000 * float(np.linalg.norm(np.diff(Pg, 2, axis=0), axis=1).std())
else:
    jitter = float("nan")
moved = 1000 * float(np.ptp(P, axis=0).max()) if len(P) else 0.0
n_before = len(st["targets"])
spin(2.5)
stopped = len([t for t in st["targets"] if t > time.time() - 1.0]) == 0
bridge.terminate()
gate_txt = ",".join(sorted(gates))
print(f"BRIDGE_MODE {a.mode} noise {a.noise} rad | TCP moved {moved:.0f} mm | tracking error median {np.median(err):.1f} mm, max {np.max(err):.1f} mm | "
      f"TCP jitter {jitter:.3f} mm | max joint speed {float(st['dq'].max()) if st['dq'] is not None else float('nan'):.2f} rad/s | gate {gate_txt}"
      + (f" | streaming stopped after chunks: {stopped}" if a.mode == "cartesian" else ""), flush=True)
ok = moved > 50 and "TRIPPED" not in gates and (stopped or a.mode != "cartesian")
print("BRIDGE_MODES", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
