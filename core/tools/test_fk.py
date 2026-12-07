#!/usr/bin/env python3
"""Check vla_core.kinematics against the stack's own measured TCP pose: FK(/joint_states) vs /current_pose (CRISP PoseBroadcaster,
fr3_hand_tcp in base), paired by stamp. Run while the arm moves (e.g. the scripted demo) to cover many configurations.

    python3 core/tools/test_fk.py [--seconds 60] [--urdf FILE]       (default: the URDF from /robot_description)
PASS if the median position error < 1 mm and the max < 3 mm, and the median rotation error < 0.5 deg.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.kinematics import ARM_JOINTS, UrdfChain, quat_to_rot, robot_description  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--urdf", default=None)
a = ap.parse_args()
rclpy.init()
node = rclpy.create_node("test_fk")
chain = UrdfChain.from_file(a.urdf) if a.urdf else UrdfChain(robot_description(node))
joints, poses = [], []


def on_js(m):
    idx = {n: i for i, n in enumerate(m.name)}
    if all(n in idx for n in ARM_JOINTS):
        joints.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, np.array([m.position[idx[n]] for n in ARM_JOINTS])))


def on_pose(m):
    p, o = m.pose.position, m.pose.orientation
    poses.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, np.array([p.x, p.y, p.z]), np.array([o.x, o.y, o.z, o.w])))


node.create_subscription(JointState, "/joint_states", on_js, 50)
node.create_subscription(PoseStamped, "/current_pose", on_pose, qos_profile_sensor_data)
end = time.time() + a.seconds
while time.time() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
if not joints or not poses:
    sys.exit(f"FK_TEST_FAILED no data (joint states {len(joints)}, poses {len(poses)})")
jt = np.array([j[0] for j in joints])
dp, dr, spread = [], [], []
for t, p, q in poses[:: max(1, len(poses) // 400)]:
    k = int(np.argmin(np.abs(jt - t)))
    if abs(jt[k] - t) > 0.002:
        continue
    T = chain.fk(joints[k][1])
    dp.append(np.linalg.norm(T[:3, 3] - p))
    R = T[:3, :3].T @ quat_to_rot(q)
    dr.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    spread.append(p)
dp, dr = 1000 * np.array(dp), np.array(dr)
moved = 1000 * float(np.ptp(np.array(spread), axis=0).max()) if spread else 0.0
ok = len(dp) > 20 and np.median(dp) < 1.0 and dp.max() < 3.0 and np.median(dr) < 0.5
print(f"FK_TEST {'PASS' if ok else 'FAIL'} pairs {len(dp)} | position error median {np.median(dp):.3f} mm, max {dp.max():.3f} mm | "
      f"rotation error median {np.median(dr):.3f} deg, max {dr.max():.3f} deg | TCP moved over {moved:.0f} mm")
sys.exit(0 if ok else 1)
