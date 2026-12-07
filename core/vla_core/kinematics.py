"""Forward kinematics of the FR3 from its URDF (numpy only), for the bridge's Cartesian mode and for tools.

The chain and the TCP come from the SAME robot description the CRISP controllers and the safety gate load (topic /robot_description,
published transient-local by the stack; or a URDF file), so a pose computed here is the pose the Cartesian impedance controller
regulates: base frame `base`, end-effector frame `fr3_hand_tcp` (controllers_gravity.yaml: base_frame / end_effector_frame).
On the twin the TCP is the fin-ray gripper's (-0.00135 0 0.12012 in fr3_hand).

    chain = UrdfChain(urdf_xml)                       # or UrdfChain.from_file(path)
    T = chain.fk(q7)                                  # (4, 4) base -> fr3_hand_tcp
    P, Q = chain.fk_batch(q)                          # q (N, 7) -> positions (N, 3), quaternions xyzw (N, 4), sign-continuous
Checked against the stack's own measured pose (/current_pose, CRISP PoseBroadcaster): core/tools/test_fk.py.
"""
import xml.etree.ElementTree as ET

import numpy as np

ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    x, y, z = axis
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rot_to_quat(R):
    """(3, 3) rotation -> quaternion (x, y, z, w), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def quat_to_rot(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class UrdfChain:
    def __init__(self, urdf_xml, base="base", tip="fr3_hand_tcp", joints=ARM_JOINTS):
        root = ET.fromstring(urdf_xml)
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        steps, link = [], tip
        while link != base:
            if link not in by_child:
                raise ValueError(f"no joint chain from {base} to {tip} in the URDF (stopped at {link})")
            j = by_child[link]
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _rpy(*rpy), xyz
            kind = j.get("type")
            if kind in ("revolute", "continuous"):
                a = j.find("axis")
                axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
                steps.append((T, j.get("name"), axis / np.linalg.norm(axis)))
            elif kind == "fixed":
                steps.append((T, None, None))
            else:
                raise ValueError(f"joint {j.get('name')}: type {kind} not supported")
            link = j.find("parent").get("link")
        self.steps = steps[::-1]
        names = [s[1] for s in self.steps if s[1] is not None]
        if names != list(joints):
            raise ValueError(f"chain joints {names} differ from {list(joints)}")
        self.joints = list(joints)

    @classmethod
    def from_file(cls, path, **kw):
        with open(path) as f:
            return cls(f.read(), **kw)

    def fk(self, q):
        """q: 7 joint angles (rad) in ARM_JOINTS order -> (4, 4) pose of the tip in the base frame."""
        T, i = np.eye(4), 0
        for origin, name, axis in self.steps:
            T = T @ origin
            if name is not None:
                J = np.eye(4)
                J[:3, :3] = _axis_angle(axis, float(q[i]))
                T = T @ J
                i += 1
        return T

    def fk_batch(self, q):
        """q (N, 7) -> positions (N, 3), quaternions xyzw (N, 4) with consecutive signs kept continuous (no flips inside a chunk)."""
        q = np.asarray(q, float)
        P, Q = np.zeros((len(q), 3)), np.zeros((len(q), 4))
        for k in range(len(q)):
            T = self.fk(q[k])
            P[k], Q[k] = T[:3, 3], rot_to_quat(T[:3, :3])
            if k and np.dot(Q[k], Q[k - 1]) < 0:
                Q[k] = -Q[k]
        return P, Q


def robot_description(node, topic="/robot_description", timeout=10.0):
    """Read the URDF the stack publishes (std_msgs/String, transient local). Returns the XML string or raises TimeoutError."""
    import time

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    got = {}
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    sub = node.create_subscription(String, topic, lambda m: got.setdefault("x", m.data), qos)
    end = time.time() + timeout
    while "x" not in got and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    if "x" not in got:
        raise TimeoutError(f"no {topic} within {timeout} s (is the stack up?)")
    return got["x"]
