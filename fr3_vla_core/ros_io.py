"""ROS 2 glue shared by the nodes: message contracts, QoS, the observation latch.

Message contract for /vla/action_chunk (trajectory_msgs/JointTrajectory):
  header.stamp         observation time (wall clock), full precision
  header.frame_id      "vla_chunk/<id>"
  joint_names          fr3_joint1..7, gripper_opening   (validated by name, never by position)
  points[k].positions  target at  stamp + time_from_start; time_from_start = k / f_exec
"""

import threading
import time

import numpy as np
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from builtin_interfaces.msg import Duration, Time
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .config import (ACTION_NAMES, ACTIVE_MODES, ARM_JOINT_NAMES, CAMERA_TOPICS, FINGER_JOINT_NAMES,
                     GRIPPER_CALIBRATIONS, TOPIC_INSTRUCTION, TOPIC_JOINT_STATES, TOPIC_SUPERVISOR)
from .imaging import imgmsg_to_rgb
from .motion import choose_stamp
from .policy import Observation

# Latched topics: a node (re)started later still receives the current instruction / supervisor mode.
LATCHED_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

# Which calibration converts the finger position of each joint-state topic (real hand vs Isaac fin-ray USD).
DEFAULT_TOPIC_CALIBRATION = {"/isaac_joint_states": "isaac_finray", "/joint_states": "franka_hand"}


def wall_now() -> float:
    return time.time()


def stamp_to_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def s_to_stamp(t: float) -> Time:
    sec = int(t)
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def s_to_duration(t: float) -> Duration:
    sec = int(t)
    return Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def chunk_to_msg(chunk: np.ndarray, t_obs: float, f_exec_hz: float, chunk_id: int) -> JointTrajectory:
    msg = JointTrajectory()
    msg.header.stamp = s_to_stamp(t_obs)
    msg.header.frame_id = f"vla_chunk/{chunk_id}"
    msg.joint_names = list(ACTION_NAMES)
    for k, row in enumerate(np.asarray(chunk, dtype=np.float64)):
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in row]
        p.time_from_start = s_to_duration(k / f_exec_hz)
        msg.points.append(p)
    return msg


def msg_to_chunk(msg: JointTrajectory) -> tuple[int, float, float, np.ndarray]:
    """-> (chunk_id, t_obs, dt, chunk (H, 8) in ACTION_NAMES order). Raises ValueError on a malformed chunk."""
    names = list(msg.joint_names)
    missing = [n for n in ACTION_NAMES if n not in names]
    if missing:
        raise ValueError(f"chunk lacks joints {missing}")
    if len(msg.points) < 2:
        raise ValueError("chunk needs at least 2 points")
    idx = [names.index(n) for n in ACTION_NAMES]
    rows = []
    for p in msg.points:
        if len(p.positions) != len(names):
            raise ValueError("point size does not match joint_names")
        rows.append([p.positions[i] for i in idx])
    chunk = np.asarray(rows, dtype=np.float64)
    t = np.array([stamp_to_s(p.time_from_start) for p in msg.points])
    dt = np.diff(t)
    if np.any(dt <= 0) or np.ptp(dt) > 1e-3:
        raise ValueError("chunk points must be evenly spaced in time")
    if abs(t[0]) > 1e-6:
        raise ValueError("first point must be at time_from_start 0 (the observation time)")
    try:
        cid = int(msg.header.frame_id.rsplit("/", 1)[-1])
    except ValueError:
        cid = -1
    return cid, stamp_to_s(msg.header.stamp), float(dt[0]), chunk


def publish_latched_once(node: Node, pub, msg, min_subs: int = 1, timeout: float = 5.0, settle: float = 1.0,
                         linger: float = 1.0) -> int:
    """Publish a latched message from a short-lived process (vla mode / vla instruct) so that it actually arrives.

    The latched sample lives only while this process runs. Waiting for "any subscriber" is not enough: discovery
    reports endpoints one by one, so a dashboard can match before the policy node and the sender exits too early.
    Waits (at least `settle` s, at most `timeout` s) until every subscriber discovered in the graph is matched and
    there are >= min_subs, publishes, then lingers for reliable delivery. Returns the matched subscriber count."""
    import rclpy  # local: keeps this module importable without a ROS context in unit tests
    topic = pub.topic_name
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
        matched = pub.get_subscription_count()
        if time.monotonic() - t0 >= settle and matched >= max(min_subs, node.count_subscribers(topic)):
            break
    n = pub.get_subscription_count()
    pub.publish(msg)
    t1 = time.monotonic()
    while time.monotonic() - t1 < linger:
        rclpy.spin_once(node, timeout_sec=0.05)
    return n


def spin_in_background(*nodes) -> SingleThreadedExecutor:
    """Callbacks run in a background thread: the latch stays current while the GPU (or the mock) works.

    Single-threaded on purpose: every callback is short, and rclpy's MultiThreadedExecutor showed GIL
    contention jitter (30 Hz timer: p99 56 ms, max 100-500 ms vs 33.6 / 34 ms single-threaded)."""
    ex = SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    return ex


class JointStateCache:
    """Arm and gripper are tracked separately: in the Isaac setup /joint_states has no fingers and
    /isaac_joint_states has them, so a message without fingers must not erase the gripper value."""

    def __init__(self, calibration_override: str | None = None):
        self.lock = threading.Lock()
        self.override = calibration_override
        self.q_arm = None
        self.t_arm = None
        self.grip = None
        self.t_grip = None
        self.arm_topic = None

    def update(self, topic: str, msg: JointState, now: float):
        idx = {n: i for i, n in enumerate(msg.name)}
        pos = msg.position
        arm = None
        if all(n in idx and idx[n] < len(pos) for n in ARM_JOINT_NAMES):
            arm = np.array([pos[idx[n]] for n in ARM_JOINT_NAMES], dtype=np.float64)
            if not np.all(np.isfinite(arm)):
                arm = None
        fingers = [pos[idx[n]] for n in FINGER_JOINT_NAMES if n in idx and idx[n] < len(pos)]
        grip = None
        if fingers:
            cal = GRIPPER_CALIBRATIONS[self.override or DEFAULT_TOPIC_CALIBRATION.get(topic, "franka_hand")]
            grip = cal.normalize(float(np.mean(fingers)))
        with self.lock:
            if arm is not None:
                self.q_arm, self.t_arm, self.arm_topic = arm, now, topic
            if grip is not None:
                self.grip, self.t_grip = grip, now

    def get(self):
        with self.lock:
            return self.q_arm, self.t_arm, self.grip, self.t_grip


class ObservationLatch(Node):
    """Latest-state latch of everything a policy observes. Snapshots are consistent and age-checked."""

    def __init__(self, name="observation_latch", max_image_age=0.2, max_state_age=0.1, require_gripper=True,
                 gripper_calibration: str | None = None, default_instruction: str | None = None,
                 joint_topics=None):
        super().__init__(name)
        self.max_image_age = max_image_age
        self.max_state_age = max_state_age
        self.require_gripper = require_gripper
        self._lock = threading.Lock()
        self.images = {role: None for role in CAMERA_TOPICS}  # role -> (msg, recv_t, stamp_t, topic)
        self.joints = JointStateCache(gripper_calibration)
        self.instruction = default_instruction
        self.mode = "IDLE"  # the policy may command the arm only after an explicit VLA_ACTIVE

        for role, topics in CAMERA_TOPICS.items():
            for topic in topics:
                self.create_subscription(Image, topic, lambda m, r=role, t=topic: self._on_image(r, t, m), qos_profile_sensor_data)
        self.joint_topics = list(joint_topics or TOPIC_JOINT_STATES)
        for topic in self.joint_topics:
            self.create_subscription(JointState, topic, lambda m, t=topic: self.joints.update(t, m, wall_now()), qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_INSTRUCTION, self._on_instruction, LATCHED_QOS)
        self.create_subscription(String, TOPIC_SUPERVISOR, self._on_mode, LATCHED_QOS)

    def topic_diagnosis(self, topics) -> str:
        """Why nothing usable arrives: no publisher at all (device not connected / not launched) vs. a silent publisher."""
        counts = {t: self.count_publishers(t) for t in topics}
        live = [t for t, n in counts.items() if n > 0]
        if not live:
            return f"no publisher on {' or '.join(topics)} (device not connected or its driver/simulator not started)"
        return f"{live[0]} has {counts[live[0]]} publisher(s) but no recent message (device stalled, QoS mismatch or wrong encoding)"

    def _on_image(self, role, topic, msg):
        now = wall_now()
        stamp = choose_stamp(stamp_to_s(msg.header.stamp), now)
        with self._lock:
            self.images[role] = (msg, now, stamp, topic)

    def _on_instruction(self, msg):
        text = msg.data.strip()
        if text:
            with self._lock:
                self.instruction = text

    def _on_mode(self, msg):
        with self._lock:
            self.mode = msg.data.strip().upper() or "IDLE"

    def is_active(self) -> bool:
        with self._lock:
            return self.mode in ACTIVE_MODES

    def snapshot(self, require_active: bool = True, image_hw: tuple | None = None, require_instruction: bool = True):
        """-> (ok, reason, Observation | None, info). Images are converted here, not in the callbacks."""
        from .imaging import letterbox

        now = wall_now()
        with self._lock:
            mode, instruction = self.mode, self.instruction
            imgs = dict(self.images)
        if require_active and mode not in ACTIVE_MODES:
            return False, f"supervisor mode is '{mode}' (needs VLA_ACTIVE: vla mode on)", None, {}
        if require_instruction and not instruction:
            return False, "no instruction yet (vla instruct \"...\")", None, {}
        info = {}
        for role, entry in imgs.items():
            if entry is None:
                return False, f"missing {role} camera: {self.topic_diagnosis(CAMERA_TOPICS[role])}", None, {}
            age = now - entry[1]
            info[f"age_{role}"] = age
            if age > self.max_image_age:
                return False, (f"stale {role} image ({age * 1000:.0f} ms > {self.max_image_age * 1000:.0f} ms): "
                               f"{self.topic_diagnosis([entry[3]])}"), None, info
        q, t_q, g, t_g = self.joints.get()
        if q is None:
            return False, f"missing arm joint states: {self.topic_diagnosis(self.joint_topics)}", None, info
        if now - t_q > self.max_state_age:
            return False, f"stale arm joint state ({(now - t_q) * 1000:.0f} ms)", None, info
        if g is None or now - t_g > max(self.max_state_age, 0.5):
            if self.require_gripper:
                return False, "missing/stale gripper finger joint state", None, info
            g = 1.0
        rgb = {}
        try:
            for role, (msg, _, _, _) in imgs.items():
                im = imgmsg_to_rgb(msg.height, msg.width, msg.encoding, msg.data, msg.step)
                rgb[role] = letterbox(im, image_hw) if image_hw else im
        except ValueError as e:
            return False, str(e), None, info
        t_obs = min(e[2] for e in imgs.values())  # the oldest image defines what the policy saw
        info["obs_age"] = now - t_obs
        state = np.concatenate([q, [g]]).astype(np.float32)
        return True, "OK", Observation(rgb, state, instruction or "", t_obs), info
