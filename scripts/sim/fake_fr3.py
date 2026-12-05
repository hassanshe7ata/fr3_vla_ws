#!/usr/bin/env python3
"""Headless, GPU-free stand-in for "FR3 + CRISP stack + cameras", for testing the VLA pipeline end to end.

Provides the same ROS interfaces the real system has:
  /joint_states                          arm + fingers (franka_hand calibration), 200 Hz
  /safety_gate/follow_joint_trajectory   action server that checks a goal like the CRISP gate does
                                         (joint range - 0.10 rad, path speed <= 0.70 x vmax from the joints NOW,
                                         sampled every 10 ms) and executes it like the joint trajectory
                                         controller (linear interpolation, new goal preempts, hold at the end)
  /target_joint                          joint impedance target (lead-limited to 0.25 rad like the gate)
  /gripper/gripper_position_controller/commands   > 0.5 opens
Diagnostics: /fake_fr3/stats (JSON): goals accepted / refused, peak |dq| / vmax, range violations.

--teleop  emulates a VR demonstration: the arm follows a smooth reference and the gripper toggles through
          franka_gripper-style action status topics (what the recorder listens to on the real robot).
Cameras are a separate process (fake_cameras.py), like the real devices.
"""

import argparse
import json
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.action import ActionServer, CancelResponse, GoalResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_action_status_default, qos_profile_sensor_data  # noqa: E402
from action_msgs.msg import GoalStatus, GoalStatusArray  # noqa: E402
from control_msgs.action import FollowJointTrajectory, GripperCommand  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray, String  # noqa: E402

from fr3_vla_core.config import (ARM_JOINT_NAMES, FINGER_JOINT_NAMES, GRIPPER_CALIBRATIONS, JOINT_LOWER,  # noqa: E402
                                 JOINT_UPPER, JOINT_VMAX, READY_GRIPPER_WIDTH, READY_Q)
from fr3_vla_core.ros_io import s_to_stamp, stamp_to_s  # noqa: E402

GATE_MARGIN, GATE_SPEED, GATE_LEAD = 0.10, 0.70, 0.25
CAL = GRIPPER_CALIBRATIONS["franka_hand"]


class FakeFR3(Node):
    def __init__(self, teleop=False, tau=0.04, rate=200.0, start_q=None):
        super().__init__("fake_fr3")
        self.q = READY_Q.copy() if start_q is None else np.asarray(start_q, dtype=float)
        self.dq = np.zeros(7)
        self.finger = READY_GRIPPER_WIDTH / 2      # per finger joint, the ready pose's opening
        self.finger_target = self.finger
        self.tau = tau
        self.dt = 1.0 / rate
        self.lock = threading.Lock()
        self.traj = None  # (t_start, times (N+1,), points (N+1, 7)) incl. the start state
        self.goal_id = None
        self.stream_target = None
        self.teleop = teleop
        self.t0 = time.time()
        self.stats = dict(goals=0, refused=0, preempted=0, peak_speed_fraction=0.0, range_violations=0, last_refusal="")
        cb = ReentrantCallbackGroup()

        self.js_pub = self.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
        self.stats_pub = self.create_publisher(String, "/fake_fr3/stats", 10)
        self.create_subscription(JointState, "/target_joint", self.on_target_joint, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, "/gripper/gripper_position_controller/commands", self.on_gripper, 10)
        ActionServer(self, FollowJointTrajectory, "/safety_gate/follow_joint_trajectory", self.execute,
                     goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=cb)
        # franka_gripper's control_msgs interface (real hand and ASU-FR3's MuJoCo hand): position = half the width
        ActionServer(self, GripperCommand, "/franka_gripper/gripper_action", self.execute_gripper,
                     cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=cb)
        self.create_timer(self.dt, self.step, callback_group=cb)
        self.create_timer(0.5, lambda: self.stats_pub.publish(String(data=json.dumps(self.stats))))
        if teleop:
            self.status_pub = {a: self.create_publisher(GoalStatusArray, f"/franka_gripper/{a}/_action/status",
                                                        qos_profile_action_status_default) for a in ("grasp", "move")}
            self.create_timer(3.0, self.teleop_gripper)
            self._closed = False
        self.get_logger().info(f"fake FR3 up (teleop={teleop})")

    # ------------------------------------------------------------------ gate-like trajectory check + JTC-like execution
    def check_path(self, traj, q_now):
        names = list(traj.joint_names)
        if sorted(names) != sorted(ARM_JOINT_NAMES):
            return "joint names"
        idx = [names.index(n) for n in ARM_JOINT_NAMES]
        pts = np.array([[p.positions[i] for i in idx] for p in traj.points])
        ts = np.array([stamp_to_s(p.time_from_start) for p in traj.points])
        if np.any(np.diff(ts) <= 0) or ts[0] <= 0:
            return "times must increase from > 0"
        lo, hi = JOINT_LOWER + GATE_MARGIN, JOINT_UPPER - GATE_MARGIN
        if np.any((pts < lo) | (pts > hi)):
            return "point outside joint range - margin"
        times = np.concatenate([[0.0], ts])
        path = np.vstack([q_now, pts])
        seg_v = np.abs(np.diff(path, axis=0)) / np.diff(times)[:, None]  # linear interpolation = constant speed per segment
        frac = float(np.max(seg_v / JOINT_VMAX))
        if frac > GATE_SPEED:
            return f"path speed {frac:.2f} x vmax > {GATE_SPEED}"
        return ""

    def on_goal(self, goal):
        with self.lock:
            q_now = self.q.copy()
        reason = self.check_path(goal.trajectory, q_now)
        if reason:
            self.stats["refused"] += 1
            self.stats["last_refusal"] = reason
            self.get_logger().warn(f"gate refused trajectory: {reason}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute(self, gh):
        tr = gh.request.trajectory
        idx = [list(tr.joint_names).index(n) for n in ARM_JOINT_NAMES]
        pts = np.array([[p.positions[i] for i in idx] for p in tr.points])
        ts = np.array([stamp_to_s(p.time_from_start) for p in tr.points])
        my_id = uuid.uuid4()
        with self.lock:
            if self.traj is not None:
                self.stats["preempted"] += 1
            ref_now = self._ref(time.time())
            start = ref_now if ref_now is not None else self.q.copy()
            self.traj = (time.time(), np.concatenate([[0.0], ts]), np.vstack([start, pts]))
            self.goal_id = my_id
            self.stream_target = None
            self.stats["goals"] += 1
        res = FollowJointTrajectory.Result()
        while rclpy.ok():
            with self.lock:
                mine = self.goal_id == my_id
                done = mine and time.time() - self.traj[0] >= self.traj[1][-1]
            if gh.is_cancel_requested:
                with self.lock:
                    if mine:
                        self.traj, self.goal_id = None, None
                gh.canceled()
                return res
            if not mine:
                gh.abort()
                return res
            if done:
                gh.succeed()
                return res
            time.sleep(0.01)
        gh.abort()
        return res

    def _ref(self, t):
        if self.traj is None:
            return None
        t_start, times, pts = self.traj
        s = t - t_start
        if s >= times[-1]:
            return pts[-1].copy()
        i = int(np.searchsorted(times, s, side="right") - 1)
        a = (s - times[i]) / (times[i + 1] - times[i])
        return (1 - a) * pts[i] + a * pts[i + 1]

    def on_target_joint(self, msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in ARM_JOINT_NAMES):
            return
        q = np.array([msg.position[idx[n]] for n in ARM_JOINT_NAMES])
        with self.lock:
            q = np.clip(q, self.q - GATE_LEAD, self.q + GATE_LEAD)  # the gate's joint lead limit
            self.stream_target, self.traj, self.goal_id = q, None, None

    def execute_gripper(self, gh):
        target = float(np.clip(gh.request.command.position, CAL.closed, CAL.open))
        with self.lock:
            self.finger_target = target
        t0 = time.time()
        while rclpy.ok() and abs(self.finger - target) > 1e-4 and time.time() - t0 < 5.0:
            time.sleep(0.02)
        res = GripperCommand.Result(position=float(self.finger), reached_goal=abs(self.finger - target) <= 1e-4)
        gh.succeed() if res.reached_goal else gh.abort()
        return res

    def on_gripper(self, msg):
        if msg.data:
            self.finger_target = CAL.open if msg.data[0] > 0.5 else CAL.closed

    def teleop_gripper(self):
        self._closed = not self._closed
        self.finger_target = CAL.closed if self._closed else CAL.open
        st = GoalStatus()
        st.goal_info.goal_id.uuid = list(uuid.uuid4().bytes)
        st.status = GoalStatus.STATUS_EXECUTING
        self.status_pub["grasp" if self._closed else "move"].publish(GoalStatusArray(status_list=[st]))

    # ------------------------------------------------------------------ physics
    def step(self):
        now = time.time()
        # integrate over the real elapsed time (capped): with a fixed dt, a CPU-starved timer made the arm fall behind its
        # wall-clock reference and report saturated (vmax) speeds that no command asked for
        h = min(max(now - getattr(self, "_t_last", now - self.dt), 0.0), 0.05)
        self._t_last = now
        with self.lock:
            if self.teleop:
                s = now - self.t0
                ref = READY_Q + np.array([0.3, 0.2, 0.15, 0.25, 0.2, 0.2, 0.4]) * np.sin(2 * np.pi * s / 6.0 + np.arange(7))
            else:
                ref = self._ref(now)
                if ref is None:
                    ref = self.stream_target if self.stream_target is not None else self.q
            dq = (ref - self.q) / self.tau
            dq = np.clip(dq, -JOINT_VMAX, JOINT_VMAX)
            dq = dq * min(1.0, self.tau / max(h, 1e-6))   # an explicit Euler step never overshoots the reference
            self.q = self.q + dq * h
            self.dq = dq
            frac = float(np.max(np.abs(dq) / JOINT_VMAX))
            self.stats["peak_speed_fraction"] = max(self.stats["peak_speed_fraction"], frac)
            if np.any((self.q < JOINT_LOWER) | (self.q > JOINT_UPPER)):
                self.stats["range_violations"] += 1
            self.finger += float(np.clip(self.finger_target - self.finger, -0.05 * h, 0.05 * h))
            q, f = self.q.copy(), self.finger
        js = JointState()
        js.header.stamp = s_to_stamp(now)
        js.name = ARM_JOINT_NAMES + FINGER_JOINT_NAMES
        js.position = [float(x) for x in q] + [f, f]
        js.velocity = [float(x) for x in self.dq] + [0.0, 0.0]
        self.js_pub.publish(js)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teleop", action="store_true")
    p.add_argument("--start-q", default=None, help="7 comma-separated joint angles [rad] (default READY_Q)")
    args, ros_args = p.parse_known_args()
    start_q = [float(x) for x in args.start_q.split(",")] if args.start_q else None
    rclpy.init(args=ros_args)
    node = FakeFR3(args.teleop, start_q=start_q)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
