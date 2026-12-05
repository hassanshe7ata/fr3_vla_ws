#!/usr/bin/env python3
"""vla home -- move the arm to the VLA ready pose (fr3_vla_core.config.READY_Q) and open the gripper to READY_GRIPPER_WIDTH.

The arm goes through ASU-FR3's safety gate (/safety_gate/follow_joint_trajectory: whole-path check, speed limit), as one
smooth minimum-jerk trajectory in joint space whose peak joint speed is --speed x vmax (default 0.2, below the bridge's 0.25).
The gripper goes through franka_gripper's control_msgs/GripperCommand action (~/gripper_action, real hand and MuJoCo hand):
position = half the width.

Needs joint_trajectory_controller active (the gate refuses otherwise: switch from the Cartesian/VR controller first).
Refuses while the supervisor is VLA_ACTIVE (the bridge would fight it). ASU-FR3's own READY_Q (its VR home and the gate's
recovery pose) is not changed: this command is how the VLA stack reaches ITS ready pose.

  vla home [--dry-run] [--speed 0.2] [--no-gripper]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from control_msgs.action import FollowJointTrajectory, GripperCommand  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

from fr3_vla_core.config import (ACTIVE_MODES, ARM_JOINT_NAMES, JOINT_LOWER, JOINT_UPPER, JOINT_VMAX,  # noqa: E402
                                 READY_GRIPPER_WIDTH, READY_Q, TOPIC_GATE_TRAJ_ACTION, TOPIC_JOINT_STATES,
                                 TOPIC_SUPERVISOR)
from fr3_vla_core.ros_io import LATCHED_QOS, s_to_duration  # noqa: E402

GRIPPER_ACTION = "/franka_gripper/gripper_action"
AT_READY_TOL = 0.01  # rad: already there


def min_jerk_plan(q0: np.ndarray, q1: np.ndarray, speed_fraction: float, f_hz: float = 50.0, min_time: float = 2.0):
    """Joint-space minimum-jerk path q0 -> q1. Peak speed of s(t) = 10t^3 - 15t^4 + 6t^5 is 1.875 x the average, so the
    duration is chosen to keep every joint at <= speed_fraction x vmax. Returns (times, positions, velocities)."""
    dq = q1 - q0
    T = max(min_time, float(np.max(1.875 * np.abs(dq) / (speed_fraction * JOINT_VMAX))))
    t = np.linspace(0.0, T, max(2, int(np.ceil(T * f_hz)) + 1))
    s = t / T
    pos = q0 + np.outer(10 * s**3 - 15 * s**4 + 6 * s**5, dq)
    vel = np.outer((30 * s**2 - 60 * s**3 + 30 * s**4) / T, dq)
    return t, pos, vel


class Home(Node):
    def __init__(self):
        super().__init__("vla_home")
        self.q, self.mode = None, "IDLE"
        for topic in TOPIC_JOINT_STATES:
            self.create_subscription(JointState, topic, self.on_js, qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_SUPERVISOR, lambda m: setattr(self, "mode", m.data.strip().upper()), LATCHED_QOS)
        self.traj = ActionClient(self, FollowJointTrajectory, TOPIC_GATE_TRAJ_ACTION)
        self.grip = ActionClient(self, GripperCommand, GRIPPER_ACTION)

    def on_js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in ARM_JOINT_NAMES):
            self.q = np.array([m.position[idx[n]] for n in ARM_JOINT_NAMES])

    def wait(self, cond, timeout):
        t0 = time.monotonic()
        while rclpy.ok() and not cond() and time.monotonic() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
        return cond()

    def run_goal(self, client, goal, timeout):
        fut = client.send_goal_async(goal)
        if not self.wait(fut.done, 5.0):
            return False, "no answer to the goal"
        gh = fut.result()
        if not gh.accepted:
            return False, "goal rejected"
        res = gh.get_result_async()
        if not self.wait(res.done, timeout):
            gh.cancel_goal_async()
            return False, "timed out (goal cancelled)"
        return res.result().status == 4, res.result().result  # 4 = SUCCEEDED


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speed", type=float, default=0.2, help="peak joint speed as a fraction of vmax (max 0.25)")
    p.add_argument("--dry-run", action="store_true", help="print the plan, move nothing")
    p.add_argument("--no-gripper", action="store_true")
    args = p.parse_args()
    if not 0.0 < args.speed <= 0.25:
        sys.exit("vla home: --speed must be in (0, 0.25]")

    rclpy.init()
    node = Home()
    try:
        if not node.wait(lambda: node.q is not None, 5.0):
            sys.exit("vla home: no arm joint states on " + " / ".join(TOPIC_JOINT_STATES) + " (is the robot stack running on this ROS_DOMAIN_ID?)")
        node.wait(lambda: False, 0.5)  # let the latched supervisor mode arrive
        if node.mode in ACTIVE_MODES:
            sys.exit("vla home: the supervisor is VLA_ACTIVE; STOP first (vla stop) so the bridge does not fight the move")
        if np.any(READY_Q < JOINT_LOWER) or np.any(READY_Q > JOINT_UPPER):
            sys.exit("vla home: READY_Q is outside the joint limits (config error)")
        dev = np.abs(READY_Q - node.q)
        print(f"current  {np.round(node.q, 3).tolist()}\nready    {np.round(READY_Q, 3).tolist()}\n"
              f"largest deviation {dev.max():.3f} rad (joint {int(dev.argmax()) + 1})")
        if dev.max() < AT_READY_TOL:
            print("arm already at the ready pose")
        else:
            t, pos, vel = min_jerk_plan(node.q, READY_Q, args.speed)
            peak = float(np.max(np.abs(vel) / JOINT_VMAX))
            print(f"plan: {t[-1]:.1f} s, {len(t)} points, peak {peak:.2f} x vmax")
            if not args.dry_run:
                goal = FollowJointTrajectory.Goal()
                goal.trajectory = JointTrajectory(joint_names=list(ARM_JOINT_NAMES))
                goal.trajectory.points = [JointTrajectoryPoint(positions=pos[k].tolist(), velocities=vel[k].tolist(),
                                                               time_from_start=s_to_duration(float(t[k])))
                                          for k in range(1, len(t))]
                if not node.traj.wait_for_server(timeout_sec=3.0):
                    sys.exit(f"vla home: no action server {TOPIC_GATE_TRAJ_ACTION} (ASU-FR3 safety gate not running?)")
                ok, res = node.run_goal(node.traj, goal, t[-1] + 10.0)
                if not ok:
                    why = getattr(res, "error_string", "") or str(res)
                    hint = ("\n  switch to the trajectory controller first, e.g.\n  ros2 control switch_controllers "
                            "--activate joint_trajectory_controller --deactivate cartesian_impedance_controller"
                            if "not active" in why else "")
                    sys.exit(f"vla home: the gate did not execute the move: {why}{hint}")
                node.wait(lambda: False, 0.3)
                print(f"arm at the ready pose (largest deviation {np.abs(READY_Q - node.q).max():.3f} rad)")
        if not args.no_gripper:
            if args.dry_run:
                print(f"gripper: would open to {READY_GRIPPER_WIDTH:.3f} m via {GRIPPER_ACTION}")
            elif not node.grip.wait_for_server(timeout_sec=3.0):
                print(f"gripper: no {GRIPPER_ACTION} action server; set the opening to {READY_GRIPPER_WIDTH} m by hand")
            else:
                g = GripperCommand.Goal()
                g.command.position = READY_GRIPPER_WIDTH / 2  # franka_gripper: position = half the width
                g.command.max_effort = 10.0
                ok, res = node.run_goal(node.grip, g, 10.0)
                print(f"gripper: {'open at' if ok else 'FAILED to open to'} {READY_GRIPPER_WIDTH:.3f} m")
                if not ok:
                    sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
