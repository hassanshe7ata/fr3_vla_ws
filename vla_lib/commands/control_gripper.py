#!/usr/bin/env python3
"""
vla gripper <open|close|grasp|move> -- FR3 gripper control through the standard Franka gripper action
(control_msgs/GripperCommand on /franka_gripper/gripper_action): the digital twin (MuJoCo fin-ray hand) and the real
franka_ros2 gripper both serve it, so the same command works on both.

  open        : open fully (40 mm per finger, 80 mm gap)
  close       : close until the fingers are blocked or fully closed (max effort 20 N, change with --effort)
  grasp       : same as close; reported as GRIPPED when something blocked the fingers (an object is held)
  grasp --gap MM : close towards a total gap of MM millimetres (blocked by an object earlier)
  move M      : go to M metres PER FINGER, 0.0 (closed) .. 0.04 (open). Opening is a move; closing below the current
                width is a grasp: it stops only where an object blocks the fingers, else it closes fully (same on the real hand).

Changed from the Isaac-physics version: no /isaac_joint_commands and no crisp adapter topic, and the finger range is
0..0.04 m (the old -0.0215..0.0185 was Isaac's joint offset). Old flags (--speed --squeeze --duration --rate) are ignored.
"""
import argparse
import sys
import time

import rclpy
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

MAX_FINGER_M = 0.04      # per finger, fully open (80 mm gap)


def main():
    parser = argparse.ArgumentParser(description="Control the FR3 gripper (digital twin or real Franka hand)")
    parser.add_argument("action", choices=["open", "close", "grasp", "move"])
    parser.add_argument("width", nargs="?", type=float, default=None, help="per-finger target in metres [0..0.04] (for 'move')")
    parser.add_argument("--effort", type=float, default=20.0, help="max force in N when closing (default 20)")
    parser.add_argument("--gap", type=float, default=None, help="for 'grasp': target total gap in mm")
    parser.add_argument("--timeout", type=float, default=15.0, help="seconds to wait for the action (default 15)")
    args, ros_args = parser.parse_known_args()
    ignored = [a for a in ros_args if a.startswith("--") and a.split("=")[0] in ("--speed", "--squeeze", "--duration", "--rate")]
    if ignored:
        print(f"note: ignoring old option(s) {ignored}", file=sys.stderr)

    if args.action == "open":
        target = MAX_FINGER_M
    elif args.action == "close":
        target = 0.0
    elif args.action == "grasp":
        target = 0.0 if args.gap is None else max(0.0, min(MAX_FINGER_M, args.gap / 2000.0))
    else:
        if args.width is None:
            print("Error: 'move' needs a per-finger target in metres [0..0.04], e.g. 'vla gripper move 0.02'")
            return 1
        target = max(0.0, min(MAX_FINGER_M, args.width))

    rclpy.init()
    node = rclpy.create_node("vla_gripper_cmd")
    width = {"m": None}
    node.create_subscription(JointState, "/franka_gripper/joint_states",
                             lambda m: width.__setitem__("m", float(sum(m.position[:2]))),
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    client = ActionClient(node, GripperCommand, "/franka_gripper/gripper_action")
    try:
        if not client.wait_for_server(timeout_sec=10.0):
            print("vla gripper: /franka_gripper/gripper_action not available (is the twin or the robot stack up?)", file=sys.stderr)
            return 1
        for _ in range(20):                                   # the width before the command decides open vs close
            rclpy.spin_once(node, timeout_sec=0.05)
        w0 = width["m"] if width["m"] is not None else MAX_FINGER_M * 2
        goal = GripperCommand.Goal()
        goal.command.position = float(target)
        goal.command.max_effort = float(args.effort)
        fut = client.send_goal_async(goal)
        end = time.time() + args.timeout
        while not fut.done() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        handle = fut.result() if fut.done() else None
        if handle is None or not handle.accepted:
            print("vla gripper: goal not accepted", file=sys.stderr)
            return 1
        res_fut = handle.get_result_async()
        while not res_fut.done() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not res_fut.done():
            print("vla gripper: timed out waiting for the result", file=sys.stderr)
            return 1
        r = res_fut.result().result
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        w = width["m"] if width["m"] is not None else 2 * r.position
        closing = target * 2 < w0 - 0.002 or args.action in ("close", "grasp")
        if r.reached_goal:
            status = "OK"
        elif closing and w > 0.002:
            status = "GRIPPED (blocked by an object)"
        elif closing:
            status = "CLOSED FULLY (nothing blocked the fingers at the target: closing is a grasp, as on the real Franka)"
        else:
            status = "NOT REACHED"
        print(f"[{args.action}] target {target * 1000:.1f} mm/finger -> measured gap {w * 1000:.1f} mm ({status})")
        return 0 if status != "NOT REACHED" else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
