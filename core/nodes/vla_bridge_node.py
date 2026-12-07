#!/usr/bin/env python3
"""
VLA <-> CRISP (gp_control/ASU-FR3) Integration Bridge & Correction Node:
  Connects Moaz's Local SmolVLA Node (/vla/action_chunk) directly to the CRISP FR3
  Control Stack (joint_trajectory_controller, joint_impedance_controller, and
  crisp_py_franka_hand_adapter).

  1. Subscribes to /vla/action_chunk (std_msgs/Float32MultiArray: 5 header + 400 floats)
  2. Performs Delay Compensation:
       dt = t_now - t_obs
       d  = round(dt * f_exec)
       valid_chunk = chunk[d:]   # shape (50 - d, 8)
  3. Clamps 7 arm joints to FR3 physical joint limits (ARM_JOINT_LIMITS).
  4. Sends the valid 7-DoF arm trajectory + 1-DoF gripper command to CRISP:
     - --mode trajectory (default): sends FollowJointTrajectory action goals to CRISP's
       /safety_gate/follow_joint_trajectory AND lookahead JointState to /target_joint.
       (Direct publishing to /joint_trajectory_controller/joint_trajectory is forbidden
       because ASU-FR3's safety_gate.py trips on any publisher bypassing the gate.)
     - --mode target_joint: streams only the lookahead JointState to /target_joint
       (for CRISP's joint_impedance_controller / torque_feedback_controller via safety_gate).
     - Gripper (all modes): sends normalized [0.0] (close) or [1.0] (open) to CRISP's
       /gripper/gripper_position_controller/commands (threshold 0.5 in crisp_py_franka_hand_adapter).
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))        # core/: vla_core
import argparse
import os
import time
import numpy as np

from vla_core.schema import GRIP_CLOSE_BELOW_M, GRIP_OPEN_ABOVE_M

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


ARM_JOINT_NAMES = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
]

# FR3 joint velocity limits (rad/s): 2.62 for joints 1-4, 5.26 for joints 5-7 (the ASU safety gate trips above 70 % of these)
ARM_VEL_LIMITS = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 5.26, 5.26], dtype=np.float32)
GRIP_FORCE_N = 20.0   # N per finger when closing (the twin's scripted task uses 20)

# FR3 joint position limits [min, max] in radians (from joint_limits.yaml / URDF)
ARM_JOINT_LIMITS = np.array(
    [
        [-2.7437, 2.7437],
        [-1.7837, 1.7837],
        [-2.9007, 2.9007],
        [-3.0421, -0.1518],
        [-2.8065, 2.8065],
        [0.5445, 4.5169],
        [-3.0159, 3.0159],
    ],
    dtype=np.float32,
)


class VlaCrispBridgeNode(Node):
    def __init__(self, f_exec_hz: float = 30.0, mode: str = "trajectory", blend_steps: int = 8, gripper: str = "actions", speed_frac: float = 0.0,
                 grip_close_below: float = GRIP_CLOSE_BELOW_M, grip_open_above: float = GRIP_OPEN_ABOVE_M):
        super().__init__("vla_crisp_bridge")
        self.f_exec_hz = f_exec_hz
        self.mode = mode
        self.blend_steps = max(0, int(blend_steps))
        self.gripper_mode = gripper
        self.grip_close_below, self.grip_open_above = float(grip_close_below), float(grip_open_above)
        self.speed_frac = float(speed_frac)           # 0 = off (lab behaviour); e.g. 0.6 = never ask for more than 60 % of a joint's velocity limit
        self._q_now: np.ndarray | None = None
        self.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self._last_grip_closed: bool | None = None
        self._prev_arm_traj: np.ndarray | None = None
        self._prev_dispatch_t: float | None = None

        # Subscriber to Moaz's Local SmolVLA Node
        self.create_subscription(
            Float32MultiArray,
            "/vla/action_chunk",
            self._on_action_chunk,
            10,
        )

        # Publishers / action client to CRISP (gp_control/ASU-FR3) controllers via safety_gate
        self.traj_ac: ActionClient | None = None
        if self.mode == "trajectory":
            self.traj_ac = ActionClient(
                self,
                FollowJointTrajectory,
                "/safety_gate/follow_joint_trajectory",
            )
        self.target_joint_pub = self.create_publisher(
            JointState,
            "/target_joint",
            10,
        )
        self.crisp_grip_pub = self.create_publisher(
            Float64MultiArray,
            "/gripper/gripper_position_controller/commands",
            10,
        )

        # Franka hand through the standard GripperCommand action (the digital twin and franka_ros2 both serve it):
        # position = half the opening, closing grasps with max_effort. The crisp_py adapter topic above is only used with --gripper crisp.
        self.gripper_ac = ActionClient(self, GripperCommand, "/franka_gripper/gripper_action")

        self.get_logger().info(
            f"VlaCrispBridgeNode started (mode='{self.mode}', f_exec={self.f_exec_hz:.0f}Hz, "
            f"blend_steps={self.blend_steps}). "
            "Bridging /vla/action_chunk -> CRISP FR3 controllers (via safety_gate)."
        )

    def _grip_decision(self, value: float) -> bool:
        """True = closed. Hysteresis: below grip_close_below close, above grip_open_above open, in between keep the previous command
        (first call: nearest side). Defaults sit between 'holding a 40 mm part' (0.020 per finger) and 'open 60 mm' (0.030)."""
        if value < self.grip_close_below:
            return True
        if value > self.grip_open_above:
            return False
        if self._last_grip_closed is None:
            return value < 0.5 * (self.grip_close_below + self.grip_open_above)
        return self._last_grip_closed

    def _on_joint_state(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in idx for n in ARM_JOINT_NAMES):
            self._q_now = np.array([msg.position[idx[n]] for n in ARM_JOINT_NAMES], dtype=np.float32)

    def _time_parametrize(self, arm_traj: np.ndarray) -> np.ndarray:
        """Times from start (s) for each point. Normal: one step = 1/f_exec. With --speed-limit-frac: the current joint state is the
        starting point and every segment takes at least as long as its fastest joint needs to stay under frac x its velocity limit,
        so a noisy or offset chunk is executed slower instead of being rejected by the safety gate (the gate itself is untouched)."""
        dt = 1.0 / self.f_exec_hz
        if self.speed_frac <= 0 or self._q_now is None:
            return (np.arange(len(arm_traj)) + 1) * dt
        pts = np.vstack([self._q_now[None, :], arm_traj])
        need = (np.abs(np.diff(pts, axis=0)) / (self.speed_frac * ARM_VEL_LIMITS)).max(axis=1)   # seconds each segment needs
        return np.cumsum(np.maximum(need, dt))

    def _on_traj_goal_response(self, chunk_id: int, future):
        try:
            goal_handle = future.result()
        except Exception as e:
            self.get_logger().warn(f"[Bridge Chunk #{chunk_id}] safety_gate goal error: {e}")
            return
        if not goal_handle.accepted:
            self.get_logger().warn(f"[Bridge Chunk #{chunk_id}] safety_gate rejected trajectory goal.")
            return
        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(lambda f: self._on_traj_result(chunk_id, f))

    def _on_traj_result(self, chunk_id: int, future):
        try:
            res = future.result().result
            if res.error_code != 0:
                self.get_logger().warn(
                    f"[Bridge Chunk #{chunk_id}] safety_gate trajectory error ({res.error_code}): {res.error_string}"
                )
        except Exception:
            pass

    def _now_stamp(self) -> tuple[int, int]:
        now_ns = time.time_ns()
        return int(now_ns // 1_000_000_000), int(now_ns % 1_000_000_000)

    def _clamp_arm_joints(self, arm_q: np.ndarray) -> np.ndarray:
        return np.clip(arm_q, ARM_JOINT_LIMITS[:, 0], ARM_JOINT_LIMITS[:, 1])

    def _blend_with_previous(self, arm_traj: np.ndarray, now_mono: float) -> tuple[np.ndarray, int]:
        """
        Bridge-Level Cosine Overlap Blending (C1-smooth seam stitching):
        Smoothly stitches the first K steps of the newly arrived delay-compensated chunk
        onto the remaining tail of the previously dispatched chunk using cosine ease-in weights:
            w[k] = 0.5 * (1 - cos(pi * (k + 1) / (K + 1)))
            q_out[k] = (1 - w[k]) * q_prev[k + shift] + w[k] * q_new[k]
        """
        if self.blend_steps <= 0 or self._prev_arm_traj is None or self._prev_dispatch_t is None:
            return arm_traj, 0

        shift = int(round(max(0.0, now_mono - self._prev_dispatch_t) * self.f_exec_hz))
        if shift >= len(self._prev_arm_traj):
            return arm_traj, 0

        prev_tail = self._prev_arm_traj[shift:]
        m = min(self.blend_steps, len(prev_tail), len(arm_traj))
        if m <= 0:
            return arm_traj, 0

        k = np.arange(1, m + 1, dtype=np.float32)
        w = (0.5 * (1.0 - np.cos(np.pi * k / float(m + 1)))).reshape(m, 1)
        blended = arm_traj.copy()
        blended[:m] = (1.0 - w) * prev_tail[:m] + w * arm_traj[:m]
        return blended, m

    def _on_action_chunk(self, msg: Float32MultiArray):
        data = msg.data
        if len(data) < 5:
            return

        chunk_id = int(data[0])
        obs_sec_day = float(data[1])
        obs_nsec_ms = float(data[2])
        horizon = int(data[3])
        action_dim = int(data[4])

        raw_chunk = np.array(data[5:], dtype=np.float32).reshape(horizon, action_dim)

        # 1. Delay compensation: d = round((t_now - t_obs) * f_exec)
        now_sec, now_nanosec = self._now_stamp()
        t_now_ms = float(now_sec % 86400) * 1000.0 + (float(now_nanosec) / 1e6)
        t_obs_ms = obs_sec_day * 1000.0 + obs_nsec_ms
        dt_sec = max(0.0, (t_now_ms - t_obs_ms) / 1000.0)
        d = int(round(dt_sec * self.f_exec_hz))

        if d >= horizon:
            self.get_logger().warn(
                f"[Chunk #{chunk_id}] Delay d={d} >= horizon={horizon} (dt={dt_sec*1000.0:.1f}ms); dropping stale chunk."
            )
            return

        valid_chunk = raw_chunk[d:]  # (N_valid, 8)
        n_valid = valid_chunk.shape[0]

        # 2. Bridge-level cosine overlap blending + clamp 7 arm joints to FR3 physical limits
        now_mono = time.monotonic()
        arm_traj, n_blended = self._blend_with_previous(valid_chunk[:, :7], now_mono)
        arm_traj = self._clamp_arm_joints(arm_traj)
        self._prev_arm_traj = arm_traj.copy()
        self._prev_dispatch_t = now_mono
        gripper_val = float(valid_chunk[0, 7])

        # 3. Publish arm command to CRISP controllers (through safety_gate)
        if self.mode == "trajectory" and self.traj_ac is not None:
            jt = JointTrajectory()
            # Leave stamp at 0 so joint_trajectory_controller executes immediately
            jt.joint_names = ARM_JOINT_NAMES
            dt_step = 1.0 / self.f_exec_hz
            times = self._time_parametrize(arm_traj)
            for step_i in range(n_valid):
                pt = JointTrajectoryPoint()
                pt.positions = [float(x) for x in arm_traj[step_i]]
                t_from_start = float(times[step_i])
                sec = int(t_from_start)
                nanosec = int((t_from_start - sec) * 1e9)
                pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
                jt.points.append(pt)
            if self.traj_ac.server_is_ready():
                goal = FollowJointTrajectory.Goal()
                goal.trajectory = jt
                send_future = self.traj_ac.send_goal_async(goal)
                send_future.add_done_callback(
                    lambda f, cid=chunk_id: self._on_traj_goal_response(cid, f)
                )
            else:
                self.get_logger().warn(
                    f"[Bridge Chunk #{chunk_id}] /safety_gate/follow_joint_trajectory not ready; skipped trajectory goal."
                )

        # Always publish lookahead JointState to /target_joint
        # (drives CRISP joint_impedance_controller / torque_feedback_controller and RViz target_viz ghost arm)
        lookahead_idx = min(5, n_valid - 1)
        tj = JointState()
        tj.header.stamp.sec = now_sec
        tj.header.stamp.nanosec = now_nanosec
        tj.name = list(ARM_JOINT_NAMES)
        tj.position = [float(x) for x in arm_traj[lookahead_idx]]
        self.target_joint_pub.publish(tj)

        # 4. Publish gripper command to CRISP's crisp_py_franka_hand_adapter
        #    (<= 0.5 closes gripper, > 0.5 opens gripper)
        grip_closed = self._grip_decision(gripper_val)
        if grip_closed != self._last_grip_closed:
            if self.gripper_mode == "crisp":
                crisp_grip = Float64MultiArray()
                crisp_grip.data = [0.0 if grip_closed else 1.0]
                self.crisp_grip_pub.publish(crisp_grip)
            elif self.gripper_ac.server_is_ready():
                goal = GripperCommand.Goal()
                goal.command.position = 0.0 if grip_closed else 0.04       # half the opening, m
                goal.command.max_effort = GRIP_FORCE_N
                self.gripper_ac.send_goal_async(goal)
            else:
                self.get_logger().warn("/franka_gripper/gripper_action not ready; gripper command skipped.")
                return                                                      # try again with the next chunk
            self._last_grip_closed = grip_closed

        self.get_logger().info(
            f"[Bridge Chunk #{chunk_id}] dt={dt_sec*1000.0:.1f}ms | skipped d={d} | "
            f"blended={n_blended} | sent {n_valid} steps ({self.mode}) -> CRISP FR3 stack"
        )


def main():
    parser = argparse.ArgumentParser(description="Bridge Moaz's SmolVLA node to CRISP FR3 stack (gp_control/ASU-FR3)")
    parser.add_argument("--f-exec-hz", type=float, default=30.0)
    parser.add_argument(
        "--blend-steps",
        type=int,
        default=8,
        help="Bridge-level cosine overlap blending steps across chunk seams (default: 8 = 267ms @ 30Hz; 0 disables)",
    )
    parser.add_argument(
        "--mode",
        choices=["trajectory", "target_joint"],
        default="trajectory",
        help="'trajectory' sends FollowJointTrajectory goals to /safety_gate/follow_joint_trajectory + lookahead to /target_joint; 'target_joint' publishes only to /target_joint (for joint_impedance_controller via safety_gate)",
    )
    parser.add_argument("--speed-limit-frac", type=float, default=float(os.environ.get("VLA_SPEED_LIMIT_FRAC", "0")),
                        help="0 = off. e.g. 0.6: stretch the chunk's timing so no joint is asked for more than this fraction of its velocity limit (slower, never rejected for speed)")
    parser.add_argument("--grip-close-below", type=float, default=GRIP_CLOSE_BELOW_M, help="per-finger metres: below this the bridge closes (default 0.023)")
    parser.add_argument("--grip-open-above", type=float, default=GRIP_OPEN_ABOVE_M, help="per-finger metres: above this it opens; in between it keeps the previous command (default 0.027)")
    parser.add_argument("--gripper", choices=["actions", "crisp"], default="actions",
                        help="'actions': /franka_gripper/gripper_action (digital twin, franka_ros2); 'crisp': legacy crisp_py hand adapter topic")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = VlaCrispBridgeNode(f_exec_hz=args.f_exec_hz, mode=args.mode, blend_steps=args.blend_steps, gripper=args.gripper, speed_frac=args.speed_limit_frac,
                                 grip_close_below=args.grip_close_below, grip_open_above=args.grip_open_above)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
