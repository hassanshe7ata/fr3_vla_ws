#!/usr/bin/env python3
"""VLA -> CRISP bridge: turns /vla/action_chunk into safe, delay-compensated arm and gripper commands.

Per chunk:
  1. validate (joint names, spacing, finite values); ignore unless /supervisor/mode == VLA_ACTIVE
  2. delay compensation: drop every row whose time is earlier than now + 1/f_exec
  3. cosine seam blending with the previously dispatched trajectory, sampled at the same absolute times
  4. safety limiting FROM THE MEASURED JOINTS (fr3_vla_core.motion.limit_arm_trajectory):
     reject a lunge (> max_start_deviation), clamp to range - margin, rate-limit to speed_fraction x vmax
  5. dispatch
       --mode trajectory : FollowJointTrajectory goal to /safety_gate/follow_joint_trajectory
                           (the gate re-checks the whole path; every bridge limit is tighter than the gate's)
       --mode stream     : a 100 Hz timer streams the interpolated trajectory to /target_joint (joint impedance via the gate)
     gripper: hysteresis on the normalized opening -> /gripper/gripper_position_controller/commands [0|1]
On supervisor != VLA_ACTIVE: trajectory goals are cancelled (the controller holds) / streaming stops at the measured joints.
/target_joint is published ONLY in stream mode: the gate trips on a second publisher there, and while the joint
trajectory controller is active the gate does not forward it anyway. RViz preview: /vla/target_preview.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from control_msgs.action import FollowJointTrajectory  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray, String  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

from fr3_vla_core.config import (ACTIVE_MODES, ARM_JOINT_NAMES, F_EXEC_HZ, TOPIC_ACTION_CHUNK, TOPIC_BRIDGE_STATUS,  # noqa: E402
                                 TOPIC_CRISP_GRIPPER, TOPIC_GATE_TRAJ_ACTION, TOPIC_JOINT_STATES, TOPIC_SUPERVISOR,
                                 TOPIC_TARGET_JOINT, TOPIC_TARGET_PREVIEW, SafetyLimits)
from fr3_vla_core.motion import (GripperHysteresis, TimedTrajectory, cosine_blend, first_future_index,  # noqa: E402
                                 limit_arm_trajectory)
from fr3_vla_core.ros_io import LATCHED_QOS, JointStateCache, msg_to_chunk, s_to_duration, wall_now  # noqa: E402


class VlaBridge(Node):
    def __init__(self, mode="trajectory", f_exec_hz=F_EXEC_HZ, blend_steps=8, limits: SafetyLimits | None = None,
                 gripper_topic=TOPIC_CRISP_GRIPPER, gate_action=TOPIC_GATE_TRAJ_ACTION, gripper_calibration=None,
                 stream_hz=100.0):
        super().__init__("vla_crisp_bridge")
        self.mode = mode
        self.f = f_exec_hz
        self.blend_steps = blend_steps
        self.limits = limits or SafetyLimits()
        self.joints = JointStateCache(gripper_calibration)
        self.supervisor = "IDLE"
        self.prev: TimedTrajectory | None = None  # last dispatched (limited) arm trajectory, absolute time
        self.grip = GripperHysteresis()
        self.goal_handle = None
        self.goal_seq = 0
        self.stats = {k: 0 for k in ("chunks", "dispatched", "stale", "malformed", "rejected", "refused_by_gate",
                                     "rate_limited", "clamped", "inactive")}
        self.last_reason = ""
        self.cb = MutuallyExclusiveCallbackGroup()  # all state changes are serialized

        self.create_subscription(JointTrajectory, TOPIC_ACTION_CHUNK, self.on_chunk, 10, callback_group=self.cb)
        for t in TOPIC_JOINT_STATES:
            self.create_subscription(JointState, t, lambda m, t=t: self.joints.update(t, m, wall_now()), qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_SUPERVISOR, self.on_supervisor, LATCHED_QOS, callback_group=self.cb)
        self.grip_pub = self.create_publisher(Float64MultiArray, gripper_topic, 10)
        self.preview_pub = self.create_publisher(JointState, TOPIC_TARGET_PREVIEW, 10)
        self.status_pub = self.create_publisher(String, TOPIC_BRIDGE_STATUS, 10)
        self.traj_ac = None
        self.target_pub = None
        if mode == "trajectory":
            self.traj_ac = ActionClient(self, FollowJointTrajectory, gate_action, callback_group=self.cb)
        else:
            self.target_pub = self.create_publisher(JointState, TOPIC_TARGET_JOINT, 10)
            # interpolated at 100 Hz: a 30 Hz staircase makes an impedance controller jerk at every step
            self.create_timer(1.0 / stream_hz, self.stream_step, callback_group=self.cb)
        self.create_timer(0.5, self.publish_status, callback_group=self.cb)
        L = self.limits
        self.get_logger().info(
            f"bridge mode={mode} f_exec={f_exec_hz:.0f} Hz blend={blend_steps} | limits: margin {L.joint_margin} rad, "
            f"speed {L.speed_fraction:.2f} x vmax, start deviation {L.max_start_deviation} rad, state age {L.max_state_age} s")

    # ------------------------------------------------------------------ supervisor
    def on_supervisor(self, msg: String):
        new = msg.data.strip().upper() or "IDLE"
        was_active = self.supervisor in ACTIVE_MODES
        self.supervisor = new
        if was_active and new not in ACTIVE_MODES:
            self.get_logger().warn(f"supervisor -> {new}: stopping VLA motion")
            self.stop_motion()

    def stop_motion(self):
        self.prev = None
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()  # the trajectory controller then holds where the arm is
            self.goal_handle = None
        if self.target_pub is not None:
            q, t_q, _, _ = self.joints.get()
            if q is not None:
                self.publish_joint(self.target_pub, q)  # freeze the impedance target at the measured joints

    # ------------------------------------------------------------------ chunks
    def on_chunk(self, msg: JointTrajectory):
        self.stats["chunks"] += 1
        if self.supervisor not in ACTIVE_MODES:
            self.stats["inactive"] += 1
            return
        try:
            cid, t_obs, dt, chunk = msg_to_chunk(msg)
        except ValueError as e:
            return self.reject("malformed", f"malformed chunk: {e}")
        if abs(dt * self.f - 1.0) > 0.01:
            return self.reject("malformed", f"chunk spacing {dt * 1e3:.1f} ms != 1/f_exec")
        if not np.all(np.isfinite(chunk)):
            return self.reject("rejected", f"chunk #{cid}: non-finite values")

        now = wall_now()
        d = first_future_index(t_obs, now + dt, self.f)  # first row at least one period in the future
        if d >= len(chunk) - 2:
            return self.reject("stale", f"chunk #{cid} is {(now - t_obs) * 1e3:.0f} ms old (d={d} >= {len(chunk) - 2})")

        q_meas, t_q, _, _ = self.joints.get()
        if q_meas is None or now - t_q > self.limits.max_state_age:
            return self.reject("rejected", "no fresh measured joint state")

        # lunge check on the RAW policy output: blending would hide it by easing it in over the seam
        raw_dev = float(np.max(np.abs(chunk[d, :7] - q_meas)))
        if raw_dev > self.limits.max_start_deviation:
            return self.reject("rejected", f"chunk #{cid}: first point {raw_dev:.3f} rad from measured joints "
                                           f"(> {self.limits.max_start_deviation}); previous trajectory continues")
        new = TimedTrajectory(t_obs + d * dt, dt, chunk[d:, :7])
        blended, n_blend = cosine_blend(self.prev, new, self.blend_steps)
        ref_now = self.prev.hold_sample(now) if self.prev is not None else None  # what the controller tracks now
        # stream mode is not path-checked by the gate (only lead-limited), so the hand-over may be wider
        tol = self.limits.max_start_deviation if self.mode == "stream" else None
        arm, rep = limit_arm_trajectory(blended, q_meas, self.f, self.limits, q_start=ref_now, handover_tol=tol)
        if not rep.ok:
            return self.reject("rejected", f"chunk #{cid}: {rep.reason}")
        self.stats["rate_limited"] += int(rep.rate_limited)
        self.stats["clamped"] += int(rep.clamped_range)
        traj = TimedTrajectory(new.t0, dt, arm)
        self.prev = traj

        if self.mode == "trajectory":
            self.send_goal(traj, now, cid)
        self.stats["dispatched"] += 1
        self.publish_preview(traj, now)

        cmd = self.grip.update(float(chunk[d, 7]), now)
        if cmd is not None:
            m = Float64MultiArray()
            m.data = [0.0 if cmd else 1.0]  # crisp_py_franka_hand_adapter: > 0.5 opens
            self.grip_pub.publish(m)
            self.get_logger().info(f"gripper -> {'CLOSE' if cmd else 'OPEN'}")
        self.get_logger().info(
            f"chunk #{cid}: age {(now - t_obs) * 1e3:.0f} ms, skipped {d}, blended {n_blend}, sent {len(arm)} pts "
            f"(start dev {rep.start_deviation:.3f} rad{', RATE-LIMITED' if rep.rate_limited else ''}"
            f"{', CLAMPED' if rep.clamped_range else ''})")

    def reject(self, kind, reason):
        self.stats[kind] += 1
        self.last_reason = reason
        self.get_logger().warn(reason, throttle_duration_sec=1.0)

    # ------------------------------------------------------------------ dispatch
    def send_goal(self, traj: TimedTrajectory, now: float, cid: int):
        if not self.traj_ac.server_is_ready():
            return self.reject("refused_by_gate", f"{TOPIC_GATE_TRAJ_ACTION} not available")
        jt = JointTrajectory()
        jt.joint_names = list(ARM_JOINT_NAMES)  # header.stamp 0 = start now
        for k, q in enumerate(traj.q):
            p = JointTrajectoryPoint()
            p.positions = [float(x) for x in q]
            p.time_from_start = s_to_duration(traj.t0 + k * traj.dt - now)
            jt.points.append(p)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = jt
        self.goal_seq += 1
        seq = self.goal_seq
        fut = self.traj_ac.send_goal_async(goal)
        fut.add_done_callback(lambda f: self.on_goal_response(seq, cid, f))

    def on_goal_response(self, seq, cid, fut):
        gh = fut.result()
        if not gh.accepted:
            return self.reject("refused_by_gate", f"chunk #{cid}: trajectory goal rejected")
        if self.supervisor not in ACTIVE_MODES:  # stopped while the goal was in flight
            gh.cancel_goal_async()
            return
        if seq == self.goal_seq:
            self.goal_handle = gh
        gh.get_result_async().add_done_callback(lambda f: self.on_result(seq, cid, f))

    def on_result(self, seq, cid, fut):
        res = fut.result().result
        # a goal superseded by a newer chunk is preempted: only the current goal's failure matters
        if seq == self.goal_seq and res.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.reject("refused_by_gate", f"chunk #{cid}: gate/controller error {res.error_code}: {res.error_string}")

    def stream_step(self):
        if self.prev is None or self.supervisor not in ACTIVE_MODES:
            return
        q = self.prev.hold_sample(wall_now())
        if q is not None:
            self.publish_joint(self.target_pub, q)

    def publish_joint(self, pub, q):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(ARM_JOINT_NAMES)
        js.position = [float(x) for x in q]
        pub.publish(js)

    def publish_preview(self, traj, now, lookahead=0.2):
        q = traj.hold_sample(now + lookahead)
        if q is not None:
            self.publish_joint(self.preview_pub, q)

    def publish_status(self):
        s = String()
        s.data = json.dumps(dict(self.stats, mode=self.mode, supervisor=self.supervisor, last_reason=self.last_reason))
        self.status_pub.publish(s)


def main():
    p = argparse.ArgumentParser(description="VLA -> CRISP bridge")
    p.add_argument("--mode", choices=["trajectory", "stream"], default="trajectory")
    p.add_argument("--f-exec-hz", type=float, default=F_EXEC_HZ)
    p.add_argument("--blend-steps", type=int, default=8, help="0 disables (use with --rtc)")
    d = SafetyLimits()
    p.add_argument("--speed-fraction", type=float, default=d.speed_fraction)
    p.add_argument("--joint-margin", type=float, default=d.joint_margin)
    p.add_argument("--max-start-deviation", type=float, default=d.max_start_deviation)
    p.add_argument("--max-state-age", type=float, default=d.max_state_age)
    p.add_argument("--stream-hz", type=float, default=100.0, help="stream mode publish rate")
    p.add_argument("--gripper-topic", default=TOPIC_CRISP_GRIPPER)
    p.add_argument("--gate-action", default=TOPIC_GATE_TRAJ_ACTION)
    args, ros_args = p.parse_known_args()
    if args.speed_fraction > 0.6 or args.joint_margin < 0.10:
        p.error("limits looser than the CRISP gate (speed trip 0.70 x vmax, margin 0.10 rad) make the gate trip/refuse")
    limits = SafetyLimits(joint_margin=args.joint_margin, speed_fraction=args.speed_fraction,
                          max_start_deviation=args.max_start_deviation, max_state_age=args.max_state_age)
    rclpy.init(args=ros_args)
    node = VlaBridge(args.mode, args.f_exec_hz, args.blend_steps, limits, args.gripper_topic, args.gate_action,
                    stream_hz=args.stream_hz)
    ex = SingleThreadedExecutor()  # all callbacks are short and non-blocking
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_motion()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
