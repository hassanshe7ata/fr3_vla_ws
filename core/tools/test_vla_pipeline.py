#!/usr/bin/env python3
"""
End-to-End Pipeline Tester & Correction Node Handshake Simulator (Stages 2 & 3):
  1. Publishes simulated D405 wrist & D435 overhead images (30 Hz), shuffled FR3
     /joint_states (50 Hz), /vla/instruction, and /supervisor/mode.
  2. Subscribes to /vla/action_chunk and /vla/metrics, running the exact Step 5
     Correction Node delay-compensation handshake:
       dt = t_now - t_obs
       d  = round(dt * f_exec)
       valid_chunk = chunk[d:]
"""

import argparse
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String, Float32MultiArray


class VlaPipelineTester(Node):
    def __init__(
        self,
        f_exec_hz: float = 30.0,
        with_isaac_bringup: bool = False,
        no_fake_cameras: bool = False,
    ):
        super().__init__("vla_pipeline_tester")
        self.f_exec_hz = f_exec_hz
        self.with_isaac_bringup = with_isaac_bringup
        self.no_fake_cameras = no_fake_cameras

        # Current simulated FR3 joint positions (in shuffled order)
        self._joint_names = [
            "fr3_joint1",
            "fr3_joint3",
            "fr3_joint2",
            "fr3_joint4",
            "fr3_joint5",
            "fr3_joint6",
            "fr3_joint7",
            "fr3_finger_joint1",
            "fr3_finger_joint2",
        ]
        self._joint_pos = {
            "fr3_joint1": 0.0,
            "fr3_joint2": -0.785,
            "fr3_joint3": 0.0,
            "fr3_joint4": -2.356,
            "fr3_joint5": 0.0,
            "fr3_joint6": 1.571,
            "fr3_joint7": 0.785,
            "fr3_finger_joint1": 0.035,
            "fr3_finger_joint2": 0.035,
        }
        self.isaac_cmd_count = 0

        # Publishers simulating cameras + supervisor + FR3/Isaac Sim
        self.pub_d405 = self.create_publisher(Image, "/camera/d405/color/image_raw", qos_profile_sensor_data)
        self.pub_d435 = self.create_publisher(Image, "/camera/d435/color/image_raw", qos_profile_sensor_data)
        joint_topic = "/isaac_joint_states" if self.with_isaac_bringup else "/joint_states"
        self.pub_joints = self.create_publisher(JointState, joint_topic, qos_profile_sensor_data)
        self.pub_instr = self.create_publisher(String, "/vla/instruction", 10)
        self.pub_mode = self.create_publisher(String, "/supervisor/mode", 10)

        if self.with_isaac_bringup:
            self.create_subscription(
                JointState,
                "/isaac_joint_commands",
                self._on_isaac_joint_commands,
                10,
            )

        # Subscribers simulating Correction Node + Benchmark Node
        self.create_subscription(Float32MultiArray, "/vla/action_chunk", self._on_action_chunk, 10)
        self.create_subscription(Float32MultiArray, "/vla/metrics", self._on_metrics, 10)

        # Dummy 256x256 RGB image buffer
        self._dummy_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8).tobytes()

        if not self.no_fake_cameras:
            self.create_timer(1.0 / 30.0, self._publish_cameras)
        self.create_timer(1.0 / 50.0, self._publish_joints)
        self.create_timer(1.0, self._publish_task_and_mode)

        cam_desc = "LIVE USB RealSense D405/D435" if self.no_fake_cameras else "fake D405/D435 @30Hz"
        self.get_logger().info(
            f"VlaPipelineTester started: using {cam_desc}, publishing {joint_topic} @50Hz, "
            "and listening for /vla/action_chunk..."
        )

    def _on_isaac_joint_commands(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name in self._joint_pos:
                self._joint_pos[name] = float(pos)
        self.isaac_cmd_count += 1
        if self.isaac_cmd_count == 1 or self.isaac_cmd_count % 25 == 0:
            self.get_logger().info(
                f"[IsaacSim Loopback] Received /isaac_joint_commands (#{self.isaac_cmd_count}) from ros2_control_node!"
            )

    def _now_stamp(self):
        now_ns = time.time_ns()
        sec = int(now_ns // 1_000_000_000)
        nanosec = int(now_ns % 1_000_000_000)
        return sec, nanosec

    def _publish_cameras(self):
        sec, nanosec = self._now_stamp()
        for pub, frame_id in ((self.pub_d405, "d405_frame"), (self.pub_d435, "d435_frame")):
            msg = Image()
            msg.header.stamp.sec = sec
            msg.header.stamp.nanosec = nanosec
            msg.header.frame_id = frame_id
            msg.height = 256
            msg.width = 256
            msg.encoding = "rgb8"
            msg.is_bigendian = 0
            msg.step = 256 * 3
            msg.data = self._dummy_img
            pub.publish(msg)

    def _publish_joints(self):
        sec, nanosec = self._now_stamp()
        msg = JointState()
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nanosec
        msg.name = list(self._joint_names)
        msg.position = [self._joint_pos[n] for n in self._joint_names]
        msg.velocity = [0.0 for _ in self._joint_names]
        msg.effort = [0.0 for _ in self._joint_names]
        self.pub_joints.publish(msg)

    def _publish_task_and_mode(self):
        instr = String()
        instr.data = "pick up the object"
        self.pub_instr.publish(instr)

        mode = String()
        mode.data = "VLA_ACTIVE"
        self.pub_mode.publish(mode)

    def _on_action_chunk(self, msg: Float32MultiArray):
        data = msg.data
        chunk_id = int(data[0])
        obs_sec_day = float(data[1])
        obs_nsec_ms = float(data[2])
        horizon = int(data[3])
        action_dim = int(data[4])

        chunk = np.array(data[5:], dtype=np.float32).reshape(horizon, action_dim)

        # Step 5 Correction Node Handshake (sub-millisecond precision):
        now_sec, now_nanosec = self._now_stamp()
        t_now_ms = float(now_sec % 86400) * 1000.0 + (float(now_nanosec) / 1e6)
        t_obs_ms = obs_sec_day * 1000.0 + obs_nsec_ms
        dt_sec = max(0.0, (t_now_ms - t_obs_ms) / 1000.0)
        d = int(round(dt_sec * self.f_exec_hz))
        valid_chunk = chunk[d:] if d < horizon else np.empty((0, action_dim), dtype=np.float32)

        self.get_logger().info(
            f"[CorrectionNode Handshake] Chunk #{chunk_id} | "
            f"dt={dt_sec*1000.0:.1f}ms | skipped d={d} steps (@{self.f_exec_hz:.0f}Hz) | "
            f"valid_chunk shape={valid_chunk.shape}"
        )

    def _on_metrics(self, msg: Float32MultiArray):
        cid, t_pre, t_inf, t_tot, obs_age = msg.data
        self.get_logger().info(
            f"[BenchmarkNode Metrics]    Chunk #{int(cid)} | "
            f"T_pre={t_pre:.1f}ms | T_inf={t_inf:.1f}ms | T_tot={t_tot:.1f}ms | obs_age={obs_age:.1f}ms"
        )


def main():
    parser = argparse.ArgumentParser(description="Test VLA + FR3 Pipeline")
    parser.add_argument("--f-exec-hz", type=float, default=30.0)
    parser.add_argument(
        "--with-isaac-bringup",
        action="store_true",
        help="Publish /isaac_joint_states and listen to /isaac_joint_commands to test alongside fr3.isaac.launch.xml",
    )
    parser.add_argument(
        "--no-fake-cameras",
        action="store_true",
        help="Do not publish fake camera images (use live USB RealSense D405/D435 instead)",
    )
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = VlaPipelineTester(
        f_exec_hz=args.f_exec_hz,
        with_isaac_bringup=args.with_isaac_bringup,
        no_fake_cameras=args.no_fake_cameras,
    )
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
