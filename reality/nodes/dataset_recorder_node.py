#!/usr/bin/env python3
"""
FR3 Dataset Recorder Node for SmolVLA Fine-Tuning (Stage 3):
  Reuses ObservationLatch to capture synchronized:
    - observation.images.camera1 : D435 overhead RGB (256, 256, 3)
    - observation.images.camera2 : D405 wrist RGB (256, 256, 3)
    - observation.state          : 8-DoF measured FR3 joint positions (fr3_joint1..7 + fr3_finger_joint1)
    - action                     : 8-DoF commanded FR3 joint positions from /isaac_joint_commands
                                   (or latest /joint_states if /isaac_joint_commands is not active)
    - task                       : language instruction string from /vla/instruction

  Saves each demonstration episode into ~/fr3_vla_ws/data/episode_XXXX.npz
  so it can be converted or loaded directly for LeRobot SmolVLA 8-DoF fine-tuning.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "core"))   # vla_core, wherever this is run from
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "core" / "nodes"))
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

import rclpy
from sensor_msgs.msg import JointState

from local_vla_node import ObservationLatch, FR3_JOINT_NAMES   # noqa: E402
from vla_core.preprocess import resize_rgb as resize_rgb_256       # noqa: E402


class DatasetRecorder(ObservationLatch):
    def __init__(self, out_dir: str = "/root/fr3_vla_ws/data", fps: float = 30.0):
        super().__init__(max_image_age_sec=0.5)
        self.out_dir = out_dir
        self.fps = fps
        os.makedirs(self.out_dir, exist_ok=True)

        self.latest_cmd_q: np.ndarray | None = None
        self.create_subscription(
            JointState,
            "/isaac_joint_commands",
            self._on_joint_commands,
            10,
        )

        self.frames_cam1 = []
        self.frames_cam2 = []
        self.frames_state = []
        self.frames_action = []
        self.frames_task = []

        self.create_timer(1.0 / self.fps, self._record_step)
        self.get_logger().info(
            f"DatasetRecorder active at {self.fps:.0f} Hz -> saving to {self.out_dir} on Ctrl+C."
        )

    def _on_joint_commands(self, msg: JointState):
        # CRISP effort/torque controllers publish /isaac_joint_commands with effort[] and empty position[].
        if not msg.position:
            return
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        cmd = np.zeros(len(FR3_JOINT_NAMES), dtype=np.float32)
        found = 0
        for out_i, jname in enumerate(FR3_JOINT_NAMES):
            idx = name_to_idx.get(jname)
            if idx is not None and idx < len(msg.position):
                cmd[out_i] = float(msg.position[idx])
                found += 1
        if found >= 7:
            with self._lock:
                self.latest_cmd_q = cmd

    def _record_step(self):
        ready, _, snap = self.get_ready_snapshot()
        if not ready:
            return

        with self._lock:
            action_q = (
                self.latest_cmd_q.copy()
                if self.latest_cmd_q is not None
                else snap["q_state"].copy()
            )

        cam1 = resize_rgb_256(snap["d435_rgb"])
        cam2 = resize_rgb_256(snap["d405_rgb"])

        self.frames_cam1.append(cam1)
        self.frames_cam2.append(cam2)
        self.frames_state.append(snap["q_state"])
        self.frames_action.append(action_q)
        self.frames_task.append(snap["task"])

        if len(self.frames_state) % int(self.fps) == 0:
            self.get_logger().info(f"Recorded {len(self.frames_state)} frames...")

    def save_episode(self):
        if not self.frames_state:
            self.get_logger().warn("No frames recorded; nothing to save.")
            return

        existing = [f for f in os.listdir(self.out_dir) if f.startswith("episode_") and f.endswith(".npz")]
        nums = []
        for f in existing:
            try:
                nums.append(int(f[len("episode_"):-len(".npz")]))
            except ValueError:
                pass
        ep_idx = (max(nums) + 1) if nums else 0
        out_path = os.path.join(self.out_dir, f"episode_{ep_idx:04d}.npz")

        states = np.stack(self.frames_state, axis=0)
        actions = np.stack(self.frames_action, axis=0)
        # In CRISP torque/effort mode (no position commands on /isaac_joint_commands),
        # set action[t] = state[t+1] so action smoothly leads observation.state by 1 frame.
        if self.latest_cmd_q is None and len(states) > 1:
            actions[:-1] = states[1:]
            actions[-1] = states[-1]

        np.savez(
            out_path,
            camera1=np.stack(self.frames_cam1, axis=0),
            camera2=np.stack(self.frames_cam2, axis=0),
            state=states,
            action=actions,
            task=np.array(self.frames_task),
            fps=np.array(self.fps, dtype=np.float32),
            joint_names=np.array(FR3_JOINT_NAMES),
        )
        self.get_logger().info(
            f"Saved episode with {len(self.frames_state)} frames (state=(N, 8), action=(N, 8)) -> {out_path}"
        )


def main():
    parser = argparse.ArgumentParser(description="Record FR3 episodes for SmolVLA fine-tuning")
    parser.add_argument("--out-dir", type=str, default="/root/fr3_vla_ws/data")
    parser.add_argument("--fps", type=float, default=30.0)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    recorder = DatasetRecorder(out_dir=args.out_dir, fps=args.fps)

    try:
        rclpy.spin(recorder)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        recorder.save_episode()
        recorder.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
