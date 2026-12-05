#!/usr/bin/env python3
"""Lab demonstration recorder (VR teleop or any other teleop), 30 Hz, raw + timestamped.

Runs for a whole session; episodes are controlled on /recorder/control (std_msgs/String):
    start [task text]   begin an episode (task = text, or the current /vla/instruction)
    stop                save, outcome = success
    fail                save, outcome = failure (kept for analysis, skipped by default at conversion)
    discard             drop the episode
CLI: vla rec start "insert the peg" | vla rec stop | vla rec fail | vla rec discard | vla rec status
Status (JSON, 2 Hz): /recorder/status.

Per frame it stores the raw measurements (fr3_vla_core/episode.py describes the format); labels are made by
`vla convert`. Gripper COMMANDS are recorded from every known source, the latest one wins:
  * franka_gripper actions (real robot, ASU-FR3 tools/vr_gripper.py): grasp goal -> closed, move goal -> open
  * /gripper/gripper_position_controller/commands (CRISP adapter, the VLA bridge): > 0.5 -> open
  * /isaac_joint_commands finger targets (Isaac Sim, vla gripper)
"""

import argparse
import json
import os
import subprocess
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_action_status_default, qos_profile_sensor_data  # noqa: E402
from action_msgs.msg import GoalStatus, GoalStatusArray  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from sensor_msgs.msg import CameraInfo, JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray, String  # noqa: E402

from fr3_vla_core.config import (CAMERA_INFO_TOPICS, CAMERA_ROLES, CAMERA_TOPICS, DEFAULT_RECORD_HW, F_EXEC_HZ, FINGER_JOINT_NAMES,  # noqa: E402
                                 GRIPPER_CALIBRATIONS, READY_Q, TOPIC_CRISP_GRIPPER, TOPIC_RECORDER_CONTROL,
                                 TOPIC_RECORDER_STATUS, TOPIC_TARGET_POSE_SAFE)
from fr3_vla_core.episode import write_raw_episode  # noqa: E402
from fr3_vla_core.ros_io import ObservationLatch, wall_now  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def camera_config_hashes() -> dict:
    """sha256 of the RealSense config files: an episode records exactly which camera settings it was made with."""
    import hashlib

    out = {}
    d = os.path.join(REPO, "config", "realsense")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        out[f] = hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()[:16]
    return out


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


class DatasetRecorder(ObservationLatch):
    def __init__(self, out_dir, fps=F_EXEC_HZ, image_hw=DEFAULT_RECORD_HW, max_seconds=180.0, setup="unknown",
                 operator="", gripper_calibration=None, franka_gripper_ns="/franka_gripper", ready_check="refuse",
                 ready_tol=0.05):
        # A frame is dropped only if an input is really dead: a gap breaks the fixed-fps timeline, while a slightly
        # old image is recorded with its age (img_age) and flagged by `vla convert`.
        super().__init__("dataset_recorder", max_image_age=0.5, max_state_age=0.1,
                         gripper_calibration=gripper_calibration)
        self.out_dir = out_dir
        self.fps = fps
        self.image_hw = tuple(image_hw)
        self.max_frames = int(max_seconds * fps)
        self.setup = setup
        self.operator = operator
        # every episode starts at the VLA ready pose (READY_Q): refuse | warn | off
        self.ready_check, self.ready_tol = ready_check, ready_tol
        self.start_dev, self.last_refusal = float("nan"), ""
        os.makedirs(out_dir, exist_ok=True)

        self.rec_lock = threading.Lock()
        self.state = "idle"  # idle | recording
        self.frames: dict[str, list] = {}
        self.task = ""
        self.dropped = 0
        self.last_drop_reason = ""
        self.t_start = 0.0
        self.saved = 0
        self.saving = 0
        self.last_saved = ""
        self.grip_cmd = np.nan  # latest commanded opening (1 open / 0 closed)
        self.grip_cmd_src = ""
        self.target_pose = np.full(7, np.nan, dtype=np.float32)
        self.t_target_pose = 0.0
        self._seen_goals = set()
        self.save_threads: list[threading.Thread] = []
        self.camera_info = {}  # role -> intrinsics as published by the driver (stored per episode: detects camera changes)
        for role, topic in CAMERA_INFO_TOPICS.items():
            self.create_subscription(CameraInfo, topic, lambda m, r=role: self.on_camera_info(r, m), qos_profile_sensor_data)

        grp = MutuallyExclusiveCallbackGroup()
        self.create_subscription(String, TOPIC_RECORDER_CONTROL, self.on_control, 10, callback_group=grp)
        self.status_pub = self.create_publisher(String, TOPIC_RECORDER_STATUS, 10)
        self.create_subscription(Float64MultiArray, TOPIC_CRISP_GRIPPER, self.on_crisp_gripper, 10)
        self.create_subscription(JointState, "/isaac_joint_commands", self.on_isaac_cmd, qos_profile_sensor_data)
        for action, opening in (("grasp", 0.0), ("move", 1.0)):
            self.create_subscription(GoalStatusArray, f"{franka_gripper_ns}/{action}/_action/status",
                                     lambda m, a=action, o=opening: self.on_gripper_action(a, o, m), qos_profile_action_status_default)
        self.create_subscription(PoseStamped, TOPIC_TARGET_POSE_SAFE, self.on_target_pose, qos_profile_sensor_data)
        self.create_timer(1.0 / fps, self.record_step, callback_group=grp)
        self.create_timer(0.5, self.publish_status)
        self.get_logger().info(f"Recorder ready ({fps:.0f} Hz, images {self.image_hw[1]}x{self.image_hw[0]}, max {max_seconds:.0f} s) "
                               f"-> {out_dir}. Control: vla rec start|stop|fail|discard")

    # ------------------------------------------------------------------ gripper command sources
    def _set_cmd(self, opening, src):
        self.grip_cmd, self.grip_cmd_src = float(opening), src

    def on_crisp_gripper(self, msg):
        if msg.data:
            self._set_cmd(1.0 if msg.data[0] > 0.5 else 0.0, "crisp_topic")

    def on_isaac_cmd(self, msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        f = [msg.position[idx[n]] for n in FINGER_JOINT_NAMES if n in idx and idx[n] < len(msg.position)]
        if f:
            o = GRIPPER_CALIBRATIONS["isaac_finray"].normalize(float(np.mean(f)))
            self._set_cmd(1.0 if o > 0.5 else 0.0, "isaac_cmd")

    def on_gripper_action(self, action, opening, msg):
        for st in msg.status_list:
            gid = bytes(st.goal_info.goal_id.uuid)
            if gid not in self._seen_goals and st.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING):
                self._seen_goals.add(gid)
                self._set_cmd(opening, f"franka_{action}")

    def on_camera_info(self, role, m):
        self.camera_info[role] = dict(width=m.width, height=m.height, frame_id=m.header.frame_id, distortion_model=m.distortion_model,
                                      k=[float(x) for x in m.k], d=[float(x) for x in m.d])

    def on_target_pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self.target_pose = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)
        self.t_target_pose = wall_now()

    # ------------------------------------------------------------------ episode control
    def on_control(self, msg):
        cmd, _, arg = msg.data.strip().partition(" ")
        cmd = cmd.lower()
        if cmd == "start":
            self.start(arg.strip())
        elif cmd in ("stop", "fail"):
            self.finish("success" if cmd == "stop" else "failure")
        elif cmd == "discard":
            with self.rec_lock:
                n = len(self.frames.get("t", []))
                self.state, self.frames = "idle", {}
            self.get_logger().warn(f"episode discarded ({n} frames)")
        else:
            self.get_logger().warn(f"unknown recorder command '{msg.data}'")

    def start(self, task):
        with self.rec_lock:
            if self.state == "recording":
                self.get_logger().warn("already recording; stop/fail/discard first")
                return
            task = task or (self.instruction or "")
            if not task:
                self.get_logger().error("no task: use `vla rec start \"<task>\"` or `vla instruct` first")
                return
            q, _, _, _ = self.joints.get()
            dev = float("nan") if q is None else float(np.max(np.abs(q - READY_Q)))
            if self.ready_check != "off" and not dev <= self.ready_tol:  # also catches NaN (no joint state)
                msg = (f"arm not at the ready pose (largest joint deviation {dev:.3f} rad > {self.ready_tol}): "
                       f"run `vla home` first")
                if self.ready_check == "refuse":
                    self.get_logger().error("episode NOT started: " + msg)
                    self.last_refusal = msg
                    return
                self.get_logger().warn(msg)
            self.start_dev, self.last_refusal = dev, ""
            self.task = task
            self.frames = {k: [] for k in ("t", "overhead", "wrist", "q_arm", "gripper_meas", "gripper_cmd", "img_age", "target_pose")}
            self.dropped, self.last_drop_reason = 0, ""
            self.t_start = wall_now()
            self.state = "recording"
        self.get_logger().info(f"RECORDING: '{task}'")

    def record_step(self):
        with self.rec_lock:
            if self.state != "recording":
                return
        ok, reason, obs, info = self.snapshot(require_active=False, image_hw=self.image_hw, require_instruction=False)
        if not ok:
            self.dropped += 1
            self.last_drop_reason = reason
            self.get_logger().warn(f"frame dropped: {reason}", throttle_duration_sec=1.0)
            return
        now = wall_now()
        pose = self.target_pose if now - self.t_target_pose < 0.2 else np.full(7, np.nan, dtype=np.float32)
        with self.rec_lock:
            if self.state != "recording":
                return
            f = self.frames
            f["t"].append(now)
            f["overhead"].append(obs.images["overhead"])
            f["wrist"].append(obs.images["wrist"])
            f["q_arm"].append(obs.state[:7])
            f["gripper_meas"].append(obs.state[7])
            f["gripper_cmd"].append(self.grip_cmd)
            f["img_age"].append([info[f"age_{r}"] for r in CAMERA_ROLES])
            f["target_pose"].append(pose)
            n = len(f["t"])
        if n >= self.max_frames:
            self.get_logger().warn("max episode length reached: saving")
            self.finish("success", note="auto-stopped at max length")

    def finish(self, outcome, note=""):
        with self.rec_lock:
            if self.state != "recording":
                self.get_logger().warn("not recording")
                return
            frames, self.frames, self.state = self.frames, {}, "idle"
            self.saving += 1
        if not frames["t"]:
            self.get_logger().warn("no frames recorded; nothing saved")
            self.saving -= 1
            return
        meta = dict(task=self.task, outcome=outcome, note=note, fps=self.fps, setup=self.setup, operator=self.operator,
                    image_hw=list(self.image_hw), camera_topics=CAMERA_TOPICS, dropped_frames=self.dropped,
                    last_drop_reason=self.last_drop_reason, t_start=self.t_start, git_rev=git_rev(),
                    gripper_cmd_source=self.grip_cmd_src or "none", camera_info=dict(self.camera_info),
                    camera_config_sha256=camera_config_hashes(),
                    start_deviation_from_ready_rad=None if np.isnan(self.start_dev) else round(self.start_dev, 4),
                    ready_q=[float(v) for v in READY_Q])
        th = threading.Thread(target=self._save, args=(frames, meta), daemon=False)
        self.save_threads.append(th)
        th.start()

    def _save(self, frames, meta):
        try:
            arrays = {
                "t": np.asarray(frames["t"], dtype=np.float64),
                "overhead": np.stack(frames["overhead"]).astype(np.uint8),
                "wrist": np.stack(frames["wrist"]).astype(np.uint8),
                "q_arm": np.asarray(frames["q_arm"], dtype=np.float32),
                "gripper_meas": np.asarray(frames["gripper_meas"], dtype=np.float32),
                "gripper_cmd": np.asarray(frames["gripper_cmd"], dtype=np.float32),
                "img_age": np.asarray(frames["img_age"], dtype=np.float32),
                "target_pose": np.asarray(frames["target_pose"], dtype=np.float32),
            }
            path = write_raw_episode(self.out_dir, arrays, meta)
            dur = arrays["t"][-1] - arrays["t"][0]
            self.saved += 1
            self.last_saved = path
            self.get_logger().info(f"SAVED {path}: {len(arrays['t'])} frames, {dur:.1f} s, outcome={meta['outcome']}, "
                                   f"dropped={meta['dropped_frames']}")
        except Exception as e:  # never lose the session because one save failed
            self.get_logger().error(f"saving failed: {e}")
        finally:
            self.saving -= 1

    def publish_status(self):
        with self.rec_lock:
            n = len(self.frames.get("t", []))
            st = dict(state=self.state, task=self.task if self.state == "recording" else "", frames=n,
                      seconds=round(n / self.fps, 1), dropped=self.dropped, last_drop_reason=self.last_drop_reason,
                      saved_this_session=self.saved, saving=self.saving, last_saved=self.last_saved,
                      gripper_cmd_source=self.grip_cmd_src, last_refusal=self.last_refusal)
        m = String()
        m.data = json.dumps(st)
        self.status_pub.publish(m)


def main(argv=None):
    p = argparse.ArgumentParser(description="FR3 lab demonstration recorder")
    p.add_argument("--out-dir", default=os.path.join(REPO, "data", "raw"))
    p.add_argument("--fps", type=float, default=F_EXEC_HZ)
    p.add_argument("--image-size", default=f"{DEFAULT_RECORD_HW[1]}x{DEFAULT_RECORD_HW[0]}", help="WxH stored per camera")
    p.add_argument("--max-seconds", type=float, default=120.0, help="auto-stop; ~18 MB/s of RAM while recording")
    p.add_argument("--setup", default=os.environ.get("FR3_SETUP", "unknown"), help="e.g. real_lab, isaac")
    p.add_argument("--operator", default=os.environ.get("FR3_OPERATOR", ""))
    p.add_argument("--gripper-calibration", default=None, choices=[None, *GRIPPER_CALIBRATIONS])
    p.add_argument("--start", default=None, help="start an episode as soon as joint states arrive, with this task (scripts/tests)")
    p.add_argument("--ready-check", choices=("refuse", "warn", "off"), default="refuse",
                   help="an episode must start at the ready pose READY_Q (vla home): refuse (default), warn, off")
    p.add_argument("--ready-tol", type=float, default=0.05, help="rad, largest joint deviation still counted as 'at ready'")
    args, ros_args = p.parse_known_args(argv)
    w, h = (int(x) for x in args.image_size.lower().split("x"))

    rclpy.init(args=ros_args)
    rec = DatasetRecorder(args.out_dir, args.fps, (h, w), args.max_seconds, args.setup, args.operator, args.gripper_calibration,
                          ready_check=args.ready_check, ready_tol=args.ready_tol)
    if args.start:  # once, after the first arm joint state (the ready check needs it)
        def _auto_start():
            if rec.joints.get()[0] is not None:
                timer.cancel()
                rec.start(args.start)
        timer = rec.create_timer(0.2, _auto_start)
    ex = SingleThreadedExecutor()  # measured: exact 30 Hz cadence; the multi-threaded one jittered up to 0.5 s
    ex.add_node(rec)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rec.state == "recording":
            rec.finish("unknown", note="recorder interrupted (Ctrl+C) while recording")
        for th in rec.save_threads:  # only our own saves; never block on executor threads
            th.join(timeout=120)
        rec.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
