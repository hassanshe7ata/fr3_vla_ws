#!/usr/bin/env python3
"""Lab recorder: synchronized 30 Hz episodes from the real cameras and the real arm, straight into a LeRobot dataset.

Episodes are driven by commands, so one recorder runs for a whole session (VR tele-op or policy roll-outs):
  /recorder/command  std_msgs/String  "start" | "stop" (save) | "discard" | "toggle" (start, or stop+save)
                     (sent by the supervisor's buttons, the VR left-controller relay, or `ros2 topic pub --once ...`)
  /recorder/status   std_msgs/String  JSON at 2 Hz: {state IDLE|RECORDING|SAVING, frames, seconds, task, episodes, last, dataset, warning}

Per frame (vla_core, identical to the sim dataset): observation.images.overhead (D435) and .wrist (D405), 512x512 letterboxed by
vla_core.preprocess.resize_rgb; observation.state = 8 values (7 joints + fr3_finger_joint1) AT THE PICTURES' STAMP (ObservationLatch);
action[t] = state[t+1]; task = /vla/instruction at the moment the episode STARTED (set it before pressing start: the supervisor does).
Records in every supervisor mode (tele-op included). An episode is written by a background thread (video encoding takes seconds), so
the next one can start at once.

  python3 reality/nodes/dataset_recorder_node.py [--root data/lerobot_dataset_lab] [--repo-id ID] [--fps 30] [--now]
  --now: start recording immediately; Ctrl+C saves (the old one-episode-per-run behaviour, `vla rec`).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "core"))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "core" / "nodes"))
import argparse
import json
import queue
import threading
import time

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String

from local_vla_node import ObservationLatch                       # noqa: E402
from vla_core.dataset import append_episode, open_dataset         # noqa: E402
from vla_core.preprocess import resize_rgb                         # noqa: E402

DEFAULT_ROOT = "/root/fr3_vla_ws/data/lerobot_dataset_lab"
DEFAULT_REPO = "hassan/fr3_peg_in_hole_lab"
DEFAULT_TASK_PLACEHOLDER = "pick up the object"                  # ObservationLatch's value before any /vla/instruction


class DatasetRecorder(ObservationLatch):
    def __init__(self, root=DEFAULT_ROOT, repo_id=DEFAULT_REPO, fps=30.0, min_frames=30):
        super().__init__(max_image_age_sec=0.5, require_active=False, node_name="dataset_recorder")
        self.root, self.repo_id, self.fps, self.min_frames = root, repo_id, fps, min_frames
        self.recording, self.task = False, None
        self.frames = {"overhead": [], "wrist": [], "state": [], "t": []}
        self.t_start, self.episodes, self.last, self.warning = 0.0, 0, "", ""
        self.jobs = queue.Queue()
        self.diag = {"ticks": 0, "not_ready": 0, "same_pictures": 0, "step_ms": 0.0}
        threading.Thread(target=self._writer, daemon=True).start()
        self.status_pub = self.create_publisher(String, "/recorder/status", 10)
        self.create_subscription(String, "/recorder/command", self._on_command, 10)
        # The record timer runs in its own callback group (MultiThreadedExecutor in main): image callbacks of two 1 MB streams must not
        # delay it. Missed ticks are still possible, so every frame keeps its picture stamp and the episode is resampled onto an exact
        # fps grid when saved (dataset time = real time).
        self.create_timer(1.0 / fps, self._record_step, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(0.5, self._publish_status)
        # Dashboard preview (vla_core/preview.py, <= 2 Hz, background JPEG): the recorded frames while recording, else the latest
        # pictures letterboxed at 2 Hz, so the tele-op operator sees the cameras without the dashboard subscribing to them.
        from vla_core.preview import PreviewPublisher
        self.preview = PreviewPublisher(self, source="recorder", max_hz=2.0)
        self.create_timer(0.5, self._idle_preview)
        self.enable_status(preview=None, source="recorder")          # /vla/input_status for the dashboard (tele-op sessions have no policy)
        self.get_logger().info(f"Recorder ready ({fps:.0f} Hz) -> {root}. Commands on /recorder/command: start | stop | discard | toggle")

    # ---------------------------------------------------------------- commands
    def _on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd == "toggle":
            cmd = "stop" if self.recording else "start"
        if cmd == "start":
            self.start()
        elif cmd == "stop":
            self.stop(save=True)
        elif cmd == "discard":
            self.stop(save=False)
        else:
            self.get_logger().warn(f"unknown recorder command '{msg.data}'")

    def start(self):
        if self.recording:
            return
        with self._lock:
            self.task = self.latest_instruction
        self.warning = "task is the placeholder: publish /vla/instruction first" if self.task == DEFAULT_TASK_PLACEHOLDER else ""
        self.frames = {"overhead": [], "wrist": [], "state": [], "t": []}
        self.t_start, self.recording = time.time(), True
        self.diag = {"ticks": 0, "not_ready": 0, "same_pictures": 0, "step_ms": 0.0}
        self.get_logger().info(f"RECORDING started, task '{self.task}'" + (f" (WARNING: {self.warning})" if self.warning else ""))

    def stop(self, save=True):
        if not self.recording:
            return
        self.recording = False
        n = len(self.frames["state"])
        if not save:
            self.last = f"discarded ({n} frames)"
            self.get_logger().info(f"RECORDING discarded ({n} frames)")
        elif n < self.min_frames:
            self.last = f"too short ({n} frames < {self.min_frames}), not saved"
            self.get_logger().warn(self.last)
        else:
            self.jobs.put((self.frames, self.task))
            self.last = f"saving {n} frames"
        self.frames = {"overhead": [], "wrist": [], "state": [], "t": []}

    # ---------------------------------------------------------------- recording
    def _record_step(self):
        if not self.recording:
            return
        t_tick = time.perf_counter()
        self.diag["ticks"] += 1
        ready, why, snap = self.get_ready_snapshot()
        if not ready:
            self.warning = why
            self.diag["not_ready"] += 1
            return
        sec, nsec = snap["obs_stamp"]
        t = sec + nsec * 1e-9
        if self.frames["t"] and t <= self.frames["t"][-1]:
            self.diag["same_pictures"] += 1
            return                                                         # same pictures as the last frame: wait for new ones
        self.frames["t"].append(t)
        self.frames["overhead"].append(resize_rgb(snap["d435_rgb"]))
        self.frames["wrist"].append(resize_rgb(snap["d405_rgb"]))
        self.frames["state"].append(snap["q_state"].astype(np.float32))
        self.preview.offer(self.frames["wrist"][-1], self.frames["overhead"][-1], snap["obs_stamp"])
        self.diag["step_ms"] = round(1000 * (time.perf_counter() - t_tick), 1)
        self.diag["images_received"] = list(self.n_images)

    def _idle_preview(self):
        if self.recording:
            return
        with self._lock:
            w, o, stamp = self.latest_d405, self.latest_d435, self.header_stamp_d405
        if w is not None and o is not None:
            self.preview.offer(w, o, stamp, letterbox=True)       # letterboxed in the preview thread, not here

    def _writer(self):
        while True:
            frames, task = self.jobs.get()
            try:
                T = np.asarray(frames["t"])
                n_out = int(round((T[-1] - T[0]) * self.fps)) + 1           # exact fps grid over the episode's real duration
                grid = T[0] + np.arange(n_out) / self.fps
                idx = np.clip(np.searchsorted(T, grid), 1, len(T) - 1)
                idx = np.where(np.abs(T[idx - 1] - grid) <= np.abs(T[idx] - grid), idx - 1, idx)   # nearest recorded frame per slot
                achieved = (len(T) - 1) / max(T[-1] - T[0], 1e-6)
                frames = {k: [frames[k][i] for i in idx] for k in ("overhead", "wrist", "state")}
                states = np.stack(frames["state"])
                actions = np.concatenate([states[1:], states[-1:]])          # action[t] = state[t+1], as in the sim dataset
                ds = open_dataset(self.root, self.repo_id, fps=self.fps)
                n = append_episode(ds, states, actions, np.stack(frames["overhead"]), np.stack(frames["wrist"]), task)
                ds.finalize()
                self.episodes = ds.meta.total_episodes
                self.last = (f"saved episode {self.episodes - 1}: {n} frames ({n / self.fps:.1f} s), task '{task}'; recorded at "
                             f"{achieved:.1f} fps" + (" (LOW: pictures repeat, check camera rate / CPU)" if achieved < 0.8 * self.fps else ""))
                self.get_logger().info(f"RECORDER_OK {self.last} -> {self.root}")
            except Exception as exc:  # noqa: BLE001
                self.last = f"SAVE FAILED: {type(exc).__name__}: {exc}"
                self.get_logger().error(self.last)

    def _publish_status(self):
        n = len(self.frames["state"])
        state = "RECORDING" if self.recording else ("SAVING" if not self.jobs.empty() or self.last.startswith("saving") else "IDLE")
        self.status_pub.publish(String(data=json.dumps({
            "state": state, "frames": n, "seconds": round(time.time() - self.t_start, 1) if self.recording else 0.0,
            "task": self.task, "episodes": self.episodes, "last": self.last, "dataset": self.root, "warning": self.warning,
            "diag": self.diag, "stamp": time.time()})))

    def shutdown(self, save_open=True):
        """Ctrl+C: save an open episode (if asked) and wait for the writer."""
        if self.recording:
            self.stop(save=save_open)
        t = time.time()
        while (not self.jobs.empty() or self.last.startswith("saving")) and time.time() - t < 300:
            time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description="Lab recorder: command-driven episodes into a LeRobot dataset")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--now", action="store_true", help="start recording at once; Ctrl+C saves")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    rec = DatasetRecorder(root=args.root, repo_id=args.repo_id, fps=args.fps)
    if args.now:
        rec.create_timer(1.0, lambda: rec.start() if not rec.recording and rec.task is None else None)
    try:
        rclpy.spin(rec)        # single-threaded: rclpy's MultiThreadedExecutor cut image delivery to ~10 Hz (8 Dec 2026)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rec.shutdown(save_open=True)
        rec.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
