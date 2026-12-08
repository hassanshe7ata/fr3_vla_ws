#!/usr/bin/env python3
"""
Local VLA Node for FR3 (Stage 2):
  1. ObservationLatch : Non-blocking ROS 2 subscriber & latest-state latch with
                        explicit FR3 joint-name mapping and < 0.2s staleness check.
  2. VlaExecutor      : Runs SmolVLA inference in torch.bfloat16 on the main GPU thread
                        (zero Python GIL contention), publishing (50, 8) joint action chunks
                        to /vla/action_chunk and timing metrics to /vla/metrics.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "core"))   # vla_core, wherever this is run from
import argparse
import os
import threading
import time
import numpy as np
import torch
import torch.nn.functional as F

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String, Float32MultiArray

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


# Shared with every recorder and the dataset writer: core/vla_core (one definition, sim and reality)
from vla_core.qos import image_qos                           # noqa: E402
from vla_core.fastimage import parse_image                   # noqa: E402
from vla_core.preprocess import imgmsg_to_rgb_numpy, resize_rgb   # noqa: E402,F401
from vla_core.schema import IMAGE_SIZE                     # noqa: E402
from vla_core.schema import JOINT_NAMES as FR3_JOINT_NAMES  # noqa: E402,F401


class ObservationLatch(Node):
    """
    Non-blocking ROS 2 Observation Buffer (Latest-State Latch).
    Stores the latest D405 wrist image, D435 overhead image, 8-DoF FR3 joint state,
    language instruction, and supervisor mode under a thread lock.
    """

    def __init__(self, max_image_age_sec: float = 0.2, require_active: bool = True, node_name: str = "observation_latch"):
        super().__init__(node_name)
        self.require_active = require_active        # False for recorders: they record in any mode (tele-op included)
        self.max_image_age_sec = max_image_age_sec
        self._lock = threading.Lock()

        # Latched state
        self.latest_d405: np.ndarray | None = None
        self.latest_d435: np.ndarray | None = None
        self.latest_q: np.ndarray | None = None
        self.latest_instruction: str = "pick up the object"
        # Starts PAUSED: the policy commands nothing until a supervisor (core/nodes/camera_web_dashboard.py, the eval driver, or
        # `ros2 topic pub /supervisor/mode ...`) says VLA_ACTIVE. Before 2026-12-08 it started active.
        self.latest_mode: str = "PAUSED"

        # Reception timestamps (monotonic) and message header stamps (sec, nanosec)
        self.recv_time_d405: float | None = None
        self.recv_time_d435: float | None = None
        self.recv_time_q: float | None = None
        self.header_stamp_d405: tuple[int, int] = (0, 0)
        self.header_stamp_d435: tuple[int, int] = (0, 0)
        # Joint states of the last ~3 s by header stamp: the snapshot pairs the pictures with the joint state AT THE PICTURES' STAMP,
        # as in every training frame (picture and state of the same instant). The twin's live cameras are ~130-350 ms old when they
        # arrive (stamped with the joint state they show); pairing them with the newest joint state told the policy the arm was ahead
        # of what it saw (fixed 2026-12-08).
        from collections import deque
        self._q_hist = deque(maxlen=4000)        # (t wall seconds, q)
        self.q_match_info = ""
        self.n_images = [0, 0]                   # wrist, overhead pictures received (diagnostics)

        # Subscribers from RealSense / Isaac Sim (Cameras, Instruction, Supervisor Mode)
        # Note: RealSense D435 publishes color/image_raw while D405 publishes color/image_rect_raw
        self.create_subscription(Image, "/camera/d405/color/image_raw", self._on_d405, image_qos(), raw=True)   # raw: vla_core.fastimage
        self.create_subscription(Image, "/camera/d405/color/image_rect_raw", self._on_d405, image_qos(), raw=True)   # raw: vla_core.fastimage
        self.create_subscription(Image, "/camera/d435/color/image_raw", self._on_d435, image_qos(), raw=True)   # raw: vla_core.fastimage
        self.create_subscription(Image, "/camera/d435/color/image_rect_raw", self._on_d435, image_qos(), raw=True)   # raw: vla_core.fastimage
        self.create_subscription(
            String,
            "/vla/instruction",
            self._on_instruction,
            10,
        )
        self.create_subscription(
            String,
            "/supervisor/mode",
            self._on_mode,
            10,
        )

        # Subscribers for FR3 Joint States (both /joint_states from ros2_control and /isaac_joint_states directly from Isaac Sim)
        self.create_subscription(
            JointState,
            "/joint_states",
            self._on_joint_states,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            JointState,
            "/isaac_joint_states",
            self._on_joint_states,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            "ObservationLatch ready. Waiting for /camera/d405/color/image_raw, "
            "/camera/d435/color/image_raw, and /joint_states..."
        )

    def _extract_stamp(self, msg) -> tuple[int, int]:
        sec = int(msg.header.stamp.sec)
        nanosec = int(msg.header.stamp.nanosec)
        # Fall back to wall-clock reception time if stamp is zero or simulation time (< Unix epoch ~1e9)
        if sec < 1_000_000_000:
            now_ns = time.time_ns()
            return int(now_ns // 1_000_000_000), int(now_ns % 1_000_000_000)
        return sec, nanosec

    def _stamp_of(self, f):
        sec, nanosec = f.stamp
        if sec < 1_000_000_000:                          # zero or simulation time: wall-clock reception time instead
            now_ns = time.time_ns()
            return int(now_ns // 1_000_000_000), int(now_ns % 1_000_000_000)
        return sec, nanosec

    def _on_d405(self, raw: bytes):
        # Images arrive serialized (raw=True) and are parsed with NumPy (vla_core.fastimage): rclpy's own conversion of a 1 MB Image
        # limited the node to ~9-24 pictures/s (8 Dec 2026). Same pixels as imgmsg_to_rgb_numpy (core/tools/test_fastimage.py).
        f = parse_image(raw)
        rgb, stamp = f.rgb, self._stamp_of(f)
        now = time.monotonic()
        self.n_images[0] += 1
        with self._lock:
            self.latest_d405 = rgb
            self.header_stamp_d405 = stamp
            self.recv_time_d405 = now

    def _on_d435(self, raw: bytes):
        f = parse_image(raw)
        rgb, stamp = f.rgb, self._stamp_of(f)
        now = time.monotonic()
        self.n_images[1] += 1
        with self._lock:
            self.latest_d435 = rgb
            self.header_stamp_d435 = stamp
            self.recv_time_d435 = now

    def _on_joint_states(self, msg: JointState):
        # Explicit joint name mapping (never assume alphabetical order in /joint_states)
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        q = np.zeros(len(FR3_JOINT_NAMES), dtype=np.float32)
        found_arm = 0
        for out_i, jname in enumerate(FR3_JOINT_NAMES):
            if jname in name_to_idx:
                q[out_i] = float(msg.position[name_to_idx[jname]])
                found_arm += 1

        if found_arm < 7:
            return

        now = time.monotonic()
        st = msg.header.stamp
        t = st.sec + st.nanosec * 1e-9 if st.sec >= 1_000_000_000 else time.time()
        with self._lock:
            self.latest_q = q
            self.recv_time_q = now
            self._q_hist.append((t, q))

    def _on_instruction(self, msg: String):
        text = msg.data.strip()
        if text:
            with self._lock:
                self.latest_instruction = text

    def _on_mode(self, msg: String):
        mode = msg.data.strip().upper()
        if mode:
            with self._lock:
                self.latest_mode = mode

    def enable_status(self, preview=None, period=1.0, source="policy"):
        """1 Hz /vla/input_status (JSON: picture and joint ages / rates, mode, how the state was matched) and, while the policy is not
        active, an idle preview (raw frames, letterboxed in the preview thread). The dashboard reads these instead of the cameras."""
        import json
        self._status_pub = self.create_publisher(String, "/vla/input_status", 10)
        self._status_prev = (time.monotonic(), list(self.n_images))

        def tick():
            now = time.monotonic()
            t0, n0 = self._status_prev
            dt = max(now - t0, 1e-3)
            with self._lock:
                d = {"source": source, "mode": self.latest_mode,
                     "wrist_age_s": None if self.recv_time_d405 is None else round(now - self.recv_time_d405, 3),
                     "overhead_age_s": None if self.recv_time_d435 is None else round(now - self.recv_time_d435, 3),
                     "joints_age_s": None if self.recv_time_q is None else round(now - self.recv_time_q, 3),
                     "wrist_hz": round((self.n_images[0] - n0[0]) / dt, 1), "overhead_hz": round((self.n_images[1] - n0[1]) / dt, 1),
                     "joint_history_s": round(self._q_hist[-1][0] - self._q_hist[0][0], 2) if len(self._q_hist) > 1 else 0.0,
                     "joints": None if self.latest_q is None else [round(float(v), 3) for v in self.latest_q[:7]],
                     "gripper_mm": None if self.latest_q is None else round(2000.0 * float(self.latest_q[7]), 1),
                     "stamp": time.time()}
                w, o, st = self.latest_d405, self.latest_d435, self.header_stamp_d405
            self._status_prev = (now, list(self.n_images))
            self._status_pub.publish(String(data=json.dumps(d)))
            if preview is not None and d["mode"] not in ("VLA_ACTIVE", "ACTIVE", "RUN") and w is not None and o is not None:
                preview.offer(w, o, st, letterbox=True)
        self.create_timer(period, tick)

    def _q_at(self, t: float):
        """Joint state at wall time t (linear between the two nearest samples; caller holds the lock). Falls back to the newest state when
        the history does not cover t (pictures without usable stamps, or older than the history)."""
        h = self._q_hist
        if len(h) < 2 or not (h[0][0] <= t <= h[-1][0] + 0.05):
            return self.latest_q.copy(), "latest (no history at the picture stamp)"
        lo, hi = 0, len(h) - 1
        while hi - lo > 1:                       # binary search on the time-ordered deque
            mid = (lo + hi) // 2
            if h[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, q0), (t1, q1) = h[lo], h[hi]
        if t >= t1:
            return q1.copy(), f"at stamp ({1000 * (t - t1):.0f} ms after the last state)"
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return ((1 - a) * q0 + a * q1).astype(np.float32), f"at stamp (lag behind newest {1000 * (h[-1][0] - t):.0f} ms)"

    def get_ready_snapshot(self) -> tuple[bool, str, dict | None]:
        """
        Readiness & Staleness Check:
        Verifies all inputs exist, supervisor mode is active, and camera feeds are < 0.2s old.
        """
        now = time.monotonic()
        with self._lock:
            if self.require_active and self.latest_mode not in ("VLA_ACTIVE", "ACTIVE", "RUN"):
                return False, f"Supervisor mode is '{self.latest_mode}' (waiting for VLA_ACTIVE)", None
            if self.latest_d405 is None:
                return False, "Missing wrist camera (/camera/d405/color/image_raw)", None
            if self.latest_d435 is None:
                return False, "Missing overhead camera (/camera/d435/color/image_raw)", None
            if self.latest_q is None:
                return False, "Missing joint states (/joint_states)", None

            age_d405 = now - self.recv_time_d405
            age_d435 = now - self.recv_time_d435
            if age_d405 > self.max_image_age_sec:
                return False, f"Stale D405 wrist image ({age_d405:.3f}s > {self.max_image_age_sec:.3f}s)", None
            if age_d435 > self.max_image_age_sec:
                return False, f"Stale D435 overhead image ({age_d435:.3f}s > {self.max_image_age_sec:.3f}s)", None

            # Use the older of the two image timestamps as the observation timestamp
            t405 = self.header_stamp_d405[0] + self.header_stamp_d405[1] * 1e-9
            t435 = self.header_stamp_d435[0] + self.header_stamp_d435[1] * 1e-9
            obs_stamp = self.header_stamp_d405 if t405 <= t435 else self.header_stamp_d435

            t_obs = min(t405, t435)
            q_obs, q_info = self._q_at(t_obs)
            # true age of the pictures: their stamp against the wall clock (receipt age alone misses the render time)
            stamp_age = time.time() - t_obs
            obs_age = stamp_age if 0.0 <= stamp_age < 5.0 else max(age_d405, age_d435)

            snapshot = {
                # no copies: every message gets a fresh array (fastimage) that nothing modifies; copying 2 MB under the lock blocked the
                # image callbacks
                "d405_rgb": self.latest_d405,
                "d435_rgb": self.latest_d435,
                "q_state": q_obs,
                "task": self.latest_instruction,
                "obs_stamp": obs_stamp,
                "obs_age_ms": float(obs_age * 1000.0),
                "q_match": q_info,
            }
            return True, "OK", snapshot


class VlaExecutor(Node):
    """
    SmolVLA Inference Loop + ActionChunk & Benchmark Metrics Publisher.
    """

    def __init__(
        self,
        latch: ObservationLatch,
        model_id: str = "lerobot/smolvla_base",
        enable_rtc: bool = False,
        rtc_guidance_weight: float = 10.0,
        rtc_exec_horizon: int = 10,
        f_exec_hz: float = 30.0,
        compile_mode: str = "off",
    ):
        super().__init__("vla_executor")
        self.latch = latch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.chunk_id = 0
        self._last_warn_time = 0.0

        # Optional Paper-1 Native LeRobot Inference-Time RTC (Inpainting) state
        self.enable_rtc = enable_rtc
        self.rtc_exec_horizon = int(rtc_exec_horizon)
        self.f_exec_hz = float(f_exec_hz)
        self._prev_raw_chunk: torch.Tensor | None = None
        self._prev_infer_t: float | None = None
        self._last_inf_ms: float = 200.0

        self.chunk_pub = self.create_publisher(Float32MultiArray, "/vla/action_chunk", 10)
        self.metrics_pub = self.create_publisher(Float32MultiArray, "/vla/metrics", 10)
        # Dashboard preview: the exact 512x512 pictures the model was given, <= 2 Hz, JPEG-encoded in a background thread after the
        # chunk is published (vla_core/preview.py). Never on the control path.
        from vla_core.preview import PreviewPublisher
        self.preview = PreviewPublisher(self, source="policy", max_hz=2.0)
        self._preview_frames = None

        self.get_logger().info(f"Loading SmolVLA policy '{model_id}' on {self.device}...")
        self.policy = SmolVLAPolicy.from_pretrained(model_id).to(self.device)
        self.policy.eval()

        # torch.compile (CUDA graphs): 300 ms -> 53 ms per chunk on an A10G (eager is CPU launch-bound: ~32k tiny kernels per pass).
        # The first start compiles for ~5 min; TORCHINDUCTOR_CACHE_DIR makes later starts fast. Not combined with RTC (autograd guidance).
        if compile_mode != "off" and self.enable_rtc:
            self.get_logger().warn("--compile is ignored with --rtc (RTC needs autograd); running eager.")
        elif compile_mode != "off":
            self.policy.model.sample_actions = torch.compile(self.policy.model.sample_actions, mode=compile_mode)
            self.get_logger().info(f"torch.compile enabled (mode='{compile_mode}'): the first passes compile (minutes on a cold cache).")

        if self.enable_rtc:
            self.policy.config.rtc_config = RTCConfig(
                enabled=True,
                max_guidance_weight=float(rtc_guidance_weight),
                execution_horizon=self.rtc_exec_horizon,
            )
            self.policy.init_rtc_processor()
            self.get_logger().info(
                f"Native LeRobot RTC Inpainting ENABLED (max_guidance_weight={rtc_guidance_weight}, "
                f"execution_horizon={self.rtc_exec_horizon})."
            )

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=model_id,
        )

        self.img_keys = [
            k for k in self.policy.config.input_features if k.startswith("observation.images")
        ]
        self.state_dim = self.policy.config.input_features["observation.state"].shape[0]
        self.target_hw = self.policy.config.input_features[self.img_keys[0]].shape[1:]

        self._warmup()

    def _warmup(self):
        self.get_logger().info("Running 3 CUDA warmup passes (a cold torch.compile cache makes the first one take minutes)...")
        raw_obs = {}
        for k in self.img_keys:
            raw_obs[k] = torch.rand((1, 3, *IMAGE_SIZE), dtype=torch.float32)   # the shape inference will see (CUDA graphs are shape-specific)
        raw_obs["observation.state"] = torch.zeros((1, self.state_dim), dtype=torch.float32)
        raw_obs["task"] = "warmup"
        batch = self.preprocessor(raw_obs)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(3):
                _ = self.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        self.get_logger().info("Warmup complete.")

    def _rgb_to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        """(H, W, 3) uint8 -> (1, 3, 512, 512) float32 in [0, 1] through the SAME letterbox the recorders write into the dataset
        (vla_core.preprocess.resize_rgb). Never resize here on its own: before 2026-12-07 this stretched to the checkpoint's
        480x640 while the dataset held 256x256 squares, so the policy saw different pictures live than in training."""
        rgb = resize_rgb(rgb)
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0

    def inference_step(self) -> bool:
        ready, reason, snap = self.latch.get_ready_snapshot()
        if not ready:
            now = time.monotonic()
            if now - self._last_warn_time >= 2.0:
                self.get_logger().warn(f"VLA waiting: {reason}")
                self._last_warn_time = now
            return False

        t0 = time.perf_counter()

        # 1. Preprocess: images + 8-DoF joint state + language task
        r435, r405 = resize_rgb(snap["d435_rgb"]), resize_rgb(snap["d405_rgb"])   # the 512x512 letterbox the model sees
        t_d435 = self._rgb_to_tensor(r435)  # Overhead camera
        t_d405 = self._rgb_to_tensor(r405)  # Wrist camera
        self._preview_frames = (r405, r435, snap["obs_stamp"])
        raw_obs = {}
        for idx, k in enumerate(self.img_keys):
            if idx == 0:
                raw_obs[k] = t_d435
            elif idx == 1:
                raw_obs[k] = t_d405
            else:
                raw_obs[k] = torch.zeros_like(t_d435)

        q8 = torch.from_numpy(snap["q_state"]).unsqueeze(0)  # (1, 8)
        if self.state_dim < 8:
            raw_obs["observation.state"] = q8[:, : self.state_dim]
        elif self.state_dim > 8:
            pad = torch.zeros((1, self.state_dim - 8), dtype=torch.float32)
            raw_obs["observation.state"] = torch.cat([q8, pad], dim=-1)
        else:
            raw_obs["observation.state"] = q8

        raw_obs["task"] = snap["task"]
        batch = self.preprocessor(raw_obs)
        t_preprocess_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Forward Pass (CUDA Event timed, zero GIL contention on main thread)
        #    Note: RTCProcessor uses internal torch.enable_grad() for autograd VJP guidance,
        #    so we use torch.no_grad() when --rtc is enabled (torch.inference_mode() when off).
        rtc_kwargs = {}
        now_infer_t = time.monotonic()
        if self.enable_rtc and self._prev_raw_chunk is not None and self._prev_infer_t is not None:
            steps_elapsed = max(0, int(round((now_infer_t - self._prev_infer_t) * self.f_exec_hz)))
            if steps_elapsed < self._prev_raw_chunk.shape[1]:
                rtc_kwargs["prev_chunk_left_over"] = self._prev_raw_chunk[:, steps_elapsed:, :].detach()
                # steps the robot executes before this chunk can start = picture age + preprocessing + inference (not inference alone)
                delay_ms = snap["obs_age_ms"] + t_preprocess_ms + self._last_inf_ms
                rtc_kwargs["inference_delay"] = max(1, int(round((delay_ms / 1000.0) * self.f_exec_hz)))
                rtc_kwargs["execution_horizon"] = self.rtc_exec_horizon

        grad_ctx = torch.no_grad() if self.enable_rtc else torch.inference_mode()
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        with grad_ctx, torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            start_evt.record()
            raw_chunk = self.policy.predict_action_chunk(batch, **rtc_kwargs)
            end_evt.record()
        torch.cuda.synchronize()
        t_inference_ms = float(start_evt.elapsed_time(end_evt))
        if self.enable_rtc:
            self._prev_raw_chunk = raw_chunk.detach()
            self._prev_infer_t = now_infer_t
            self._last_inf_ms = t_inference_ms

        # 3. Postprocess & format to (50, 8) FR3 joint chunk
        unnorm_chunk = self.postprocessor(raw_chunk)  # (1, 50, action_dim) on CPU
        chunk_np = unnorm_chunk.squeeze(0).detach().cpu().numpy().astype(np.float32)
        horizon, act_dim = chunk_np.shape
        if act_dim < 8:
            fr3_chunk = np.tile(snap["q_state"], (horizon, 1))
            fr3_chunk[:, :act_dim] = chunk_np
        else:
            fr3_chunk = chunk_np[:, :8]

        t_total_ms = (time.perf_counter() - t0) * 1000.0
        self.chunk_id += 1
        obs_sec, obs_nanosec = snap["obs_stamp"]

        # 4. Publish /vla/action_chunk:
        #    Note: float32 has 24-bit mantissa (~7 digits), so we store (obs_sec % 86400)
        #    and (obs_nanosec / 1e6) in ms to preserve sub-millisecond timestamp precision!
        obs_sec_day = float(obs_sec % 86400)
        obs_nsec_ms = float(obs_nanosec) / 1e6

        chunk_msg = Float32MultiArray()
        header_floats = [
            float(self.chunk_id),
            obs_sec_day,
            obs_nsec_ms,
            float(horizon),
            8.0,
        ]
        chunk_msg.data = header_floats + fr3_chunk.flatten().tolist()
        self.chunk_pub.publish(chunk_msg)

        # 5. Publish /vla/metrics:
        #    [chunk_id, t_preprocess_ms, t_inference_ms, t_total_ms, obs_age_ms]
        metrics_msg = Float32MultiArray()
        metrics_msg.data = [
            float(self.chunk_id),
            float(t_preprocess_ms),
            float(t_inference_ms),
            float(t_total_ms),
            float(snap["obs_age_ms"]),
        ]
        self.metrics_pub.publish(metrics_msg)
        if self._preview_frames is not None:
            self.preview.offer(*self._preview_frames)
        self.get_logger().info(
            f"[Chunk #{self.chunk_id}] shape=(50, 8) | "
            f"T_pre={t_preprocess_ms:.1f}ms | T_inf={t_inference_ms:.1f}ms | "
            f"T_total={t_total_ms:.1f}ms | picture age {snap['obs_age_ms']:.0f}ms | state {snap['q_match']}"
        )
        return True


def main():
    parser = argparse.ArgumentParser(description="FR3 Local SmolVLA Node")
    parser.add_argument("--model-id", type=str, default=os.environ.get("VLA_MODEL"),
                        help="checkpoint dir (pretrained_model_merged) or hub id; default $VLA_MODEL. Required: no silent fallback to an untrained base")
    parser.add_argument("--rate-hz", type=float, default=5.0)
    parser.add_argument("--compile", dest="compile_mode", default=os.environ.get("VLA_COMPILE", "off"),
                        help="torch.compile mode (e.g. reduce-overhead = CUDA graphs, 5.7x faster) or off; default from env VLA_COMPILE")
    parser.add_argument("--max-image-age", type=float, default=0.2)
    parser.add_argument("--num-steps", type=int, default=0, help="flow-matching denoising steps (0 = checkpoint value, 10); 5 halves inference time")
    parser.add_argument("--rtc", action="store_true", help="Enable native LeRobot Inference-Time RTC inpainting")
    parser.add_argument("--rtc-guidance-weight", type=float, default=10.0, help="RTC max_guidance_weight (default: 10.0)")
    parser.add_argument("--rtc-exec-horizon", type=int, default=10, help="RTC execution_horizon steps (default: 10)")
    parser.add_argument("--f-exec-hz", type=float, default=30.0, help="Robot execution frequency in Hz for RTC delay estimate")
    args, ros_args = parser.parse_known_args()
    # The observation latch thread runs Python ~1000x/s (1 kHz joint states). With Python's default 5 ms GIL switch interval, every time
    # the inference thread releases the GIL (any torch call) it may wait up to 5 ms to get it back, and preprocessing (many small steps)
    # took ~190 ms live instead of ~30 ms (8 Dec 2026). A 0.5 ms interval hands the GIL back 10x sooner. VLA_GIL_SWITCH_S overrides.
    _sys.setswitchinterval(float(os.environ.get("VLA_GIL_SWITCH_S", "0.0005")))
    if not args.model_id:
        parser.error("no model: pass --model-id PATH or set VLA_MODEL (e.g. /root/fr3_vla_ws/data/outputs/RUN/checkpoints/last/pretrained_model_merged)")

    rclpy.init(args=ros_args)
    latch_node = ObservationLatch(max_image_age_sec=args.max_image_age)
    executor_node = VlaExecutor(
        latch=latch_node,
        model_id=args.model_id,
        compile_mode=args.compile_mode,
        enable_rtc=args.rtc,
        rtc_guidance_weight=args.rtc_guidance_weight,
        rtc_exec_horizon=args.rtc_exec_horizon,
        f_exec_hz=args.f_exec_hz,
    )
    if args.num_steps > 0:
        executor_node.policy.config.num_steps = args.num_steps
        executor_node.policy.model.config.num_steps = args.num_steps
        executor_node.get_logger().info(f"flow-matching num_steps = {args.num_steps}")

    period = 1.0 / args.rate_hz
    executor_node.get_logger().info(
        f"VlaExecutor loop running at {args.rate_hz:.1f} Hz. Publishing (50, 8) chunks to /vla/action_chunk."
    )

    # The latch is spun in its own thread, continuously, also while the GPU runs: before 2026-12-08 it was drained for a moment between
    # inferences only, so the joint history (1 kHz /joint_states) held just a few samples from just before each drain, the state at the
    # pictures' stamp was usually not in it (silent fallback to the newest state), and pictures were picked up late.
    latch_node.enable_status(preview=executor_node.preview)
    latch_exec = rclpy.executors.SingleThreadedExecutor()
    latch_exec.add_node(latch_node)
    threading.Thread(target=latch_exec.spin, daemon=True, name="observation-latch").start()

    try:
        while rclpy.ok():
            t_loop = time.monotonic()
            # Run 1 uninterrupted GPU inference step
            ran = executor_node.inference_step()
            if not ran:
                time.sleep(0.05)
                continue

            elapsed = time.monotonic() - t_loop
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        executor_node.destroy_node()
        latch_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
