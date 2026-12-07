#!/usr/bin/env python3
"""
vla test-inputs -- Fixed-Seed 3-Input Sensitivity Verification for SmolVLA.

Captures one frozen snapshot (D455 overhead + D405 wrist + joint state) from live ROS 2
topics (or from saved PNGs with --offline), fixes the PyTorch/CUDA RNG seed so flow-matching
noise is identical across runs, and runs 5 controlled forward passes:
  0. Baseline              : (D455_live, D405_live, instr_A)
  1. Repeatability Check   : (D455_live, D405_live, instr_A)  -> must be ~0.000 deg
  2. Vary Camera 1 (D455)  : (zeros,     D405_live, instr_A)  -> must be > 0
  3. Vary Camera 2 (D405)  : (D455_live, zeros,     instr_A)  -> must be > 0
  4. Vary Instruction      : (D455_live, D405_live, instr_B)  -> must be > 0
"""

import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


FR3_JOINT_NAMES = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
    "fr3_finger_joint1",
]


def capture_live_snapshot(timeout: float = 5.0):
    import rclpy
    from rclpy.node import Node
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "core"))
    from vla_core.qos import image_qos
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState

    def imgmsg_to_rgb(msg: Image) -> np.ndarray:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding in ("bgr8", "8UC3"):
            arr = arr[:, :, ::-1]
        elif msg.encoding == "rgba8":
            arr = arr[:, :, :3]
        elif msg.encoding == "bgra8":
            arr = arr[:, :, :3][:, :, ::-1]
        return arr.copy()

    rclpy.init()
    node = Node("vla_test_inputs_capture")
    state = {"d435": None, "d405": None, "q": None}

    def on_d435(msg):
        state["d435"] = imgmsg_to_rgb(msg)

    def on_d405(msg):
        state["d405"] = imgmsg_to_rgb(msg)

    def on_js(msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        q = np.zeros(8, dtype=np.float32)
        found = 0
        for i, jn in enumerate(FR3_JOINT_NAMES):
            if jn in idx:
                q[i] = float(msg.position[idx[jn]])
                found += 1
        if found >= 7:
            state["q"] = q

    for t in ("/camera/d435/color/image_raw", "/camera/d435/color/image_rect_raw"):
        node.create_subscription(Image, t, on_d435, image_qos())
    for t in ("/camera/d405/color/image_raw", "/camera/d405/color/image_rect_raw"):
        node.create_subscription(Image, t, on_d405, image_qos())
    node.create_subscription(JointState, "/joint_states", on_js, qos_profile_sensor_data)
    node.create_subscription(JointState, "/isaac_joint_states", on_js, qos_profile_sensor_data)

    try:
        t0 = time.monotonic()
        while rclpy.ok() and (time.monotonic() - t0) < timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            if state["d435"] is not None and state["d405"] is not None and state["q"] is not None:
                break
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return state["d435"], state["d405"], state["q"]


def load_offline_snapshot(snap_dir: str):
    import cv2

    p435 = os.path.join(snap_dir, "d435_latest.png")
    p405 = os.path.join(snap_dir, "d405_latest.png")
    img435 = cv2.cvtColor(cv2.imread(p435), cv2.COLOR_BGR2RGB)
    img405 = cv2.cvtColor(cv2.imread(p405), cv2.COLOR_BGR2RGB)
    q = np.radians([0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0, 0.0]).astype(np.float32)
    return img435, img405, q


def rgb_to_tensor(rgb: np.ndarray, target_hw=None) -> torch.Tensor:
    """Same letterbox as the recorders and local_vla_node (vla_core.preprocess.resize_rgb); target_hw is ignored (kept for callers)."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "core"))
    from vla_core.preprocess import resize_rgb
    return torch.from_numpy(resize_rgb(rgb)).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0


def run_pass(policy, preprocessor, postprocessor, img_keys, state_dim, target_hw, d435, d405, q, task: str, seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    t_d435 = rgb_to_tensor(d435, target_hw)
    t_d405 = rgb_to_tensor(d405, target_hw)

    raw_obs = {}
    for idx, k in enumerate(img_keys):
        if idx == 0:
            raw_obs[k] = t_d435
        elif idx == 1:
            raw_obs[k] = t_d405
        else:
            raw_obs[k] = torch.zeros_like(t_d435)

    q8 = torch.from_numpy(q).unsqueeze(0)
    if state_dim < 8:
        raw_obs["observation.state"] = q8[:, :state_dim]
    elif state_dim > 8:
        raw_obs["observation.state"] = torch.cat([q8, torch.zeros((1, state_dim - 8), dtype=torch.float32)], dim=-1)
    else:
        raw_obs["observation.state"] = q8

    raw_obs["task"] = task
    batch = preprocessor(raw_obs)

    with torch.inference_mode(), torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16):
        raw_chunk = policy.predict_action_chunk(batch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    unnorm = postprocessor(raw_chunk).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return unnorm


def main():
    parser = argparse.ArgumentParser(description="Fixed-seed 3-input sensitivity test for SmolVLA")
    parser.add_argument("--model-id", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instr-a", type=str, default="pick up the orange peg and insert it into the blue hole")
    parser.add_argument("--instr-b", type=str, default="move the arm up and stay still")
    parser.add_argument("--offline", action="store_true", help="Use saved PNG snapshots instead of live ROS 2 topics")
    parser.add_argument("--snap-dir", type=str, default="/root/fr3_vla_ws/data/input_snapshots")
    args, _ = parser.parse_known_args()

    print("=" * 84)
    print("  VLA 3-INPUT SENSITIVITY TEST (Fixed RNG Seed)")
    print("=" * 84)

    if args.offline:
        print(f"[1/3] Loading offline snapshots from {args.snap_dir} ...")
        d435, d405, q = load_offline_snapshot(args.snap_dir)
    else:
        print("[1/3] Capturing 1 frozen live snapshot from ROS 2 (D455, D405, /joint_states) ...")
        d435, d405, q = capture_live_snapshot(timeout=5.0)
        if d435 is None or d405 is None or q is None:
            print("  Live topics unavailable; falling back to saved PNGs in", args.snap_dir)
            d435, d405, q = load_offline_snapshot(args.snap_dir)

    print(f"  D455 shape={d435.shape} mean={d435.mean():.1f} | D405 shape={d405.shape} mean={d405.mean():.1f}")
    print(f"  Joints [deg]: {np.round(np.degrees(q[:7]), 1)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2/3] Loading '{args.model_id}' on {device} (seed={args.seed}) ...")
    policy = SmolVLAPolicy.from_pretrained(args.model_id).to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_id)
    img_keys = [k for k in policy.config.input_features if k.startswith("observation.images")]
    state_dim = policy.config.input_features["observation.state"].shape[0]
    target_hw = policy.config.input_features[img_keys[0]].shape[1:]

    print("[3/3] Running 5 controlled forward passes with identical RNG seed ...")
    blank_435 = np.zeros_like(d435)
    blank_405 = np.zeros_like(d405)

    c_base = run_pass(policy, preprocessor, postprocessor, img_keys, state_dim, target_hw, d435, d405, q, args.instr_a, args.seed)
    c_same = run_pass(policy, preprocessor, postprocessor, img_keys, state_dim, target_hw, d435, d405, q, args.instr_a, args.seed)
    c_cam1 = run_pass(policy, preprocessor, postprocessor, img_keys, state_dim, target_hw, blank_435, d405, q, args.instr_a, args.seed)
    c_cam2 = run_pass(policy, preprocessor, postprocessor, img_keys, state_dim, target_hw, d435, blank_405, q, args.instr_a, args.seed)
    c_inst = run_pass(policy, preprocessor, postprocessor, img_keys, state_dim, target_hw, d435, d405, q, args.instr_b, args.seed)

    tests = [
        ("Repeatability (same inputs)", c_same, "zero"),
        ("Vary Camera 1 (D455 Overhead)", c_cam1, "nonzero"),
        ("Vary Camera 2 (D405 Wrist)", c_cam2, "nonzero"),
        ("Vary Instruction (/vla/instruction)", c_inst, "nonzero"),
    ]

    print("\n" + "=" * 84)
    print(f'  Instruction A (Baseline): "{args.instr_a}"')
    print(f'  Instruction B (Varied)  : "{args.instr_b}"')
    print(f"  Action Chunk Shape      : {c_base.shape}  (model act_dim={c_base.shape[1]})")
    print("-" * 84)
    print(f"  {'Test Case':<36s} {'Mean |Δ| [deg]':>15s} {'Max |Δ| [deg]':>15s} {'Status':>10s}")
    print("-" * 84)

    all_pass = True
    for name, chunk, expect in tests:
        diff_deg = np.degrees(np.abs(chunk - c_base))
        mean_d = float(diff_deg.mean())
        max_d = float(diff_deg.max())
        if expect == "zero":
            ok = max_d < 1e-3
        else:
            ok = max_d > 0.05
        all_pass = all_pass and ok
        print(f"  {name:<36s} {mean_d:15.4f} {max_d:15.4f} {'PASS' if ok else 'FAIL':>10s}")

    print("=" * 84)
    print(f"  OVERALL VERDICT: {'PASS — Output depends on D455, D405, and Instruction!' if all_pass else 'CHECK RESULTS ABOVE'}")
    print("=" * 84)


if __name__ == "__main__":
    main()
