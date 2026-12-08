#!/usr/bin/env python3
"""Stage 1 of the two-stage recording: record ROBOT STATES ONLY from the digital twin (no camera images).

Writes one twin_episode_v1 file per episode (format: the twin's twin/episode_format.md) to data/states/episode_XXXX.npz:
  t, q (N,7), fingers (N,2), seed, part_names, parts (N,P,7), task (the twin's per-episode instruction), layout (JSON: target peg,
  hole_xy, mistake, ...), and from the twin: tripped (bool), result (JSON string
  from /twin/episode_result at the end). Stage 2 (the twin) renders the cameras from it: `./run.sh replay FILE --publish`.
Stops on Ctrl-C or --seconds. Status for the supervisor: /vla/recorder/status (JSON, 1 Hz).
Run:  python3 sim/nodes/state_recorder_node.py [--seconds N] [--task TEXT] [--out-dir DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

sys.path.insert(0, "/root/twin")
from pathlib import Path   # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from vla_core.schema import ARM_JOINT_NAMES, DEFAULT_TASK, FPS   # noqa: E402
from twin_client import TwinClient, TwinError    # noqa: E402

ARM = ARM_JOINT_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (default: until Ctrl-C)")
    ap.add_argument("--task", default=None, help="default: the twin's per-episode instruction (/twin/status layout), else the schema default")
    ap.add_argument("--out-dir", default="/root/fr3_vla_ws/data/states")
    ap.add_argument("--fps", type=float, default=float(FPS))
    ap.add_argument("--no-trim", action="store_true", help="keep the idle head and tail (default: trim to the motion +- 1 s; replay renders ~5 frames/s)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    twin = TwinClient(name="state_recorder")
    node = twin.node
    s = twin.status()
    if s["state"] != "READY":
        print(f"STATE_RECORDER_REFUSED twin is {s['state']} (gate {s['gate']}); reset it first", flush=True)
        return 1
    layout = s.get("layout") or {}
    task = a.task or layout.get("instruction") or DEFAULT_TASK          # e.g. "put the orange peg in its hole"
    best = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    cur = {"q": None, "f": None, "parts": {}}

    def on_arm(m):
        i = {n: k for k, n in enumerate(m.name)}
        if all(n in i for n in ARM):
            cur["q"] = [m.position[i[n]] for n in ARM]

    def on_tf(m):
        for t in m.transforms:
            if t.child_frame_id.startswith("object/"):
                p, q = t.transform.translation, t.transform.rotation
                cur["parts"][t.child_frame_id[7:]] = [p.x, p.y, p.z, q.w, q.x, q.y, q.z]

    node.create_subscription(JointState, "/franka/joint_states", on_arm, best)
    node.create_subscription(JointState, "/franka_gripper/joint_states", lambda m: cur.__setitem__("f", list(m.position[:2])), best)
    node.create_subscription(TFMessage, "/tf", on_tf, 100)
    status = node.create_publisher(String, "/vla/recorder/status", 10)
    end = time.time() + 15
    while (cur["q"] is None or cur["f"] is None or not cur["parts"]) and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if cur["q"] is None or cur["f"] is None or not cur["parts"]:
        print("STATE_RECORDER_REFUSED no joint states / part poses from the twin", flush=True)
        return 1
    names = sorted(cur["parts"])
    t, q, f, parts, tripped = [], [], [], [], False
    start, last_status = time.time(), 0.0
    print(f"STATE_RECORDER recording at {a.fps:.0f} Hz, seed {s['seed']}, task '{task}' (Ctrl-C to stop)", flush=True)
    try:
        while not a.seconds or time.time() - start < a.seconds:
            tick = start + len(t) / a.fps
            while time.time() < tick:
                rclpy.spin_once(node, timeout_sec=0.002)
            t.append(time.time()); q.append(cur["q"]); f.append(cur["f"]); parts.append([cur["parts"][n] for n in names])
            if time.time() - last_status > 1.0:
                last_status = time.time()
                st = twin.latest_status() or {"state": "?"}       # cached: never block the 30 Hz loop
                tripped = tripped or st["state"] == "TRIPPED"
                status.publish(String(data=json.dumps({"state": "RECORDING_STATES", "rows": len(t), "twin": st["state"], "stamp": time.time()})))
    except KeyboardInterrupt:
        pass
    try:
        result = twin.episode_result()
    except TwinError as exc:
        result = {"error": str(exc)}
    t, q, f, parts = np.array(t), np.array(q), np.array(f), np.array(parts)
    if not a.no_trim:
        moving = np.where(np.abs(np.diff(q, axis=0)).sum(1) > 1e-4)[0]
        if len(moving):
            lo, hi = max(moving[0] - int(a.fps), 0), min(moving[-1] + int(a.fps), len(t))
            t, q, f, parts = t[lo:hi], q[lo:hi], f[lo:hi], parts[lo:hi]
            print(f"STATE_RECORDER trimmed idle time: rows {lo}..{hi}", flush=True)
    nums = [int(x[8:-4]) for x in os.listdir(a.out_dir) if x.startswith("episode_") and x.endswith(".npz")]
    path = os.path.join(a.out_dir, f"episode_{(max(nums) + 1) if nums else 0:04d}.npz")
    np.savez(path, t=t, q=q, fingers=f, seed=np.array(s["seed"]), part_names=np.array(names),
             parts=parts, task=np.array(task), tripped=np.array(tripped), result=np.array(json.dumps(result)),
             layout=np.array(json.dumps(layout)))
    print(f"STATE_RECORDER_OK {len(t)} rows -> {path} tripped={tripped} result={json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
