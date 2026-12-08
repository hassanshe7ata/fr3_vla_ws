#!/usr/bin/env python3
"""Closed-loop evaluation driver (runs in the fr3_vla container, next to local_vla_node and vla_bridge_node, with the twin and the
live cameras up). For each seed: twin reset -> publish the instruction -> run N seconds while recording both camera views into an mp4 and tracking
what the policy achieved -> the twin's verdict. Writes OUT/seed_NN/{attempt.mp4, contact_sheet.jpg, result.json} and OUT/results.json.

    python3 sim/tools/eval_driver.py --seeds "19 20 21 22" --out /root/fr3_vla_ws/data/demos/NAME [--seconds 60] [--bridge-log FILE]
Attempt classes (best that happened): SUCCESS (peg in the hole), NEAR_HOLE (peg carried within 3 cm of the hole axis), LIFTED (peg raised > 2 cm),
GRASPED_OR_MOVED (peg displaced > 1 cm), REACHED (hand got within 5 cm of the peg), NO_CONTACT (none of these).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, String
from tf2_msgs.msg import TFMessage

sys.path.insert(0, "/root/twin")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from twin_client import TwinClient, TwinError                  # noqa: E402
from step_tracker import StepTracker                          # noqa: E402
from vla_core.preprocess import imgmsg_to_rgb_numpy            # noqa: E402
from vla_core.qos import image_qos                             # noqa: E402
from vla_core.schema import DEFAULT_TASK, TOPIC_OVERHEAD, TOPIC_WRIST   # noqa: E402

ARM = [f"fr3_joint{i}" for i in range(1, 8)]


class Writer:
    """Real-time mp4: each picture is held until the next one arrives, so 1 s of video = 1 s of the attempt (the live cameras
    deliver ~6-7 irregular pictures/s; writing them back to back at a fixed rate made the video run fast and stutter)."""
    def __init__(self, path, size, fps=15):
        import av

        self.c = av.open(str(path), "w")
        self.s = self.c.add_stream("libx264", rate=fps)
        self.s.width, self.s.height, self.s.pix_fmt = size[0], size[1], "yuv420p"
        self.s.options = {"crf": "24", "preset": "fast"}
        self.fps, self.n, self.last = fps, 0, None

    def _put(self, rgb):
        import av

        for p in self.s.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.c.mux(p)
        self.n += 1

    def add(self, rgb, t):
        """rgb shown from time t (s since the attempt started)."""
        while self.last is not None and self.n < int(t * self.fps):
            self._put(self.last)
        self.last = rgb
        if self.n <= int(t * self.fps):
            self._put(rgb)

    def close(self):
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()


def compose(wrist, overhead, text):
    h = 360
    w1, w2 = int(wrist.shape[1] * h / wrist.shape[0]), int(overhead.shape[1] * h / overhead.shape[0])
    img = np.hstack([cv2.resize(wrist, (w1, h)), cv2.resize(overhead, (w2, h))])
    img = np.vstack([np.zeros((24, img.shape[1], 3), np.uint8), img])
    cv2.putText(img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--task", default=None, help="instruction for every seed (default: the twin's per-episode instruction, e.g. 'put the orange peg in its hole')")
    ap.add_argument("--steps", action="store_true", help="tell the policy the current sub-task (live StepTracker, oracle in sim): \"<task>. Step: <sub-task>\"")
    ap.add_argument("--bridge-log", default=None, help="the bridge's log file, to count chunks the safety gate refused")
    ap.add_argument("--node-wait", type=float, default=900.0, help="seconds to wait for the policy node (cold torch.compile takes ~5 min)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    twin = TwinClient(name="eval_driver")
    node = twin.node
    st = {"wrist": None, "over": None, "over_n": 0, "metrics": 0, "q": None, "qt": None, "peg": None, "hand": None, "chunks": 0, "target": None}

    def on_wrist(m):
        st["wrist"] = imgmsg_to_rgb_numpy(m)

    def on_over(m):
        st["over"], st["over_n"] = imgmsg_to_rgb_numpy(m), st["over_n"] + 1

    def on_joint(m):
        i = {n: k for k, n in enumerate(m.name)}
        if all(n in i for n in ARM):
            q, t = np.array([m.position[i[n]] for n in ARM]), time.time()
            if st["q"] is not None and t > st["qt"]:
                st["vmax"] = max(st.get("vmax", 0.0), float(np.abs(q - st["q"]).max() / (t - st["qt"])) if t - st["qt"] > 0.002 else 0.0)
            st["q"], st["qt"] = q, t

    def on_tf(m):
        for t in m.transforms:
            p = t.transform.translation
            if st["target"] and t.child_frame_id == f"object/{st['target']}":       # the episode's target peg
                st["peg"] = np.array([p.x, p.y, p.z])
            # (robot link transforms in /tf are parent-relative: the hand comes from /current_pose below)

    best = __import__("rclpy.qos", fromlist=["x"])
    be = best.QoSProfile(depth=5, reliability=best.ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Image, TOPIC_WRIST, on_wrist, image_qos())
    node.create_subscription(Image, TOPIC_OVERHEAD, on_over, image_qos())
    node.create_subscription(JointState, "/franka/joint_states", on_joint, be)
    node.create_subscription(JointState, "/franka_gripper/joint_states", lambda m: st.__setitem__("w", float(sum(m.position[:2]))), be)
    node.create_subscription(PoseStamped, "/current_pose", lambda m: st.__setitem__("hand", np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])), be)
    node.create_subscription(TFMessage, "/tf", on_tf, 100)
    node.create_subscription(Float32MultiArray, "/vla/metrics", lambda m: st.__setitem__("metrics", st["metrics"] + 1), 10)
    node.create_subscription(String, "/vla/input_status", lambda m: st.__setitem__("node_ready", '"source": "policy"' in m.data), 10)
    node.create_subscription(Float32MultiArray, "/vla/action_chunk", lambda m: st.__setitem__("chunks", st["chunks"] + 1), 10)
    instr = node.create_publisher(String, "/vla/instruction", 10)
    mode_pub = node.create_publisher(String, "/supervisor/mode", 10)           # the policy node only infers while this is VLA_ACTIVE
    node.create_subscription(String, "/safety_gate/status", lambda m: on_gate(m), 10)

    def on_gate(m):
        try:
            g = json.loads(m.data)
        except ValueError:
            return
        if g.get("state") == "TRIPPED" and g.get("reason"):
            st["trip_reason"] = str(g["reason"])[:160]

    def set_mode(mode):
        for _ in range(6):
            mode_pub.publish(String(data=mode))
            rclpy.spin_once(node, timeout_sec=0.05)

    def spin(sec):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.01)

    print(f"EVAL waiting for the policy node (up to {a.node_wait:.0f} s)", flush=True)
    end = time.time() + a.node_wait
    # the node starts PAUSED (it infers only in VLA_ACTIVE, which this driver sets per seed): wait for its /vla/input_status, which it
    # publishes once the model is loaded and warmed up (source "policy"); a chunk is not a usable signal before activation
    while not st.get("node_ready") and st["metrics"] < 1 and time.time() < end:
        instr.publish(String(data=a.task or DEFAULT_TASK))
        spin(1.0)
    if not st.get("node_ready") and st["metrics"] < 1:
        print("EVAL_FAILED the policy node never reported ready (/vla/input_status)", flush=True)
        return 1
    set_mode("PAUSED")                                           # no commands while the twin resets: a command into a tripped / starting arm trips it again
    results = []
    for seed in [int(x) for x in a.seeds.split()]:
        d = out / f"seed_{seed:02d}"
        d.mkdir(exist_ok=True)
        print(f"EVAL seed {seed}: reset", flush=True)
        try:
            twin.reset(seed)
        except TwinError as exc:
            print(f"EVAL seed {seed}: reset FAILED {exc}", flush=True)
            continue
        spin(4.0)
        lay = None
        for _ in range(60):                                      # the status for THIS seed: target peg, its hole, the instruction
            s0 = twin.latest_status() or {}
            if s0.get("seed") == seed and s0.get("layout"):
                lay = s0["layout"]
                break
            spin(0.2)
        if lay is None:
            print(f"EVAL seed {seed}: no layout in /twin/status, skipping", flush=True)
            continue
        st["target"] = lay["target"]
        task = a.task or lay["instruction"]
        for k in ("peg", "hand"):
            st[k] = None
        spin(1.0)
        peg0 = None if st["peg"] is None else st["peg"].copy()
        tracker = None
        if a.steps:
            if peg0 is None:
                print(f"EVAL seed {seed}: no pose of {st['target']} for the step tracker, skipping", flush=True)
                continue
            tracker = StepTracker(lay["hole_xy"], peg0)
        step_name, step_time = "approach", {}
        log_off = os.path.getsize(a.bridge_log) if a.bridge_log and os.path.exists(a.bridge_log) else 0
        chunks0, st["vmax"] = st["chunks"], 0.0
        st["trip_reason"] = None
        set_mode("VLA_ACTIVE")
        wr = Writer(d / "attempt.mp4", (1116 // 2 * 2, 384))
        t0, last_n, frames, tick, last_pub, t_prev = time.time(), -1, [], 0.0, 0.0, None
        track = {"peg_dz": 0.0, "peg_move": 0.0, "min_radial_mm": 1e9, "min_hand_peg_m": 1e9, "tripped": 0, "max_depth_mm": -1e9}
        hand_path = []                                           # (t, xyz) of the measured hand: how smoothly the wrist camera moved
        res, consecutive_trip, ended_by_trip = {}, 0, False
        while time.time() - t0 < a.seconds:
            if consecutive_trip >= 3:                            # the gate froze the arm and stays tripped: the attempt is over
                ended_by_trip = True
                break
            rclpy.spin_once(node, timeout_sec=0.02)
            if tracker is not None and st.get("w") is not None and st["peg"] is not None:
                step_name = tracker.update(st["w"], st["peg"])
                now = time.time()
                step_time[step_name] = step_time.get(step_name, 0.0) + (now - t_prev if t_prev else 0.0)
                t_prev = now
                if time.time() - last_pub > 0.2:
                    last_pub = time.time()
                    instr.publish(String(data=tracker.instruction(task, step_name)))
            elif tracker is None and time.time() - last_pub > 0.5:
                last_pub = time.time()
                instr.publish(String(data=task))
            if st["peg"] is not None and peg0 is not None:
                track["peg_dz"] = max(track["peg_dz"], float(st["peg"][2] - peg0[2]))
                track["peg_move"] = max(track["peg_move"], float(np.linalg.norm(st["peg"][:2] - peg0[:2])))
            if st["hand"] is not None and (not hand_path or time.time() - hand_path[-1][0] >= 1 / 30):
                hand_path.append((time.time(), st["hand"].copy()))
            if st["hand"] is not None and st["peg"] is not None:
                track["min_hand_peg_m"] = min(track["min_hand_peg_m"], float(np.linalg.norm(st["hand"] - st["peg"])))
            if time.time() - tick > 1.0:
                tick = time.time()
                s = twin.latest_status() or {}
                if s.get("state") == "TRIPPED":
                    track["tripped"] += 1
                    consecutive_trip += 1
                else:
                    consecutive_trip = 0
                try:
                    res = twin.episode_result()
                    track["min_radial_mm"] = min(track["min_radial_mm"], res["radial_mm"])
                    track["max_depth_mm"] = max(track["max_depth_mm"], res["depth_mm"] if res["radial_mm"] < 20 else -1e9)
                except TwinError:
                    pass
            if st["over_n"] != last_n and st["over"] is not None and st["wrist"] is not None:
                last_n = st["over_n"]
                s = twin.latest_status() or {}
                txt = f"seed {seed}  t={time.time() - t0:4.1f}s  gate={s.get('gate', '?')}  gripper={s.get('gripper_mm', '?')}mm  chunks={st['chunks'] - chunks0}" + (f"  step: {step_name}" if tracker is not None else "")
                img = compose(st["wrist"], st["over"], txt)
                wr.add(img, time.time() - t0)
                frames.append(img)
        wr.close()
        set_mode("PAUSED")
        try:
            final = twin.episode_result()
        except TwinError:
            final = res
        refused = 0
        if a.bridge_log and os.path.exists(a.bridge_log):
            with open(a.bridge_log, errors="ignore") as f:
                f.seek(log_off)
                refused = sum((("safety_gate trajectory error" in l) and ("preempted" not in l)) or ("rejected trajectory" in l) for l in f)
        cls = ("SUCCESS" if final.get("success") else "NEAR_HOLE" if track["min_radial_mm"] < 30 and track["peg_dz"] > 0.02
               else "LIFTED" if track["peg_dz"] > 0.02 else "GRASPED_OR_MOVED" if track["peg_move"] > 0.01
               else "REACHED" if track["min_hand_peg_m"] < 0.05 else "NO_CONTACT")
        n = len(frames)
        if n:
            idx = np.linspace(0, n - 1, 6).astype(int)
            rows = [cv2.resize(frames[i], (558, 192)) for i in idx]
            cv2.imwrite(str(d / "contact_sheet.jpg"), cv2.cvtColor(np.vstack([np.hstack(rows[:3]), np.hstack(rows[3:])]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        jitter = {}
        if len(hand_path) > 30:                                  # hand acceleration on a uniform 30 Hz grid: jerks show up as spikes
            ht = np.array([h[0] for h in hand_path])
            hx = np.array([h[1] for h in hand_path])
            g = np.arange(ht[0], ht[-1], 1 / 30)
            hg = np.stack([np.interp(g, ht, hx[:, i]) for i in range(3)], axis=1)
            acc = np.linalg.norm(np.diff(hg, 2, axis=0), axis=1) * 900.0
            jitter = {"hand_accel_rms_m_s2": round(float(np.sqrt((acc ** 2).mean())), 3), "hand_accel_p99_m_s2": round(float(np.percentile(acc, 99)), 3)}
        r = {"seed": seed, "target": st["target"], **jitter, "instruction": task, "class": cls, "success": bool(final.get("success")), "final": final, "seconds": a.seconds, "frames": n,
             "chunks": st["chunks"] - chunks0, "chunks_refused_by_gate": refused, "max_joint_speed_rad_s": round(st.get("vmax", 0.0), 2),
             "peg_max_rise_mm": round(1000 * track["peg_dz"], 1), "peg_max_xy_move_mm": round(1000 * track["peg_move"], 1),
             "closest_hand_to_peg_mm": None if track["min_hand_peg_m"] > 1e8 else round(1000 * track["min_hand_peg_m"], 1),
             "min_peg_to_hole_radial_mm": None if track["min_radial_mm"] > 1e8 else track["min_radial_mm"], "gate_trip_seconds": track["tripped"], "ended_by_gate_trip": ended_by_trip, "trip_reason": st.get("trip_reason"), "instruction_mode": "steps" if a.steps else "plain",
             "seconds_in_step": {k: round(v, 1) for k, v in step_time.items()}}
        (d / "result.json").write_text(json.dumps(r, indent=1))
        results.append(r)
        print(f"EVAL seed {seed}: {cls} | chunks {r['chunks']} (refused by gate {refused}) | peg rose {r['peg_max_rise_mm']} mm, moved {r['peg_max_xy_move_mm']} mm | "
              f"closest to hole axis {r['min_peg_to_hole_radial_mm']} mm | trips {track['tripped']}" + (f" ({r['trip_reason']})" if r["trip_reason"] else "") + (f" | steps {r['seconds_in_step']}" if tracker is not None else ""), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print("EVAL_DONE", json.dumps({r["seed"]: r["class"] for r in results}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
