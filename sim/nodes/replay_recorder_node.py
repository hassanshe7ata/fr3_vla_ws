#!/usr/bin/env python3
"""Stage 3 of the two-stage recording: record the twin's replay in lockstep, straight into a LeRobot dataset.

The twin (./run.sh replay EPISODE.npz --publish, Isaac Sim) publishes, per recorded row, the two camera images, the 8-DoF joint
state and /replay/status ROW; this node stores exactly one frame per row (matched by stamp), acknowledges it on /replay/ack
and, at DONE, appends the whole episode to the LeRobotDataset (created or resumed) and exits. Nothing but the dataset is
written: no .npz, no pictures.

  camera1 / observation.images.overhead = /camera/d435/color/image_raw (512x512 letterboxed, vla_core.preprocess.resize_rgb)
  camera2 / observation.images.wrist    = /camera/d405/color/image_raw
  observation.state = 8 values (7 joints + fr3_finger_joint1);  action[t] = state[t+1] (last: itself)
  task              = the episode's `task` string (from the states file), else --task
Status for the supervisor: /vla/recorder/status (std_msgs/String JSON, 1 Hz).
Run:  python3 sim/nodes/replay_recorder_node.py [--root DIR] [--repo-id ID]     (start it BEFORE the replay)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String, UInt32

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_verify import verify_episode                      # noqa: E402
from vla_core.dataset import append_episode, open_dataset      # noqa: E402
from vla_core.preprocess import imgmsg_to_rgb_numpy, resize_rgb as resize_rgb_256   # noqa: E402
from vla_core.schema import DEFAULT_TASK, FPS, JOINT_NAMES, REPO_ID, TOPIC_OVERHEAD, TOPIC_WRIST   # noqa: E402


def key(stamp):
    return (int(stamp.sec), int(stamp.nanosec))


def row_key(t):                                           # the same split the publisher uses
    sec = int(t)
    return (sec, int((t - sec) * 1e9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/fr3_vla_ws/data/lerobot_dataset")
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--timeout", type=float, default=3600.0, help="give up if no replay arrives/finishes within this")
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("replay_recorder")
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    img = {"d405": {}, "d435": {}}
    joints = {}
    ep = {"rows": [], "info": None, "done": False, "pending": [], "t": []}

    def on_img(name):
        def cb(m):
            img[name][key(m.header.stamp)] = resize_rgb_256(imgmsg_to_rgb_numpy(m))
        return cb

    def on_joint(m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in JOINT_NAMES):
            joints[key(m.header.stamp)] = np.array([m.position[idx[n]] for n in JOINT_NAMES], np.float32)

    def on_status(m):
        d = json.loads(m.data)
        if d["state"] == "START":
            for c in (img["d405"], img["d435"], joints):
                c.clear()
            ep.update(rows=[], info=d, done=False, pending=[], t=[])
            node.get_logger().info(f"START episode {d['episode']}: {d['rows']} rows, seed {d['seed']}")
        elif d["state"] == "ROW":
            ep["pending"].append(d)
        elif d["state"] == "DONE":
            ep["done"] = True

    node.create_subscription(Image, TOPIC_WRIST, on_img("d405"), qos)
    node.create_subscription(Image, TOPIC_OVERHEAD, on_img("d435"), qos)
    node.create_subscription(JointState, "/replay/joint_states", on_joint, qos)
    node.create_subscription(String, "/replay/status", on_status, qos)
    ack = node.create_publisher(UInt32, "/replay/ack", qos)
    status = node.create_publisher(String, "/vla/recorder/status", 10)
    state = {"s": "WAITING"}
    last_status = 0.0
    start = time.time()
    print("RECORDER waiting for a replay (/replay/status START)", flush=True)

    while True:
        rclpy.spin_once(node, timeout_sec=0.01)
        if time.time() - last_status > 1.0:
            last_status = time.time()
            status.publish(String(data=json.dumps({"state": state["s"], "rows": len(ep["rows"]), "stamp": time.time()})))
        if time.time() - start > a.timeout:
            print("RECORDER_FAILED timeout", flush=True)
            return 1
        while ep["pending"]:
            d = ep["pending"][0]
            k = row_key(d["t"])
            if k in img["d405"] and k in img["d435"] and k in joints:
                ep["pending"].pop(0)
                ep["rows"].append((joints.pop(k), img["d435"].pop(k), img["d405"].pop(k)))
                ep["t"].append(d["t"])
                state["s"] = "RECORDING"
                ack.publish(UInt32(data=d["row"]))
            else:
                break                                      # the images of this row are still on their way
        if ep["done"] and not ep["pending"]:
            break

    info, rows = ep["info"], ep["rows"]
    if len(rows) != info["rows"]:
        print(f"RECORDER_FAILED got {len(rows)} of {info['rows']} rows", flush=True)
        return 1
    state["s"] = "CONVERTING"
    states = np.stack([r[0] for r in rows])
    actions = np.concatenate([states[1:], states[-1:]])
    overhead, wrist = np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])
    task = info.get("task") or a.task
    ds = open_dataset(a.root, a.repo_id, fps=FPS)
    n = append_episode(ds, states, actions, overhead, wrist, task)
    ds.finalize()
    verdict = "n/a"
    try:
        report = verify_episode(Path(a.root).parent / "verify" / f"{info['episode']}", states, actions, overhead, wrist, ep["t"], info,
                                dataset_root=a.root, repo_id=a.repo_id, episode_index=ds.meta.total_episodes - 1)
        verdict = report["verdict"]
        print(f"VERIFY {verdict} {report['counts']} -> {Path(a.root).parent / 'verify' / info['episode']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"VERIFY_FAILED {type(exc).__name__}: {exc}", flush=True)
    done_file = Path(a.root).parent / "rendered.json"            # which states files are already in the dataset (generate_episodes.sh skips them)
    done = json.loads(done_file.read_text()) if done_file.exists() else []
    done_file.write_text(json.dumps(sorted(set(done) | {f"{info['episode']}"})))
    print(f"RECORDER_OK {n} frames appended to {a.root} (episodes now {ds.meta.total_episodes})", flush=True)
    status.publish(String(data=json.dumps({"state": "DONE", "rows": n, "verify": verdict, "stamp": time.time()})))
    time.sleep(0.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
