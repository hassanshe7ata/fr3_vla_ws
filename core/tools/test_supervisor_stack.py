#!/usr/bin/env python3
"""Offline end-to-end test of the lab control path on FAKE sensors (no robot, no twin, no GPU): dashboard/supervisor + recorder + bridge.

Run inside the container on a private ROS domain so nothing real hears it:
    ROS_DOMAIN_ID=77 ./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; python3 core/tools/test_supervisor_stack.py --urdf FILE"
Fakes: both cameras (848x480 / 640x480, 30 Hz, stamped), /joint_states (200 Hz) and /current_pose, /safety_gate/status, /robot_description,
a node named vla_executor (the policy's name), and later a node publishing /target_pose (stands in for the VR tele-op).
Checks: PAUSED at start; activation refused until the policy node exists; activates; auto-pause on a second /target_pose publisher and
on a gate trip; task broadcast; recorder start/stop -> one 512x512 LeRobot episode with the supervisor's task; discard -> none; bridge
creates /target_pose only while chunks arrive and releases it after the hold timeout.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, String

WS = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True)
ap.add_argument("--port", type=int, default=8091)
a = ap.parse_args()
ROOT = WS / "logs" / "test_supervisor_dataset"
shutil.rmtree(ROOT, ignore_errors=True)
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


rclpy.init()
fake = rclpy.create_node("fake_lab")
rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
tl = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
pub_w = fake.create_publisher(Image, "/camera/d405/color/image_rect_raw", rel)
pub_o = fake.create_publisher(Image, "/camera/d435/color/image_raw", rel)
pub_j = fake.create_publisher(JointState, "/joint_states", 10)
pub_p = fake.create_publisher(PoseStamped, "/current_pose", 10)
pub_g = fake.create_publisher(String, "/safety_gate/status", 10)
pub_d = fake.create_publisher(String, "/robot_description", tl)
pub_d.publish(String(data=open(a.urdf).read()))
pub_c = fake.create_publisher(Float32MultiArray, "/vla/action_chunk", 10)
modes, gate = [], {"state": "PASS", "reason": ""}
fake.create_subscription(String, "/supervisor/mode", lambda m: modes.append(m.data), 10)
q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.03])
rng = np.random.default_rng(0)


PIX = {(h, w): rng.integers(0, 255, (h, w, 3), dtype=np.uint8).tobytes() for h, w in ((480, 848), (480, 640))}


def img(h, w, t):
    m = Image()
    m.header.stamp.sec, m.header.stamp.nanosec = t // 10**9, t % 10**9
    m.height, m.width, m.encoding, m.step = h, w, "rgb8", 3 * w
    m.data = PIX[(h, w)]                                          # same pixels, new stamp: a cheap 30 Hz camera
    return m


def cams():
    t = time.time_ns()                                            # both cameras of one capture share the stamp, as on the twin
    pub_w.publish(img(480, 848, t))
    pub_o.publish(img(480, 640, t))


def tick_fast():
    t = time.time_ns()
    js = JointState()
    js.header.stamp.sec, js.header.stamp.nanosec = t // 10**9, t % 10**9
    js.name = [f"fr3_joint{i}" for i in range(1, 8)] + ["fr3_finger_joint1", "fr3_finger_joint2"]
    js.position = [float(v) for v in q0[:7]] + [0.03, 0.03]
    pub_j.publish(js)
    p = PoseStamped()
    p.pose.position.x, p.pose.position.z, p.pose.orientation.x = 0.4, 0.4, 1.0
    pub_p.publish(p)


fake.create_timer(0.005, tick_fast)
fake.create_timer(1 / 30, cams)
fake.create_timer(0.2, lambda: pub_g.publish(String(data=json.dumps(gate))))


def spin(sec):
    end = time.time() + sec
    while time.time() < end:
        rclpy.spin_once(fake, timeout_sec=0.005)


def api(path, body=None):
    req = urllib.request.Request(f"http://localhost:{a.port}{path}", data=body.encode() if body else None, method="POST" if body else "GET")
    return json.loads(urllib.request.urlopen(req, timeout=5).read() or b"{}")


def cmd(c, wait=1.5):
    api("/api/cmd", c)
    spin(wait)
    return api("/api/status")


logs = open(WS / "logs" / "test_supervisor_procs.log", "w")
procs = [subprocess.Popen([sys.executable, str(WS / "core/nodes/camera_web_dashboard.py"), "--port", str(a.port), "--task", "test task alpha"], stdout=logs, stderr=subprocess.STDOUT),
         subprocess.Popen([sys.executable, str(WS / "reality/nodes/dataset_recorder_node.py"), "--root", str(ROOT), "--repo-id", "test/supervisor"], stdout=logs, stderr=subprocess.STDOUT),
         subprocess.Popen([sys.executable, str(WS / "core/nodes/vla_bridge_node.py"), "--mode", "cartesian"], stdout=logs, stderr=subprocess.STDOUT)]
try:
    spin(12)
    s = api("/api/status")
    check("starts PAUSED", s["mode"] == "PAUSED" and modes and modes[-1] == "PAUSED", s["mode"])
    check("previews arrive (recorder, <= 2/s, 512x512 JPEG)", 0.5 < s["preview"]["wrist"]["hz"] <= 2.5 and s["preview"]["overhead"]["source"] == "recorder", str(s["preview"]))
    check("dashboard subscribes to no camera / joint stream", not any(i.node_name == "camera_web_dashboard" for t in ("/camera/d405/color/image_rect_raw",
          "/camera/d435/color/image_raw", "/joint_states", "/current_pose") for i in fake.get_subscriptions_info_by_topic(t)))
    check("activation blocked without policy node", any("policy" in b for b in s["activate_blockers"]), str(s["activate_blockers"]))
    s = cmd("activate")
    check("activate refused without policy node", s["mode"] == "PAUSED")

    pol = rclpy.create_node("vla_executor")                       # stands in for local_vla_node, incl. its /vla/input_status
    pol_pub = pol.create_publisher(String, "/vla/input_status", 10)
    fake.create_timer(1.0, lambda: pol_pub.publish(String(data=json.dumps({"source": "policy", "wrist_age_s": 0.03, "overhead_age_s": 0.03,
                      "joints_age_s": 0.001, "wrist_hz": 30, "overhead_hz": 30, "joints": [0.0] * 7, "gripper_mm": 60.0}))))
    spin(3.5)
    s = api("/api/status")
    check("ready once the policy node exists", s["activate_blockers"] == [], str(s["activate_blockers"]))
    s = cmd("activate")
    check("activates", s["mode"] == "VLA_ACTIVE" and modes[-1] == "VLA_ACTIVE", s["mode"])

    # bridge: publishers only while chunks arrive
    pre = [i.node_name for i in fake.get_publishers_info_by_topic("/target_pose")]
    for k in range(10):
        n = time.time_ns()
        arm = np.tile(q0, (50, 1)).astype(np.float32)
        pub_c.publish(Float32MultiArray(data=[float(k), (n // 10**9) % 86400, (n % 10**9) / 1e6, 50.0, 8.0] + arm.ravel().tolist()))
        spin(0.2)
    during = [i.node_name for i in fake.get_publishers_info_by_topic("/target_pose")]
    spin(2.5)
    after = [i.node_name for i in fake.get_publishers_info_by_topic("/target_pose")]
    check("bridge idle holds no /target_pose", "vla_crisp_bridge" not in pre, str(pre))
    check("bridge publishes while chunks arrive", "vla_crisp_bridge" in during, str(during))
    check("bridge releases after the hold timeout", "vla_crisp_bridge" not in after, str(after))

    vr = rclpy.create_node("vr_teleop")                           # stands in for the VR tele-op
    vr_pub = vr.create_publisher(PoseStamped, "target_pose", 10)
    spin(3.0)
    s = api("/api/status")
    check("auto-pause when VR publishes /target_pose", s["mode"] == "PAUSED" and s["vr_teleop"], f"{s['mode']} {s['target_pose_publishers']}")
    s = cmd("activate")
    check("activation refused while VR publishes", s["mode"] == "PAUSED", str(s["activate_blockers"]))
    s = cmd("teleop")
    check("tele-op mode", s["mode"] == "TELEOP")
    vr.destroy_publisher(vr_pub)
    spin(2.5)
    s = cmd("activate")
    check("activates again after VR stopped", s["mode"] == "VLA_ACTIVE")
    gate = {"state": "TRIPPED", "reason": "test trip"}
    spin(2.5)
    s = api("/api/status")
    check("auto-pause on gate trip", s["mode"] == "PAUSED", s["mode"])
    gate = {"state": "PASS", "reason": ""}

    s = cmd("task:insert the orange peg")
    check("task broadcast", s["task"] == "insert the orange peg")
    s = cmd("record_start", 3.0)
    check("recording", s["recorder"]["state"] == "RECORDING" and s["recorder"]["frames"] > 10, str(s["recorder"]))   # rate: separate, load-aware check
    s = cmd("record_stop", 1.0)
    for _ in range(60):
        s = api("/api/status")
        if s["recorder"].get("last", "").startswith("saved"):
            break
        spin(1.0)
    check("episode saved", s["recorder"]["last"].startswith("saved"), s["recorder"]["last"])
    import re
    m = re.search(r"recorded at ([0-9.]+) fps", s["recorder"]["last"])
    import os
    load, cpus = os.getloadavg()[0], os.cpu_count()
    if load > cpus:
        print(f"SKIP recorder frame rate: machine overloaded (load {load:.1f} on {cpus} CPUs), {m.group(0) if m else ''}", flush=True)
    else:
        check("recorder keeps up (>= 24 of 30 fps)", m and float(m.group(1)) >= 24.0, m.group(0) if m else "")
    s = cmd("record_start", 2.0)
    s = cmd("record_discard", 1.5)
    check("discard", s["recorder"]["last"].startswith("discarded"), s["recorder"]["last"])
    info = json.load(open(ROOT / "meta" / "info.json"))
    shapes = {k: v["shape"] for k, v in info["features"].items() if "image" in k}
    check("dataset: 1 episode, 512x512, 8-dim state", info["total_episodes"] == 1 and all(v == [512, 512, 3] for v in shapes.values())
          and info["features"]["observation.state"]["shape"] == [8], f"{info['total_episodes']} episodes {shapes}")
    import pandas as pd
    df = pd.concat(pd.read_parquet(p) for p in sorted(ROOT.glob("data/**/*.parquet")))
    tasks = pd.read_parquet(ROOT / "meta" / "tasks.parquet") if (ROOT / "meta" / "tasks.parquet").exists() else None
    check("episode task = supervisor task", tasks is not None and "insert the orange peg" in list(tasks.index), str(None if tasks is None else list(tasks.index)))
finally:
    for p in procs:
        p.terminate()
    time.sleep(1)
print("SUPERVISOR_STACK_TEST", "OK" if all(results) else "FAILED", f"({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
