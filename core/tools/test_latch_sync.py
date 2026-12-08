#!/usr/bin/env python3
"""ObservationLatch as local_vla_node runs it since 2026-12-08 (own thread, continuous): with 1 kHz /joint_states and 30 Hz cameras whose
pictures are 150 ms old (as on the twin), the snapshot must pair each picture with the joint state AT ITS STAMP, while a fake 'inference'
blocks the main thread. Also checks /vla/input_status. Run in the container on a private domain:
    ROS_DOMAIN_ID=77 ./start-vla.sh bash -c "source /opt/ros/jazzy/setup.bash; python3 core/tools/test_latch_sync.py"
"""
import json, sys, threading, time
from pathlib import Path
import numpy as np
import rclpy, rclpy.executors
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes")); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_vla_node import ObservationLatch   # noqa: E402

rclpy.init()
latch = ObservationLatch(max_image_age_sec=1.0, require_active=False)
latch.enable_status()
ex = rclpy.executors.SingleThreadedExecutor(); ex.add_node(latch)
threading.Thread(target=ex.spin, daemon=True).start()

fake = rclpy.create_node("fake_sensors")
rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
pw = fake.create_publisher(Image, "/camera/d405/color/image_rect_raw", rel); po = fake.create_publisher(Image, "/camera/d435/color/image_raw", rel)
pj = fake.create_publisher(JointState, "/joint_states", 50)
status = {}
fake.create_subscription(String, "/vla/input_status", lambda m: status.update(json.loads(m.data)), 10)
W = np.zeros((480, 848, 3), np.uint8).tobytes(); O = np.zeros((480, 640, 3), np.uint8).tobytes()
T0 = time.time()
q_of = lambda t: (t - T0)                                   # noqa: E731  joint 1 = seconds since start: the state tells its own time

def joints():
    t = time.time(); m = JointState(); ns = int(t * 1e9)
    m.header.stamp.sec, m.header.stamp.nanosec = ns // 10**9, ns % 10**9
    m.name = [f"fr3_joint{i}" for i in range(1, 8)] + ["fr3_finger_joint1"]; m.position = [q_of(t)] + [0.0] * 7
    pj.publish(m)

def cams():
    ns = int((time.time() - 0.150) * 1e9)                     # the picture shows the world 150 ms ago
    for p, d, w in ((pw, W, 848), (po, O, 640)):
        m = Image(); m.header.stamp.sec, m.header.stamp.nanosec = ns // 10**9, ns % 10**9
        m.height, m.width, m.encoding, m.step, m.data = 480, w, "rgb8", 3 * w, d; p.publish(m)

fake.create_timer(0.001, joints); fake.create_timer(1 / 30, cams)
fex = rclpy.executors.SingleThreadedExecutor(); fex.add_node(fake)
threading.Thread(target=fex.spin, daemon=True).start()
time.sleep(4)
errs, matched = [], 0
for _ in range(20):
    time.sleep(0.2)                                           # main thread busy, as during inference: the latch keeps receiving
    ok, why, snap = latch.get_ready_snapshot()
    if not ok:
        continue
    sec, nsec = snap["obs_stamp"]
    t_pic = sec + nsec * 1e-9
    errs.append(1000 * abs(float(snap["q_state"][0]) - q_of(t_pic)))
    matched += snap["q_match"].startswith("at stamp")
res = []
def check(n, c, d=""): res.append(bool(c)); print(f"{'PASS' if c else 'FAIL'} {n} {d}", flush=True)
check("snapshots taken", len(errs) >= 15, f"{len(errs)}")
check("state matched at the picture stamp (not newest)", matched == len(errs), f"{matched}/{len(errs)}")
check("state time error < 5 ms", errs and max(errs) < 5.0, f"max {max(errs):.2f} ms" if errs else "")
check("joint history covers > 0.5 s", status.get("joint_history_s", 0) > 0.5, f"{status.get('joint_history_s')} s, {status.get('wrist_hz')} / {status.get('overhead_hz')} pictures/s")
print("LATCH_SYNC_TEST", "OK" if all(res) else "FAILED")
import os
sys.stdout.flush(); os._exit(0 if all(res) else 1)               # executor threads are daemons; skip their shutdown noise
