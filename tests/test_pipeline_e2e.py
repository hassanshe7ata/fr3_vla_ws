"""End-to-end tests: the real node scripts as separate processes, closed loop with scripts/sim/fake_fr3.py.

No GPU: the policy is the mock backend. Isolated ROS domain + localhost discovery so the lab network is
never touched. Each scenario asserts SAFETY outcomes, not just that messages flow:
  * nothing moves until the supervisor says VLA_ACTIVE, and motion stops when it is withdrawn
  * the CRISP-like gate never refuses a bridge trajectory; joint speed and range stay within limits
  * a slow 0.9 s inference (overloaded GPU, remote inference) still produces fresh, executed chunks
  * injected faults (lunges, NaN, joint-limit violations) are rejected or clamped, never executed
  * Isaac-style simulation-time camera stamps do not break delay compensation
  * the recorder produces valid, labelled episodes from a teleop session
"""

import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("rclpy")
DOMAIN = str(random.randint(150, 200))
os.environ["ROS_DOMAIN_ID"] = DOMAIN
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float32MultiArray, String  # noqa: E402

sys.path.insert(0, REPO)
from fr3_vla_core.config import GRIPPER_CALIBRATIONS, JOINT_VMAX, READY_Q  # noqa: E402
from fr3_vla_core.ros_io import LATCHED_QOS  # noqa: E402

PY = sys.executable
FAKE = os.path.join(REPO, "scripts/sim/fake_fr3.py")
CAMS = os.path.join(REPO, "scripts/sim/fake_cameras.py")
VLA = os.path.join(REPO, "scripts/nodes/local_vla_node.py")
BRIDGE = os.path.join(REPO, "scripts/nodes/vla_bridge_node.py")
RECORDER = os.path.join(REPO, "scripts/nodes/dataset_recorder_node.py")
SUPERVISOR = os.path.join(REPO, "scripts/nodes/supervisor_node.py")


class Probe(Node):
    def __init__(self):
        super().__init__("e2e_probe")
        self.bridge, self.fake, self.rec = {}, {}, {}
        self.metrics = []
        self.dq_peak = 0.0
        self.last_dq = np.zeros(7)
        self.create_subscription(String, "/vla/bridge_status", lambda m: self.bridge.update(json.loads(m.data)), 10)
        self.create_subscription(String, "/fake_fr3/stats", lambda m: self.fake.update(json.loads(m.data)), 10)
        self.create_subscription(String, "/recorder/status", lambda m: self.rec.update(json.loads(m.data)), 10)
        self.create_subscription(Float32MultiArray, "/vla/metrics", lambda m: self.metrics.append(list(m.data)), 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, qos_profile_sensor_data)
        self.instr = self.create_publisher(String, "/vla/instruction", LATCHED_QOS)
        self.mode = self.create_publisher(String, "/supervisor/mode", LATCHED_QOS)
        self.ctl = self.create_publisher(String, "/recorder/control", 10)

    def on_js(self, m):
        dq = np.abs(np.array(m.velocity[:7]))
        self.last_dq = dq
        self.dq_peak = max(self.dq_peak, float(np.max(dq / JOINT_VMAX)))

    def set_mode(self, mode):
        self.mode.publish(String(data=mode))

    def reset_peak(self):
        self.dq_peak = 0.0


@pytest.fixture(scope="module")
def probe():
    rclpy.init()
    node = Probe()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    yield node
    ex.shutdown()
    node.destroy_node()
    rclpy.shutdown()


@pytest.fixture
def procs(tmp_path, probe):
    started = []

    def start(name, *args):
        log = open(tmp_path / f"{name}.log", "w")
        p = subprocess.Popen([PY, *args], stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(), cwd=REPO)
        started.append((name, p, log))
        return p

    yield start
    probe.set_mode("IDLE")
    for name, p, log in started:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    for name, p, log in started:
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()
    probe.bridge.clear()
    probe.fake.clear()
    probe.metrics.clear()


def wait_for(cond, timeout, msg):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return
        time.sleep(0.1)
    raise AssertionError(f"timeout: {msg}")


def logs(tmp_path):
    return "\n".join(f"==== {p.name}\n" + p.read_text()[-3000:] for p in tmp_path.glob("*.log"))


def run_stack(procs, probe, vla_args=(), bridge_args=(), fake_args=(), cam_args=()):
    procs("fake", FAKE, *fake_args)
    procs("cams", CAMS, *cam_args)
    procs("bridge", BRIDGE, *bridge_args)
    procs("vla", VLA, "--policy", "mock", *vla_args)
    probe.instr.publish(String(data="insert the orange peg into the blue hole"))
    wait_for(lambda: probe.bridge and probe.fake, 20, "stack did not come up")


def test_closed_loop_trajectory_mode(procs, probe, tmp_path):
    run_stack(procs, probe)
    time.sleep(3.0)
    assert probe.fake.get("goals", 0) == 0, "arm commanded before supervisor VLA_ACTIVE"
    assert not probe.metrics, "policy ran while IDLE"

    probe.reset_peak()
    probe.set_mode("VLA_ACTIVE")
    wait_for(lambda: probe.bridge.get("dispatched", 0) >= 15, 25, "no chunks dispatched\n" + logs(tmp_path))
    b, f = dict(probe.bridge), dict(probe.fake)
    assert f["refused"] == 0, f"CRISP-like gate refused a bridge trajectory: {f['last_refusal']}"
    assert f["range_violations"] == 0
    assert b["stale"] == 0 and b["malformed"] == 0, b
    assert probe.dq_peak < 0.30, f"joint speed reached {probe.dq_peak:.2f} x vmax"  # bridge limit 0.25 (+ tracking)

    probe.set_mode("IDLE")
    time.sleep(1.5)
    goals = probe.fake["goals"]
    time.sleep(1.5)
    assert probe.fake["goals"] == goals, "goals still sent after IDLE"
    assert float(np.max(probe.last_dq)) < 1e-3, f"arm still moving after IDLE: {probe.last_dq}"


def test_slow_gpu_latency_still_executes(procs, probe, tmp_path):
    """~0.9 s per chunk (overloaded GPU / remote inference). Chunks must still be fresh enough to execute."""
    run_stack(procs, probe, vla_args=("--mock-latency", "0.9", "--rate-hz", "1.0"))
    probe.reset_peak()
    probe.set_mode("VLA_ACTIVE")
    wait_for(lambda: probe.bridge.get("dispatched", 0) >= 5, 30, "no chunks dispatched\n" + logs(tmp_path))
    assert probe.bridge["stale"] == 0 and probe.fake["refused"] == 0
    assert probe.dq_peak < 0.30
    assert all(m[3] < 1300 for m in probe.metrics), "observation -> publish exceeded 1.3 s"


@pytest.mark.parametrize("fault", ["jump", "nan", "limits"])
def test_faulty_policy_outputs_are_contained(procs, probe, tmp_path, fault):
    fake_args = ()
    if fault == "limits":  # start with joint 4 near its upper limit (-0.1518): the drift must be clamped
        q0 = READY_Q.copy()
        q0[3] = -0.42  # only joint 4 moved; every other joint at the ready pose the mock policy steers to
        fake_args = ("--start-q", ",".join(f"{v:.4f}" for v in q0))
    run_stack(procs, probe, vla_args=("--mock-fault", fault, "--mock-latency", "0.05"), fake_args=fake_args)
    probe.reset_peak()
    probe.set_mode("VLA_ACTIVE")
    wait_for(lambda: probe.bridge.get("chunks", 0) >= 16, 30, "too few chunks\n" + logs(tmp_path))
    b = probe.bridge
    if fault in ("jump", "nan"):
        assert b["rejected"] >= 1, b
    else:
        assert b["clamped"] >= 1, f"{b}\n" + logs(tmp_path)
    assert probe.fake["refused"] == 0 and probe.fake["range_violations"] == 0
    assert probe.dq_peak < 0.30, f"fault reached the arm: {probe.dq_peak:.2f} x vmax"


def test_stream_mode_and_isaac_sim_time_stamps(procs, probe, tmp_path):
    run_stack(procs, probe, bridge_args=("--mode", "stream"), cam_args=("--stamps", "sim"))
    probe.reset_peak()
    probe.set_mode("VLA_ACTIVE")
    wait_for(lambda: probe.bridge.get("dispatched", 0) >= 10, 25, "no chunks dispatched\n" + logs(tmp_path))
    assert probe.bridge["stale"] == 0
    assert max(m[1] for m in probe.metrics) < 200, "observation age wrong with sim-time stamps"
    assert probe.dq_peak > 0.005, "arm did not move in stream mode"
    assert probe.dq_peak < 0.35


def test_camera_loss_stops_the_policy_and_the_arm(procs, probe, tmp_path):
    run_stack(procs, probe, cam_args=("--drop-after", "12"))
    probe.set_mode("VLA_ACTIVE")
    wait_for(lambda: probe.bridge.get("dispatched", 0) >= 5, 12, "no chunks dispatched\n" + logs(tmp_path))
    time.sleep(max(0.0, 12 - 5) + 3.5)  # cameras gone; the last trajectory (<= 1.7 s) has run out
    n = len(probe.metrics)
    time.sleep(1.5)
    assert len(probe.metrics) == n, "policy kept inferring on stale images"
    assert float(np.max(probe.last_dq)) < 1e-3, "arm still moving after camera loss"
    log = (tmp_path / "vla.log").read_text()
    assert "stale" in log and "publisher(s) but no recent message" in log, "camera loss not explained"


def test_unconnected_camera_is_reported_not_fatal(procs, probe, tmp_path):
    procs("fake", FAKE)  # robot, but no camera process at all
    procs("bridge", BRIDGE)
    vla = procs("vla", VLA, "--policy", "mock")
    probe.instr.publish(String(data="insert the peg"))
    probe.set_mode("VLA_ACTIVE")
    time.sleep(6.0)
    assert vla.poll() is None, "policy node exited instead of waiting for the camera"
    log = (tmp_path / "vla.log").read_text()
    assert "missing" in log and "no publisher on /camera/" in log, log[-1500:]
    assert probe.fake.get("goals", 0) == 0


def test_recorder_session_produces_valid_labelled_episodes(procs, probe, tmp_path):
    from fr3_vla_core.episode import label_episode, load_raw_episode, validate_episode

    out = tmp_path / "raw"
    procs("fake", FAKE, "--teleop")
    procs("cams", CAMS)
    # the fake teleop arm never rests at the ready pose: warn only (the ready check has its own test)
    procs("recorder", RECORDER, "--out-dir", str(out), "--setup", "e2e", "--ready-check", "warn")
    wait_for(lambda: probe.rec.get("state") == "idle", 20, "recorder not up\n" + logs(tmp_path))
    probe.ctl.publish(String(data="start insert the peg"))
    wait_for(lambda: probe.rec.get("state") == "recording", 5, "did not start")
    time.sleep(7.0)
    probe.ctl.publish(String(data="stop"))
    probe.ctl.publish(String(data="start a discarded try"))
    time.sleep(1.5)
    probe.ctl.publish(String(data="discard"))
    wait_for(lambda: probe.rec.get("saved_this_session") == 1 and probe.rec.get("saving") == 0, 20, "not saved\n" + logs(tmp_path))
    files = sorted(out.glob("*.npz"))
    assert len(files) == 1
    a, meta = load_raw_episode(str(files[0]))
    assert meta["task"] == "insert the peg" and meta["outcome"] == "success"
    assert validate_episode(a["t"], 30.0) == [], validate_episode(a["t"], 30.0)
    assert 6.0 < a["t"][-1] - a["t"][0] < 8.0
    assert a["overhead"].shape[1:] == (240, 424, 3)
    assert "camera_config_sha256" in meta and "d435_overhead.yaml" in meta["camera_config_sha256"]
    assert set(np.unique(a["gripper_cmd"][np.isfinite(a["gripper_cmd"])])) == {0.0, 1.0}, "gripper commands not captured"
    state, action, src = label_episode(a)
    assert src == "gripper_cmd" and np.ptp(action[:, :7], axis=0).max() > 0.1
    r = subprocess.run([PY, os.path.join(REPO, "vla_lib/commands/convert_dataset.py"), "--raw-dir", str(out), "--dry-run"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "[ok]" in r.stdout, r.stdout + r.stderr


def test_supervisor_gates_on_and_stops_on_camera_loss(procs, probe, tmp_path):
    """The supervisor node over its HTTP API: ON only when ready, watchdog stop on camera loss, external ON refused."""
    port = random.randint(18000, 18999)
    base = f"http://127.0.0.1:{port}"

    def post(path, body=None, header=True):
        req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(), method="POST",
                                     headers={"X-VLA-Supervisor": "1"} if header else {})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def state():
        try:
            with urllib.request.urlopen(base + "/state", timeout=5) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, ConnectionError):
            return None

    run_stack(procs, probe, cam_args=("--drop-after", "18"))
    procs("sup", SUPERVISOR, "--port", str(port))
    wait_for(lambda: state() is not None, 15, "supervisor UI not up\n" + logs(tmp_path))
    wait_for(lambda: state()["ready_problems"] == [], 15, f"never ready: {state()}")
    assert state()["mode"] == "IDLE" and probe.fake.get("goals", 0) == 0
    with pytest.raises(urllib.error.HTTPError):
        post("/api/on", header=False)  # a cross-site form post cannot arm the robot
    assert state()["mode"] == "IDLE"

    assert post("/api/on")["ok"]
    wait_for(lambda: probe.bridge.get("dispatched", 0) >= 5, 12, "no chunks after ON\n" + logs(tmp_path))
    assert state()["mode"] == "VLA_ACTIVE"

    wait_for(lambda: (state() or {}).get("fault"), 25, "watchdog did not stop on camera loss\n" + logs(tmp_path))
    s = state()
    assert s["mode"] == "IDLE" and "camera" in s["fault"], s
    time.sleep(2.5)  # the last trajectory has run out
    goals = probe.fake["goals"]
    time.sleep(1.0)
    assert probe.fake["goals"] == goals and float(np.max(probe.last_dq)) < 1e-3, "arm still driven after the fault"

    r = post("/api/on")
    assert not r["ok"] and any("camera" in p for p in r["problems"]), r
    probe.set_mode("VLA_ACTIVE")  # an external `vla mode on` while not ready
    time.sleep(1.5)
    s = state()
    assert s["mode"] == "IDLE" and any("ON refused (external" in e for e in s["events"]), s["events"]


def test_episode_must_start_at_ready_pose_and_vla_home_gets_there(procs, probe, tmp_path):
    """The recorder refuses an episode away from READY_Q; `vla home` (go_home.py) moves the arm there through the
    gate-like action server and opens the gripper to READY_GRIPPER_WIDTH; then the episode starts."""
    from fr3_vla_core.config import READY_GRIPPER_WIDTH
    from fr3_vla_core.episode import load_raw_episode

    out = tmp_path / "raw"
    q0 = READY_Q + np.array([0.3, -0.25, 0.2, 0.3, -0.2, -0.3, 0.4])
    procs("fake", FAKE, "--start-q", ",".join(f"{v:.4f}" for v in q0))
    procs("cams", CAMS)
    procs("recorder", RECORDER, "--out-dir", str(out), "--setup", "e2e")
    wait_for(lambda: probe.rec.get("state") == "idle", 20, "recorder not up\n" + logs(tmp_path))
    probe.ctl.publish(String(data="start insert the peg"))
    wait_for(lambda: "ready pose" in probe.rec.get("last_refusal", ""), 5, f"not refused: {probe.rec}")
    assert probe.rec["state"] == "idle"

    probe.reset_peak()
    r = subprocess.run([PY, os.path.join(REPO, "vla_lib/commands/go_home.py"), "--speed", "0.25"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "arm at the ready pose" in r.stdout and "gripper: open at 0.060 m" in r.stdout, r.stdout
    assert probe.fake["refused"] == 0 and probe.dq_peak < 0.30, probe.dq_peak

    probe.ctl.publish(String(data="start insert the peg"))
    wait_for(lambda: probe.rec.get("state") == "recording", 5, f"did not start: {probe.rec}")
    time.sleep(1.5)
    probe.ctl.publish(String(data="stop"))
    wait_for(lambda: probe.rec.get("saved_this_session") == 1 and probe.rec.get("saving") == 0, 20, "not saved")
    a, meta = load_raw_episode(str(sorted(out.glob("*.npz"))[0]))
    assert meta["start_deviation_from_ready_rad"] < 0.05 and np.allclose(meta["ready_q"], READY_Q)
    assert abs(a["gripper_meas"][0] - GRIPPER_CALIBRATIONS["franka_hand"].normalize(READY_GRIPPER_WIDTH / 2)) < 0.02
