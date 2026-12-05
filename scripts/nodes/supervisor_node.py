#!/usr/bin/env python3
"""VLA supervisor: the one place that decides whether the VLA may drive the arm. Web UI on http://localhost:8080.

  * owns /supervisor/mode (latched): starts in IDLE, switches to VLA_ACTIVE only when every readiness check passes
  * watchdog while VLA_ACTIVE: stale joints / camera / bridge, a silent policy, rejected chunks -> IDLE + latched fault
  * an external `vla mode on|off` is adopted, and refused (back to IDLE) if the system is not ready
  * publishes the instruction typed in the UI (/vla/instruction, latched) and shows cameras, joints, latency, bridge
    decisions and the recorder status
Rules: fr3_vla_core/supervision.py. STOP is always accepted; Space or Esc in the page is STOP.

  python3 scripts/nodes/supervisor_node.py [--port 8080] [--host 127.0.0.1]
The UI listens on localhost only by default: nobody else on the network can arm the robot.
"""
import argparse
import collections
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from std_msgs.msg import Float32MultiArray, String

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fr3_vla_core.config import (ACTIVE_MODES, CAMERA_TOPICS, READY_Q, TOPIC_ACTION_CHUNK, TOPIC_BRIDGE_STATUS,  # noqa: E402
                                 TOPIC_INSTRUCTION, TOPIC_METRICS, TOPIC_RECORDER_STATUS, TOPIC_SUPERVISOR)
from fr3_vla_core.imaging import imgmsg_to_rgb  # noqa: E402
from fr3_vla_core.ros_io import LATCHED_QOS, ObservationLatch, spin_in_background, wall_now  # noqa: E402
from fr3_vla_core.supervision import Health, SupervisorLimits, readiness, watchdog  # noqa: E402

ACTIVE = "VLA_ACTIVE"
IDLE = "IDLE"


class Supervisor(ObservationLatch):
    """Sees exactly what the policy sees (it is an ObservationLatch), plus bridge, policy metrics and recorder."""

    def __init__(self, limits: SupervisorLimits, view_only: bool = False):
        super().__init__("vla_supervisor_view" if view_only else "vla_supervisor", require_gripper=False)
        self.view_only = view_only      # cameras + health only: never publishes the mode or an instruction
        self.limits = limits
        self.lock = threading.RLock()
        self.cmd = IDLE                 # what this node last published on /supervisor/mode
        self.t_published_active = -1e9  # when this node last published VLA_ACTIVE
        self.fault = None               # latched reason of the last automatic stop
        self.active_since = None
        self.stats_at_on = {}
        self.bridge, self.t_bridge = {}, None
        self.metrics, self.t_chunk = None, None
        self.recorder = {}
        self.events = collections.deque(maxlen=40)
        self.mode_pub = None if view_only else self.create_publisher(String, TOPIC_SUPERVISOR, LATCHED_QOS)
        self.instr_pub = None if view_only else self.create_publisher(String, TOPIC_INSTRUCTION, LATCHED_QOS)
        self.create_subscription(String, TOPIC_BRIDGE_STATUS, self._on_bridge, 10)
        self.create_subscription(Float32MultiArray, TOPIC_METRICS, self._on_metrics, 10)
        self.create_subscription(String, TOPIC_RECORDER_STATUS, self._on_recorder, 10)
        self.create_timer(0.1, self._tick)
        if view_only:
            self.event("view-only supervisor started: no control over the arm")
        else:
            self._publish(IDLE)
            self.event("supervisor started: IDLE")

    # ------------------------------------------------------------------ inputs
    def _on_bridge(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.bridge, self.t_bridge = d, wall_now()

    def _on_metrics(self, msg):
        with self.lock:
            self.metrics, self.t_chunk = list(msg.data), wall_now()

    def _on_recorder(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.recorder = d

    def _on_mode(self, msg):
        """Every /supervisor/mode sample: our own echoes and other publishers (`vla mode`, a test, rqt).

        Our own samples cannot be told apart from others', so the rule is asymmetric and errs on the safe side:
          * anything but VLA_ACTIVE while we are ACTIVE -> stop (a late echo of an old IDLE only causes a spurious stop)
          * VLA_ACTIVE while we are IDLE -> an ON request through the readiness checks, unless we published
            VLA_ACTIVE ourselves in the last 2 s (then it is our own late echo after a STOP and must NOT re-arm)."""
        super()._on_mode(msg)
        m = msg.data.strip().upper() or IDLE
        if self.view_only:
            with self.lock:
                self.cmd = m        # just display what the real supervisor decided
            return
        with self.lock:
            cmd, t_on = self.cmd, self.t_published_active
        if m in ACTIVE_MODES:
            if cmd != ACTIVE and wall_now() - t_on > 2.0:
                self.request_on("external `vla mode on`")
        elif cmd == ACTIVE:
            self.request_stop(f"external `vla mode {m.lower()}`")

    # ------------------------------------------------------------------ decisions
    def health(self) -> Health:
        now = wall_now()
        _, t_q, _, _ = self.joints.get()
        with self._lock:
            imgs = dict(self.images)
            instruction = self.instruction
        with self.lock:
            t_bridge = self.t_bridge
        return Health(
            joint_age=None if t_q is None else now - t_q,
            camera_ages={r: (None if e is None else now - e[1]) for r, e in imgs.items()},
            bridge_age=None if t_bridge is None else now - t_bridge,
            instruction=instruction,
            policy_nodes=self.count_publishers(TOPIC_ACTION_CHUNK),
            bridge_nodes=self.count_subscribers(TOPIC_ACTION_CHUNK))

    def request_on(self, source: str) -> tuple:
        if self.view_only:
            return False, ["view-only supervisor: use the stack's supervisor (vla sup)"]
        problems = readiness(self.health(), self.limits)
        with self.lock:
            if problems:
                self.event(f"ON refused ({source}): " + "; ".join(problems))
                self._publish(IDLE)          # an external VLA_ACTIVE must not stand
                return False, problems
            self.fault = None
            self.active_since = wall_now()
            self.stats_at_on = dict(self.bridge)
            self.t_chunk = None
            self._publish(ACTIVE)
            self.event(f"VLA_ACTIVE ({source})")
            return True, []

    def request_stop(self, reason: str, fault: bool = False):
        if self.view_only:
            return
        with self.lock:
            was = self.cmd
            if fault:
                self.fault = reason
            self.active_since = None
            self._publish(IDLE)
            if was != IDLE or fault:
                self.event(("FAULT -> IDLE: " if fault else "IDLE: ") + reason)

    def set_instruction(self, text: str):
        text = text.strip()
        if text and not self.view_only:
            self.instr_pub.publish(String(data=text))
            self.event(f'instruction: "{text}"')

    def _tick(self):
        with self.lock:
            if self.view_only or self.cmd != ACTIVE or self.active_since is None:
                return
            now = wall_now()
            active_for = now - self.active_since
            chunk_age = None if self.t_chunk is None else now - self.t_chunk
            bridge, at_on = dict(self.bridge), dict(self.stats_at_on)
        faults = watchdog(self.health(), active_for, chunk_age, bridge, at_on, self.limits)
        if faults:
            self.request_stop("; ".join(faults), fault=True)

    def _publish(self, mode: str):
        self.cmd = mode
        if mode == ACTIVE:
            self.t_published_active = wall_now()
        self.mode_pub.publish(String(data=mode))

    def event(self, text: str):
        line = time.strftime("%H:%M:%S ") + text
        self.events.appendleft(line)
        self.get_logger().info(text)

    # ------------------------------------------------------------------ UI
    def state(self) -> dict:
        h = self.health()
        q, _, g, _ = self.joints.get()
        with self.lock:
            m = self.metrics
            return {
                "mode": self.cmd, "fault": self.fault, "view_only": self.view_only,
                "active_for": None if self.active_since is None else round(wall_now() - self.active_since, 1),
                "ready_problems": readiness(h, self.limits),
                "health": {"joint_age": h.joint_age, "camera_ages": h.camera_ages, "bridge_age": h.bridge_age,
                           "policy_nodes": h.policy_nodes, "bridge_nodes": h.bridge_nodes},
                "instruction": h.instruction,
                "q_deg": None if q is None else [round(float(np.degrees(v)), 1) for v in q],
                "gripper": None if g is None else round(float(g), 2),
                "ready_dev": None if q is None else round(float(np.max(np.abs(q - READY_Q))), 3),
                "metrics": None if m is None else {"chunk": int(m[0]), "obs_age_ms": round(m[1]), "inference_ms": round(m[2]),
                                                   "obs_to_publish_ms": round(m[3]), "len": int(m[4])},
                "chunk_age": None if self.t_chunk is None else round(wall_now() - self.t_chunk, 1),
                "bridge": self.bridge, "recorder": self.recorder, "events": list(self.events),
            }

    def camera_jpeg(self, role: str):
        with self._lock:
            e = self.images.get(role)
        if e is None:
            return None
        msg = e[0]
        try:
            rgb = imgmsg_to_rgb(msg.height, msg.width, msg.encoding, msg.data, msg.step)
        except ValueError:
            return None
        w = 424
        h = max(1, int(rgb.shape[0] * w / rgb.shape[1]))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None


def make_handler(sup: Supervisor):
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "supervisor_ui.html"), "rb").read()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.path = self.path.split("?", 1)[0]   # the page adds ?t=<time> to defeat image caching
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/state":
                return self._send(200, json.dumps(sup.state()).encode())
            if self.path.startswith("/cam/") and self.path.endswith(".jpg"):
                role = self.path[5:-4]
                if role in CAMERA_TOPICS:
                    jpg = sup.camera_jpeg(role)
                    return self._send(200, jpg, "image/jpeg") if jpg else self._send(404, b"{}")
            self._send(404, b'{"error": "not found"}')

        def do_POST(self):
            # custom header: a page from another site cannot send it without a CORS preflight, which we never allow
            if self.headers.get("X-VLA-Supervisor") != "1":
                return self._send(403, b'{"error": "missing X-VLA-Supervisor header"}')
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            if self.path == "/api/stop":
                sup.request_stop("operator STOP")
                return self._send(200, b'{"ok": true}')
            if self.path == "/api/on":
                ok, problems = sup.request_on("operator")
                return self._send(200, json.dumps({"ok": ok, "problems": problems}).encode())
            if self.path == "/api/instruction":
                sup.set_instruction(str(body.get("text", "")))
                return self._send(200, b'{"ok": true}')
            self._send(404, b'{"error": "not found"}')

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 exposes the ON button to the network: avoid")
    p.add_argument("--policy-grace", type=float, default=SupervisorLimits.policy_startup_grace,
                   help="seconds after ON before a silent policy is a fault (first SmolVLA inference is slow)")
    p.add_argument("--view-only", action="store_true",
                   help="cameras and health only (camera checks next to a running stack): never touches the mode")
    p.add_argument("--no-stop-on-bridge-fault", action="store_true", help="only count rejected chunks, keep running")
    args = p.parse_args()

    rclpy.init()
    sup = Supervisor(SupervisorLimits(policy_startup_grace=args.policy_grace,
                                      stop_on_bridge_fault=not args.no_stop_on_bridge_fault), view_only=args.view_only)
    spin_in_background(sup)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(sup))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[supervisor] http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}  "
          f"(mode IDLE; ON only when every check passes)", flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait()
    # leaving: the arm must not keep following the VLA without a supervisor
    sup.request_stop("supervisor shutting down")
    time.sleep(0.5)
    server.shutdown()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
