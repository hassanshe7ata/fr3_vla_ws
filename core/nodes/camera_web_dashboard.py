#!/usr/bin/env python3
"""
Live ROS 2 Web Dashboard for Intel RealSense D405 (Wrist) & D435 (Overhead) + FR3 VLA Status.
Runs an HTTP server on http://localhost:8080 with live MJPEG streams and telemetry JSON.
Works alongside realsense2_camera_node and local_vla_node.py without locking /dev/video*.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, String


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>FR3 RealSense D405 + D435 Live Dashboard</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      padding: 24px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 24px;
      padding-bottom: 16px;
      border-bottom: 1px solid #1e293b;
    }
    h1 { font-size: 1.5rem; font-weight: 700; color: #38bdf8; }
    .badge {
      padding: 6px 12px;
      border-radius: 9999px;
      font-size: 0.85rem;
      font-weight: 600;
      background: #1e293b;
      color: #94a3b8;
    }
    .badge.ok { background: #064e3b; color: #34d399; }
    .badge.warn { background: #78350f; color: #fbbf24; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 20px;
      margin-bottom: 20px;
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      overflow: hidden;
      box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 16px;
      background: #0f172a;
      border-bottom: 1px solid #334155;
    }
    .card-title { font-weight: 600; font-size: 1.05rem; }
    .topic { font-family: monospace; font-size: 0.8rem; color: #94a3b8; margin-top: 2px; }
    .video-wrap {
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #020617;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
    }
    .video-wrap img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .stats-bar {
      display: flex;
      gap: 16px;
      padding: 10px 16px;
      font-size: 0.85rem;
      color: #cbd5e1;
      background: #1e293b;
    }
    .stat span { color: #38bdf8; font-weight: 600; font-family: monospace; }
    .status-panel {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 16px;
    }
    .status-panel h2 { font-size: 1rem; color: #38bdf8; margin-bottom: 10px; }
    pre {
      background: #0f172a;
      padding: 12px;
      border-radius: 8px;
      font-family: monospace;
      font-size: 0.85rem;
      color: #e2e8f0;
      overflow-x: auto;
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>FR3 Vision-Language-Action — Live Camera & ROS 2 Dashboard</h1>
      <div class="topic">Streaming live from ROS 2 Jazzy topics without blocking USB V4L2 devices</div>
    </div>
    <div id="overall-badge" class="badge">Connecting...</div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">Intel RealSense D405 (Wrist Camera)</div>
          <div class="topic">/camera/d405/color/image_rect_raw</div>
        </div>
        <div id="d405-badge" class="badge">Waiting</div>
      </div>
      <div class="video-wrap">
        <img src="/stream/d405" alt="D405 Stream" />
      </div>
      <div class="stats-bar">
        <div class="stat">FPS: <span id="d405-fps">0.0</span></div>
        <div class="stat">Resolution: <span id="d405-res">-</span></div>
        <div class="stat">Frames: <span id="d405-count">0</span></div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">Intel RealSense D435 (Overhead Camera)</div>
          <div class="topic">/camera/d435/color/image_raw</div>
        </div>
        <div id="d435-badge" class="badge">Waiting</div>
      </div>
      <div class="video-wrap">
        <img src="/stream/d435" alt="D435 Stream" />
      </div>
      <div class="stats-bar">
        <div class="stat">FPS: <span id="d435-fps">0.0</span></div>
        <div class="stat">Resolution: <span id="d435-res">-</span></div>
        <div class="stat">Frames: <span id="d435-count">0</span></div>
      </div>
    </div>
  </div>

  <div class="status-panel">
    <h2>FR3 Joint States & SmolVLA Status</h2>
    <pre id="telemetry-json">Loading ROS 2 telemetry...</pre>
  </div>

  <script>
    async function pollStats() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();

        for (const cam of ['d405', 'd435']) {
          const info = data.cameras[cam];
          document.getElementById(`${cam}-fps`).textContent = info.fps.toFixed(1);
          document.getElementById(`${cam}-res`).textContent = info.resolution || '-';
          document.getElementById(`${cam}-count`).textContent = info.count;
          const badge = document.getElementById(`${cam}-badge`);
          if (info.active) {
            badge.textContent = 'LIVE';
            badge.className = 'badge ok';
          } else {
            badge.textContent = 'NO SIGNAL';
            badge.className = 'badge warn';
          }
        }

        const overall = document.getElementById('overall-badge');
        if (data.cameras.d405.active && data.cameras.d435.active) {
          overall.textContent = 'BOTH CAMERAS STREAMING';
          overall.className = 'badge ok';
        } else {
          overall.textContent = 'WAITING FOR CAMERA TOPICS';
          overall.className = 'badge warn';
        }

        document.getElementById('telemetry-json').textContent = JSON.stringify({
          vla_status: data.vla_status,
          joint_positions: data.joints
        }, null, 2);
      } catch (e) {}
    }
    setInterval(pollStats, 500);
    pollStats();
  </script>
</body>
</html>
"""


class CameraDashboardNode(Node):
    def __init__(self):
        super().__init__("camera_web_dashboard")
        self.lock = threading.Lock()
        self.frames = {"d405": None, "d435": None}
        self.stats = {
            "d405": {"count": 0, "fps": 0.0, "last_ts": 0.0, "resolution": "", "timestamps": []},
            "d435": {"count": 0, "fps": 0.0, "last_ts": 0.0, "resolution": "", "timestamps": []},
        }
        self.joints = {}
        self.vla_status = "Waiting for /vla/metrics..."
        self.vla_instruction = "pick up the object"
        self.supervisor_mode = "VLA_ACTIVE"

        for qos in (qos_profile_sensor_data, 10):
            self.create_subscription(Image, "/camera/d405/color/image_rect_raw", lambda m: self._on_image("d405", m), qos)
            self.create_subscription(Image, "/camera/d405/color/image_raw", lambda m: self._on_image("d405", m), qos)
            self.create_subscription(Image, "/camera/d435/color/image_raw", lambda m: self._on_image("d435", m), qos)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.create_subscription(JointState, "/isaac_joint_states", self._on_joints, qos_profile_sensor_data)
        self.create_subscription(String, "/vla/status", self._on_vla, 10)
        self.create_subscription(String, "/vla/instruction", self._on_instruction, 10)
        self.create_subscription(String, "/supervisor/mode", self._on_mode, 10)
        self.create_subscription(Float32MultiArray, "/vla/metrics", self._on_metrics, 10)

    def _on_image(self, cam: str, msg: Image):
        now = time.time()
        with self.lock:
            st = self.stats[cam]
            # Avoid duplicate trigger from dual QoS subscriptions within 5ms
            if now - st["last_ts"] < 0.005:
                return
            st["last_ts"] = now
            st["count"] += 1
            st["resolution"] = f"{msg.width}x{msg.height} ({msg.encoding})"
            st["timestamps"].append(now)
            st["timestamps"] = [t for t in st["timestamps"] if now - t <= 2.0]
            if len(st["timestamps"]) > 1:
                st["fps"] = (len(st["timestamps"]) - 1) / (st["timestamps"][-1] - st["timestamps"][0])

        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            if msg.encoding in ("rgb8", "bgr8"):
                img = arr.reshape((msg.height, msg.width, 3))
                if msg.encoding == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            else:
                img = arr.reshape((msg.height, msg.width, -1))
            ok, jpeg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self.lock:
                    self.frames[cam] = jpeg.tobytes()
        except Exception:
            pass

    def _on_joints(self, msg: JointState):
        with self.lock:
            self.joints = {k: round(v, 4) for k, v in zip(msg.name, msg.position)}

    def _on_vla(self, msg: String):
        with self.lock:
            self.vla_status = msg.data

    def _on_instruction(self, msg: String):
        with self.lock:
            self.vla_instruction = msg.data

    def _on_mode(self, msg: String):
        with self.lock:
            self.supervisor_mode = msg.data

    def _on_metrics(self, msg: Float32MultiArray):
        if len(msg.data) >= 5:
            cid, t_pre, t_inf, t_tot, obs_age = msg.data[:5]
            with self.lock:
                self.vla_status = (
                    f"ACTIVE ({self.supervisor_mode}) | Task: '{self.vla_instruction}' | "
                    f"Chunk #{int(cid)} | T_inf={t_inf:.1f}ms | T_tot={t_tot:.1f}ms | obs_age={obs_age:.1f}ms"
                )

    def get_placeholder_jpeg(self, title: str) -> bytes:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (23, 15, 2)
        cv2.putText(img, title, (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (248, 189, 56), 2)
        cv2.putText(img, "Waiting for ROS 2 camera topic...", (40, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
        _, jpeg = cv2.imencode(".jpg", img)
        return jpeg.tobytes()


def make_handler(node: CameraDashboardNode):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                now = time.time()
                with node.lock:
                    payload = {
                        "cameras": {
                            cam: {
                                "count": node.stats[cam]["count"],
                                "fps": node.stats[cam]["fps"] if now - node.stats[cam]["last_ts"] < 2.0 else 0.0,
                                "resolution": node.stats[cam]["resolution"],
                                "active": (now - node.stats[cam]["last_ts"]) < 2.0,
                            }
                            for cam in ("d405", "d435")
                        },
                        "joints": node.joints,
                        "vla_status": node.vla_status,
                    }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/stream/d405", "/stream/d435"):
                cam = self.path.split("/")[-1]
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        with node.lock:
                            frame = node.frames.get(cam)
                        if frame is None:
                            frame = node.get_placeholder_jpeg(f"Camera {cam.upper()}")
                        self.wfile.write(b"--FRAME\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(frame)))
                        self.end_headers()
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.05)
                except Exception:
                    pass
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    rclpy.init()
    node = CameraDashboardNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(node))
    print(f"\n==================================================================")
    print(f" Live Camera Web Dashboard running at: http://localhost:{args.port}")
    print(f"==================================================================\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
