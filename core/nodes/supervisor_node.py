#!/usr/bin/env python3
"""Supervisor: one page that shows the whole system and the only node that decides who may move the arm.

  python3 core/nodes/supervisor_node.py [--port 8080] [--task "pick up the red peg and insert it into the blue hole"]
  open http://localhost:8080

Modes (/supervisor/mode, std_msgs/String, republished at 2 Hz; it starts PAUSED):
  PAUSED      nobody commands the arm through the VLA stack (the policy node infers nothing, the bridge releases its publishers)
  VLA_ACTIVE  the policy drives the arm. Refused while: the gate is TRIPPED, another node publishes /target_pose (VR tele-op running),
              no policy node (vla_executor) is up, or camera / joint data are stale.
  TELEOP      the VR tele-op drives the arm (ASU-FR3 `./fr3 vr`); the VLA stack stays silent. Recording works in every mode.
Automatic: VLA_ACTIVE drops to PAUSED when the gate trips, cameras or joint states go stale, or a second /target_pose publisher appears.

It also publishes the task on /vla/instruction (1 Hz), so the policy and the recorder use the task shown on the page, and it sends
/recorder/command (start | stop | discard | toggle) and calls /safety_gate/reset.

Commands from anywhere (VR left-controller relay reality/tools/vr_buttons_relay.py, scripts): /supervisor/command std_msgs/String
  pause | activate | teleop | record_toggle | record_start | record_stop | record_discard | reset_gate | task:<text>
Shown: both cameras, mode, gate state and reason, the active motion controller, policy chunk rate / inference time / picture age,
joints, gripper opening, TCP, the recorder (state, frames, episodes, last save, warnings), the publishers of /target_pose, an event log.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, String

from vla_core.fastimage import parse_image
from vla_core.qos import image_qos
from vla_core.schema import DEFAULT_TASK, JOINT_NAMES

MODES = ("PAUSED", "VLA_ACTIVE", "TELEOP")
STALE_S = 1.0                    # cameras / joints older than this: not ready (auto-pause while active)
POLICY_NODE, BRIDGE_NODE = "vla_executor", "vla_crisp_bridge"


class Supervisor(Node):
    def __init__(self, task: str):
        super().__init__("supervisor")
        self.lock = threading.Lock()
        self.mode, self.task = "PAUSED", task
        self.cmds: "queue.Queue[str]" = queue.Queue()
        self.events = deque(maxlen=40)
        self.jpeg = {"wrist": None, "overhead": None}
        self.t = {"wrist": 0.0, "overhead": 0.0, "joints": 0.0, "pose": 0.0, "gate": 0.0, "recorder": 0.0, "metrics": 0.0}
        self.cam_hz = {"wrist": deque(maxlen=30), "overhead": deque(maxlen=30)}
        self.q, self.grip_mm, self.tcp = None, None, None
        self.gate = {"state": "?", "reason": ""}
        self.recorder = {"state": "not running"}
        self.metrics = {}
        self.chunk_times = deque(maxlen=50)
        self.controller = "?"
        self.target_pose_pubs: list[str] = []
        self.nodes: list[str] = []

        self.mode_pub = self.create_publisher(String, "/supervisor/mode", 10)
        self.task_pub = self.create_publisher(String, "/vla/instruction", 10)
        self.rec_pub = self.create_publisher(String, "/recorder/command", 10)
        for topic, name in (("/camera/d405/color/image_raw", "wrist"), ("/camera/d405/color/image_rect_raw", "wrist"),
                            ("/camera/d435/color/image_raw", "overhead"), ("/camera/d435/color/image_rect_raw", "overhead")):
            self.create_subscription(Image, topic, lambda m, n=name: self._on_image(n, m), image_qos(), raw=True)
        self.create_subscription(JointState, "/joint_states", self._on_joints, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/current_pose", self._on_pose, qos_profile_sensor_data)
        self.create_subscription(String, "/safety_gate/status", self._on_gate, 10)
        self.create_subscription(String, "/recorder/status", self._on_recorder, 10)
        self.create_subscription(Float32MultiArray, "/vla/metrics", self._on_metrics, 10)
        self.create_subscription(Float32MultiArray, "/vla/action_chunk", lambda m: self.chunk_times.append(time.time()), 10)
        self.create_subscription(String, "/supervisor/command", lambda m: self.cmds.put(m.data), 10)

        from std_srvs.srv import Trigger
        from controller_manager_msgs.srv import ListControllers
        self.Trigger, self.ListControllers = Trigger, ListControllers
        self.reset_cli = self.create_client(Trigger, "/safety_gate/reset")
        self.lc_cli = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self._lc_pending = 0.0

        self.create_timer(0.1, self._process_commands)
        self.create_timer(0.5, self._publish_mode)
        self.create_timer(1.0, self._slow_checks)
        self.event(f"supervisor started: mode PAUSED, task '{task}'")

    # ------------------------------------------------------------------ inputs
    def event(self, text):
        with self.lock:
            self.events.appendleft(f"{time.strftime('%H:%M:%S')}  {text}")
        self.get_logger().info(text)

    def _on_image(self, name, raw):
        now = time.time()
        self.cam_hz[name].append(now)
        if now - self.t[name] < 0.1:                     # encode at most 10 pictures/s per camera for the page
            return
        rgb = parse_image(raw).rgb
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (480, int(480 * h / w)))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.lock:
                self.jpeg[name], self.t[name] = buf.tobytes(), now

    def _on_joints(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in JOINT_NAMES[:7]):
            with self.lock:
                self.q = [round(float(m.position[idx[n]]), 3) for n in JOINT_NAMES[:7]]
                self.t["joints"] = time.time()
        f = [m.position[idx[n]] for n in ("fr3_finger_joint1", "fr3_finger_joint2") if n in idx]
        if f:
            with self.lock:
                self.grip_mm = round(1000 * (sum(f) if len(f) == 2 else 2 * f[0]), 1)

    def _on_pose(self, m):
        p = m.pose.position
        with self.lock:
            self.tcp, self.t["pose"] = [round(p.x, 3), round(p.y, 3), round(p.z, 3)], time.time()

    def _on_gate(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            prev = self.gate.get("state")
            self.gate, self.t["gate"] = d, time.time()
        if d.get("state") != prev:
            self.event(f"gate {prev} -> {d.get('state')} {d.get('reason', '')}".strip())

    def _on_recorder(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            prev = self.recorder.get("last")
            self.recorder, self.t["recorder"] = d, time.time()
        if d.get("last") and d.get("last") != prev:
            self.event(f"recorder: {d['last']}")

    def _on_metrics(self, m):
        d = list(m.data)
        if len(d) >= 5:
            with self.lock:
                self.metrics = {"chunk": int(d[0]), "t_pre_ms": round(d[1]), "t_inf_ms": round(d[2]), "t_total_ms": round(d[3]),
                                "picture_age_ms": round(d[4])}
                self.t["metrics"] = time.time()

    # ------------------------------------------------------------------ mode logic
    def readiness(self):
        """Reasons VLA_ACTIVE is not allowed now (empty = allowed)."""
        now, why = time.time(), []
        with self.lock:
            gate, others = self.gate.get("state", "?"), [n for n in self.target_pose_pubs if not n.endswith(BRIDGE_NODE)]
            ages = {k: now - self.t[k] for k in ("wrist", "overhead", "joints")}
            nodes = list(self.nodes)
        if gate == "TRIPPED":
            why.append(f"gate TRIPPED ({self.gate.get('reason', '')}): reset it first")
        if others:
            why.append(f"{', '.join(others)} publishes /target_pose (VR tele-op?): stop it first")
        if not any(n.endswith(POLICY_NODE) for n in nodes):
            why.append("no policy node (vla_executor) running")
        for k, a in ages.items():
            if a > STALE_S:
                why.append(f"{k} {'never received' if a > 1e8 else f'stale ({a:.1f} s)'}")
        return why

    def set_mode(self, mode, why=""):
        if mode not in MODES:
            return
        if mode == "VLA_ACTIVE":
            blockers = self.readiness()
            if blockers:
                self.event("activate REFUSED: " + "; ".join(blockers))
                return
        with self.lock:
            prev, self.mode = self.mode, mode
        if prev != mode:
            self.event(f"mode {prev} -> {mode}" + (f" ({why})" if why else ""))
            self._publish_mode()

    def _publish_mode(self):
        with self.lock:
            mode, task = self.mode, self.task
        self.mode_pub.publish(String(data=mode))
        self.task_pub.publish(String(data=task))

    def _process_commands(self):
        while not self.cmds.empty():
            raw = self.cmds.get().strip()
            cmd = raw.lower()
            if cmd in ("pause", "stop_vla"):
                self.set_mode("PAUSED", "command")
            elif cmd == "activate":
                self.set_mode("VLA_ACTIVE", "command")
            elif cmd == "teleop":
                self.set_mode("TELEOP", "command")
            elif cmd.startswith("record_"):
                sub = cmd[len("record_"):]
                if sub in ("start", "stop", "discard", "toggle"):
                    self.rec_pub.publish(String(data=sub))
                    self.event(f"recorder command: {sub}")
            elif cmd == "reset_gate":
                if self.reset_cli.service_is_ready():
                    fut = self.reset_cli.call_async(self.Trigger.Request())
                    fut.add_done_callback(lambda f: self.event(f"gate reset: {f.result().message if f.result() else 'no answer'}"))
                else:
                    self.event("gate reset: /safety_gate/reset not available")
            elif cmd.startswith("task:"):
                text = raw[5:].strip()
                if text:
                    with self.lock:
                        self.task = text
                    self.event(f"task set: '{text}'")
                    self._publish_mode()
            elif cmd:
                self.event(f"unknown command '{raw}'")

    def _slow_checks(self):
        names = [f"{ns.rstrip('/')}/{n}" for n, ns in self.get_node_names_and_namespaces()]
        pubs = [i.node_namespace.rstrip("/") + "/" + i.node_name for i in self.get_publishers_info_by_topic("/target_pose")]
        with self.lock:
            self.nodes, self.target_pose_pubs, mode = names, pubs, self.mode
        if mode == "VLA_ACTIVE":                         # auto-pause
            blockers = self.readiness()
            if blockers:
                self.set_mode("PAUSED", "auto: " + "; ".join(blockers))
        if self.lc_cli.service_is_ready() and time.time() - self._lc_pending > 3.0:
            self._lc_pending = time.time()

            def done(f):
                self._lc_pending = 0.0
                try:
                    active = [c.name for c in f.result().controller if c.state == "active" and "broadcaster" not in c.name]
                    with self.lock:
                        self.controller = ", ".join(active) or "none"
                except Exception:  # noqa: BLE001
                    pass
            self.lc_cli.call_async(self.ListControllers.Request()).add_done_callback(done)

    # ------------------------------------------------------------------ status for the page
    def status(self):
        now = time.time()
        with self.lock:
            chunks = [t for t in self.chunk_times if now - t < 5.0]
            hz = {k: (len(v) - 1) / (v[-1] - v[0]) if len(v) > 2 and now - v[-1] < STALE_S else 0.0 for k, v in self.cam_hz.items()}
            d = {
                "mode": self.mode, "task": self.task, "gate": self.gate, "controller": self.controller,
                "cameras": {k: {"hz": round(hz[k], 1), "age_s": round(now - self.t[k], 2) if self.t[k] else None} for k in ("wrist", "overhead")},
                "joints": self.q, "joints_age_s": round(now - self.t["joints"], 2) if self.t["joints"] else None,
                "gripper_mm": self.grip_mm, "tcp": self.tcp,
                "policy": dict(self.metrics, chunk_hz=round(len(chunks) / 5.0, 1),
                               running=any(n.endswith(POLICY_NODE) for n in self.nodes),
                               age_s=round(now - self.t["metrics"], 1) if self.t["metrics"] else None),
                "bridge": {"running": any(n.endswith(BRIDGE_NODE) for n in self.nodes),
                           "publishing": any(n.endswith(BRIDGE_NODE) for n in self.target_pose_pubs)},
                "target_pose_publishers": self.target_pose_pubs,
                "vr_teleop": any("vr" in n.lower() for n in self.target_pose_pubs + self.nodes),
                "recorder": dict(self.recorder, alive=bool(self.t["recorder"]) and now - self.t["recorder"] < 3.0),
                "events": list(self.events),
            }
        d["activate_blockers"] = self.readiness()
        return d


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FR3 Supervisor</title><style>
:root{--bg:#f4f5f7;--card:#fff;--fg:#1c1f24;--mut:#6b7280;--line:#e3e5e8;--ok:#15803d;--warn:#b45309;--bad:#b91c1c;--acc:#1d4ed8}
@media (prefers-color-scheme:dark){:root{--bg:#121417;--card:#1b1e23;--fg:#e8eaed;--mut:#9aa0a6;--line:#2b2f36;--ok:#4ade80;--warn:#fbbf24;--bad:#f87171;--acc:#93b4ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--card)}
h1{font-size:16px;margin:0 12px 0 0}#mode{font-weight:700;font-size:18px;padding:4px 12px;border-radius:6px}
.PAUSED{background:#6b728022}.VLA_ACTIVE{background:#15803d33;color:var(--ok)}.TELEOP{background:#1d4ed833;color:var(--acc)}
button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.big{font-weight:700}button.stop{background:var(--bad);color:#fff;border-color:var(--bad)}button.go{border-color:var(--ok);color:var(--ok)}
button.rec{border-color:var(--bad);color:var(--bad)}button:disabled{opacity:.45;cursor:not-allowed}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.cams{display:grid;grid-template-columns:1fr 1fr;gap:8px}.cams img{width:100%;background:#000;border-radius:6px;aspect-ratio:16/10;object-fit:contain}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:10px}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:0 0 6px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px}.kv span:nth-child(odd){color:var(--mut)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}#events{font:12px ui-monospace,monospace;max-height:220px;overflow:auto;white-space:pre-wrap}
.row{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}input{font:inherit;padding:7px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);flex:1;min-width:200px}
#block{font-size:12px}</style></head><body>
<header><h1>FR3 Supervisor</h1><span id="mode" class="PAUSED">PAUSED</span>
<button class="stop big" onclick="cmd('pause')" title="Space">PAUSE</button>
<button class="go big" id="act" onclick="cmd('activate')">Activate VLA</button>
<button onclick="cmd('teleop')">Tele-op mode</button>
<span style="flex:1"></span>
<button class="rec" id="rs" onclick="cmd('record_start')">&#9679; Record</button>
<button onclick="cmd('record_stop')">Stop &amp; save</button>
<button onclick="cmd('record_discard')">Discard</button>
<button onclick="cmd('reset_gate')">Reset gate</button></header>
<main><section><div class="cams"><div><div class="card"><h2>Wrist (D405) <span id="cw"></span></h2><img src="/cam/wrist.mjpg" alt="wrist camera"></div></div>
<div><div class="card"><h2>Overhead (D435) <span id="co"></span></h2><img src="/cam/overhead.mjpg" alt="overhead camera"></div></div></div>
<div class="card"><h2>Task</h2><div class="row"><input id="task"><button onclick="cmd('task:'+document.getElementById('task').value)">Set task</button></div></div>
<div class="card"><h2>Events</h2><div id="events"></div></div></section>
<section><div class="card"><h2>Activation</h2><div id="block"></div></div>
<div class="card"><h2>Safety gate</h2><div class="kv" id="gate"></div></div>
<div class="card"><h2>Policy and bridge</h2><div class="kv" id="pol"></div></div>
<div class="card"><h2>Recorder</h2><div class="kv" id="rec"></div></div>
<div class="card"><h2>Robot</h2><div class="kv" id="rob"></div></div></section></main>
<script>
let typing=false;const T=document.getElementById('task');T.onfocus=()=>typing=true;T.onblur=()=>typing=false;
async function cmd(c){await fetch('/api/cmd',{method:'POST',body:c});poll()}
document.onkeydown=e=>{if(e.code==='Space'&&document.activeElement!==T){e.preventDefault();cmd('pause')}};
const kv=(el,rows)=>document.getElementById(el).innerHTML=rows.map(([k,v,c])=>`<span>${k}</span><span class="${c||''}">${v??'-'}</span>`).join('');
async function poll(){try{const s=await (await fetch('/api/status')).json();
const m=document.getElementById('mode');m.textContent=s.mode;m.className=s.mode;if(!typing)T.value=s.task;
const b=s.activate_blockers;document.getElementById('act').disabled=b.length>0;
document.getElementById('block').innerHTML=b.length?b.map(x=>`<div class="warn">&#9888; ${x}</div>`).join(''):'<span class="ok">ready to activate</span>';
document.getElementById('cw').textContent=`${s.cameras.wrist.hz} Hz`;document.getElementById('co').textContent=`${s.cameras.overhead.hz} Hz`;
const g=s.gate.state;kv('gate',[['state',g,g==='TRIPPED'?'bad':(g==='PASS'||g==='HOLD'?'ok':'warn')],['reason',s.gate.reason||''],['controller',s.controller],
 ['/target_pose from',(s.target_pose_publishers||[]).join(', ')||'nobody'],['VR tele-op',s.vr_teleop?'running':'not seen',s.vr_teleop?'warn':'']]);
const p=s.policy;kv('pol',[['policy node',p.running?'running':'not running',p.running?'ok':'bad'],['chunks',`${p.chunk_hz} /s`],['inference',p.t_inf_ms!=null?p.t_inf_ms+' ms':null],
 ['picture age',p.picture_age_ms!=null?p.picture_age_ms+' ms':null],['bridge',s.bridge.running?(s.bridge.publishing?'streaming':'idle (no publishers)'):'not running']]);
const r=s.recorder;kv('rec',[['state',r.alive?r.state:'not running',r.state==='RECORDING'?'bad':(r.alive?'ok':'warn')],['frames',r.state==='RECORDING'?`${r.frames} (${r.seconds} s)`:null],
 ['task',r.task],['episodes',r.episodes],['last',r.last],['warning',r.warning,'warn'],['dataset',r.dataset]]);
document.getElementById('rs').disabled=!r.alive||r.state==='RECORDING';
kv('rob',[['joints',s.joints?s.joints.join('  '):null],['gripper',s.gripper_mm!=null?s.gripper_mm+' mm':null],['TCP',s.tcp?s.tcp.join('  ')+' m':null],
 ['joint data age',s.joints_age_s!=null?s.joints_age_s+' s':'never',s.joints_age_s>1?'bad':'']]);
document.getElementById('events').textContent=s.events.join('\n');}catch(e){document.getElementById('block').innerHTML='<span class="bad">supervisor not reachable</span>'}}
setInterval(poll,500);poll();</script></body></html>"""


def serve(sup: Supervisor, port: int):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif self.path == "/api/status":
                self._send(200, "application/json", json.dumps(sup.status()).encode())
            elif self.path in ("/cam/wrist.mjpg", "/cam/overhead.mjpg"):
                name = "wrist" if "wrist" in self.path else "overhead"
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = None
                try:
                    while True:
                        with sup.lock:
                            jpg = sup.jpeg[name]
                        if jpg is not None and jpg is not last:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            last = jpg
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.path == "/api/cmd":
                body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)).decode("utf-8", "replace")
                sup.cmds.put(body)
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"not found")

    httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    sup.get_logger().info(f"supervisor page: http://localhost:{port}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--task", default=DEFAULT_TASK)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    sup = Supervisor(args.task)
    serve(sup, args.port)
    try:
        rclpy.spin(sup)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        sup.mode_pub.publish(String(data="PAUSED"))
        sup.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
