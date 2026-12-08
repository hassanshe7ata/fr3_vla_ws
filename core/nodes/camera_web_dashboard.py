#!/usr/bin/env python3
"""FR3 dashboard and supervisor: one web page (http://localhost:8080) that shows the system and the only node that decides who may move the arm.

  python3 core/nodes/camera_web_dashboard.py [--port 8080] [--task "..."] [--display-only]

LOWEST PRIORITY BY DESIGN: it subscribes to no camera, joint-state or pose stream (those would be extra copies of 1 MB / 1 kHz data on
the machine that runs the policy and the recorder). It reads only:
  /vla/preview/wrist, /vla/preview/overhead   CompressedImage 512x512 JPEG, <= 2 Hz (vla_core/preview.py): from the policy node the exact
                                              pictures the model was given; from the recorder the recorded / latest pictures
  /vla/input_status   1 Hz JSON from the policy node and the recorder: camera and joint ages and rates, joints, gripper
  /vla/metrics, /vla/action_chunk (policy speed), /safety_gate/status, /recorder/status, controller_manager (active controller, 3 s)

Modes (/supervisor/mode, republished at 2 Hz; starts PAUSED; --display-only publishes nothing, for core/launch --test):
  PAUSED      the policy infers nothing, the bridge releases its publishers
  VLA_ACTIVE  the policy drives the arm. Refused while: the gate is TRIPPED, another node publishes /target_pose (VR tele-op), no policy node
              (vla_executor) runs, or the policy's camera / joint inputs are stale (> 1 s). Drops to PAUSED by itself when any of these appears.
  TELEOP      the VR tele-op drives the arm (ASU-FR3 ./fr3 vr); the VLA stack stays silent. Recording works in every mode.
It publishes the task on /vla/instruction (1 Hz), sends /recorder/command and calls /safety_gate/reset.
Commands from anywhere (VR left-controller relay reality/tools/vr_buttons_relay.py, scripts): /supervisor/command std_msgs/String
  pause | activate | teleop | record_toggle | record_start | record_stop | record_discard | reset_gate | task:<text>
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

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray, String

from vla_core.preview import TOPICS as PREVIEW_TOPICS
from vla_core.schema import DEFAULT_TASK

MODES = ("PAUSED", "VLA_ACTIVE", "TELEOP")
STALE_S = 1.0
POLICY_NODE, BRIDGE_NODE = "vla_executor", "vla_crisp_bridge"


class Dashboard(Node):
    def __init__(self, task: str, display_only: bool = False):
        super().__init__("camera_web_dashboard")
        self.display_only = display_only
        self.lock = threading.Lock()
        self.mode, self.task = "PAUSED", task
        self.cmds: "queue.Queue[str]" = queue.Queue()
        self.events = deque(maxlen=40)
        self.jpeg = {"wrist": None, "overhead": None}
        self.preview_t = {"wrist": deque(maxlen=10), "overhead": deque(maxlen=10)}
        self.preview_src = {"wrist": "", "overhead": ""}
        self.inputs, self.t_inputs = {}, {}                  # per source ("policy", "recorder"): last /vla/input_status and its arrival
        self.gate, self.t_gate = {"state": "?", "reason": ""}, 0.0
        self.recorder, self.t_recorder = {"state": "not running"}, 0.0
        self.metrics, self.t_metrics = {}, 0.0
        self.chunk_times = deque(maxlen=50)
        self.controller = "?"
        self.target_pose_pubs, self.nodes = [], []

        if not display_only:
            self.mode_pub = self.create_publisher(String, "/supervisor/mode", 10)
            self.task_pub = self.create_publisher(String, "/vla/instruction", 10)
            self.rec_pub = self.create_publisher(String, "/recorder/command", 10)
            self.create_subscription(String, "/supervisor/command", lambda m: self.cmds.put(m.data), 10)
            self.create_timer(0.1, self._process_commands)
            self.create_timer(0.5, self._publish_mode)
        else:
            self.create_subscription(String, "/supervisor/mode", lambda m: setattr(self, "mode", m.data), 10)
        for key, topic in PREVIEW_TOPICS.items():
            self.create_subscription(CompressedImage, topic, lambda m, k=key: self._on_preview(k, m), 2)
        self.create_subscription(String, "/vla/input_status", self._on_inputs, 10)
        self.create_subscription(String, "/safety_gate/status", self._on_gate, 10)
        self.create_subscription(String, "/recorder/status", self._on_recorder, 10)
        self.create_subscription(Float32MultiArray, "/vla/metrics", self._on_metrics, 10)
        self.create_subscription(Float32MultiArray, "/vla/action_chunk", lambda m: self.chunk_times.append(time.time()), 10)

        from controller_manager_msgs.srv import ListControllers
        from std_srvs.srv import Trigger
        self.Trigger, self.ListControllers = Trigger, ListControllers
        self.reset_cli = self.create_client(Trigger, "/safety_gate/reset")
        self.lc_cli = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self._lc_pending = 0.0
        self.create_timer(1.0, self._slow_checks)
        self.event(f"dashboard started: mode {'(display only)' if display_only else 'PAUSED'}, task '{task}'")

    # ------------------------------------------------------------------ inputs
    def event(self, text):
        with self.lock:
            self.events.appendleft(f"{time.strftime('%H:%M:%S')}  {text}")
        self.get_logger().info(text)

    def _on_preview(self, key, m):
        with self.lock:
            self.jpeg[key] = bytes(m.data)
            self.preview_t[key].append(time.time())
            self.preview_src[key] = m.header.frame_id

    def _on_inputs(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self.inputs[d.get("source", "?")], self.t_inputs[d.get("source", "?")] = d, time.time()

    def _on_gate(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            prev = self.gate.get("state")
            self.gate, self.t_gate = d, time.time()
        if d.get("state") != prev:
            self.event(f"gate {prev} -> {d.get('state')} {d.get('reason', '')}".strip())

    def _on_recorder(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            prev = self.recorder.get("last")
            self.recorder, self.t_recorder = d, time.time()
        if d.get("last") and d.get("last") != prev:
            self.event(f"recorder: {d['last']}")

    def _on_metrics(self, m):
        d = list(m.data)
        if len(d) >= 5:
            with self.lock:
                self.metrics = {"chunk": int(d[0]), "t_pre_ms": round(d[1]), "t_inf_ms": round(d[2]), "t_total_ms": round(d[3]),
                                "picture_age_ms": round(d[4])}
                self.t_metrics = time.time()

    # ------------------------------------------------------------------ mode logic
    def _policy_inputs(self):
        """The policy node's own view of its inputs (None if it is not reporting)."""
        with self.lock:
            d, t = self.inputs.get("policy"), self.t_inputs.get("policy", 0.0)
        return d if d is not None and time.time() - t < 3.0 else None

    def readiness(self):
        why = []
        with self.lock:
            gate, others = self.gate.get("state", "?"), [n for n in self.target_pose_pubs if not n.endswith(BRIDGE_NODE)]
            nodes = list(self.nodes)
        if gate == "TRIPPED":
            why.append(f"gate TRIPPED ({self.gate.get('reason', '')}): reset it first")
        if others:
            why.append(f"{', '.join(others)} publishes /target_pose (VR tele-op?): stop it first")
        if not any(n.endswith(POLICY_NODE) for n in nodes):
            why.append("no policy node (vla_executor) running")
        inp = self._policy_inputs()
        if inp is None:
            why.append("policy inputs not reported (/vla/input_status)")
        else:
            for k in ("wrist_age_s", "overhead_age_s", "joints_age_s"):
                a = inp.get(k)
                if a is None or a > STALE_S:
                    why.append(f"policy {k[:-6]} {'never received' if a is None else f'stale ({a:.1f} s)'}")
        return why

    def set_mode(self, mode, why=""):
        if mode not in MODES or self.display_only:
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
                    self.reset_cli.call_async(self.Trigger.Request()).add_done_callback(
                        lambda f: self.event(f"gate reset: {f.result().message if f.result() else 'no answer'}"))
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
        if mode == "VLA_ACTIVE" and not self.display_only:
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
            inputs = {k: dict(v, age_s=round(now - self.t_inputs[k], 1)) for k, v in self.inputs.items() if now - self.t_inputs[k] < 10}
            src = inputs.get("policy") or inputs.get("recorder") or {}
            prev = {k: {"hz": round((len(v) - 1) / (v[-1] - v[0]), 1) if len(v) > 2 and now - v[-1] < 3 else 0.0,
                        "source": self.preview_src[k]} for k, v in self.preview_t.items()}
            d = {
                "mode": self.mode, "display_only": self.display_only, "task": self.task, "gate": self.gate, "controller": self.controller,
                "preview": prev, "inputs": inputs,
                "cameras": {"wrist": {"hz": src.get("wrist_hz"), "age_s": src.get("wrist_age_s")},
                            "overhead": {"hz": src.get("overhead_hz"), "age_s": src.get("overhead_age_s")}},
                "joints": src.get("joints"), "joints_age_s": src.get("joints_age_s"), "gripper_mm": src.get("gripper_mm"),
                "policy": dict(self.metrics, chunk_hz=round(len(chunks) / 5.0, 1),
                               running=any(n.endswith(POLICY_NODE) for n in self.nodes),
                               age_s=round(now - self.t_metrics, 1) if self.t_metrics else None),
                "bridge": {"running": any(n.endswith(BRIDGE_NODE) for n in self.nodes),
                           "publishing": any(n.endswith(BRIDGE_NODE) for n in self.target_pose_pubs)},
                "target_pose_publishers": self.target_pose_pubs,
                "vr_teleop": any("vr" in n.lower() for n in self.target_pose_pubs + self.nodes),
                "recorder": dict(self.recorder, alive=bool(self.t_recorder) and now - self.t_recorder < 3.0),
                "events": list(self.events),
            }
        d["activate_blockers"] = self.readiness()
        return d


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FR3 Dashboard</title><style>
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
.cams{display:grid;grid-template-columns:1fr 1fr;gap:8px}.cams img{width:100%;background:#000;border-radius:6px;aspect-ratio:1/1;object-fit:contain}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:10px}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:0 0 6px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px}.kv span:nth-child(odd){color:var(--mut)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}#events{font:12px ui-monospace,monospace;max-height:220px;overflow:auto;white-space:pre-wrap}
.row{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}input{font:inherit;padding:7px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);flex:1;min-width:200px}
#block{font-size:12px}.note{color:var(--mut);font-size:12px}</style></head><body>
<header><h1>FR3 Dashboard</h1><span id="mode" class="PAUSED">PAUSED</span>
<button class="stop big" onclick="cmd('pause')" title="Space">PAUSE</button>
<button class="go big" id="act" onclick="cmd('activate')">Activate VLA</button>
<button onclick="cmd('teleop')">Tele-op mode</button>
<span style="flex:1"></span>
<button class="rec" id="rs" onclick="cmd('record_start')">&#9679; Record</button>
<button onclick="cmd('record_stop')">Stop &amp; save</button>
<button onclick="cmd('record_discard')">Discard</button>
<button onclick="cmd('reset_gate')">Reset gate</button></header>
<main><section><div class="cams"><div><div class="card"><h2>Wrist (D405) <span id="cw"></span></h2><img src="/stream/wrist" alt="wrist camera preview"></div></div>
<div><div class="card"><h2>Overhead (D435) <span id="co"></span></h2><img src="/stream/overhead" alt="overhead camera preview"></div></div></div>
<div class="note">Previews: the 512x512 pictures the policy / recorder actually use, at most 2 per second (not the raw cameras).</div>
<div class="card"><h2>Task</h2><div class="row"><input id="task"><button onclick="cmd('task:'+document.getElementById('task').value)">Set task</button></div></div>
<div class="card"><h2>Events</h2><div id="events"></div></div></section>
<section><div class="card"><h2>Activation</h2><div id="block"></div></div>
<div class="card"><h2>Safety gate</h2><div class="kv" id="gate"></div></div>
<div class="card"><h2>Policy inputs and bridge</h2><div class="kv" id="pol"></div></div>
<div class="card"><h2>Recorder</h2><div class="kv" id="rec"></div></div>
<div class="card"><h2>Robot</h2><div class="kv" id="rob"></div></div></section></main>
<script>
let typing=false;const T=document.getElementById('task');T.onfocus=()=>typing=true;T.onblur=()=>typing=false;
async function cmd(c){await fetch('/api/cmd',{method:'POST',body:c});poll()}
document.onkeydown=e=>{if(e.code==='Space'&&document.activeElement!==T){e.preventDefault();cmd('pause')}};
const kv=(el,rows)=>document.getElementById(el).innerHTML=rows.map(([k,v,c])=>`<span>${k}</span><span class="${c||''}">${v??'-'}</span>`).join('');
const age=a=>a==null?'never':a+' s';
async function poll(){try{const s=await (await fetch('/api/status')).json();
const m=document.getElementById('mode');m.textContent=s.mode+(s.display_only?' (display only)':'');m.className=s.mode;if(!typing)T.value=s.task;
const b=s.activate_blockers;document.getElementById('act').disabled=b.length>0||s.display_only;
document.getElementById('block').innerHTML=b.length?b.map(x=>`<div class="warn">&#9888; ${x}</div>`).join(''):'<span class="ok">ready to activate</span>';
document.getElementById('cw').textContent=`preview ${s.preview.wrist.hz}/s ${s.preview.wrist.source}`;document.getElementById('co').textContent=`preview ${s.preview.overhead.hz}/s ${s.preview.overhead.source}`;
const g=s.gate.state;kv('gate',[['state',g,g==='TRIPPED'?'bad':(g==='PASS'||g==='HOLD'?'ok':'warn')],['reason',s.gate.reason||''],['controller',s.controller],
 ['/target_pose from',(s.target_pose_publishers||[]).join(', ')||'nobody'],['VR tele-op',s.vr_teleop?'running':'not seen',s.vr_teleop?'warn':'']]);
const p=s.policy,c=s.cameras;kv('pol',[['policy node',p.running?'running':'not running',p.running?'ok':'bad'],
 ['wrist camera',c.wrist.hz!=null?`${c.wrist.hz} Hz, ${age(c.wrist.age_s)} old`:null,c.wrist.age_s>1?'bad':''],
 ['overhead camera',c.overhead.hz!=null?`${c.overhead.hz} Hz, ${age(c.overhead.age_s)} old`:null,c.overhead.age_s>1?'bad':''],
 ['chunks',`${p.chunk_hz} /s`],['inference',p.t_inf_ms!=null?p.t_inf_ms+' ms':null],['picture age',p.picture_age_ms!=null?p.picture_age_ms+' ms':null],
 ['bridge',s.bridge.running?(s.bridge.publishing?'streaming':'idle (no publishers)'):'not running']]);
const r=s.recorder;kv('rec',[['state',r.alive?r.state:'not running',r.state==='RECORDING'?'bad':(r.alive?'ok':'warn')],['frames',r.state==='RECORDING'?`${r.frames} (${r.seconds} s)`:null],
 ['task',r.task],['episodes',r.episodes],['last',r.last],['warning',r.warning,'warn'],['dataset',r.dataset]]);
document.getElementById('rs').disabled=!r.alive||r.state==='RECORDING'||s.display_only;
kv('rob',[['joints',s.joints?s.joints.join('  '):null],['gripper',s.gripper_mm!=null?s.gripper_mm+' mm':null],['joint data age',age(s.joints_age_s),s.joints_age_s>1?'bad':'']]);
document.getElementById('events').textContent=s.events.join('\n');}catch(e){document.getElementById('block').innerHTML='<span class="bad">dashboard not reachable</span>'}}
setInterval(poll,500);poll();</script></body></html>"""


def serve(dash: Dashboard, port: int):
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
                self._send(200, "application/json", json.dumps(dash.status()).encode())
            elif self.path.startswith("/stream/"):
                key = {"wrist": "wrist", "d405": "wrist", "overhead": "overhead", "d435": "overhead"}.get(self.path.split("/")[-1])
                if key is None:
                    return self._send(404, "text/plain", b"not found")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = None
                try:
                    while True:
                        with dash.lock:
                            jpg = dash.jpeg[key]
                        if jpg is not None and jpg is not last:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            last = jpg
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.path == "/api/cmd" and not dash.display_only:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)).decode("utf-8", "replace")
                dash.cmds.put(body)
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"not found")

    httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    dash.get_logger().info(f"dashboard: http://localhost:{port}")


def main():
    ap = argparse.ArgumentParser(description="FR3 dashboard and supervisor")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--display-only", action="store_true", help="show only: publish no mode / task (core/launch --test, where the tester sets them)")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    dash = Dashboard(args.task, display_only=args.display_only)
    serve(dash, args.port)
    try:
        rclpy.spin(dash)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if not dash.display_only:
            dash.mode_pub.publish(String(data="PAUSED"))
        dash.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
