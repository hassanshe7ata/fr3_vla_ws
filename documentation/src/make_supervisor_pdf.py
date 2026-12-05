#!/usr/bin/env python3
"""Builds documentation/SUPERVISOR.pdf. Code blocks are read from the source files, so the PDF follows the code.

  dot -Tpng -Gdpi=200 documentation/src/supervisor_<name>.dot -o documentation/img/supervisor_<name>.png   (3 diagrams)
  python3 documentation/src/make_supervisor_pdf.py        (needs: pip install reportlab; a venv is enough)
"""
import ast
import datetime
import os
import sys
import textwrap

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IMG = os.path.join(REPO, "documentation", "img")
OUT = os.path.join(REPO, "documentation", "SUPERVISOR.pdf")
sys.path.insert(0, REPO)
from fr3_vla_core.supervision import SupervisorLimits  # noqa: E402

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
for name, f in [("Sans", "DejaVuSans.ttf"), ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Sans-Oblique", "DejaVuSans-Oblique.ttf"),
                ("Mono", "DejaVuSansMono.ttf"), ("Mono-Bold", "DejaVuSansMono-Bold.ttf")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONT_DIR, f)))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Oblique", boldItalic="Sans-Bold")

INK, MUTED, ACCENT, LINE, SHADE = (colors.HexColor(c) for c in ("#1d232b", "#5b6470", "#2563eb", "#d6dbe1", "#f4f6f9"))
S = {
    "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=22, leading=27, textColor=INK, spaceAfter=4),
    "sub": ParagraphStyle("sub", fontName="Sans", fontSize=11, leading=15, textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=15, leading=19, textColor=INK, spaceBefore=12, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=11.5, leading=15, textColor=ACCENT, spaceBefore=9, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Sans", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9.5, leading=13.5, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.3, leading=10.8, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Sans-Bold", fontSize=8.3, leading=10.8, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="Sans-Oblique", fontSize=8.5, leading=11, textColor=MUTED, alignment=TA_CENTER,
                          spaceBefore=3, spaceAfter=8),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=6.9, leading=8.6, textColor=INK, backColor=SHADE,
                           borderColor=LINE, borderWidth=0.5, borderPadding=5, leftIndent=5, rightIndent=5,
                           spaceBefore=4, spaceAfter=9),
    "cmd": ParagraphStyle("cmd", fontName="Mono", fontSize=8.2, leading=10.6, textColor=INK, backColor=SHADE,
                          borderColor=LINE, borderWidth=0.5, borderPadding=5, leftIndent=5, rightIndent=5,
                          spaceBefore=3, spaceAfter=8),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def code(text, style="code", width=None):
    width = width or (100 if style == "cmd" else 118)  # characters that fit the frame at each font size
    lines = []
    for ln in textwrap.dedent(text).rstrip().splitlines():
        while len(ln) > width:
            cut = ln.rfind(" ", 0, width)
            cut = cut if cut > width // 2 else width
            lines.append(ln[:cut])
            ln = " " * (len(ln) - len(ln.lstrip()) + 4) + ln[cut:].lstrip()
        lines.append(ln)
    return Preformatted("\n".join(lines), S[style])


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), S["cellh" if header and i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SHADE])]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), INK))
    t.setStyle(TableStyle(st))
    return t


def figure(name, max_w, max_h, caption):
    path = os.path.join(IMG, name)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    k = min(max_w / iw, max_h / ih)
    return KeepTogether([Image(path, width=iw * k, height=ih * k), P(caption, "cap")])


def source(path, qualname):
    """Exact source of a function / class (Class.method, or a nested function name) from a repo file."""
    text = open(os.path.join(REPO, path)).read()
    tree = ast.parse(text)
    parts = qualname.split(".")
    nodes = [tree]
    for part in parts:
        found = None
        for n in nodes:
            for c in ast.walk(n):
                if isinstance(c, (ast.FunctionDef, ast.ClassDef)) and c.name == part:
                    found = c
                    break
            if found:
                break
        if not found:
            raise KeyError(f"{qualname} not in {path}")
        nodes = [found]
    node = nodes[0]
    start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno)
    seg = "\n".join(text.splitlines()[start - 1:node.end_lineno])
    return seg, start, node.end_lineno


def code_block(path, qualname, title, explain):
    seg, a, b = source(path, qualname)
    brk = CondPageBreak(6 * cm)
    head = P(f"<b>{title}</b> &nbsp;<font color='#5b6470' size='8'>{path}:{a}-{b}</font>", "h2")
    return [brk, KeepTogether([head] + [P(e) for e in explain[:1]])] + [P(e) for e in explain[1:]] + [code(seg)]


# ------------------------------------------------------------------------------------------------ page layout
PW, PH = A4
LW, LH = landscape(A4)
M = 1.6 * cm


def decorate(canvas, doc):
    w, h = canvas._pagesize
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(M, h - 1.0 * cm, "FR3 VLA stack · Supervisor node")
    canvas.drawRightString(w - M, h - 1.0 * cm, "fr3_vla_ws · branch revision/vla-pipeline-hardening")
    canvas.drawRightString(w - M, 0.9 * cm, f"{doc.page}")
    canvas.setStrokeColor(LINE)
    canvas.line(M, h - 1.15 * cm, w - M, h - 1.15 * cm)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=1.6 * cm, bottomMargin=1.5 * cm,
                      title="VLA Supervisor Node", author="FR3 VLA team", subject="Supervisor node design and code")
doc.addPageTemplates([
    PageTemplate("P", [Frame(M, 1.5 * cm, PW - 2 * M, PH - 3.1 * cm, id="p")], onPage=decorate, pagesize=A4),
    PageTemplate("L", [Frame(M, 1.4 * cm, LW - 2 * M, LH - 3.0 * cm, id="l")], onPage=decorate, pagesize=landscape(A4)),
])
FW = PW - 2 * M          # portrait frame width
LFW, LFH = LW - 2 * M, LH - 3.0 * cm

lim = SupervisorLimits()
story = []

# ------------------------------------------------------------------------------------------------ 1. summary
story += [
    P("VLA Supervisor Node", "title"),
    P(f"Design, behaviour, code walkthrough and system integration · {datetime.date.today():%d %B %Y}", "sub"),
    P("1. What it is", "h1"),
    P("The supervisor is the single authority that decides whether the vision-language-action (VLA) policy may drive "
      "the FR3. The policy and the bridge only move the arm while the latched topic <font name='Mono'>/supervisor/mode</font> "
      "says <b>VLA_ACTIVE</b>; the supervisor is the one node that publishes it. It adds three things the other nodes "
      "cannot provide on their own: a human operator in the loop, checks across the whole system before the arm is "
      "handed over, and a watchdog that takes the arm back when any part of the chain fails."),
    *bullets([
        "<b>Owns the mode.</b> Starts in IDLE. Publishes VLA_ACTIVE only when every readiness check passes.",
        "<b>Watchdog.</b> While active, stale joint states, a frozen camera, a silent bridge, a policy that stops "
        "producing chunks, or a chunk the bridge had to reject force IDLE. The reason stays visible (latched fault) "
        "until the operator presses VLA ON again and the checks pass.",
        "<b>Adopts the terminal.</b> <font name='Mono'>vla mode on|off</font> and <font name='Mono'>vla stop</font> still "
        "work: an external OFF is honoured, an external ON goes through the same readiness checks.",
        "<b>Operator UI</b> on <font name='Mono'>http://localhost:8080</font>: VLA ON, STOP (also Space/Esc), the "
        "instruction, both camera images exactly as the policy receives them, joint angles, latency, bridge decisions, "
        "recorder status and an event log.",
        "<b>Defence in depth.</b> It does not replace the existing guards: the policy still refuses stale observations, "
        "the bridge still clamps/rejects chunks, and ASU-FR3's safety gate still checks every path.",
    ]),
    P("Files", "h2"),
    table([["File", "Role"],
           ["scripts/nodes/supervisor_node.py", "ROS node + HTTP server (the process)"],
           ["scripts/nodes/supervisor_ui.html", "the operator page (no external libraries, works offline)"],
           ["fr3_vla_core/supervision.py", "the rules: readiness() and watchdog(), pure functions, unit-tested"],
           ["tests/test_supervision.py", "rule tests (6)"],
           ["tests/test_pipeline_e2e.py :: test_supervisor_gates_on_and_stops_on_camera_loss",
            "the real node against the fake FR3 over HTTP"],
           ["scripts/launch/run_integrated_system.sh", "starts it with every stack (vla sim / rb / rr)"],
           ["scripts/launch/launch_realsense_cameras.sh", "starts a view-only instance on :8081 for camera checks"]],
          [7.8 * cm, FW - 7.8 * cm]),
]

# ------------------------------------------------------------------------------------------------ 2. how to open it
story += [
    P("2. Opening it", "h1"),
    P("It is started automatically with every stack. Open the page from any terminal with <font name='Mono'>vla sup</font> "
      "(or point a browser at the address). The page listens on localhost only."),
    code("""\
        # GPU-free closed loop (fake FR3, fake cameras, mock policy): own ROS domain 102
        ROS_DOMAIN_ID=102 VLA_HOST=1 vla sim          # or inside the container: ./start-vla.sh standalone, then vla sim
        vla sup                                        # opens http://localhost:8080
        # with ASU-FR3 (MuJoCo / Isaac on domain 100, real arm on 101):
        ./start-vla.sh mujoco   then   vla rb --robot crisp --cameras external --policy smolvla
        # standalone (any ROS 2 Jazzy shell):
        python3 scripts/nodes/supervisor_node.py [--port 8080] [--host 127.0.0.1] [--policy-grace 15]
                                                 [--no-stop-on-bridge-fault] [--view-only]""", "cmd"),
    P("Typical session: type the instruction and press <b>Send</b>; the readiness list turns green ('all checks pass'); "
      "press <b>VLA ON</b>. <b>STOP</b>, Space or Esc return to IDLE at any moment, also while typing. If the watchdog "
      "stops the run, a red banner gives the reason; fix it and press VLA ON again."),
    P("Only one controlling supervisor should run per ROS domain. A second instance for viewing only "
      "(<font name='Mono'>--view-only</font>, used by the camera launcher on port 8081) never publishes the mode or an "
      "instruction and hides the buttons."),
]

# ------------------------------------------------------------------------------------------------ 3. system diagram
story += [
    P("3. Where it sits in the system", "h1"),
    P("Figure 1 on the next page shows the data flow. The supervisor talks only to ROS topics and the ROS graph; it "
      "has no direct link to ASU-FR3, whose safety gate keeps checking every trajectory the bridge sends."),
    P("Interfaces", "h2"),
    table([["Topic / endpoint", "Type · QoS", "Direction", "Purpose"],
           ["/supervisor/mode", "std_msgs/String · reliable, transient-local (latched)", "publishes + subscribes",
            "IDLE / VLA_ACTIVE for the policy and the bridge; also listens to adopt external commands"],
           ["/vla/instruction", "std_msgs/String · latched", "publishes + subscribes", "task text typed in the UI; shows external instructions"],
           ["/camera/d435/color/image_raw, /camera/d405/color/image_rect_raw (+ image_raw)", "sensor_msgs/Image · best effort",
            "subscribes", "camera ages (health) and the JPEG preview; the same latch class the policy uses"],
           ["/joint_states, /isaac_joint_states", "sensor_msgs/JointState · best effort", "subscribes", "joint age, joint angles, gripper opening"],
           ["/vla/metrics", "std_msgs/Float32MultiArray", "subscribes", "[chunk id, image age, inference ms, obs→publish ms, length]: policy liveness"],
           ["/vla/bridge_status", "std_msgs/String (JSON, 2 Hz)", "subscribes", "bridge liveness and counters: dispatched, stale, rejected, malformed, refused_by_gate …"],
           ["/recorder/status", "std_msgs/String (JSON)", "subscribes", "shown in the UI (lab recording)"],
           ["/vla/action_chunk (graph only)", "publisher / subscriber counts", "graph query", "is a policy node / a bridge running at all"],
           ["HTTP GET /, /state, /cam/&lt;role&gt;.jpg", "127.0.0.1:8080", "serves", "page, JSON state (polled every 0.3 s), camera JPEGs (every 0.2 s)"],
           ["HTTP POST /api/on, /api/stop, /api/instruction", "JSON, header X-VLA-Supervisor: 1", "serves", "operator commands"]],
          [4.6 * cm, 4.2 * cm, 2.5 * cm, FW - 11.3 * cm]),
    NextPageTemplate("L"), PageBreak(),
    figure("supervisor_system.png", LFW, LFH - 2.2 * cm,
           "Figure 1. Data flow. Blue arrows: what the supervisor commands. Dashed: what it only observes. "
           "Solid grey: the control path that it gates."),
    NextPageTemplate("P"), PageBreak(),
]

# ------------------------------------------------------------------------------------------------ 4. behaviour
story += [
    P("4. Behaviour", "h1"),
    figure("supervisor_states.png", FW * 0.82, 9.5 * cm,
           "Figure 2. Mode state machine. The fault state is IDLE with the reason latched for the operator."),
    P("Readiness: all must hold before VLA ON", "h2"),
    table([["Check", "Limit", "Why"],
           ["arm joint states received and fresh", f"&lt; {lim.joint_max_age} s", "the bridge plans from the measured joints"],
           ["each camera role (overhead, wrist) fresh", f"&lt; {lim.camera_max_age} s", "the policy needs both images (it refuses images older than 0.2 s itself)"],
           ["an instruction is set", "non-empty", "SmolVLA is language-conditioned"],
           ["a policy node exists", "≥ 1 publisher on /vla/action_chunk", "otherwise ON would silently do nothing"],
           ["a bridge exists and reports", f"≥ 1 subscriber; status &lt; {lim.bridge_max_age} s", "nothing reaches the robot without it"]],
          [6.2 * cm, 4.6 * cm, FW - 10.8 * cm]),
    P("Watchdog: any of these while VLA_ACTIVE forces IDLE (checked at 10 Hz)", "h2"),
    table([["Fault", "Limit", "Notes"],
           ["arm joint states stale", f"&gt; {lim.joint_max_age} s", "robot driver / simulator stopped"],
           ["a camera stale", f"&gt; {lim.camera_max_age} s", "unplugged camera, crashed driver, renderer paused"],
           ["bridge status stale", f"&gt; {lim.bridge_max_age} s", "bridge crashed or hung"],
           ["policy silent", f"no chunk for &gt; {lim.policy_max_silence} s, after a {lim.policy_startup_grace:.0f} s start-up grace",
            "the first SmolVLA inference (CUDA warm-up) is slow; --policy-grace changes the grace"],
           ["bridge rejected / malformed / gate-refused a chunk", "any new one since ON",
            "the bridge already discarded that chunk; the run stops so a person looks at it (--no-stop-on-bridge-fault: count only)"]],
          [5.4 * cm, 5.4 * cm, FW - 10.8 * cm]),
    P("External commands", "h2"),
    P("Samples on <font name='Mono'>/supervisor/mode</font> cannot be told apart by publisher, so the rule is "
      "asymmetric and errs on the safe side. While the supervisor is ACTIVE, anything other than VLA_ACTIVE stops it, "
      "even a late echo of an old IDLE (at worst a spurious stop). While it is IDLE, VLA_ACTIVE is treated as an ON "
      "request through the readiness checks, except within 2 s of its own last VLA_ACTIVE: that is its own echo "
      "arriving after a STOP, and it must never re-arm the arm. A refused external ON is answered with IDLE at once."),
]

# ------------------------------------------------------------------------------------------------ 5. internals
story += [
    NextPageTemplate("L"), PageBreak(),
    P("5. Inside the node: threads and shared state", "h1"),
    figure("supervisor_threads.png", LFW, LFH - 5.0 * cm,
           "Figure 3. Three kinds of threads share one state object; every decision goes through request_on / request_stop."),
    P("ROS callbacks run in one background <font name='Mono'>SingleThreadedExecutor</font> (the same choice as the policy "
      "and the recorder: rclpy's multi-threaded executor showed GIL jitter). HTTP requests run in their own threads. "
      "Two locks protect the state: the inherited latch lock for images, joints, mode and instruction, and a re-entrant "
      "supervisor lock for the decision state, so request_on can be called from an HTTP thread or from a callback "
      "without deadlocking. Publishing never waits for subscribers, so holding the lock while publishing is safe."),
    NextPageTemplate("P"), PageBreak(),
]

# ------------------------------------------------------------------------------------------------ 6. code walkthrough
story.append(P("6. Code walkthrough", "h1"))
story.append(P("The blocks below are copied from the source when this PDF is built (path and line numbers in each "
               "heading), in the order a request travels through them."))
story += code_block("fr3_vla_core/supervision.py", "SupervisorLimits", "6.1 Limits and the health snapshot",
                    ["All thresholds in one frozen dataclass. They are rough, logical starting values, chosen relative to "
                     "the rates in the system (joints at 1 kHz, cameras at 30 Hz, bridge status at 2 Hz, chunks every "
                     "0.2-1 s); tune them after the first runs on the real stack."])
story += code_block("fr3_vla_core/supervision.py", "readiness", "6.2 readiness(): may the arm be handed over?",
                    ["A pure function of a Health snapshot: no ROS, no time source, no side effects, so every rule is "
                     "unit-tested. It returns human-readable problems; an empty list means ready. The same strings appear "
                     "in the UI's readiness list and in a refused ON."])
story += code_block("fr3_vla_core/supervision.py", "watchdog", "6.3 watchdog(): must the arm be taken back?",
                    ["Evaluated every 100 ms while active. The policy-silence rule uses the time since ON when no chunk "
                     "arrived yet, and only after the start-up grace. Bridge faults compare counters with their values at "
                     "ON, so old rejections never stop a new run, and a restarted bridge (counters lower) is not a fault."])
story += code_block("scripts/nodes/supervisor_node.py", "Supervisor.__init__", "6.4 Construction",
                    ["The supervisor <i>is</i> an ObservationLatch: it subscribes to the same camera and joint topics with "
                     "the same QoS as the policy, so 'healthy' means healthy for the policy. It then adds the bridge, "
                     "metrics and recorder subscriptions, the two latched publishers and a 10 Hz timer, and publishes IDLE "
                     "immediately: starting the supervisor can never start the arm."])
story += code_block("scripts/nodes/supervisor_node.py", "Supervisor._on_mode", "6.5 Adopting or refusing external commands",
                    ["The asymmetric rule from section 4. The base class call keeps the latch's own copy of the mode current."])
story += code_block("scripts/nodes/supervisor_node.py", "Supervisor.health", "6.6 Building the health snapshot",
                    ["Ages are computed against the wall clock at the moment of the check. The node counts on the ROS graph "
                     "tell whether a policy and a bridge exist even before they produce anything."])
story += code_block("scripts/nodes/supervisor_node.py", "Supervisor.request_on", "6.7 request_on(): the only way to VLA_ACTIVE",
                    ["Checks readiness first; on failure it records why and publishes IDLE (so an external VLA_ACTIVE does "
                     "not stand). On success it clears the latched fault, remembers the time and the bridge counters at "
                     "ON (the watchdog's reference), and publishes VLA_ACTIVE."])
story += code_block("scripts/nodes/supervisor_node.py", "Supervisor.request_stop", "6.8 request_stop(): always accepted",
                    ["No checks: stopping is always allowed. A watchdog stop passes fault=True, which latches the reason "
                     "for the UI banner."])
story += code_block("scripts/nodes/supervisor_node.py", "Supervisor._tick", "6.9 _tick(): the watchdog loop",
                    ["Copies what it needs under the lock, evaluates the rules outside it, and stops with all fault "
                     "reasons joined in one message."])
story += code_block("scripts/nodes/supervisor_node.py", "do_POST", "6.10 Operator commands over HTTP",
                    ["The custom header is a cheap guard against another web page in the same browser posting to "
                     "localhost: a cross-site request cannot carry it without a CORS pre-flight, which the server never "
                     "answers. Together with the localhost-only bind, nobody else can arm the robot."])
story += code_block("scripts/nodes/supervisor_node.py", "main", "6.11 Start-up and shutdown",
                    ["The ROS executor and the HTTP server run in background threads; the main thread waits for SIGINT / "
                     "SIGTERM, then publishes IDLE and waits 0.5 s for delivery before exiting, so a normal shutdown never "
                     "leaves the arm following the VLA."])

# ------------------------------------------------------------------------------------------------ 7. UI
story += [
    CondPageBreak(14 * cm),
    P("7. The operator page", "h1"),
    figure("supervisor_ui.jpg", FW, 11 * cm,
           "Figure 4. The supervisor during a GPU-free run (fake FR3, fake cameras, mock policy) right after VLA ON."),
    table([["Panel", "Shows"],
           ["Header", "mode badge, STOP (Space/Esc), VLA ON (enabled only when ready), time since ON; red banner = latched fault"],
           ["Instruction", "text box (Enter sends), the current instruction, the readiness list (red problems or 'all checks pass')"],
           ["Cameras", "both roles as the policy receives them (scaled to 424 px wide), refreshed at 5 Hz"],
           ["Health", "ages of joints, each camera and the bridge status; whether the policy and bridge nodes exist"],
           ["Policy and bridge", "last chunk and its age, inference and observation-to-publish latency, bridge counters and last reason, recorder state"],
           ["Arm", "joint angles in degrees and the normalized gripper opening (0 closed, 1 open)"],
           ["Events", "the last 40 decisions with time stamps (ON, refusals with reasons, STOP, faults)"]],
          [3.2 * cm, FW - 3.2 * cm]),
]

# ------------------------------------------------------------------------------------------------ 8. safety notes
story += [
    P("8. Design decisions and known limits", "h1"),
    *bullets([
        "<b>Fail-safe start.</b> Every node starts IDLE, and the supervisor publishes IDLE on start and on a normal exit.",
        "<b>Open item: supervisor crash.</b> If the process is killed (kill -9, power loss of that PC), its latched "
        "sample disappears but the policy and the bridge keep the last value they received. A heartbeat (the bridge "
        "stops when no supervisor sample arrived for ~1 s) closes this gap; it changes the bridge and is left for a "
        "decision. Until then: the hardware E-stop and ASU-FR3's safety gate remain the last line.",
        "<b>Terminal commands race the supervisor briefly.</b> A refused external <font name='Mono'>vla mode on</font> "
        "reaches the policy and the bridge a few milliseconds before the supervisor's IDLE; no chunk can be produced in "
        "that time (inference takes ≥ 150 ms). With the supervisor running, prefer the page.",
        "<b>One controller per domain.</b> Two controlling supervisors on one ROS domain would fight over the mode; "
        "extra instances must use --view-only.",
        "<b>Thresholds are first estimates</b> (section 6.1), to be tuned with the real stack.",
        "<b>Not a safety-rated function.</b> It improves operation and catches software faults; it is not a substitute "
        "for the robot's certified stop functions.",
    ]),
    P("9. Verification", "h1"),
    *bullets([
        "<font name='Mono'>tests/test_supervision.py</font>: readiness for each missing piece, watchdog quiet on a healthy "
        "run, stale inputs, policy silence only after the grace, bridge rejections (and the disable switch, and "
        "restarted-bridge counters).",
        "<font name='Mono'>test_supervisor_gates_on_and_stops_on_camera_loss</font>: the real node with the fake FR3, "
        "fake cameras, bridge and mock policy. IDLE at start; a POST without the header is refused; ON is accepted when "
        "ready and chunks reach the robot; when the cameras stop, the watchdog latches a camera fault, the robot stops "
        "receiving goals and stands still; ON and an external VLA_ACTIVE are both refused while the camera is missing.",
        "Manual run on this PC (Figure 4): instruction, VLA ON, 16 chunks dispatched with 0 stale and 0 rejected, "
        "then STOP with the Space key.",
        "Not yet run against ASU-FR3's live stack or the real robot.",
    ]),
]

doc.build(story)
print(OUT)
