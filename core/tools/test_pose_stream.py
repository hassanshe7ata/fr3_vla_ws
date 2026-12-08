#!/usr/bin/env python3
"""Offline checks of vla_core.pose_stream (no ROS):  python3 core/tools/test_pose_stream.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.pose_stream import PoseStream, _q_to_rotvec, _qinv, _qmul, _rotvec_to_q  # noqa: E402

DT = 1 / 30
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS" if cond else "FAIL"), name, detail)


def plan(p0, v, n=40, rot=0.0):
    t = (np.arange(n) + 1) * DT
    P = np.array(p0) + np.outer(t, v)
    Q = np.array([_rotvec_to_q([0, 0, rot + 0.2 * ti]) for ti in t])
    return t, P, Q, np.zeros((n, 7)) + 0.1 * t[:, None]


s = PoseStream(seam_s=0.4)
s.add(0.0, *plan([0.4, 0.0, 0.2], [0.05, 0, 0]))
before = s.sample(0.30)
s.add(0.30, *plan([0.43, 0.02, 0.21], [0.05, 0, 0], rot=0.5))      # 2-3 cm and 0.5 rad off: a disagreeing chunk
after = s.sample(0.30)
check("no position jump at the switch", np.linalg.norm(after[0] - before[0]) < 1e-9, f"{np.linalg.norm(after[0] - before[0]):.2e} m")
ang = np.linalg.norm(_q_to_rotvec(_qmul(after[1], _qinv(before[1]))))
check("no orientation jump at the switch", ang < 1e-9, f"{ang:.2e} rad")
steps = [np.linalg.norm(s.sample(0.30 + (k + 1) * DT)[0] - s.sample(0.30 + k * DT)[0]) for k in range(20)]
check("smooth hand-over (no frame moves > 6 mm)", max(steps) < 0.006, f"max {max(steps) * 1000:.1f} mm/frame")
t, P, Q, J = plan([0.43, 0.02, 0.21], [0.05, 0, 0], rot=0.5)
late = s.sample(0.30 + 0.6)
e = 0.6
k = int(np.searchsorted(t, e))
a = (e - t[k - 1]) / (t[k] - t[k - 1])
want = (1 - a) * P[k - 1] + a * P[k]
check("offset gone after seam_s: the new plan is followed exactly", np.linalg.norm(late[0] - want) < 1e-9 and s.offset is None,
      f"{np.linalg.norm(late[0] - want):.2e} m")
r = PoseStream(seam_s=0.4)
r.add(0.0, [1e-3], [[0.5, 0.1, 0.3]], [[0, 0, 0, 1.0]], [np.zeros(7)])   # seeded with the measured pose (bridge restart)
r.add(0.0, *plan([0.52, 0.1, 0.3], [0, 0, 0]))
check("resume starts at the measured pose", np.linalg.norm(r.sample(0.0)[0] - [0.5, 0.1, 0.3]) < 1e-9)
print("POSE_STREAM_TESTS", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
