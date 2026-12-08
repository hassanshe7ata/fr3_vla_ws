"""Seam-free streaming of a chunked Cartesian plan (used by vla_bridge_node --mode cartesian). Pure numpy, testable offline.

Every new chunk is a fresh plan (times, positions, quaternions xyzw, joints), already delay-compensated by the bridge. Switching to it
directly makes the streamed target STEP from what is being commanded now to the new plan's first pose: with policy noise and picture
delays that changes from chunk to chunk, consecutive chunks disagree by 1-3 cm, so the hand (and the wrist camera on it) jerks 2-5 times a
second. Here the new plan takes over with its own shape at once, plus the mismatch at the switch as an offset that fades to zero over
`seam_s` with a smoothstep (position and orientation): the target is continuous, its velocity changes gradually, and the policy's plan
is followed exactly once the offset has faded.

    s = PoseStream(seam_s=0.4)
    s.add(t_now, times, P, Q, J)       # times: seconds from t_now of each plan point (first one > 0)
    p, q, j = s.sample(t)              # target for time t (holds the last point after the plan ends)
"""
import numpy as np


def _qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def _qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _q_to_rotvec(q):
    q = q if q[3] >= 0 else -q
    s = np.linalg.norm(q[:3])
    if s < 1e-12:
        return np.zeros(3)
    return q[:3] / s * 2.0 * np.arctan2(s, q[3])


def _rotvec_to_q(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.r_[v / a * np.sin(a / 2), np.cos(a / 2)]


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10 + u * (-15 + 6 * u))      # quintic: zero velocity and acceleration at both ends


class PoseStream:
    def __init__(self, seam_s=0.4):
        self.seam_s = float(seam_s)
        self.plan = None              # (t0, times, P, Q, J)
        self.offset = None            # (t0, dp, dr rotvec, dj)

    def _plan_at(self, t):
        t0, ts, P, Q, J = self.plan
        e = t - t0
        if e <= ts[0]:                # before the first point: hold it (its offset makes the start continuous)
            return P[0], Q[0], J[0]
        if e >= ts[-1]:
            return P[-1], Q[-1], J[-1]
        k = int(np.searchsorted(ts, e))
        a = (e - ts[k - 1]) / max(ts[k] - ts[k - 1], 1e-9)
        q0, q1 = Q[k - 1], Q[k] if np.dot(Q[k - 1], Q[k]) >= 0 else -Q[k]
        q = (1 - a) * q0 + a * q1
        return (1 - a) * P[k - 1] + a * P[k], q / np.linalg.norm(q), (1 - a) * J[k - 1] + a * J[k]

    def sample(self, t):
        if self.plan is None:
            return None
        p, q, j = self._plan_at(t)
        if self.offset is not None:
            t0, dp, dr, dj = self.offset
            w = 1.0 - _smoothstep((t - t0) / self.seam_s) if self.seam_s > 0 else 0.0
            if w <= 0.0:
                self.offset = None
            else:
                p, j = p + w * dp, j + w * dj
                q = _qmul(_rotvec_to_q(w * dr), q)
        return p, q / np.linalg.norm(q), j

    def add(self, t_now, times, P, Q, J):
        current = self.sample(t_now)                          # what is commanded now (incl. any offset still fading)
        Q = np.array(Q, float)
        for i in range(1, len(Q)):                            # one quaternion hemisphere along the plan
            if np.dot(Q[i], Q[i - 1]) < 0:
                Q[i] = -Q[i]
        self.plan = (float(t_now), np.asarray(times, float), np.asarray(P, float), Q, np.asarray(J, float))
        if current is None:
            self.offset = None
            return
        p_new, q_new, j_new = self._plan_at(t_now)
        p_cur, q_cur, j_cur = current
        if np.dot(q_cur, q_new) < 0:
            q_new = -q_new
        self.offset = (float(t_now), p_cur - p_new, _q_to_rotvec(_qmul(q_cur, _qinv(q_new))), j_cur - j_new)
