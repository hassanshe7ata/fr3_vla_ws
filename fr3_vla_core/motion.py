"""ROS-free trajectory logic of the bridge: timing, delay compensation, seam blending, safety limiting.

All functions are pure (numpy in, numpy out) so they are unit-tested without ROS or a GPU.
Convention: a chunk is an (H, 8) array; row k is the target at  t_obs + k / f_exec  (wall-clock seconds).
Columns 0..6 are arm joints [rad], column 7 is the normalized gripper opening [0, 1].
"""

from dataclasses import dataclass
import math

import numpy as np

from .config import SafetyLimits


def choose_stamp(header_t: float, recv_t: float, max_skew: float = 0.5) -> float:
    """Pick the observation time of a sensor message (wall clock, seconds).

    Real RealSense stamps are system time and better than the reception time; Isaac Sim stamps are
    simulation time (seconds since Play) and must not be compared with wall clock. A header stamp is
    trusted only if it is close to, and not after, the reception time.
    """
    if header_t > 0.0 and -0.05 <= recv_t - header_t <= max_skew:
        return header_t
    return recv_t


def first_future_index(t_obs: float, t_now: float, f_exec_hz: float) -> int:
    """Index of the first chunk row whose time is not in the past (never execute stale targets)."""
    return max(0, int(math.ceil((t_now - t_obs) * f_exec_hz - 1e-9)))


@dataclass
class TimedTrajectory:
    """A trajectory with absolute timing: row k is the target at t0 + k * dt."""

    t0: float
    dt: float
    q: np.ndarray  # (N, D)

    def sample(self, t: float) -> np.ndarray | None:
        """Linear interpolation at absolute time t; None outside the trajectory."""
        if len(self.q) == 0:
            return None
        s = (t - self.t0) / self.dt
        eps = 1e-6  # float error of (t0 + k*dt - t0) / dt
        if s < -eps or s > len(self.q) - 1 + eps:
            return None
        s = min(max(s, 0.0), len(self.q) - 1)
        i = int(math.floor(s))
        if i >= len(self.q) - 1:
            return self.q[-1].copy()
        a = s - i
        return (1.0 - a) * self.q[i] + a * self.q[i + 1]

    def hold_sample(self, t: float) -> np.ndarray | None:
        """Like sample(), but holds the last point after the end (what a trajectory controller does)."""
        if len(self.q) == 0 or t < self.t0:
            return None
        return self.sample(min(t, self.t0 + (len(self.q) - 1) * self.dt))


def cosine_blend(prev: TimedTrajectory | None, new: TimedTrajectory, steps: int) -> tuple[np.ndarray, int]:
    """Blend the first `steps` rows of `new` from the previously dispatched trajectory, sampled at the
    same absolute times (C1-smooth seam). Rows where `prev` is undefined are taken from `new`."""
    q = new.q.copy()
    if prev is None or steps <= 0:
        return q, 0
    m = min(steps, len(q))
    n_blended = 0
    for k in range(m):
        p = prev.sample(new.t0 + k * new.dt)
        if p is None:
            break
        w = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (m + 1)))
        q[k] = (1.0 - w) * p + w * q[k]
        n_blended += 1
    return q, n_blended


@dataclass
class LimitReport:
    ok: bool
    reason: str = ""
    start_deviation: float = 0.0
    clamped_range: bool = False
    rate_limited: bool = False


def limit_arm_trajectory(
    arm: np.ndarray, q_meas: np.ndarray, f_exec_hz: float, limits: SafetyLimits, q_start: np.ndarray | None = None,
    handover_tol: np.ndarray | float | None = None,
) -> tuple[np.ndarray, LimitReport]:
    """Make an arm trajectory (N, 7) safe to execute from the measured joints q_meas (7,).

    1. reject non-finite values;
    2. reject if the first point is further than max_start_deviation from the measured joints
       (the model is predicting from a wrong state; executing would be a lunge);
    3. clamp every point into [lower + margin, upper - margin];
    4. rate-limit point to point, starting from q_start, so no segment exceeds speed_fraction x vmax.
       q_start is the reference the controller is executing right now (seamless hand-over between
       chunks); it is only used when every joint is within handover_tol of the measured joints,
       otherwise q_meas is used. Default tolerance keeps the first segment, measured from q_meas the
       way the CRISP gate checks it, below 0.6 x vmax.
       Ramping from the measured joints while the controller tracks a reference that leads them makes
       the target jump back by the tracking lag at every chunk (seen in the stream-mode e2e test).
    """
    arm = np.asarray(arm, dtype=np.float64)
    q_meas = np.asarray(q_meas, dtype=np.float64)
    if arm.ndim != 2 or arm.shape[1] != 7 or len(arm) == 0:
        return arm, LimitReport(False, f"bad arm trajectory shape {arm.shape}")
    if not np.all(np.isfinite(arm)):
        return arm, LimitReport(False, "non-finite values in chunk")
    if q_meas.shape != (7,) or not np.all(np.isfinite(q_meas)):
        return arm, LimitReport(False, "no valid measured joint state")

    dev = float(np.max(np.abs(arm[0] - q_meas)))
    if dev > limits.max_start_deviation:
        return arm, LimitReport(False, f"first point {dev:.3f} rad from measured joints (> {limits.max_start_deviation})", dev)

    lo, hi = limits.q_min(), limits.q_max()
    clamped = np.clip(arm, lo, hi)
    clamped_range = bool(np.any(clamped != arm))

    step = limits.max_step(f_exec_hz)
    out = np.empty_like(clamped)
    prev = q_meas.copy()  # if the arm is outside the margin, the ramp leads it back in at the speed limit
    if handover_tol is None:
        handover_tol = max(0.0, 0.6 - limits.speed_fraction) * limits.vmax / float(f_exec_hz)
    if q_start is not None and np.all(np.isfinite(q_start)) and np.all(np.abs(q_start - q_meas) <= handover_tol):
        prev = np.asarray(q_start, dtype=np.float64).copy()
    rate_limited = False
    for k in range(len(clamped)):
        delta = clamped[k] - prev
        lim = np.clip(delta, -step, step)
        if np.any(lim != delta):
            rate_limited = True
        prev = prev + lim
        out[k] = prev
    return out, LimitReport(True, "", dev, clamped_range, rate_limited)


class GripperHysteresis:
    """Turns the continuous normalized gripper opening into open/close commands without chatter."""

    def __init__(self, close_below: float = 0.35, open_above: float = 0.65, min_interval_s: float = 0.5):
        assert 0.0 <= close_below < open_above <= 1.0
        self.close_below = close_below
        self.open_above = open_above
        self.min_interval_s = min_interval_s
        self.closed: bool | None = None
        self._t_last = -1e9

    def update(self, opening: float, t: float) -> bool | None:
        """Returns the new command (True = close, False = open) when it changes, else None."""
        want = self.closed
        if opening < self.close_below:
            want = True
        elif opening > self.open_above:
            want = False
        if want is None or want == self.closed:
            return None
        if self.closed is not None and t - self._t_last < self.min_interval_s:
            return None
        self.closed = want
        self._t_last = t
        return want
