"""Supervisor rules: when may the VLA drive the arm, and when must it be stopped. Pure functions (unit-tested).

The supervisor node (scripts/nodes/supervisor_node.py) owns /supervisor/mode. It feeds these functions with what it
sees on the ROS graph and acts on the result:
  readiness(...)  -> problems that REFUSE a switch to VLA_ACTIVE (operator ON button or an external `vla mode on`)
  watchdog(...)   -> faults that FORCE IDLE while VLA_ACTIVE; the fault stays latched until the operator presses ON again
                     and readiness passes.
Defence in depth: the policy node already refuses stale observations and the bridge clamps or rejects chunks; the
supervisor adds the system-level view (a dead policy, a silent bridge, repeated rejections) and a human in the loop.
"""
from dataclasses import dataclass

COUNTED_BRIDGE_FAULTS = ("rejected", "malformed", "refused_by_gate")


@dataclass(frozen=True)
class SupervisorLimits:
    joint_max_age: float = 0.5        # s, arm joint states
    camera_max_age: float = 1.0       # s, each camera role (the policy itself refuses images older than 0.2 s)
    bridge_max_age: float = 2.0       # s, bridge status is published at 2 Hz
    policy_max_silence: float = 3.0   # s without a new chunk while active (inference is ~0.15-1 s)
    policy_startup_grace: float = 15.0  # s after ON before a silent policy is a fault (first SmolVLA call is slow)
    stop_on_bridge_fault: bool = True  # a rejected / malformed / gate-refused chunk stops the run


@dataclass
class Health:
    """What the supervisor node observed, as ages in seconds (None = never received)."""
    joint_age: float | None
    camera_ages: dict            # role -> age | None
    bridge_age: float | None
    instruction: str | None
    policy_nodes: int            # publishers on /vla/action_chunk
    bridge_nodes: int            # subscribers on /vla/action_chunk


def _age_problem(name, age, limit):
    if age is None:
        return f"no {name} received"
    if age > limit:
        return f"{name} stale ({age:.1f} s > {limit:.1f} s)"
    return None


def readiness(h: Health, lim: SupervisorLimits = SupervisorLimits()) -> list:
    """Everything that must hold before the arm may be handed to the VLA. Empty list = ready."""
    probs = [_age_problem("arm joint states", h.joint_age, lim.joint_max_age)]
    probs += [_age_problem(f"{role} camera image", age, lim.camera_max_age) for role, age in sorted(h.camera_ages.items())]
    if not (h.instruction or "").strip():
        probs.append("no instruction (type one, or: vla instruct \"...\")")
    if h.policy_nodes < 1:
        probs.append("policy node not running (no publisher on /vla/action_chunk)")
    if h.bridge_nodes < 1:
        probs.append("bridge not running (no subscriber on /vla/action_chunk)")
    probs.append(_age_problem("bridge status", h.bridge_age, lim.bridge_max_age))
    return [p for p in probs if p]


def watchdog(h: Health, active_for: float, last_chunk_age: float | None, bridge_stats: dict, bridge_stats_at_on: dict,
             lim: SupervisorLimits = SupervisorLimits()) -> list:
    """Faults while VLA_ACTIVE. Empty list = keep running.

    active_for       seconds since the switch to VLA_ACTIVE
    last_chunk_age   seconds since the last /vla/metrics message (None = no chunk since ON)
    bridge_stats     latest /vla/bridge_status counters; bridge_stats_at_on the counters at the switch to ON
    """
    faults = [_age_problem("arm joint states", h.joint_age, lim.joint_max_age)]
    faults += [_age_problem(f"{role} camera image", age, lim.camera_max_age) for role, age in sorted(h.camera_ages.items())]
    faults.append(_age_problem("bridge status", h.bridge_age, lim.bridge_max_age))
    if active_for > lim.policy_startup_grace:
        silence = active_for if last_chunk_age is None else min(last_chunk_age, active_for)
        if silence > lim.policy_max_silence:
            faults.append(f"policy produced no chunk for {silence:.1f} s")
    if lim.stop_on_bridge_fault:
        for k in COUNTED_BRIDGE_FAULTS:
            new = int(bridge_stats.get(k, 0)) - int(bridge_stats_at_on.get(k, 0))
            if new > 0:
                reason = bridge_stats.get("last_reason") or ""
                faults.append(f"bridge {k.replace('_', ' ')} {new} chunk(s)" + (f": {reason}" if reason else ""))
    return [f for f in faults if f]
