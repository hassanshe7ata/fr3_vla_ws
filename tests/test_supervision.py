"""Supervisor rules (fr3_vla_core/supervision.py): when ON is refused and when the watchdog forces IDLE."""
from fr3_vla_core.supervision import Health, SupervisorLimits, readiness, watchdog


def healthy(**kw):
    h = dict(joint_age=0.01, camera_ages={"overhead": 0.03, "wrist": 0.03}, bridge_age=0.3,
             instruction="insert the peg", policy_nodes=1, bridge_nodes=1)
    h.update(kw)
    return Health(**h)


def test_ready_when_everything_is_fresh():
    assert readiness(healthy()) == []


def test_on_refused_for_each_missing_piece():
    assert any("arm joint states" in p for p in readiness(healthy(joint_age=None)))
    assert any("wrist camera image stale" in p for p in readiness(healthy(camera_ages={"overhead": 0.03, "wrist": 2.0})))
    assert any("no instruction" in p for p in readiness(healthy(instruction="  ")))
    assert any("policy node" in p for p in readiness(healthy(policy_nodes=0)))
    assert any("bridge not running" in p for p in readiness(healthy(bridge_nodes=0)))
    assert any("bridge status" in p for p in readiness(healthy(bridge_age=None)))


def test_watchdog_quiet_on_a_healthy_run():
    assert watchdog(healthy(), active_for=30, last_chunk_age=0.2, bridge_stats={"rejected": 2}, bridge_stats_at_on={"rejected": 2}) == []


def test_watchdog_stale_inputs():
    f = watchdog(healthy(joint_age=0.8, camera_ages={"overhead": 1.5, "wrist": 0.03}), 30, 0.2, {}, {})
    assert any("arm joint states stale" in x for x in f) and any("overhead camera" in x for x in f)


def test_silent_policy_only_after_the_startup_grace():
    lim = SupervisorLimits(policy_startup_grace=15, policy_max_silence=3)
    assert watchdog(healthy(), active_for=10, last_chunk_age=None, bridge_stats={}, bridge_stats_at_on={}, lim=lim) == []
    assert watchdog(healthy(), active_for=20, last_chunk_age=None, bridge_stats={}, bridge_stats_at_on={}, lim=lim)
    assert watchdog(healthy(), active_for=40, last_chunk_age=5.0, bridge_stats={}, bridge_stats_at_on={}, lim=lim)
    assert watchdog(healthy(), active_for=40, last_chunk_age=1.0, bridge_stats={}, bridge_stats_at_on={}, lim=lim) == []


def test_new_bridge_rejections_stop_the_run_unless_disabled():
    stats = {"rejected": 3, "malformed": 0, "refused_by_gate": 0, "last_reason": "lunge 0.6 rad"}
    f = watchdog(healthy(), 30, 0.2, stats, {"rejected": 2})
    assert f == ["bridge rejected 1 chunk(s): lunge 0.6 rad"]
    assert watchdog(healthy(), 30, 0.2, stats, {"rejected": 2}, SupervisorLimits(stop_on_bridge_fault=False)) == []
    # counters lower than at ON (bridge restarted) are not faults
    assert watchdog(healthy(), 30, 0.2, {"rejected": 0}, {"rejected": 5}) == []
