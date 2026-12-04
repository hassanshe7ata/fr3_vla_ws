"""Unit tests of the ROS-free core (no GPU, no ROS needed except the last section)."""

import numpy as np
import pytest

from fr3_vla_core.config import ACTION_NAMES, GRIPPER_CALIBRATIONS, JOINT_LOWER, JOINT_UPPER, READY_Q, SafetyLimits
from fr3_vla_core.episode import label_episode, load_raw_episode, validate_episode, write_raw_episode
from fr3_vla_core.imaging import imgmsg_to_rgb, letterbox
from fr3_vla_core.motion import (GripperHysteresis, TimedTrajectory, choose_stamp, cosine_blend, first_future_index,
                                 limit_arm_trajectory)
from fr3_vla_core.policy import MockPolicy, Observation, resolve_camera_map

F = 30.0
L = SafetyLimits()


# ---------------------------------------------------------------- timing
def test_choose_stamp_trusts_plausible_header_only():
    now = 1_700_000_000.0
    assert choose_stamp(now - 0.03, now) == now - 0.03  # real camera stamp
    assert choose_stamp(12.5, now) == now  # Isaac sim time -> reception time
    assert choose_stamp(now + 2.0, now) == now  # stamp from the future
    assert choose_stamp(now - 5.0, now) == now  # implausibly old -> clock problem


def test_first_future_index_never_points_to_the_past():
    t_obs = 100.0
    for age in np.linspace(0, 1.5, 97):
        d = first_future_index(t_obs, t_obs + age, F)
        assert t_obs + d / F >= t_obs + age - 1e-9
        assert t_obs + (d - 1) / F < t_obs + age or d == 0


# ---------------------------------------------------------------- safety limiter
def test_limiter_accepts_and_preserves_slow_trajectory():
    arm = READY_Q + np.linspace(0, 0.1, 40)[:, None] * np.ones(7)  # 0.0025 rad/step = 0.077 rad/s
    out, rep = limit_arm_trajectory(arm, READY_Q, F, L)
    assert rep.ok and not rep.rate_limited and not rep.clamped_range
    np.testing.assert_allclose(out, arm)


def test_limiter_rejects_lunge_and_bad_values():
    _, rep = limit_arm_trajectory(np.tile(READY_Q + 0.5, (10, 1)), READY_Q, F, L)
    assert not rep.ok and "rad from measured" in rep.reason
    bad = np.tile(READY_Q, (10, 1))
    bad[3, 2] = np.nan
    assert not limit_arm_trajectory(bad, READY_Q, F, L)[1].ok
    assert not limit_arm_trajectory(np.tile(READY_Q, (10, 1)), np.full(7, np.nan), F, L)[1].ok


def test_limiter_bounds_speed_from_measured_state_and_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q_meas = READY_Q + rng.normal(0, 0.3, 7)
        arm = q_meas + np.cumsum(rng.normal(0, 0.08, (50, 7)), axis=0)  # wild: up to ~2.4 rad/s per joint
        arm[0] = q_meas + rng.uniform(-0.2, 0.2, 7)
        out, rep = limit_arm_trajectory(arm, q_meas, F, L)
        assert rep.ok
        steps = np.abs(np.diff(np.vstack([q_meas, out]), axis=0)) * F  # rad/s, including measured -> first point
        assert np.all(steps <= L.speed_fraction * L.vmax + 1e-9)
        # every point ends inside range - margin unless it is still ramping back from a measured state outside it
        inside = np.all((out >= L.q_min() - 1e-9) & (out <= L.q_max() + 1e-9), axis=1)
        assert inside[-1] or not np.all((q_meas >= L.q_min()) & (q_meas <= L.q_max()))


def test_limiter_keeps_joint4_below_its_negative_upper_limit():
    arm = np.tile(READY_Q, (50, 1))
    arm[:, 3] = np.linspace(READY_Q[3], 0.3, 50)  # model asks joint 4 past -0.1518
    out, rep = limit_arm_trajectory(arm, READY_Q, F, L)
    assert rep.ok and rep.clamped_range
    assert out[:, 3].max() <= JOINT_UPPER[3] - L.joint_margin + 1e-12


def test_limiter_hands_over_from_executing_reference():
    q_meas = READY_Q.copy()
    ref_now = q_meas + 0.015  # controller reference leads the arm (tracking lag)
    arm = np.tile(ref_now + 0.001, (20, 1))  # new chunk continues where the reference is
    out_meas, _ = limit_arm_trajectory(arm, q_meas, F, L)
    out_ref, _ = limit_arm_trajectory(arm, q_meas, F, L, q_start=ref_now)
    assert np.max(np.abs(out_ref[0] - ref_now)) < 0.002  # seamless
    gate_bound = 0.6 * L.vmax / F
    assert np.all(np.abs(out_ref[0] - q_meas) <= gate_bound + 1e-12)  # still fine for the gate's check from q_meas
    far = q_meas + 0.2  # reference far from the arm: not trusted, ramp from the measured joints
    out_far, _ = limit_arm_trajectory(arm, q_meas, F, L, q_start=far)
    np.testing.assert_allclose(out_far, out_meas)


def test_bridge_limits_are_inside_the_crisp_gate():
    assert L.speed_fraction < 0.70 and L.joint_margin >= 0.10 and L.max_start_deviation <= 0.25


# ---------------------------------------------------------------- blending
def test_cosine_blend_is_continuous_at_the_seam():
    dt = 1 / F
    prev = TimedTrajectory(0.0, dt, np.tile(np.zeros(7), (50, 1)))
    new = TimedTrajectory(0.5, dt, np.tile(np.full(7, 0.2), (40, 1)))  # disagrees by 0.2 rad
    out, n = cosine_blend(prev, new, 8)
    assert n == 8
    assert abs(out[0, 0] - 0.0) < 0.2 * 0.15  # starts near the old trajectory
    np.testing.assert_allclose(out[8:], new.q[8:])
    assert np.all(np.diff(out[:10, 0]) >= -1e-12)  # monotone transition, no overshoot


def test_blend_without_overlap_is_identity():
    dt = 1 / F
    prev = TimedTrajectory(0.0, dt, np.zeros((10, 7)))
    new = TimedTrajectory(5.0, dt, np.ones((10, 7)))
    out, n = cosine_blend(prev, new, 8)
    assert n == 0
    np.testing.assert_allclose(out, new.q)


def test_timed_trajectory_sampling():
    tr = TimedTrajectory(10.0, 0.1, np.arange(5, dtype=float)[:, None] * np.ones((1, 7)))
    assert tr.sample(9.9) is None and tr.sample(10.45) is None  # before / after
    assert tr.sample(10.25)[0] == pytest.approx(2.5)
    assert tr.hold_sample(99.0)[0] == 4.0


# ---------------------------------------------------------------- gripper
def test_gripper_calibrations_agree_on_meaning():
    for cal in GRIPPER_CALIBRATIONS.values():
        assert cal.normalize(cal.open) == 1.0 and cal.normalize(cal.closed) == 0.0
        assert cal.normalize(cal.denormalize(0.3)) == pytest.approx(0.3)


def test_gripper_hysteresis_no_chatter():
    h = GripperHysteresis(min_interval_s=0.5)
    noisy = 0.5 + 0.1 * np.sin(np.arange(200))  # hovers around the middle: never crosses a threshold
    assert all(h.update(x, i * 0.033) is None for i, x in enumerate(noisy))
    assert h.update(0.1, 10.0) is True  # close
    assert h.update(0.9, 10.1) is None  # too soon to reopen
    assert h.update(0.9, 10.7) is False  # open


# ---------------------------------------------------------------- images
def test_letterbox_keeps_aspect_and_size():
    img = np.zeros((480, 848, 3), np.uint8)
    img[:, :, 0] = 255
    out = letterbox(img, (240, 320))
    assert out.shape == (240, 320, 3)
    assert out[0, 0, 0] == 0 and out[120, 160, 0] == 255  # padded top/bottom, content in the middle


def test_imgmsg_decoding_handles_bgr_and_row_padding():
    h, w = 2, 3
    bgr = np.array([[[1, 2, 3]] * w] * h, np.uint8)
    step = w * 3 + 4  # padded rows
    data = b"".join(bgr[r].tobytes() + b"\0" * 4 for r in range(h))
    rgb = imgmsg_to_rgb(h, w, "bgr8", data, step)
    assert rgb.shape == (2, 3, 3) and tuple(rgb[0, 0]) == (3, 2, 1)
    with pytest.raises(ValueError):
        imgmsg_to_rgb(h, w, "16UC1", data)


# ---------------------------------------------------------------- camera mapping
def test_camera_map_by_name_never_by_order():
    keys = ["observation.images.wrist", "observation.images.overhead"]  # reversed order on purpose
    m, extra = resolve_camera_map(keys, {})
    assert m == {"overhead": "observation.images.overhead", "wrist": "observation.images.wrist"} and extra == []
    with pytest.raises(ValueError):
        resolve_camera_map(["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"], {})
    m, extra = resolve_camera_map(["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"],
                                  {"overhead": "observation.images.camera1", "wrist": "observation.images.camera2"})
    assert extra == ["observation.images.camera3"]


# ---------------------------------------------------------------- mock policy
def test_mock_policy_starts_at_state_and_is_smooth():
    pol = MockPolicy(latency_s=0.0)
    state = np.concatenate([READY_Q + 0.05, [1.0]]).astype(np.float32)
    ch = pol.infer(Observation({}, state, "insert the peg", 1000.0))
    assert ch.shape == (50, len(ACTION_NAMES))
    assert np.max(np.abs(ch[0, :7] - state[:7])) < 0.02
    out, rep = limit_arm_trajectory(ch[:, :7], state[:7], F, L)
    assert rep.ok and not rep.clamped_range


# ---------------------------------------------------------------- episodes
def _fake_episode(n=90, fps=30.0, with_cmd=True):
    t = 1000.0 + np.arange(n) / fps
    q = READY_Q[None, :] + 0.1 * np.sin(np.arange(n) / 10.0)[:, None]
    meas = np.clip(1.0 - np.maximum(0, np.arange(n) - 40) / 20.0, 0, 1)  # closes from frame 40 to 60
    cmd = np.where(np.arange(n) >= 38, 0.0, 1.0) if with_cmd else np.full(n, np.nan)
    return {"t": t, "overhead": np.zeros((n, 24, 32, 3), np.uint8), "wrist": np.zeros((n, 24, 32, 3), np.uint8),
            "q_arm": q.astype(np.float32), "gripper_meas": meas.astype(np.float32), "gripper_cmd": cmd.astype(np.float32),
            "img_age": np.zeros((n, 2), np.float32), "target_pose": np.full((n, 7), np.nan, np.float32)}


def test_labels_use_next_joints_and_commanded_gripper():
    ep = _fake_episode()
    state, action, src = label_episode(ep)
    assert src == "gripper_cmd" and len(state) == len(action) == 89
    np.testing.assert_allclose(action[:, :7], ep["q_arm"][1:90])
    assert action[37, 7] == 1.0 and action[38, 7] == 0.0  # the command, not the slower measured fingers
    np.testing.assert_allclose(state[:, 7], ep["gripper_meas"][:89])


def test_labels_fallback_to_measured_lookahead():
    state, action, src = label_episode(_fake_episode(with_cmd=False), gripper_lookahead=5)
    assert src.startswith("measured") and len(action) == 85
    assert action[0, 7] == 1.0 and action[-1, 7] == 0.0


def test_validate_detects_gaps_and_wrong_rate():
    t = np.arange(100) / 30.0
    assert validate_episode(t, 30.0) == []
    t_gap = t.copy()
    t_gap[50:] += 0.2
    assert any("gap" in p for p in validate_episode(t_gap, 30.0))
    assert any("does not match" in p for p in validate_episode(np.arange(100) / 15.0, 30.0))


def test_raw_episode_roundtrip_and_legacy(tmp_path):
    ep = _fake_episode()
    path = write_raw_episode(str(tmp_path), ep, {"task": "t", "fps": 30.0, "outcome": "success"})
    a, meta = load_raw_episode(path)
    assert meta["n_frames"] == 90 and meta["format"] == "fr3_vla_raw_v2"
    np.testing.assert_array_equal(a["q_arm"], ep["q_arm"])
    assert write_raw_episode(str(tmp_path), ep, {}).endswith("episode_000001.npz")
    # legacy v1 file from the old recorder (raw finger metres, Isaac calibration, no timestamps)
    n = 40
    st = np.zeros((n, 8), np.float32)
    st[:, 7] = 0.0185
    np.savez(tmp_path / "old.npz", camera1=np.zeros((n, 4, 4, 3), np.uint8), camera2=np.zeros((n, 4, 4, 3), np.uint8),
             state=st, action=st, task=np.array(["x"] * n), fps=np.array(30.0))
    a, meta = load_raw_episode(str(tmp_path / "old.npz"))
    assert meta["format"] == "legacy_v1" and np.all(a["gripper_meas"] == 1.0)


# ---------------------------------------------------------------- ROS message contract
def test_chunk_message_roundtrip_and_validation():
    pytest.importorskip("trajectory_msgs")
    from fr3_vla_core.ros_io import chunk_to_msg, msg_to_chunk

    ch = np.random.default_rng(1).normal(size=(50, 8))
    t_obs = 1_764_800_000.123456
    msg = chunk_to_msg(ch, t_obs, F, 42)
    cid, t, dt, back = msg_to_chunk(msg)
    assert cid == 42 and abs(t - t_obs) < 1e-6 and dt == pytest.approx(1 / F)  # full precision (old float32 header: ~ms)
    np.testing.assert_allclose(back, ch)
    msg.joint_names = list(reversed(msg.joint_names))  # reordered names are mapped by name
    for p in msg.points:
        p.positions = list(reversed(p.positions))
    np.testing.assert_allclose(msg_to_chunk(msg)[3], ch)
    msg.joint_names = msg.joint_names[:-1]
    with pytest.raises(ValueError):
        msg_to_chunk(msg)


def test_joint_cache_keeps_gripper_from_other_topic():
    pytest.importorskip("sensor_msgs")
    from sensor_msgs.msg import JointState

    from fr3_vla_core.config import ARM_JOINT_NAMES, FINGER_JOINT_NAMES
    from fr3_vla_core.ros_io import JointStateCache

    c = JointStateCache()
    isaac = JointState(name=ARM_JOINT_NAMES + FINGER_JOINT_NAMES, position=list(READY_Q) + [-0.0215, -0.0215])
    arm_only = JointState(name=list(ARM_JOINT_NAMES), position=list(READY_Q + 0.01))
    c.update("/isaac_joint_states", isaac, 1.0)
    c.update("/joint_states", arm_only, 1.1)  # the old latch reset the gripper to 0 m here
    q, _, g, _ = c.get()
    assert g == 0.0 and q[0] == pytest.approx(0.01)
    partial = JointState(name=ARM_JOINT_NAMES[:6] + FINGER_JOINT_NAMES, position=[0.0] * 8)
    c.update("/joint_states", partial, 1.2)  # 6 arm joints: must NOT be accepted as an arm state
    assert c.get()[0][0] == pytest.approx(0.01)
