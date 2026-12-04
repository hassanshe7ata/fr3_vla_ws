"""Raw episode format (what the recorder writes) and its labelling into (state, action) pairs.

Design rule: the recorder stores RAW, timestamped measurements and commands; the labels a policy is
trained on (action = next joints, gripper = commanded open/close) are derived at conversion time.
Labelling choices can then change without re-recording in the lab.

Raw episode = episode_XXXXXX.npz + episode_XXXXXX.json (metadata), format RAW_FORMAT_VERSION:
  t             (N,)        float64  wall-clock time of each frame [s]
  overhead      (N,H,W,3)   uint8    RGB, letterboxed to the record size
  wrist         (N,H,W,3)   uint8
  q_arm         (N,7)       float32  measured arm joints [rad]
  gripper_meas  (N,)        float32  measured normalized gripper opening [0..1]
  gripper_cmd   (N,)        float32  last commanded opening (1 open / 0 closed), NaN = no command seen yet
  img_age       (N,2)       float32  age of the overhead / wrist image at frame time [s]
  target_pose   (N,7)       float32  teleop target (x y z qx qy qz qw) from /target_pose_safe, NaN if none
"""

import json
import os
import re

import numpy as np

from .config import GRIPPER_CALIBRATIONS, RAW_FORMAT_VERSION
from .motion import GripperHysteresis

RAW_KEYS = ("t", "overhead", "wrist", "q_arm", "gripper_meas", "gripper_cmd", "img_age", "target_pose")
_EP_RE = re.compile(r"^episode_(\d+)\.npz$")


def next_episode_index(out_dir: str) -> int:
    nums = [int(m.group(1)) for f in os.listdir(out_dir) if (m := _EP_RE.match(f))]
    return max(nums) + 1 if nums else 0


def write_raw_episode(out_dir: str, arrays: dict, meta: dict, index: int | None = None) -> str:
    """Write arrays + metadata atomically (tmp file + rename); returns the .npz path."""
    os.makedirs(out_dir, exist_ok=True)
    missing = [k for k in RAW_KEYS if k not in arrays]
    if missing:
        raise ValueError(f"raw episode is missing {missing}")
    idx = next_episode_index(out_dir) if index is None else index
    base = os.path.join(out_dir, f"episode_{idx:06d}")
    meta = dict(meta, format=RAW_FORMAT_VERSION, n_frames=int(len(arrays["t"])), episode_index=idx)
    tmp = base + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, base + ".npz")
    with open(base + ".json.tmp", "w") as f:
        json.dump(meta, f, indent=2, default=_json_default)
    os.replace(base + ".json.tmp", base + ".json")
    return base + ".npz"


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_raw_episode(path: str, legacy_calibration: str = "isaac_finray") -> tuple[dict, dict]:
    """Load a raw episode. Legacy (v1) recordings of the old recorder are converted on the fly:
    their gripper column was the raw fr3_finger_joint1 position in meters, and they had no timestamps."""
    d = dict(np.load(path, allow_pickle=False))
    meta_path = path[:-4] + ".json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if "q_arm" in d:
        return d, meta
    # ---- legacy v1: camera1 (overhead), camera2 (wrist), state (N, 8), action (N, 8), task, fps
    cal = GRIPPER_CALIBRATIONS[legacy_calibration]
    fps = float(d["fps"])
    n = len(d["state"])
    grip = np.array([cal.normalize(x) for x in d["state"][:, 7]], dtype=np.float32)
    arrays = {
        "t": np.arange(n, dtype=np.float64) / fps,
        "overhead": d["camera1"],
        "wrist": d["camera2"],
        "q_arm": d["state"][:, :7].astype(np.float32),
        "gripper_meas": grip,
        "gripper_cmd": np.full(n, np.nan, dtype=np.float32),
        "img_age": np.zeros((n, 2), dtype=np.float32),
        "target_pose": np.full((n, 7), np.nan, dtype=np.float32),
    }
    tasks = [str(x) for x in d["task"]] if "task" in d else ["unknown"]
    meta = {"format": "legacy_v1", "fps": fps, "task": tasks[0], "outcome": "unknown", "gripper_calibration": legacy_calibration,
            "warning": "legacy v1: timestamps synthesized, images stretched to 256x256"}
    return arrays, meta


def validate_episode(t: np.ndarray, fps: float, max_gap_frames: float = 2.5, min_frames: int = 15) -> list[str]:
    """Problems that make an episode unusable for a fixed-fps dataset (empty list = OK)."""
    problems = []
    if len(t) < min_frames:
        return [f"only {len(t)} frames (< {min_frames})"]
    dt = np.diff(t)
    if np.any(dt <= 0):
        problems.append("timestamps not strictly increasing")
    med = float(np.median(dt))
    if abs(med * fps - 1.0) > 0.10:
        problems.append(f"median frame period {med * 1000:.1f} ms does not match {fps:.1f} fps")
    worst = float(dt.max())
    if worst > max_gap_frames / fps:
        problems.append(f"gap of {worst * 1000:.0f} ms ({worst * fps:.1f} frames) at frame {int(dt.argmax())}")
    return problems


def label_episode(arrays: dict, action_offset: int = 1, gripper_lookahead: int = 5) -> tuple[np.ndarray, np.ndarray, str]:
    """Build (state (M, 8), action (M, 8)) with M = N - max(action_offset, gripper_lookahead used).

    state[t]  = [q_arm[t], gripper_meas[t]]
    action[t] = [q_arm[t + action_offset], gripper_cmd(t)]           when a gripper command was recorded
              = [q_arm[t + action_offset], binarized gripper_meas[t + lookahead]]   otherwise
    The arm label is the next measured joint position: the VLA output is executed by a joint
    trajectory controller, so it must learn joint positions the arm actually reached.
    """
    q = arrays["q_arm"].astype(np.float32)
    g_meas = arrays["gripper_meas"].astype(np.float32)
    g_cmd = arrays["gripper_cmd"].astype(np.float32)
    n = len(q)
    have_cmd = bool(np.any(np.isfinite(g_cmd)))

    if have_cmd:
        g_act = _forward_fill(g_cmd)
        # before the first command the gripper does what it measures (binarized)
        lead = ~np.isfinite(g_act)
        g_act[lead] = _binarize(g_meas)[lead]
        cut = action_offset
        source = "gripper_cmd"
    else:
        cut = max(action_offset, gripper_lookahead)
        fut = np.concatenate([g_meas[gripper_lookahead:], np.repeat(g_meas[-1:], gripper_lookahead)])
        g_act = _binarize(fut)
        source = f"measured+{gripper_lookahead}"

    m = n - cut
    if m <= 0:
        raise ValueError("episode too short to label")
    state = np.concatenate([q[:m], g_meas[:m, None]], axis=1)
    action = np.concatenate([q[action_offset : action_offset + m], g_act[:m, None]], axis=1)
    return state, action, source


def _forward_fill(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    last = np.nan
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = out[i]
        else:
            out[i] = last
    return out


def _binarize(opening: np.ndarray) -> np.ndarray:
    h = GripperHysteresis(min_interval_s=0.0)
    out = np.empty_like(opening)
    state = 1.0 if opening[0] >= 0.5 else 0.0
    for i, o in enumerate(opening):
        c = h.update(float(o), float(i))
        if c is not None:
            state = 0.0 if c else 1.0
        out[i] = state
    return out
