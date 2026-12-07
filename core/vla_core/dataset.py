"""Append FR3 episodes to ONE local LeRobotDataset v3.0 (created on first use, resumed afterwards). Shared by sim and reality.

Features come from vla_core.schema: observation.state (8), action (8), observation.images.overhead / .wrist (video), task.
Videos (mp4), no stored raw images.
"""
from pathlib import Path

import numpy as np

from .schema import FPS, IMAGE_SIZE, JOINT_NAMES, STATE_DIM, VIDEO_KEYS


def features(image_shape=(*IMAGE_SIZE, 3), joint_names=JOINT_NAMES, state_dim=STATE_DIM):
    names = ["height", "width", "channels"]
    return {
        "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": list(joint_names)},
        "action": {"dtype": "float32", "shape": (state_dim,), "names": list(joint_names)},
        VIDEO_KEYS["overhead"]: {"dtype": "video", "shape": tuple(image_shape), "names": names},
        VIDEO_KEYS["wrist"]: {"dtype": "video", "shape": tuple(image_shape), "names": names},
    }


def open_dataset(root, repo_id, fps=FPS, image_shape=(*IMAGE_SIZE, 3)):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    if (root / "meta" / "info.json").exists():
        return LeRobotDataset.resume(repo_id=repo_id, root=root)
    return LeRobotDataset.create(repo_id=repo_id, fps=int(round(fps)), root=root, robot_type="fr3",
                                 features=features(image_shape), use_videos=True)


def check_arrays(states, actions, overhead, wrist):
    """Raise ValueError unless the episode arrays have the shapes and dtypes the schema demands (both recorders call this)."""
    n = len(states)
    if states.shape != (n, STATE_DIM) or actions.shape != (n, STATE_DIM):
        raise ValueError(f"state/action must be ({n}, {STATE_DIM}), got {states.shape} / {actions.shape}")
    for name, a in (("overhead", overhead), ("wrist", wrist)):
        if a.shape != (n, *IMAGE_SIZE, 3) or a.dtype != np.uint8:
            raise ValueError(f"{name} must be uint8 ({n}, {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}, 3), got {a.dtype} {a.shape}")
    if not (np.isfinite(states).all() and np.isfinite(actions).all()):
        raise ValueError("state/action contain NaN or inf")


def append_episode(ds, states, actions, overhead, wrist, task):
    """states, actions (N,8) float32; overhead, wrist (N,*IMAGE_SIZE,3) uint8 (letterboxed by resize_rgb); task str. Returns the number of frames."""
    check_arrays(states, actions, overhead, wrist)
    for t in range(len(states)):
        ds.add_frame({"observation.state": states[t].astype(np.float32), "action": actions[t].astype(np.float32),
                      VIDEO_KEYS["overhead"]: overhead[t], VIDEO_KEYS["wrist"]: wrist[t], "task": task})
    ds.save_episode()
    return len(states)
