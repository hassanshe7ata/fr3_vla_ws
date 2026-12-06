"""Append FR3 episodes to ONE local LeRobotDataset v3.0 (created on first use, resumed afterwards).

Same features as vla_lib/commands/convert_dataset.py: observation.state (8), action (8), observation.images.overhead (D435),
observation.images.wrist (D405), task. Videos (mp4), no stored raw images.
"""
from pathlib import Path

import numpy as np

JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)] + ["fr3_finger_joint1"]


def open_dataset(root, repo_id, fps, image_shape=(256, 256, 3)):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    if (root / "meta" / "info.json").exists():
        return LeRobotDataset.resume(repo_id=repo_id, root=root)
    features = {
        "observation.state": {"dtype": "float32", "shape": (8,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (8,), "names": JOINT_NAMES},
        "observation.images.overhead": {"dtype": "video", "shape": tuple(image_shape), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": tuple(image_shape), "names": ["height", "width", "channels"]},
    }
    return LeRobotDataset.create(repo_id=repo_id, fps=int(round(fps)), root=root, robot_type="fr3", features=features, use_videos=True)


def append_episode(ds, states, actions, overhead, wrist, task):
    """states, actions (N,8) float32; overhead, wrist (N,H,W,3) uint8; task str. Returns the number of frames."""
    for t in range(len(states)):
        ds.add_frame({"observation.state": states[t].astype(np.float32), "action": actions[t].astype(np.float32),
                      "observation.images.overhead": overhead[t], "observation.images.wrist": wrist[t], "task": task})
    ds.save_episode()
    return len(states)
