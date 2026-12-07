#!/usr/bin/env python3
"""Dataset schema test (no ROS, no robot): both recorders produce data through vla_core.dataset, so this is the one contract.
Run in the fr3_vla container:  python3 core/tools/test_dataset_schema.py
Checks: constants, array validation (good and bad), a synthetic 12-frame episode round-trips through LeRobot (create, append
a second episode by resume, reload), and that the feature names equal what convert_dataset.py and the recorders use."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core import dataset, schema                      # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name, detail)
    if not ok:
        fails.append(name)


check("8 joints, one finger", schema.JOINT_NAMES[-1] == "fr3_finger_joint1" and schema.STATE_DIM == 8)
check("feature names", set(dataset.features()) == {"observation.state", "action", "observation.images.overhead", "observation.images.wrist"})
n = 12
rng = np.random.default_rng(0)
st = rng.normal(size=(n, 8)).astype(np.float32)
act = np.concatenate([st[1:], st[-1:]])
img = lambda: rng.integers(0, 255, (n, *schema.IMAGE_SIZE, 3), dtype=np.uint8)   # noqa: E731
dataset.check_arrays(st, act, img(), img())
for label, args in (("bad state width", (st[:, :7], act, img(), img())),
                    ("bad image dtype", (st, act, img().astype(np.float32), img())),
                    ("bad image size", (st, act, np.zeros((n, 64, 64, 3), np.uint8), img())),
                    ("nan", (np.full((n, 8), np.nan, np.float32), act, img(), img()))):
    try:
        dataset.check_arrays(*args)
        check("rejects " + label, False)
    except ValueError:
        check("rejects " + label, True)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "ds"
    for ep in range(2):                                    # second pass resumes the dataset
        ds = dataset.open_dataset(root, "test/fr3", schema.FPS)
        dataset.append_episode(ds, st, act, img(), img(), "test task")
        ds.finalize()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    back = LeRobotDataset("test/fr3", root=root)
    check("two episodes appended by resume", back.meta.total_episodes == 2 and back.meta.total_frames == 2 * n,
          f"{back.meta.total_episodes} episodes, {back.meta.total_frames} frames")
    item = back[3]
    check("round trip shapes", tuple(item["observation.state"].shape) == (8,) and tuple(item["observation.images.wrist"].shape) == (3, *schema.IMAGE_SIZE))
    check("action[t] == state[t+1]", np.allclose(back[3]["action"].numpy(), back[4]["observation.state"].numpy(), atol=1e-6))
    check("task stored", item["task"] == "test task")
sys.exit(1 if fails else 0)
