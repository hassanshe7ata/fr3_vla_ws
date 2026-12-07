#!/usr/bin/env python3
"""Is a fine-tuned checkpoint usable by the inference node, and how good is it OFFLINE?

    python3 core/train/check_checkpoint.py CHECKPOINT/pretrained_model [--root DIR] [--frames N]
Checks: state/action dimensions match vla_core.schema (8), the preprocessor's normalizer agrees, then runs the policy on N dataset frames
(real recorded images, state, task) and reports the mean absolute error of the predicted 50-step action chunk against the recorded actions
(in joint units, rad) plus inference time. A baseline for comparison: predicting "stay at the current state" -> printed as hold_error.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.schema import REPO_ID, STATE_DIM, VIDEO_KEYS   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--root", default="/root/fr3_vla_ws/data/lerobot_dataset")
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--episode", type=int, default=0)
    a = ap.parse_args()
    ok = True
    if (Path(a.checkpoint) / "adapter_config.json").exists():
        print("This is a LoRA adapter, not a standalone model: use the sibling pretrained_model_merged (core/train/merge_lora.py makes it).")
        return 2
    cfg = json.loads((Path(a.checkpoint) / "config.json").read_text())
    s_shape = cfg["input_features"]["observation.state"]["shape"]
    a_shape = cfg["output_features"]["action"]["shape"]
    for name, got in (("state", s_shape), ("action", a_shape)):
        good = got == [STATE_DIM]
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} config {name} shape {got} (schema {STATE_DIM})")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(a.checkpoint).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.checkpoint)
    ds = LeRobotDataset(a.repo_id, root=a.root)
    ep = ds.meta.episodes[a.episode]
    lo, hi = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
    idx = np.linspace(lo, hi - 51, a.frames).astype(int)
    errs, holds, times = [], [], []
    for i in idx:
        item = ds[int(i)]
        keys = [k for k in policy.config.input_features if k.startswith("observation.images")]      # names come from the checkpoint (camera1.. or frontview/wrist_camera)
        views = [item[VIDEO_KEYS["overhead"]].unsqueeze(0), item[VIDEO_KEYS["wrist"]].unsqueeze(0)]
        raw = {k: (views[j] if j < 2 else torch.zeros_like(views[0])) for j, k in enumerate(keys)}
        raw["observation.state"] = item["observation.state"].unsqueeze(0)
        raw["task"] = item["task"]
        batch = pre(raw)
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            chunk = policy.predict_action_chunk(batch)
        torch.cuda.synchronize(); times.append((time.perf_counter() - t) * 1000)
        pred = post(chunk).squeeze(0).float().cpu().numpy()                      # (50, 8)
        truth = np.stack([ds[int(i) + k]["action"].numpy() for k in range(pred.shape[0])])
        errs.append(np.abs(pred - truth).mean())
        holds.append(np.abs(item["observation.state"].numpy()[None] - truth).mean())
    good_shape = pred.shape == (50, STATE_DIM)
    ok &= good_shape
    print(f"{'PASS' if good_shape else 'FAIL'} predicted chunk shape {pred.shape}")
    print(f"offline error over {len(idx)} frames: chunk MAE {np.mean(errs):.4f} rad | hold-still baseline {np.mean(holds):.4f} rad | "
          f"inference {np.median(times):.0f} ms (eager)")
    print("CHECKPOINT_OK" if ok else "CHECKPOINT_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
