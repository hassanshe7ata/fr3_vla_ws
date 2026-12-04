#!/usr/bin/env python3
"""vla test-inputs -- fixed-seed input sensitivity test of a SmolVLA checkpoint (needs the GPU/torch container).

One frozen observation (live via the same ObservationLatch the policy node uses, or saved PNGs with --offline),
then 5 forward passes with an identical RNG seed:
  0 baseline (overhead, wrist, instr A)      1 repeat            -> must be identical
  2 overhead camera black                    3 wrist camera black -> must change the chunk
  4 instruction B                                                 -> must change the chunk
It uses fr3_vla_core.policy.SmolVLABackend, i.e. exactly the node's camera mapping and preprocessing.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402

from fr3_vla_core.config import READY_Q  # noqa: E402
from fr3_vla_core.policy import Observation, SmolVLABackend, parse_camera_map  # noqa: E402


def live_observation(timeout=5.0):
    import rclpy

    from fr3_vla_core.ros_io import ObservationLatch, spin_in_background

    rclpy.init()
    latch = ObservationLatch("vla_test_inputs", max_image_age=0.5, max_state_age=0.5, default_instruction="-")
    ex = spin_in_background(latch)
    t0 = time.monotonic()
    obs, reason = None, ""
    while time.monotonic() - t0 < timeout and obs is None:
        ok, reason, obs, _ = latch.snapshot(require_active=False)
        time.sleep(0.1)
    ex.shutdown()
    latch.destroy_node()
    rclpy.shutdown()
    if obs is None:
        print(f"  live snapshot failed: {reason}")
    return obs


def offline_observation(snap_dir):
    import cv2

    imgs = {}
    for role, cam in (("overhead", "d435"), ("wrist", "d405")):
        bgr = cv2.imread(os.path.join(snap_dir, f"{cam}_latest.png"))
        if bgr is None:
            sys.exit(f"missing {cam}_latest.png in {snap_dir} (save one with `vla in png`)")
        imgs[role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Observation(imgs, np.concatenate([READY_Q, [1.0]]).astype(np.float32), "-", time.time())


def main():
    p = argparse.ArgumentParser(description="Fixed-seed input sensitivity test")
    p.add_argument("--model-id", default=os.environ.get("VLA_MODEL_ID", ""))
    p.add_argument("--camera-map", default=None)
    p.add_argument("--fill-missing-cameras", action="store_true")
    p.add_argument("--allow-dim-mismatch", action="store_true", help="needed for lerobot/smolvla_base (SO-100)")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--instr-a", default="pick up the orange peg and insert it into the blue hole")
    p.add_argument("--instr-b", default="move the arm up and stay still")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--snap-dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "input_snapshots"))
    args = p.parse_args()
    if not args.model_id:
        sys.exit("--model-id (or VLA_MODEL_ID) is required")
    import torch

    obs = None if args.offline else live_observation()
    if obs is None:
        print(f"using offline snapshots from {args.snap_dir}")
        obs = offline_observation(args.snap_dir)
    pol = SmolVLABackend(args.model_id, dtype=args.dtype, num_steps=args.num_steps, camera_map=parse_camera_map(args.camera_map),
                         fill_missing_cameras=args.fill_missing_cameras, allow_dim_mismatch=args.allow_dim_mismatch)

    def run(images, task):
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        return pol.infer(Observation(images, obs.state, task, obs.t_obs))

    black = {r: np.zeros_like(im) for r, im in obs.images.items()}
    base = run(obs.images, args.instr_a)
    cases = [("repeat (must be identical)", run(obs.images, args.instr_a), "zero"),
             ("overhead camera black", run({**obs.images, "overhead": black["overhead"]}, args.instr_a), "nonzero"),
             ("wrist camera black", run({**obs.images, "wrist": black["wrist"]}, args.instr_a), "nonzero"),
             ("instruction B", run(obs.images, args.instr_b), "nonzero")]
    ok_all = True
    print(f"\n{'case':<30} {'mean |d| deg':>13} {'max |d| deg':>12}  result")
    for name, ch, expect in cases:
        d = np.degrees(np.abs(ch[:, :7] - base[:, :7]))
        ok = d.max() < 1e-3 if expect == "zero" else d.max() > 0.05
        ok_all &= ok
        print(f"{name:<30} {d.mean():13.4f} {d.max():12.4f}  {'PASS' if ok else 'FAIL'}")
    print("\nVERDICT:", "PASS: the chunk depends on both cameras and the instruction" if ok_all else "CHECK the failing cases")


if __name__ == "__main__":
    main()
