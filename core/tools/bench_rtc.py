#!/usr/bin/env python3
"""Inference-time benchmark: plain vs RTC (eager, autograd guidance), at a given number of flow-matching steps.
    python3 core/tools/bench_rtc.py MODEL_DIR [--num-steps 10] [--reps 8]"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.schema import IMAGE_SIZE  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--num-steps", type=int, default=10)
ap.add_argument("--reps", type=int, default=8)
a = ap.parse_args()
policy = SmolVLAPolicy.from_pretrained(a.model).to("cuda").eval()
policy.config.num_steps = a.num_steps
policy.model.config.num_steps = a.num_steps
pre, post = make_pre_post_processors(policy.config, pretrained_path=a.model)
keys = [k for k in policy.config.input_features if k.startswith("observation.images")]
obs = {k: torch.rand(1, 3, *IMAGE_SIZE) for k in keys}
obs["observation.state"] = torch.zeros(1, 8)
obs["task"] = "pick up the red peg and insert it into the blue hole"
batch = pre(obs)


def run(rtc, reps):
    ts, prev = [], None
    for _ in range(reps):
        kw = {}
        if rtc and prev is not None:
            kw = dict(prev_chunk_left_over=prev[:, 6:, :], inference_delay=6, execution_horizon=10)
        torch.cuda.synchronize(); t = time.perf_counter()
        with (torch.no_grad() if rtc else torch.inference_mode()), torch.autocast("cuda", dtype=torch.bfloat16):
            out = policy.predict_action_chunk(batch, **kw)
        torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t))
        prev = out.detach()
    return sorted(ts[2:])[len(ts[2:]) // 2]


print(f"num_steps={a.num_steps} plain eager: {run(False, a.reps):.0f} ms", flush=True)
policy.config.rtc_config = RTCConfig(enabled=True, max_guidance_weight=10.0, execution_horizon=10)
policy.init_rtc_processor() if hasattr(policy, "init_rtc_processor") else None
print(f"num_steps={a.num_steps} RTC eager:   {run(True, a.reps):.0f} ms", flush=True)
