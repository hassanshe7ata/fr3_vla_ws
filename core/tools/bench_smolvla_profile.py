#!/usr/bin/env python3
"""Where does SmolVLA inference time go? GPU kernel time vs wall time, per-stage timing, and the config that sets the work.
Run in the fr3_vla container with the GPU idle:  python3 core/tools/bench_smolvla_profile.py"""
import time

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cuda").eval()
pre, _ = make_pre_post_processors(policy.config, pretrained_path="lerobot/smolvla_base")
c = policy.config
print("dtype of weights:", next(policy.parameters()).dtype)
print({k: getattr(c, k, None) for k in ("chunk_size", "n_action_steps", "num_steps", "num_vlm_layers", "use_cache", "freeze_vision_encoder",
                                         "vlm_model_name", "tokenizer_max_length", "resize_imgs_with_padding", "num_expert_layers", "expert_width_multiplier")})
raw = {k: torch.rand((1, *v.shape)) for k, v in c.input_features.items() if k.startswith("observation.images")}
raw["observation.state"] = torch.zeros((1, c.input_features["observation.state"].shape[0]))
raw["task"] = "pick up the red peg and insert it into the blue hole"
batch = pre(raw)
print("image tensors in batch:", [k for k in batch if k.startswith("observation.images")])


def timed(n=20):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            policy.predict_action_chunk(batch)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


for _ in range(5):
    timed(1)
print(f"baseline wall time, median of 20: {timed():.0f} ms")

from torch.profiler import ProfilerActivity, profile
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        policy.predict_action_chunk(batch)
    torch.cuda.synchronize()
ev = prof.key_averages()
cuda_total = sum(e.self_device_time_total for e in ev) / 1000
cpu_total = sum(e.self_cpu_time_total for e in ev) / 1000
n_kernels = sum(e.count for e in ev if e.self_device_time_total > 0)
print(f"one pass: GPU kernel time {cuda_total:.0f} ms over {n_kernels} kernels; CPU self time {cpu_total:.0f} ms")
print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=8, max_name_column_width=60))
