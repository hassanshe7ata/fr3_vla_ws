#!/usr/bin/env python3
"""torch.compile of SmolVLA's sample_actions (the library's own compile_model option), timed against eager on identical input.
python3 core/tools/bench_smolvla_compile.py MODE [STEPS]     MODE: reduce-overhead | max-autotune-no-cudagraphs | default"""
import sys
import time

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

mode = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cuda").eval()
pre, _ = make_pre_post_processors(policy.config, pretrained_path="lerobot/smolvla_base")
c = policy.config
c.num_steps = steps
raw = {k: torch.rand((1, *v.shape)) for k, v in c.input_features.items() if k.startswith("observation.images")}
raw["observation.state"] = torch.zeros((1, c.input_features["observation.state"].shape[0]))
raw["task"] = "pick up the red peg and insert it into the blue hole"
batch = pre(raw)
noise = torch.randn((1, c.chunk_size, c.max_action_dim), device="cuda")


def run():
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return policy.predict_action_chunk(batch, noise=noise.clone())


def wall(n=30):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); run(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return ts[n // 2]


for _ in range(3):
    run()
ref = run().float().clone()
print(f"eager, {steps} steps: {wall():.0f} ms", flush=True)
policy.model.sample_actions = torch.compile(policy.model.sample_actions, mode=mode)
t0 = time.time()
try:
    for _ in range(3):
        out = run()
    print(f"compile ({mode}) first 3 calls took {time.time() - t0:.0f} s", flush=True)
    out = run().float().clone()
    print(f"compiled {mode}, {steps} steps: {wall():.0f} ms, max |diff| vs eager = {(out - ref).abs().max():.4f}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"compile {mode} FAILED after {time.time() - t0:.0f} s: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
