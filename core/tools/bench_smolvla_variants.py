#!/usr/bin/env python3
"""SmolVLA inference speed-ups, measured on identical input and noise (GPU idle):
  baseline | fewer flow-matching steps | CUDA graph of the whole pass (removes the ~32k Python kernel launches per pass).
Prints wall time (median of 30) and the largest difference of the action chunk against the baseline (same noise)."""
import sys
import time

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cuda").eval()
pre, _ = make_pre_post_processors(policy.config, pretrained_path="lerobot/smolvla_base")
c = policy.config
raw = {k: torch.rand((1, *v.shape)) for k, v in c.input_features.items() if k.startswith("observation.images")}
raw["observation.state"] = torch.zeros((1, c.input_features["observation.state"].shape[0]))
raw["task"] = "pick up the red peg and insert it into the blue hole"
batch = pre(raw)
noise = torch.randn((1, c.chunk_size, c.max_action_dim), device="cuda")


def run():
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return policy.predict_action_chunk(batch, noise=noise.clone())


def wall(fn, n=30):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return ts[n // 2]


ref = run().float().clone()
print(f"baseline (num_steps={c.num_steps}): {wall(run):.0f} ms", flush=True)
for steps in (5, 3):
    c.num_steps = steps
    out = run().float()
    print(f"num_steps={steps}: {wall(run):.0f} ms, max |diff| vs 10 steps = {(out - ref).abs().max():.3f} (chunk values std {ref.std():.3f})", flush=True)


def graphed(steps):
    c.num_steps = steps
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = run()

    def replay():
        g.replay()
        return static_out
    return replay


for steps in (10, 5):
    try:
        replay = graphed(steps)
        c.num_steps = steps
        out = replay().float().clone()
        print(f"CUDA graph, num_steps={steps}: {wall(replay):.0f} ms, max |diff| vs eager 10 steps = {(out - ref).abs().max():.3f}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"CUDA graph, num_steps={steps}: FAILED {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        break
