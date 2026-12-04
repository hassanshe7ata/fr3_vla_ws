#!/usr/bin/env python3
"""SmolVLA latency / memory benchmark for the GPU at hand (e.g. RTX 4070 vs an AWS instance).

  python3 scripts/tools/bench_smolvla.py --model-id lerobot/smolvla_base --dtype auto --num-steps 10 5
Prints per configuration: mean / p95 / max inference time and peak VRAM, plus the derived execution budget:
at f_exec = 30 Hz a 50-step chunk lasts 1.67 s; the bridge skips ceil(latency * 30) rows of it.
"""

import argparse
import contextlib

import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="lerobot/smolvla_base")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--num-steps", type=int, nargs="+", default=[10])
    p.add_argument("--runs", type=int, default=30)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA not available (check the driver: nvidia-smi)"
    cap = torch.cuda.get_device_capability()
    print(f"GPU {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}, torch {torch.__version__}, archs {torch.cuda.get_arch_list()}")
    if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        print("WARNING: this torch build has no kernels for this GPU (install a torch build for this GPU)")
    dtype = args.dtype if args.dtype != "auto" else ("bf16" if cap[0] >= 8 else "fp32")
    ac = contextlib.nullcontext() if dtype == "fp32" else torch.autocast("cuda", dtype=torch.bfloat16 if dtype == "bf16" else torch.float16)

    policy = SmolVLAPolicy.from_pretrained(args.model_id).to("cuda").eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=args.model_id)
    raw = {k: torch.rand((1, *f.shape)) for k, f in policy.config.input_features.items() if k.startswith("observation.images")}
    raw["observation.state"] = torch.zeros((1, policy.config.input_features["observation.state"].shape[0]))
    raw["task"] = "pick up the peg"
    batch = pre(raw)
    params = sum(p.numel() for p in policy.parameters())
    print(f"params {params / 1e6:.0f} M ({params * 4 / 2**30:.2f} GiB fp32), dtype {dtype}, chunk {policy.config.chunk_size}")

    for steps in args.num_steps:
        policy.config.num_steps = steps
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), ac:
            for _ in range(3):
                policy.predict_action_chunk(batch)
            torch.cuda.synchronize()
            ts = []
            for _ in range(args.runs):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                policy.predict_action_chunk(batch)
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b))
        ts = np.array(ts)
        skip = int(np.ceil(ts.mean() / 1000 * 30)) + 1
        print(f"num_steps={steps:2d}: mean {ts.mean():6.0f} ms  p95 {np.percentile(ts, 95):6.0f}  max {ts.max():6.0f} | "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:5.0f} MiB | bridge skips ~{skip} of {policy.config.chunk_size} rows")


if __name__ == "__main__":
    main()
