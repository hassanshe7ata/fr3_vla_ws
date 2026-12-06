import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    assert torch.cuda.is_available(), "CUDA is not available!"
    device = "cuda"
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    print("Loading lerobot/smolvla_base from Hugging Face...")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path="lerobot/smolvla_base",
    )

    print("\n--- SmolVLA Config ---")
    print("chunk_size     :", policy.config.chunk_size)
    print("max_state_dim  :", getattr(policy.config, "max_state_dim", None))
    print("max_action_dim :", getattr(policy.config, "max_action_dim", None))
    print("input_features :", policy.config.input_features)
    print("output_features:", policy.config.output_features)

    # Build raw observation dict (preprocessor adds batch dim, tokenizes 'task', moves to GPU & normalizes)
    img_keys = [k for k in policy.config.input_features if k.startswith("observation.images")]
    raw_obs = {}
    for k in img_keys:
        c, h, w = policy.config.input_features[k].shape
        raw_obs[k] = torch.rand((1, c, h, w), dtype=torch.float32)

    state_dim = policy.config.input_features["observation.state"].shape[0]
    raw_obs["observation.state"] = torch.zeros((1, state_dim), dtype=torch.float32)
    raw_obs["task"] = "pick up the object"

    # Run preprocessor once to inspect processed batch keys
    batch = preprocessor(raw_obs)
    print("Processed batch keys:", list(batch.keys()))

    print("\nRunning 5 warmup passes...")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(5):
            raw_chunk = policy.predict_action_chunk(batch)
            unnorm_chunk = postprocessor(raw_chunk)
    torch.cuda.synchronize()

    horizon = unnorm_chunk.shape[1]
    if unnorm_chunk.shape[-1] < 8:
        pad = torch.zeros((1, horizon, 8 - unnorm_chunk.shape[-1]), dtype=unnorm_chunk.dtype)
        fr3_chunk = torch.cat([unnorm_chunk, pad], dim=-1)
    else:
        fr3_chunk = unnorm_chunk[:, :, :8]
    print(f"Raw chunk shape: {tuple(raw_chunk.shape)} -> FR3 chunk shape: {tuple(fr3_chunk.shape)}")

    print("Running 100 timed forward passes...")
    timings_ms = []
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(100):
            start_evt.record()
            _ = policy.predict_action_chunk(batch)
            end_evt.record()
            torch.cuda.synchronize()
            timings_ms.append(start_evt.elapsed_time(end_evt))

    arr = np.array(timings_ms)
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print("\n=== SmolVLA RTX 4070 Benchmark Results ===")
    print(f"T_inference mean : {arr.mean():.2f} ms")
    print(f"T_inference std  : {arr.std():.2f} ms")
    print(f"T_inference p95  : {np.percentile(arr, 95):.2f} ms")
    print(f"T_inference max  : {arr.max():.2f} ms")
    print(f"Peak VRAM        : {vram_mb:.1f} MB")


if __name__ == "__main__":
    main()
