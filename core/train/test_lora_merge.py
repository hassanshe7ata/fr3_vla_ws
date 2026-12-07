#!/usr/bin/env python3
"""LoRA merge check on the CPU (no GPU, no dataset): does the merged standalone model equal base + adapter?

    python3 core/train/test_lora_merge.py
Builds a LoRA adapter on lerobot/smolvla_base with LeRobot's own wrap_with_peft (same defaults as `finetune_smolvla.py --lora`), gives it random
non-zero LoRA weights so the adapter really changes the output, saves it like training does, runs merge_lora.merge, and compares the action
chunk of adapter-model vs merged-model on the same input and noise. Slow on one core (a few minutes); meant to run at low priority."""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lerobot.policies.factory import make_pre_post_processors            # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy      # noqa: E402
from merge_lora import merge                                              # noqa: E402

torch.manual_seed(0)
base_id = "lerobot/smolvla_base"
policy = SmolVLAPolicy.from_pretrained(base_id).to("cpu").eval()
pre, _ = make_pre_post_processors(policy.config, pretrained_path=base_id,
                                  preprocessor_overrides={"device_processor": {"device": "cpu"}})
c = policy.config
raw = {k: torch.rand((1, *v.shape)) for k, v in c.input_features.items() if k.startswith("observation.images")}
raw["observation.state"] = torch.zeros((1, c.input_features["observation.state"].shape[0]))
raw["task"] = "pick up the red peg and insert it into the blue hole"
batch = pre(raw)
noise = torch.randn((1, c.chunk_size, c.max_action_dim))

policy.config.pretrained_path = base_id                                  # training sets this; LeRobot refuses PEFT without it
peft_model = policy.wrap_with_peft(peft_cli_overrides={"method_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": None,
                                                       "full_training_modules": None, "init_type": None})
n_lora = 0
with torch.no_grad():
    for name, p in peft_model.named_parameters():
        if "lora_B" in name:
            p.copy_(torch.randn_like(p) * 0.02)
            n_lora += 1
print(f"LoRA modules adapted: {n_lora}; trainable parameters: {sum(p.numel() for p in peft_model.parameters() if p.requires_grad) / 1e6:.2f} M", flush=True)


def predict(model):
    with torch.inference_mode():
        return model.predict_action_chunk(batch, noise=noise.clone()).float()


ref = predict(peft_model)
with tempfile.TemporaryDirectory() as tmp:
    adapter = Path(tmp) / "pretrained_model"
    peft_model.save_pretrained(adapter)
    c.save_pretrained(adapter)                                           # training also writes config.json next to the adapter
    merged_dir = merge(adapter)
    print("merged files:", sorted(f.name for f in merged_dir.iterdir()), flush=True)
    merged = SmolVLAPolicy.from_pretrained(merged_dir).to("cpu").eval()
    got = predict(merged)
    diff = (got - ref).abs().max().item()
    base_diff = (predict(SmolVLAPolicy.from_pretrained(base_id).to("cpu").eval()) - ref).abs().max().item()
    print(f"max |merged - adapter model| = {diff:.5f}; (adapter vs plain base differs by {base_diff:.5f}, so the adapter matters)")
    ok = diff < 0.05 * max(ref.std().item(), 1e-6) + 1e-3 and base_diff > 10 * diff
    print("LORA_MERGE_OK" if ok else "LORA_MERGE_FAILED")
    sys.exit(0 if ok else 1)
