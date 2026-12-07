#!/usr/bin/env python3
"""Merge a LoRA adapter checkpoint into a standalone SmolVLA checkpoint the inference node and check_checkpoint can load.

    python3 core/train/merge_lora.py ADAPTER_DIR [OUT_DIR]        ADAPTER_DIR = .../checkpoints/last/pretrained_model (has adapter_config.json)
OUT_DIR defaults to ADAPTER_DIR + "_merged". Why: LeRobot reloads an adapter as "base policy from the adapter's base_model_name_or_path"
(the 6-value SO-100 config) + adapter, which would drop our 8-value config; and a merged model has no LoRA overhead (keeps torch.compile speed).
Here the base weights are loaded with the fine-tuned config.json (8 values), the adapter is applied and merged, and the processors
(normalizer stats, tokenizer settings) are copied next to the merged weights.
"""
import shutil
import sys
from pathlib import Path


def merge(adapter_dir, out_dir=None, device="cpu"):
    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir) if out_dir else adapter_dir.with_name(adapter_dir.name + "_merged")
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"{adapter_dir} has no adapter_config.json: not a LoRA checkpoint")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from peft import PeftConfig, PeftModel

    cfg = PreTrainedConfig.from_pretrained(adapter_dir)                  # the fixed config.json: state 8, action 8, empty camera
    base = PeftConfig.from_pretrained(adapter_dir).base_model_name_or_path
    policy = SmolVLAPolicy.from_pretrained(base, config=cfg)
    cfg.use_peft = False
    model = PeftModel.from_pretrained(policy, adapter_dir)
    merged = model.merge_and_unload().to(device).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir)
    for f in adapter_dir.iterdir():                                       # processors: normalizer stats, tokenizer, rename map
        if f.name.startswith("policy_") or f.name == "train_config.json":
            shutil.copy2(f, out_dir / f.name)
    return out_dir


if __name__ == "__main__":
    print("MERGED", merge(*sys.argv[1:3]))
