#!/usr/bin/env python3
"""Fine-tune SmolVLA on a dataset written by our recorders (sim, real, or both merged). Shared by sim and reality.

    python3 core/train/finetune_smolvla.py [--steps N] [--batch-size B] [--root DIR] [--output-dir DIR] [--eval-split F] [-- extra lerobot-train args]

Wraps `lerobot-train` with this project's settings: default base Arangol18/franka-lift-bottle-smolvla-base-60k (Franka, joint space), the
overhead/wrist cameras mapped to that base's camera names (see vla_core.schema.BASES), and checkpoint saving at the end only (each is ~1.3 GB).
Always LoRA (LeRobot's PEFT, rank 16 on the action expert's q/v and the state/action projections; the VLM and vision encoder stay frozen, full
fine-tuning is not offered). The checkpoint is a small adapter; unless --no-merge it is then merged into a standalone checkpoint `pretrained_model_merged` (core/train/merge_lora.py), which is what the node and check_checkpoint load.
AFTER training it fixes every saved config: lerobot keeps the base model's 6-value state shape in config.json although the model
trained on our 8 values (the base config wins over the dataset), and the inference node and normalizer must agree on 8.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vla_core.schema import BASES, FRANKA_BASE, REPO_ID, SMOLVLA_BASE, SMOLVLA_CAMERA_MAP, STATE_DIM   # noqa: E402


def fix_checkpoint_config(pretrained_model_dir):
    """Set observation.state to STATE_DIM in config.json (and train_config.json's policy copy). Returns True if anything changed."""
    changed = False
    for name, getter in (("config.json", lambda d: d), ("train_config.json", lambda d: d.get("policy", {}))):
        p = Path(pretrained_model_dir) / name
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        feat = getter(data).get("input_features", {}).get("observation.state")
        if feat is not None and feat["shape"] != [STATE_DIM]:
            feat["shape"] = [STATE_DIM]
            p.write_text(json.dumps(data, indent=4))
            changed = True
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--root", default="/root/fr3_vla_ws/data/lerobot_dataset")
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--base", default=FRANKA_BASE, help="starting checkpoint: hub id or a path with pretrained_model/ (default: the Franka joint-space SmolVLA)")
    ap.add_argument("--profile", default=None, help="key of vla_core.schema.BASES that gives the camera mapping; default: the --base value (set it when --base is a local copy)")
    ap.add_argument("--empty-cameras", type=int, default=None, help="extra empty camera slots; default 1 for smolvla_base (3 slots), 0 for 2-camera checkpoints such as lerobot/smolvla_libero")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--save-freq", type=int, default=0, help="0 = only at the end")
    ap.add_argument("--eval-split", type=float, default=0.0, help="fraction of episodes held out for eval loss")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default 2 x rank")
    ap.add_argument("--lora-targets", default=None, help="regex of modules to adapt (default: LeRobot's SmolVLA choice = expert q/v + state/action projections)")
    ap.add_argument("--no-merge", action="store_true", help="keep only the small adapter, do not write the merged standalone checkpoint")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    args, extra = ap.parse_known_args()
    profile = BASES.get(args.profile or args.base, {"camera_map": SMOLVLA_CAMERA_MAP, "empty_cameras": 0})
    out = args.output_dir or f"/root/fr3_vla_ws/data/outputs/smolvla_{args.steps}"
    cmd = ["lerobot-train", f"--policy.path={args.base}", "--policy.push_to_hub=false", f"--policy.empty_cameras={args.empty_cameras if args.empty_cameras is not None else profile['empty_cameras']}",
           f"--dataset.repo_id={args.repo_id}", f"--dataset.root={args.root}",
           f"--rename_map={json.dumps(profile['camera_map'])}", f"--batch_size={args.batch_size}", f"--steps={args.steps}",
           f"--save_freq={args.save_freq or args.steps}", f"--num_workers={args.num_workers}", "--wandb.enable=false",
           f"--output_dir={out}"]
    # LoRA only, VLM frozen (owner's rule): LeRobot's SmolVLA default targets are the action expert's q/v and the state/action projections.
    # A custom --lora-targets must stay inside the action head: anything naming the VLM / vision tower is refused.
    if args.lora_targets and re.search(r"vlm|vision|text_model|connector", args.lora_targets) and "lm_expert" not in args.lora_targets:
        sys.exit("refused: --lora-targets reaches the VLM; only the action expert (lm_expert) and the state/action projections may be adapted")
    cmd += ["--peft.method_type=LORA", f"--peft.r={args.lora_rank}", f"--peft.lora_alpha={args.lora_alpha or 2 * args.lora_rank}"]
    if args.lora_targets:
        cmd += [f"--peft.target_modules={args.lora_targets}"]
    if args.eval_split > 0:
        cmd += [f"--dataset.eval_split={args.eval_split}", f"--eval_steps={max(args.steps // 10, 1)}"]
    cmd += [a for a in extra if a != "--"]
    print("FINETUNE", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    for cfg in sorted(Path(out).glob("checkpoints/*/pretrained_model")):
        print(f"FINETUNE config fix {'applied' if fix_checkpoint_config(cfg) else 'not needed'}: {cfg}", flush=True)
        if not args.no_merge and (cfg / "adapter_config.json").exists() and not cfg.resolve().name.endswith("_merged"):
            if cfg.parent.is_symlink():                                   # 'last' points at a numbered checkpoint that is handled itself
                continue
            from merge_lora import merge
            print("FINETUNE merged standalone checkpoint:", merge(cfg), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
