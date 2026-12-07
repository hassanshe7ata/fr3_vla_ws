#!/usr/bin/env python3
"""Fine-tune SmolVLA on a dataset written by our recorders (sim, real, or both merged). Shared by sim and reality.

    python3 core/train/finetune_smolvla.py [--steps N] [--batch-size B] [--root DIR] [--output-dir DIR] [--eval-split F] [-- extra lerobot-train args]

Wraps `lerobot-train` with this project's settings: base lerobot/smolvla_base (only the 100M-parameter action expert trains), the
overhead/wrist cameras mapped to camera1/camera2 plus one empty camera, and checkpoint saving at the end only (each is ~1.3 GB).
AFTER training it fixes every saved config: lerobot keeps the base model's 6-value state shape in config.json although the model
trained on our 8 values (the base config wins over the dataset), and the inference node and normalizer must agree on 8.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.schema import REPO_ID, SMOLVLA_BASE, SMOLVLA_CAMERA_MAP, STATE_DIM   # noqa: E402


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
    ap.add_argument("--base", default=SMOLVLA_BASE, help="starting checkpoint (hub id or a path with pretrained_model/)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--save-freq", type=int, default=0, help="0 = only at the end")
    ap.add_argument("--eval-split", type=float, default=0.0, help="fraction of episodes held out for eval loss")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    args, extra = ap.parse_known_args()
    out = args.output_dir or f"/root/fr3_vla_ws/data/outputs/smolvla_{args.steps}"
    cmd = ["lerobot-train", f"--policy.path={args.base}", "--policy.push_to_hub=false", "--policy.empty_cameras=1",
           f"--dataset.repo_id={args.repo_id}", f"--dataset.root={args.root}",
           f"--rename_map={json.dumps(SMOLVLA_CAMERA_MAP)}", f"--batch_size={args.batch_size}", f"--steps={args.steps}",
           f"--save_freq={args.save_freq or args.steps}", f"--num_workers={args.num_workers}", "--wandb.enable=false",
           f"--output_dir={out}"]
    if args.eval_split > 0:
        cmd += [f"--dataset.eval_split={args.eval_split}", f"--eval_steps={max(args.steps // 10, 1)}"]
    cmd += [a for a in extra if a != "--"]
    print("FINETUNE", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    for cfg in sorted(Path(out).glob("checkpoints/*/pretrained_model")):
        print(f"FINETUNE config fix {'applied' if fix_checkpoint_config(cfg) else 'not needed'}: {cfg}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
