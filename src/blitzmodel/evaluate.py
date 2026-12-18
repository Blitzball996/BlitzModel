"""Re-evaluate the identical held-out corpus used during training."""
import argparse
import json
from pathlib import Path

from .config import BlitzConfig
from .train import datasets, device_for, evaluate, load_checkpoint, restore


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--val-data", type=Path)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    ckpt = load_checkpoint(args.checkpoint)
    device = device_for(args.device)
    tr = ckpt["training"]
    _, val, fingerprint = datasets(args, BlitzConfig(**ckpt["config"]), tr)
    if fingerprint != ckpt["signature"]["fingerprint"]:
        raise ValueError("data or split differs from checkpoint")
    model = restore(ckpt, device)
    del ckpt
    print(json.dumps(evaluate(model, val, int(tr.get("batch_size", 4)), device), indent=2))


if __name__ == "__main__":
    main()
