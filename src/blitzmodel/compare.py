"""Paired comparison on the same validation records, with a motion baseline."""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from .config import BlitzConfig
from .objectives import run_batch
from .train import datasets, device_for, load_checkpoint, restore


@torch.inference_mode()
def compare(args):
    device = device_for(args.device)
    a, b = (load_checkpoint(path) for path in (args.first, args.second))
    if a["signature"]["fingerprint"] != b["signature"]["fingerprint"] or a["steps"] != b["steps"]:
        raise ValueError("comparison needs identical data and update count")
    _, val, digest = datasets(args, BlitzConfig(**a["config"]), a["training"])
    if digest != a["signature"]["fingerprint"]:
        raise ValueError("comparison data differ from training")
    models = [restore(s, device) for s in (a, b)]
    stats = []
    for batch in DataLoader(val, batch_size=64):
        batch = {k: v.to(device) for k, v in batch.items()}
        valid = batch["actions"].ge(0) & batch["outcomes"].ge(0)
        if not valid.any():
            continue
        scores = []
        for model in models:
            out = run_batch(model, batch)[-1]
            scores.append((out.action_logits.argmax(-1) == batch["actions"]).float())
            scores.append((out.outcome_logits.sigmoid() - batch["outcomes"]).square())
        if args.pen:
            scores.append(((batch["events"][:, -2] > 0).long() == batch["actions"]).float())
        stats.append(torch.stack(scores, dim=1)[valid].cpu())
    if not stats:
        raise ValueError("expected held-out action and outcome pairs")
    rows = torch.cat(stats).double()
    result = dict(rows=len(rows), steps=a["steps"], first_only=int((rows[:, 0] > rows[:, 2]).sum()),
                  second_only=int((rows[:, 0] < rows[:, 2]).sum()))
    for i, name in enumerate(("first", "second")):
        result[name] = dict(accuracy=rows[:, 2*i].mean().item(), brier=rows[:, 2*i+1].mean().item())
    if args.pen:
        result["persistence_accuracy"] = rows[:, 4].mean().item()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", required=True)
    p.add_argument("--second", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--val-data")
    p.add_argument("--device", default="auto")
    p.add_argument("--pen", action="store_true", help="include the raw pen velocity persistence baseline")
    print(json.dumps(compare(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
