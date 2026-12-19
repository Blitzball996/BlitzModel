"""Audit a staged world run against its training split and replay learned controllers."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from .brain import Brain
from .episodes import load_source, pack
from .unified import SharedWorld
from .world_train import evaluate


def audit(root, cache):
    torch.set_num_threads(2)
    modes = ("shared996", "expanded", "shared997", "dock", "robot")
    runs, models = {}, {}
    data = {n: pack(load_source(n, cache))[n] for n in ("dock","robot","pen")}
    for mode in modes:
        folder = Path(root) / mode
        path = folder / "world.pt"
        model, history = SharedWorld.load(path)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        for record in history:
            for domain in record["domains"]:
                if data[domain].manifest() != record["episode_digests"][domain]:
                    raise ValueError("training episode or test membership changed")
        scores = {name: evaluate(model, name, data[name]) for name in model.domains}
        for name, original in metrics["test"].items():
            for k, value in original.items():
                if abs(scores[name][k] - value) > 1e-5:
                    raise ValueError(f"unable to reproduce {mode} {name} {k}")
        models[mode] = model
        runs[mode] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          training=metrics, reevaluated=scores)
    original = models["shared996"].state_dict()
    expanded = models["expanded"].state_dict()
    if not all(torch.equal(expanded[k], v) for k,v in original.items()):
        raise ValueError("previous model changed")
    brain = Brain(models["expanded"])
    stats = {}
    for scenario in ("nominal", "gust", "jam"):
        stats[scenario] = {}
        for policy in ("shared", "search", "model", "pd", "open"):
            trials = [brain.simulate(seed, scenario=scenario, policy=policy) for seed in range(10000,10032)]
            stats[scenario][policy] = dict(successes=sum(t["success"] for t in trials),
                                          mean_steps=sum(t["steps"] for t in trials)/len(trials),
                                          stops=dict(Counter(t["reason"] for t in trials)))
    return dict(format="blitz-world-audit-v1", domain_runs=runs, frozen_tensors=len(original),
                evaluation_seeds=list(range(10000,10032)), simulation_only=True, closed_loop=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/v3"))
    parser.add_argument("--cache", type=Path, default=Path("data/cups/rgb5.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/v3/audit.json"))
    args = parser.parse_args()
    result = audit(args.root, args.cache)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out)


if __name__ == "__main__":
    main()
