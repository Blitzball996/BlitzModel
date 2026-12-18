"""Compare binary interventions on the simulated cup benchmark, without executing actions."""
import argparse
from itertools import product
import json
from pathlib import Path

import torch

from .experience import ExperienceStore
from .rollout import PredictiveEnsemble


def quadratic(saved, features, actions):
    if saved["features"] != features.size(-1) or saved["horizon"] != actions.size(1):
        raise ValueError("wrong horizon or feature count")
    x = torch.cat((features.new_ones(len(features), 1), features, actions.float()), 1)
    i, j = torch.triu_indices(x.size(1), x.size(1))
    return ((x[:, i] * x[:, j]).double() @ saved["weights"]).sigmoid()


@torch.inference_mode()
def select(folder, observation, mode="adaptive", margin=0.03, memory=None, object_id="cup"):
    if len(observation) != 10 or not 0 <= margin <= 1:
        raise ValueError("expected ten cup features and valid margin")
    actions = torch.tensor(list(product(range(2), repeat=3)))
    x = torch.tensor(observation, dtype=torch.float32).expand(len(actions), -1)
    cost = actions.sum(-1) * .08
    def load(key):
        return torch.load(Path(folder) / (key + ".pt"), weights_only=True, map_location="cpu")
    disagreement = None
    if mode in ("adaptive", "quadratic"):
        # Never shorten the horizon when comparing terminal risk.
        p = quadratic(load("quadratic"), x, actions)
        ordered = (p + cost).sort().values
        if mode == "quadratic" or ordered[1] - ordered[0] >= margin:
            mode = "quadratic"
        else:
            mode = "ema"
    if mode != "quadratic":
        saved = load(mode)
        if saved["task"] != "cup":
            raise ValueError("expected cup checkpoint")
        net = PredictiveEnsemble(**saved["config"])
        net.load_state_dict(saved["model"])
        risks = net.eval()(x, actions)[2][:, :, -1].sigmoid()
        p, disagreement = risks.mean(0), risks.std(0, unbiased=False)
    results = []
    for i, act in enumerate(actions.tolist()):
        risk, ids = float(p[i]), []
        if memory is not None:
            risk, ids = memory.adapt("cup-v1", object_id, observation, act, risk, strength=8.)
        sigma = float(disagreement[i]) if disagreement is not None else None
        results.append(dict(actions=act, risk=risk, evidence_count=len(ids), spread=sigma,
                            score=risk + .5 * (sigma or 0) + float(cost[i])))
    return dict(mode=mode, candidates=sorted(results, key=lambda item: item["score"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--mode", choices=("adaptive", "quadratic", "ema", "variance", "supervised"),
                   default="adaptive")
    p.add_argument("--material", choices=("polymer", "metal", "ceramic", "glass"), required=True)
    p.add_argument("--height", type=int, choices=range(1, 6), required=True)
    p.add_argument("--surface", choices=("carpet", "wood", "tile"), required=True)
    p.add_argument("--object", default="cup")
    p.add_argument("--memory", type=Path)
    p.add_argument("--observed", type=int, choices=(0, 1))
    p.add_argument("--actions", type=int, choices=(0, 1), nargs=3)
    p.add_argument("--evidence")
    p.add_argument("--replaces")
    args = p.parse_args()
    observation = ([int(args.material == name) for name in ("polymer", "metal", "ceramic", "glass")]
                   + [args.height / 5] + [int(args.surface == n) for n in ("carpet", "wood", "tile")]
                   + [0., 0.])
    memory = ExperienceStore(args.memory) if args.memory else None
    if args.observed is not None:
        if memory is None or not args.actions or not args.evidence:
            p.error("feedback requires --memory, --actions and --evidence")
        key = memory.record("cup-v1", args.object, observation, args.actions, args.observed,
                            args.evidence, replaces=args.replaces)
        print(f"record={key}")
    print(json.dumps(select(args.folder, observation, args.mode, memory=memory, object_id=args.object), indent=2))


if __name__ == "__main__":
    main()
