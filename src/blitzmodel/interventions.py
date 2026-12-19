"""Evaluate paired intervention effects and planner regret in the cup simulator only."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import torch

from .decide import select
from .forecast import cups


PATHS = tuple(product((0, 1), repeat=3))
NAMES = ["".join(map(str, path)) for path in PATHS]
COST = torch.tensor([.08 * sum(path) for path in PATHS], dtype=torch.float64)


def exact_risk(contexts):
    """Analytic terminal probabilities, in PATHS order. For scoring only."""
    result = []
    for row in contexts:
        material, height, surface = int(row[:4].argmax()), round(float(row[4]) * 5), int(row[5:8].argmax())
        # Mirror forecast.cups' zero-based height and float32 impact probability.
        logit = (-3.3, -.8, .35, 1.05)[material] + (height - 3) * .9 + (-2., 0., .9)[surface]
        impact = float(torch.tensor(logit).sigmoid())
        risks = []
        for path in PATHS:
            h, airborne_mass = height / 5, 1.
            for t, attempt in enumerate(path):
                if attempt:
                    airborne_mass *= 1 - (.82, .66, .32)[t]
                h -= (.08, .32, .61)[t]
                if h <= 1e-6:
                    risks.append(airborne_mass * impact)
                    break
        result.append(risks)
    return torch.tensor(result, dtype=torch.float64)


def grid(data):
    """Check and group the original ordered simulator trials without mixing initial states."""
    states, actions, labels = data
    initial = states[:, 0].reshape(-1, len(PATHS), 32, 10)
    contexts = initial[:, 0, 0]
    if (not torch.all(initial == contexts[:, None, None]) or
            not torch.all(actions.reshape(-1, len(PATHS), 32, 3) == torch.tensor(PATHS)[:, None])):
        raise ValueError("expected all eight interventions and 32 trials per initial state")
    return contexts, labels[:, -1].reshape(len(contexts), len(PATHS), 32).double().mean(-1)


def score(truth, prediction, choices):
    """Effects use all unordered pairs at a fixed start. Costs use selected actions only."""
    if (prediction.shape != truth.shape or not torch.isfinite(prediction).all()
            or not ((prediction >= 0) & (prediction <= 1)).all()):
        raise ValueError("invalid predicted probabilities")
    i, j = torch.triu_indices(len(PATHS), len(PATHS), offset=1)
    error = prediction - truth
    rows = torch.arange(len(truth))
    risks = truth[rows, choices]
    costs = risks + COST[choices]
    regret = costs - (truth + COST).amin(1)
    return dict(risk_mae=float(error.abs().mean()),
                effect_mae=float((error[:, i] - error[:, j]).abs().mean()),
                expected_break_rate=float(risks.mean()), expected_cost=float(costs.mean()),
                mean_regret=float(regret.mean()), max_regret=float(regret.max()),
                optimal_count=int((regret < 1e-12).sum()),
                choices=[NAMES[k] for k in choices])


def predict(folder, mode, contexts):
    # Use the production scorer, including tie order, adaptive routing and head disagreement.
    plans = [select(folder, state.tolist(), mode=mode) for state in contexts]
    predictions, choices = [], []
    for plan in plans:
        ranked = plan["candidates"]
        by_path = {tuple(item["actions"]): item["risk"] for item in ranked}
        predictions.append([by_path[path] for path in PATHS])
        choices.append(PATHS.index(tuple(ranked[0]["actions"])))
    return torch.tensor(predictions, dtype=torch.float64), torch.tensor(choices)


@torch.inference_mode()
def evaluate(folders):
    train, test = cups(seed=996)
    training, observed = grid(train)
    contexts, _ = grid(test)
    if (len(training) != 48 or len(contexts) != 12 or
            len(torch.cat((training, contexts)).unique(dim=0)) != 60):
        raise ValueError("expected disjoint 48/12 cup combinations")
    # Learn one constant action ranking from the training trials, never the evaluation labels.
    fixed = observed.mean(0).expand(len(contexts), -1)
    truth = exact_risk(contexts)
    report = dict(domain="forecast.cups simulator only", simulator_seed=996,
                  starts=len(contexts), paths=NAMES, attempt_cost=.08,
                  paired_comparisons=len(contexts) * len(PATHS) * (len(PATHS) - 1) // 2,
                  exact_cost_floor=float((truth + COST).amin(1).mean()),
                  train_fixed=score(truth, fixed, (fixed + COST).argmin(1)),
                  contexts=[dict(material=int(row[:4].argmax()), height=round(float(row[4]) * 5),
                                 surface=int(row[5:8].argmax()), exact_risk=risks.tolist())
                            for row, risks in zip(contexts, truth)], runs={})
    for folder in folders:
        if folder.name in report["runs"]:
            raise ValueError("checkpoint folder names must be distinct")
        modes = ("quadratic", "ema", "variance", "supervised")
        run = dict(checkpoint_sha256={name: sha256((folder / (name + ".pt")).read_bytes()).hexdigest()
                                      for name in modes})
        for mode in (*modes, "adaptive"):
            risks, choices = predict(folder, mode, contexts)
            run[mode] = score(truth, risks, choices)
            if mode == "quadratic":
                # Same context estimator, but suppress the action dependence completely.
                blind = risks.mean(1, keepdim=True).expand_as(risks)
                run["action_blind"] = score(truth, blind, (blind + COST).argmin(1))
        report["runs"][folder.name] = run
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders", type=Path, nargs="+",
                   default=[Path("runs/final-cup996"), Path("runs/final-cup997")])
    p.add_argument("--out", type=Path, default=Path("runs/interventions.json"))
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    report = evaluate(args.folders)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
