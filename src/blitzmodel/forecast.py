"""Run controlled multi-step experiments on UCI pen sequences or simulated cup interventions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .experience import ExperienceStore
from .rollout import PredictiveEnsemble, plan
from .train import atomic_save, device_for


def cups(seed=996):
    # A deliberately disclosed simulator. Never feed its coefficients into the learner.
    generator = torch.Generator().manual_seed(seed)
    train, test = [], []
    for m, height, surface in product(range(4), range(5), range(3)):
        group = test if (m + 2 * height + surface) % 5 == 0 else train
        for actions in product(range(2), repeat=3):
            for trial in range(32):
                h, caught, broken = (height + 1) / 5, False, False
                def observe():
                    return [float(i == m) for i in range(4)] + [h] + [
                        float(i == surface) for i in range(3)] + [float(caught), float(broken)]
                states, labels = [observe()], []
                for t, action in enumerate(actions):
                    airborne = h > 1e-6 and not caught and not broken
                    if action and airborne:
                        caught = torch.rand((), generator=generator).item() < (0.82, 0.66, 0.32)[t]
                    if airborne and not caught:
                        h = max(0., h - (0.08, 0.32, 0.61)[t])
                    if airborne and h <= 1e-6 and not caught:
                        logit = (-3.3, -0.8, 0.35, 1.05)[m] + (height - 2) * 0.9 + (-2., 0., 0.9)[surface]
                        broken = torch.rand((), generator=generator).item() < torch.sigmoid(torch.tensor(logit)).item()
                        h = 0.
                    states.append(observe())
                    labels.append(float(broken))
                group.append((states, actions, labels))
    return tuple(tuple(torch.tensor(v) for v in zip(*rows)) for rows in (train, test))


def pen(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            # The first action is known. Unobserved later actions get a separate ID.
            e, future = item["event"], item["future_event"]
            states = [(e + future)[2*i:2*i+8] for i in range(5)]
            # Reconstruct raw integer displacements before deciding if a tie is positive.
            labels = [float(sum(round(v * 20) for v in future[:2*i:2]) > 0) for i in range(1, 5)]
            if labels[-1] != item["outcome"]:
                raise ValueError("inconsistent pen outcome, regenerate using blitzmodel.pendigits")
            rows.append((states, [item["action"], 2, 2, 2], labels))
    return tuple(torch.tensor(v) for v in zip(*rows))


def design(data):
    s, a, _ = data
    return torch.cat((torch.ones_like(s[:, 0, :1]), s[:, 0], a.float()), 1)


def baseline(train, test, save=None):
    x, y = design(train), train[2][:, -1]
    z, target = design(test), test[2][:, -1]
    # Quadratic logistic regression includes action interactions. Fit on train only.
    def expand(x):
        i, j = torch.triu_indices(x.size(1), x.size(1))
        return (x[:, i] * x[:, j]).double()
    x, z = expand(x), expand(z)
    w = torch.zeros(x.size(1), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w, y.double()) + 1e-5 * w.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    if save is not None:
        atomic_save(dict(weights=w.detach(), features=train[0].size(-1),
                         horizon=train[1].size(-1)), save)
    return float(((z @ w.detach()).sigmoid() - target).square().mean())


@torch.inference_mode()
def score(model, test):
    s, a, y = test
    probs, outputs = [], []
    for x, act in zip(s[:, 0].split(512), a.split(512)):
        _, pred, logits = model(x, act)
        probs.append(logits.sigmoid())
        outputs.append(pred.mean(0))
    p = torch.cat(probs, 1)
    mean = p.mean(0)
    scores = dict(brier_by_step=(mean - y).square().mean(0).tolist(),
                  accuracy=float(((mean[:, -1] >= .5) == y[:, -1].bool()).float().mean()),
                  disagreement=float(p[:, :, -1].std(0, unbiased=False).mean()),
                  forecast_mae=float((torch.cat(outputs) - s[:, 1:]).abs().mean()))
    return scores


def cup_checks(model, test, directory):
    s, a, y = test
    # Same initial state, all eight interventions. Score selected policies on independent trials.
    contexts = s[:, 0].reshape(-1, 8, 32, s.size(-1))[:, 0, 0]
    observed = y[:, -1].reshape(-1, 8, 32).mean(-1)
    costs = a.sum(-1).reshape(-1, 8, 32)[:, :, 0] * 0.08
    picks = [plan(model, x, [0., 0.08], horizon=3) for x in contexts]
    indices = [sum(v * (2 ** (2-i)) for i, v in enumerate(p.actions)) for p in picks]
    chosen = torch.arange(len(indices)), indices
    with torch.inference_mode():
        risk = model(contexts, torch.zeros(len(contexts), 3, dtype=torch.long,
                                           device=contexts.device))[2].sigmoid()[:, :, -1].mean(0)
    # Store feedback from separate calibration trials only. Keep the remaining trials unseen.
    path = directory / "experience.sqlite"
    memory = ExperienceStore(path)
    scope = "calibration-" + str(time.time_ns())
    calibration = y[:, -1].reshape(-1, 8, 32)[:, 0]
    adjusted = []
    for i, state in enumerate(contexts.tolist()):
        for trial in range(4):
            memory.record(scope, str(i), state, [0]*3, float(calibration[i, trial]), f"calibration-{trial}")
        adjusted.append(memory.adapt(scope, str(i), state, [0]*3, float(risk[i]), strength=8.)[0])
    query = calibration[:, 4:]
    return dict(plan_break_rate=float(observed[chosen].mean()), wait_break_rate=float(observed[:, 0].mean()),
                plan_cost=float((observed + costs)[chosen].mean()),
                best_fixed_cost=float((observed + costs).mean(0).min()), example=asdict(picks[0]),
                prior_brier=float((query - risk[:, None]).square().mean()),
                feedback_brier=float((query - query.new_tensor(adjusted)[:, None]).square().mean()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("cup", "pen"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/pen"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=996)
    p.add_argument("--device", default="auto")
    p.add_argument("--modes", nargs="+", choices=("ema", "variance", "supervised"),
                   default=["ema", "variance", "supervised"])
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("steps must be positive")
    torch.set_num_threads(2)
    device = device_for(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    training, test = (cups() if args.task == "cup" else
                      (pen(args.data / "train.jsonl"), pen(args.data / "valid.jsonl")))
    summary = dict(task=args.task, seed=args.seed, steps=args.steps, device=str(device),
                   train=len(training[0]), test=len(test[0]),
                   quadratic_brier=baseline(training, test, args.out / "quadratic.pt"))
    print(json.dumps(summary), flush=True)
    training = tuple(v.to(device) for v in training)
    test = tuple(v.to(device) for v in test)
    for mode in args.modes:
        torch.manual_seed(args.seed)
        config = dict(features=training[0].size(-1), actions=2 if args.task == "cup" else 3, mode=mode)
        model = PredictiveEnsemble(**config).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=0.002)
        n = len(training[0])
        bootstrap = (torch.rand(len(model.heads), n, device=device) < 0.8).float()
        start = time.perf_counter()
        for _ in range(args.steps):
            idx = torch.randint(n, (128,), device=device)
            optim.zero_grad(set_to_none=True)
            loss = model.objective(*(v[idx] for v in training), bootstrap[:, idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            model.update()
        model.eval()
        metrics = score(model, test)
        metrics["seconds"] = round(time.perf_counter() - start, 2)
        if args.task == "cup":
            metrics.update(cup_checks(model, test, args.out))
        summary[mode] = metrics
        print(mode, json.dumps(metrics), flush=True)
        atomic_save(dict(config=config, model=model.state_dict(), task=args.task, seed=args.seed,
                         steps=args.steps, metrics=metrics), args.out / f"{mode}.pt")
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
