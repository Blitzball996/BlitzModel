"""Train a visual policy and latent world model on episode-isolated control data."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from .train import atomic_save, device_for
from .video import dataset
from .visuomotor import ActionWorld


def sample(data, episodes, starts, history, horizon):
    # At time t the last available command is t-1. Action t advances frame t to t+1.
    times = starts[:, None] + torch.arange(-history, horizon, device=starts.device)
    ep = episodes[:, None]
    frames = data["rgb"][ep, times + 1].float() / 255.
    actions = data["actions"][ep, times]
    return frames[:, :history], actions[:, :history], actions[:, history:], frames[:, history:]


def evaluation_batch(data, first, net):
    device = data["rgb"].device
    starts = torch.arange(net.history, data["rgb"].size(1) - net.horizon, 4, device=device)
    episodes = torch.arange(first, first + 5, device=device)
    return sample(data, episodes.repeat(len(starts)), starts.repeat_interleave(5), net.history, net.horizon)


def candidates(past, truth):
    """Five aligned recordings per starting time. Transfer displacements to the same origin."""
    delta = truth - past[:, -1:]
    bank = delta.reshape(-1, 5, *truth.shape[1:]).repeat_interleave(5, 0)
    shuffle = torch.rand(len(truth), 5, generator=torch.Generator().manual_seed(812)).argsort(1).to(truth.device)
    indices = torch.arange(len(truth), device=truth.device)
    label = (shuffle == (indices % 5)[:, None]).long().argmax(1)
    return bank[indices[:, None], shuffle] + past[:, -1:, None], label


def standardized(scores):
    return (scores - scores.mean(-1, keepdim=True)) / scores.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)


def combine(costs, forward, weight):
    return standardized(costs.mean(0)) + weight * standardized(forward)


def gates(costs, scores, threshold):
    ordered = scores.sort(1).values
    margin = ordered[:, 1] - ordered[:, 0]
    votes = costs.argmin(-1) == scores.argmin(-1)[None]
    return margin > threshold, votes.float().mean(0) >= 2/3, margin


def accepted(costs, scores, threshold):
    margin_ok, agreement_ok, margin = gates(costs, scores, threshold)
    return margin_ok & agreement_ok, margin


@torch.no_grad()
def assess(net, batch, weight, threshold=.2):
    x, past, truth, target = batch
    state = net.observe(x, past)
    options, labels = candidates(past, truth)
    goal = target[:, -1]
    costs, forward = net.score(state, goal, options)
    scores = combine(costs, forward, weight)
    # evaluation_batch groups five recordings per start. Wrap within the
    # time group so the first goal never comes from a different time.
    wrong_goal = goal.unflatten(0, (-1, 5)).roll(1, 1).flatten(0, 1)
    swapped, swapped_f = net.score(state, wrong_goal, options)
    confidence, _ = accepted(costs, scores, threshold)
    correct = scores.argmin(1) == labels
    policy = net.propose(state)
    y = (truth - past[:, -1:]) / net.scale
    velocity = (past[:, -1] - past[:, -2]) / net.scale
    extrap = velocity[:, None] * torch.arange(1, net.horizon+1, device=x.device)[None, :, None]
    normalized = (options - past[:, -1:, None]) / net.scale
    visual_only = net.observe(x, past.new_zeros(past.shape) + net.center)
    blank = net.observe(torch.zeros_like(x), past)

    def match(prediction):
        return (normalized - prediction[:, None]).abs().mean((-1, -2))

    def accuracy(s):
        return int((s.argmin(1) == labels).sum()) / len(labels)

    def mae(prediction):
        return float((prediction - y).abs().mean())

    metric = dict(n=len(x), hold_mae=mae(0), velocity_mae=mae(extrap), policy_mae=mae(policy),
                  blank_mae=mae(net.propose(blank)), removed_past_mae=mae(net.propose(visual_only)),
                  hold_accuracy=accuracy(match(torch.zeros_like(y))), velocity_accuracy=accuracy(match(extrap)),
                  history_accuracy=accuracy(match(policy)), inverse_accuracy=accuracy(costs.mean(0)),
                  combined_accuracy=accuracy(scores), swapped_goal_accuracy=accuracy(combine(swapped, swapped_f, weight)),
                  accepted=int(confidence.sum()), accepted_accuracy=float(correct[confidence].float().mean())
                  if confidence.any() else None, per_episode=correct.view(-1,5).float().mean(0).tolist())
    if weight:
        metric["forward_accuracy"] = accuracy(forward)
    return metric


def load_world(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "action-world-v1":
        raise ValueError("expected action-world-v1")
    net = ActionWorld(**payload["config"])
    net.load_state_dict(payload["state"])
    return net.to(device).eval(), {k: v for k, v in payload.items() if k != "state"}


def fit(data, out, steps, seed, jepa_weight, batch_size, config):
    out.mkdir(parents=True, exist_ok=False)
    device = data["rgb"].device
    torch.manual_seed(seed)
    model = ActionWorld(**config).to(device)
    model.fit_normalization(data["actions"][:40])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    validation = evaluation_batch(data, 40, model)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    started = time.perf_counter()
    weight = .4 if jepa_weight else 0.
    best = math.inf
    history = []
    for step in range(1, steps + 1):
        model.train()
        episodes = torch.randint(40, (batch_size,), device=device)
        starts = torch.randint(model.history, data["rgb"].size(1) - model.horizon, (batch_size,), device=device)
        batch = sample(data, episodes, starts, model.history, model.horizon)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(*batch, jepa_weight=jepa_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        model.update_teacher()
        if step % 100 == 0 or step == steps:
            model.eval()
            report = assess(model, validation, weight)
            history.append(dict(step=step, loss=float(loss.detach()), **report))
            objective = report["policy_mae"] + .2 * (1 - report["combined_accuracy"])
            print(json.dumps(dict(step=step, validation_objective=objective)), flush=True)
            if objective < best:
                best = objective
                atomic_save(dict(format="action-world-v1", state=model.state_dict(), config=config,
                                 fps=data["fps"], revision=data["revision"], seed=seed, step=step,
                                 jepa_weight=jepa_weight, ranking_weight=weight, margin=.2), out / "best.pt")
    net, meta = load_world(out / "best.pt", device)
    report = dict(**meta, steps=steps, batch_size=batch_size, bf16=use_bf16, history=history,
                  train_seconds=time.perf_counter() - started, device=str(device),
                  params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  test=assess(net, evaluation_batch(data, 45, net), weight))
    if device.type == "cuda":
        report["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report["test"]), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seed", type=int, default=996)
    p.add_argument("--jepa-weight", type=float, default=.25)
    args = p.parse_args(argv)
    if not 0 <= args.jepa_weight < math.inf or args.steps < 1 or args.batch < 2:
        p.error("invalid training budget or JEPA weight")
    torch.set_num_threads(2)
    data = dataset(args.data, device_for(args.device))
    fit(data, args.out, args.steps, args.seed, args.jepa_weight, args.batch, dict(history=3, horizon=8))


if __name__ == "__main__":
    main()
