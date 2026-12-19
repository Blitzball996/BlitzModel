"""Multi-domain pretraining, isolated branch updates, and held-out empirical checks."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import chain
import json
from pathlib import Path
import time

import torch

from .config import BlitzConfig
from .episodes import load_source, pack
from .unified import SharedWorld


def paired_commands(ids, actions):
    times, buckets = defaultdict(int), defaultdict(list)
    for row, ep in enumerate(ids):
        buckets[times[ep]].append(row)
        times[ep] += 1
    index = torch.arange(len(actions))
    for rows in buckets.values():
        if len(rows) >= 2:
            index[rows] = torch.tensor(rows[1:] + rows[:1])
    return actions[index], (actions[index] != actions).any(1)


@torch.inference_mode()
def evaluate(model, name, data):
    x, u, y = data["test"]
    ids = data.ids["test"]
    train_x, train_u, train_y = data["train"]
    def linear(a, b):
        return torch.cat((a, b, torch.ones(len(a), 1)), 1).double()
    design = linear(train_x, train_u)
    coef = torch.linalg.solve(design.T @ design + 1e-4 * torch.eye(design.size(1)),
                              design.T @ (train_y - train_x).double())
    ridge = x + (linear(x, u) @ coef).float()
    def predict(actions):
        results = [model(name, s, a)[:2] for s, a in zip(x.split(256), actions.split(256))]
        return tuple(torch.cat(values) for values in zip(*results))
    policy, forecast = predict(u)
    alternate, different = paired_commands(ids, u)
    _, swapped = predict(alternate)
    def mae(z):
        return float((z-y).abs().mean())
    return dict(test_transitions=len(x), test_episodes=len(set(ids)), state_mae=mae(forecast), hold_mae=mae(x),
                linear_mae=mae(ridge), changed_commands=int(different.sum()),
                recorded_subset_mae=float((forecast-y)[different].abs().mean()) if different.any() else None,
                swapped_vs_recorded_mae=float((swapped-y)[different].abs().mean()) if different.any() else None,
                policy_mae=float((policy-u).abs().mean()),
                mean_command_mae=float((model.domains[name].u_center-u).abs().mean()))


@torch.inference_mode()
def closed_loop(model, count=32):
    from .embodied import run_episode

    def control(obs):
        x = torch.tensor(obs, dtype=torch.float32).view(1, -1)
        return model("dock", x)[0][0].clamp(-1, 1).numpy()

    results = {}
    for scenario in ("nominal", "gust", "jam"):
        runs = [run_episode(seed, scenario=scenario, controller=control)
                for seed in range(10000, 10000 + count)]
        results[scenario] = dict(episodes=count, successes=sum(r["success"] for r in runs),
                                 mean_steps=sum(r["steps"] for r in runs)/count,
                                 reasons={k: sum(r["reason"] == k for r in runs)
                                          for k in sorted({r["reason"] for r in runs})})
    return results


def train(groups, *, steps, batch, seed, output, init=None, joint=False, config=None, device="cpu",
          update_existing=False):
    if min(steps, batch) < 1 or not groups:
        raise ValueError("positive steps, batch and domains required")
    output = Path(output)
    if output.exists():
        raise FileExistsError("use a fresh directory to keep all previous weights")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if init:
        if config:
            raise ValueError("the checkpoint defines the model architecture")
        model, history = SharedWorld.load(init)
    else:
        model, history = SharedWorld({}, config), []
        joint = True
    existing = set(model.domains)
    if existing.intersection(groups) and not (joint or update_existing):
        raise ValueError("select only a new domain, or explicitly set --update-existing or --joint")
    manifests = {name: data.manifest() for name, data in groups.items()}
    for stage in history:
        for name in set(stage["domains"]).intersection(groups):
            prior = stage.get("episode_digests", {}).get(name)
            if not prior:
                raise ValueError("previous split unavailable for requested domain")
            if any(set(prior[a]).intersection(manifests[name][b])
                   for a, b in (("train", "test"), ("test", "train"))):
                raise ValueError("episode split changed across checkpoints")
    for name, splits in groups.items():
        x, u, y = splits["train"]
        shape = (x.size(1), u.size(1))
        if name not in model.domains:
            model.add(name, *shape)
            model.domains[name].fit_units(x, u, y)
        elif shape != model.domains[name].dimensions:
            raise ValueError("existing domain has different observation or action dimensions")
    model = model.to(device).train()
    params = model.trainable(list(groups), joint=joint)
    optimizer = torch.optim.AdamW(params, lr=.002, weight_decay=.001)
    batches = {n: tuple(a.to(device) for a in s["train"]) for n, s in groups.items()}
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    losses = []
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        # One equally weighted batch per domain. Larger datasets cannot crowd out small ones.
        for name, dataset in batches.items():
            ix = torch.randint(len(dataset[0]), (batch,), generator=generator).to(device)
            loss = model.loss(name, *(a[ix] for a in dataset)) / len(batches)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if i in (0, steps - 1) or (i+1) % 100 == 0:
            losses.append([i+1, total])
    elapsed = time.perf_counter() - started
    model = model.cpu().eval()
    record = dict(domains=list(groups), mode="joint" if joint else "branch",
                  seed=seed, steps=steps, batch_per_domain=batch,
                  train_counts={n: len(v[0]) for n, v in batches.items()})
    record["frozen_domains"] = sorted(existing.difference(groups))
    model.save(output / "world.pt", history + [dict(record, episode_digests=manifests)])
    loaded, _ = SharedWorld.load(output / "world.pt")
    preserved = None
    if not joint:
        prior, _ = SharedWorld.load(init)
        saved = loaded.state_dict()
        keys = [key for key in prior.state_dict() if key.startswith("core.") or
                any(key.startswith(f"domains.{n}.") for n in record["frozen_domains"])]
        preserved = all(torch.equal(v, saved[k]) for k, v in prior.state_dict().items() if k in keys)
        if not preserved:
            raise RuntimeError("a frozen tensor changed")
    report = dict(**record, train_seconds=elapsed, device=str(device), losses=losses,
                  parameters=sum(p.numel() for p in loaded.parameters()),
                  updated_parameters=sum(p.numel() for p in params),
                  frozen_tensors_verified=preserved,
                  test={n: evaluate(loaded, n, s) for n, s in groups.items()})
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return loaded, report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", default=["dock", "robot"], help="dock, robot, pen or JSONL file paths")
    p.add_argument("--cache", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--config", type=Path)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=996)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--update-existing", action="store_true", help="explicitly update selected existing branches")
    p.add_argument("--joint", action="store_true", help="when resuming, update shared weights with all domains")
    p.add_argument("--closed-loop", action="store_true", help="run the dock policy on held-out simulator starts")
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    groups = pack(chain.from_iterable(load_source(src, args.cache) for src in args.source))
    if args.closed_loop and "dock" not in groups and not args.init:
        p.error("closed-loop check needs a dock domain")
    config = BlitzConfig.from_yaml(args.config) if args.config else None
    model, report = train(groups, steps=args.steps, batch=args.batch, seed=args.seed, output=args.out,
                          init=args.init, joint=args.joint, config=config, device=args.device,
                          update_existing=args.update_existing)
    if args.closed_loop:
        if "dock" not in model.domains or model.domains["dock"].dimensions != (6, 2):
            p.error("closed-loop check requires a trained dock policy")
        report["closed_loop"] = closed_loop(model)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
