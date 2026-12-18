"""Evaluate reversible action-head updates, including a rehearsal and retention control."""
import argparse
import copy
import json
from pathlib import Path

import torch

from .action_train import load_world, sample
from .train import atomic_save, device_for
from .video import dataset


def slices(model, data, episodes, starts):
    idx = torch.tensor(episodes, device=model.center.device)
    start = torch.tensor(starts, device=model.center.device)
    return sample(data, idx.repeat_interleave(len(start)), start.repeat(len(idx)),
                  model.history, model.horizon)[:3]


@torch.no_grad()
def error(model, batch):
    frames, past, actual = batch
    state = model.observe(frames, past)
    forecast = model.propose(state)
    return float((forecast - (actual - state.previous[:, None]) / model.scale).abs().mean())


@torch.no_grad()
def adjust(model, feedback, anchors=None, ridge=20.):
    frames, past, actual = feedback
    if anchors is not None:
        old_images, old_past, _ = anchors
        old = model.observe(old_images, old_past)
        frozen = old.previous[:, None] + model.propose(old) * model.scale
        frames = torch.cat((frames, old_images))
        past = torch.cat((past, old_past))
        actual = torch.cat((actual, frozen))
    state = model.observe(frames, past)
    model.update_from_feedback(state, actual, ridge)


def experiment(model, data):
    if data["stride"] != 5 or model.horizon != 8 or model.history != 3:
        raise ValueError("protocol requires 10 Hz, three frames of context and eight predictions")
    # Episodes 40..44 were previously used for validation. They are only a retention probe.
    old = slices(model, data, range(40, 45), range(3, 71, 8))
    anchors = slices(model, data, range(0, 40, 2), [5, 29, 53])
    rows = []
    for episode in range(45, 50):
        feedback = slices(model, data, [episode], [3, 15, 27])
        query = slices(model, data, [episode], [40, 52, 64])
        for mode in ("base", "feedback", "rehearsal"):
            candidate = copy.deepcopy(model)
            if mode != "base":
                adjust(candidate, feedback, anchors if mode == "rehearsal" else None)
            rows.append(dict(episode=episode, mode=mode, fitted=error(candidate, feedback),
                             future=error(candidate, query), retention=error(candidate, old)))
    averages = {}
    for mode in ("base", "feedback", "rehearsal"):
        averages[mode] = {key: sum(r[key] for r in rows if r["mode"] == mode) / 5
                          for key in ("fitted", "future", "retention")}
    return dict(averages=averages, episodes=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--episode", type=int, choices=range(50))
    p.add_argument("--starts", type=int, nargs="+")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("use a new output path to retain the previous weights or report")
    if (args.episode is None) != (args.starts is None):
        p.error("specify --episode and --starts together")
    device = device_for(args.device)
    model, meta = load_world(args.checkpoint, device)
    data = dataset(args.data, device)
    if data["revision"] != meta["revision"] or data["fps"] != meta["fps"]:
        p.error("dataset mismatch")
    if args.episode is None:
        if meta.get("feedback"):
            p.error("run the comparison from the original model")
        results = experiment(model, data)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
        print(json.dumps(results["averages"]))
        return
    if data["stride"] != 5:
        p.error("calibration protocol needs 10 Hz")
    prior = meta.get("feedback", [])
    ids = [[args.episode, t] for t in args.starts]
    if (len(args.starts) > 64 or len(set(args.starts)) != len(args.starts)
            or any(item in prior for item in ids) or min(args.starts) < model.history
            or max(args.starts) + model.horizon >= data["rgb"].size(1)):
        p.error("duplicate or out of range correction")
    batch = slices(model, data, [args.episode], args.starts)
    anchors = slices(model, data, range(0, 40, 2), [5, 29, 53])
    before = error(model, batch)
    adjust(model, batch, anchors)
    after = error(model, batch)
    if not after < before:
        raise RuntimeError("update did not improve the observed examples")
    meta["feedback"] = prior + ids
    atomic_save(dict(state=model.state_dict(), **meta), args.out)
    print(json.dumps(dict(fitted_before=before, fitted_after=after, feedback=meta["feedback"])))


if __name__ == "__main__":
    main()
