"""Offline action-intervention diagnostics for the visual world model.

This benchmark keeps the observation history fixed, swaps the future action
chunk, and measures latent sensitivity. Swapped chunks do not have observed
future frames, so their error is intentionally reported as unavailable rather
than treated as ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .action_train import load_world, sample
from .train import device_for
from .video import dataset


@torch.no_grad()
def evaluate(model, data, first=45, count=5, stride=8):
    device = data["rgb"].device
    if (any(type(v) is not int for v in (first, count, stride)) or
            first < 0 or count < 2 or first + count > data["rgb"].size(0) or stride < 1):
        raise ValueError("choose at least two valid episodes and a positive stride")
    if data["rgb"].size(1) <= model.history + model.horizon:
        raise ValueError("episode too short for a complete prediction window")
    starts = torch.arange(model.history, data["rgb"].size(1) - model.horizon, stride,
                          device=device)
    episodes = torch.arange(first, first + count, device=device)
    ep = episodes.repeat_interleave(len(starts))
    st = starts.repeat(len(episodes))
    frames, past, truth, targets = sample(data, ep, st, model.history, model.horizon)
    state = model.observe(frames, past)
    truth_path = model.predict(state, truth)
    target_path = model.teacher(targets)
    truth_error = (1 - F.cosine_similarity(truth_path, target_path, dim=-1)).mean()
    # A deterministic intervention swaps each chunk with the next recording at
    # the same time. Only the model's response is measured for this branch.
    # Rows are episode-major. A one-row shift would mostly change time
    # within the same recording, confounding the intervention with motion.
    swapped = truth.unflatten(0, (count, len(starts))).roll(-1, 0).flatten(0, 1)
    swapped_path = model.predict(state, swapped)
    sensitivity = (1 - F.cosine_similarity(truth_path[:, -1], swapped_path[:, -1], dim=-1)).mean()
    action_distance = (truth - swapped).abs().mean()
    horizon_error = 1 - F.cosine_similarity(truth_path, target_path, dim=-1)
    return {
        "first_episode": first,
        "stride": stride,
        "swap": "next episode (cyclic), same start, absolute controls",
        "windows": len(truth),
        "episodes": count,
        "horizon": model.horizon,
        "truth_open_loop_latent_error": float(truth_error),
        "truth_error_by_step": horizon_error.mean(0).tolist(),
        "action_swap_sensitivity": float(sensitivity),
        "action_swap_distance": float(action_distance),
        "swapped_counterfactual_error": None,
        "interpretation": "swapped chunks have no observed future frame and are not scored as ground truth",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a new output path")
    device = device_for(args.device)
    model, meta = load_world(args.checkpoint, device)
    data = dataset(args.data, device)
    if data["revision"] != meta["revision"] or data["fps"] != meta["fps"]:
        parser.error("dataset mismatch")
    result = dict(format="counterfactual-v2", checkpoint=str(args.checkpoint),
                  jepa_weight=meta.get("jepa_weight"), **evaluate(model, data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
