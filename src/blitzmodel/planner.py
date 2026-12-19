"""Offline visual planning with a train-only trajectory library and RGB previews."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch

from .action_train import combine, evaluation_batch, gates, load_world
from .stream import StreamModel
from .train import device_for
from .video import dataset


class VisualPlanner:
    def __init__(self, model, meta, data):
        if meta["revision"] != data["revision"] or meta["fps"] != data["fps"]:
            raise ValueError("camera time base or revision mismatch")
        self.model = model.eval()
        self.meta = meta
        self.device = model.center.device
        actions = data["actions"][:40]
        # The library has only past controls and training displacements. No test frames.
        sequences = actions.unfold(1, model.history + model.horizon, 1).transpose(-1, -2)
        sequences = sequences[:, :-1].flatten(0, 1)
        self.keys = ((sequences[:, :model.history] - model.center) / model.scale).flatten(1)
        self.values = sequences[:, model.history:] - sequences[:, model.history-1:model.history]
        self.limit = None

    @torch.inference_mode()
    def calibrate(self, data):
        # Select by inverse-model residual only, without consulting held-out actions.
        x, past, _, targets = evaluation_batch(data, 40, self.model)
        results = self.rank(x, past, targets[:, -1])
        self.limit = float(torch.quantile(results["residual"], .70))
        return self.limit

    def proposals(self, state, past, count):
        net = self.model
        if not 3 <= count <= min(len(self.keys) + 2, 32):
            raise ValueError("expected between 3 and 32 proposals")
        dist = torch.cdist(((past - net.center) / net.scale).flatten(1), self.keys)
        nearest = dist.topk(count - 2, largest=False).indices
        learned = net.propose(state) * net.scale
        hold = torch.zeros_like(learned)
        delta = torch.cat((learned[:, None], hold[:, None], self.values[nearest]), 1)
        return (delta + state.previous[:, None, None]).clamp(net.low, net.high)

    def refine(self, state, goal_code, candidates):
        """Optional proposal substitution before the usual ranking and abstention gates."""
        return candidates, {}

    @torch.inference_mode()
    def rank(self, frames, past, goal, count=8):
        model = self.model
        if (frames.shape[1:] != (model.history, 3, 72, 96) or
                goal.shape != frames[:, -1].shape or not torch.isfinite(past).all()
                or not torch.isfinite(frames).all() or not torch.isfinite(goal).all()):
            raise ValueError("invalid observations or commands")
        state = model.observe(frames, past)
        candidates = self.proposals(state, past, count)
        goal_code = model.visual(goal[:, None])[:, 0]
        candidates, details = self.refine(state, goal_code, candidates)
        costs, forward = model.score_features(state, goal_code, candidates)
        scores = combine(costs, forward, self.meta["ranking_weight"])
        if not torch.isfinite(scores).all():
            raise FloatingPointError("invalid trajectory scores")
        margin_ok, agreement_ok, margin = gates(costs, scores, self.meta["margin"])
        use = margin_ok & agreement_ok
        best = scores.argmin(-1)
        rows = torch.arange(len(best), device=self.device)
        selected = candidates[rows, best]
        residual = costs.mean(0)[rows, best]
        original = use
        if self.limit is not None:
            use = use & (residual <= self.limit)
        return dict(candidates=candidates, selected=selected, index=best, margin=margin, use=use,
                    margin_ok=margin_ok, agreement_ok=agreement_ok,
                    scores=scores, spread=costs.std(0, unbiased=False), residual=residual, original=original,
                    **details)


def load_rgb(path, device, meta):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["revision"] != meta["revision"] or saved["fps"] != meta["fps"]:
        raise ValueError("RGB decoder and planner use incompatible observations")
    rgb = StreamModel(**saved["config"])
    rgb.load_state_dict(saved["weights"])
    return rgb.to(device).eval()


@torch.inference_mode()
def replan(planner, data):
    """Replay recorded observations with a fixed endpoint. The simulator never acts."""
    net = planner.model
    starts = torch.arange(net.history, data["rgb"].size(1) - net.horizon,
                          net.horizon, device=net.center.device).repeat_interleave(5)
    episodes = torch.arange(45, 50, device=net.center.device).repeat(len(starts) // 5)
    goal = data["rgb"][episodes, starts + net.horizon].float() / 255
    updates, policies, holds, labels, kept = [], [], [], [], []
    for offset in range(net.horizon):
        now = starts + offset
        past_idx = now[:, None] + torch.arange(-net.history, 0, device=net.center.device)
        images = data["rgb"][episodes[:, None], past_idx + 1].float() / 255
        past = data["actions"][episodes[:, None], past_idx]
        plan = planner.rank(images, past, goal)
        if offset == 0:
            open_plan = plan["selected"]
            open_policy = plan["candidates"][:, 0]
        updates.append(plan["selected"][:, 0])
        policies.append(plan["candidates"][:, 0, 0])
        holds.append(past[:, -1])
        labels.append(data["actions"][episodes, now])
        kept.append(plan["use"])
    actual = torch.stack(labels, 1)
    def mae(x):
        return float(((x - actual) / net.scale).abs().mean())
    return dict(windows=len(starts), updates=len(starts)*net.horizon, open_plan=mae(open_plan),
                open_policy=mae(open_policy), replan=mae(torch.stack(updates, 1)),
                reobserve_policy=mae(torch.stack(policies, 1)), hold_previous=mae(torch.stack(holds, 1)),
                accepted=int(torch.stack(kept).sum()))


@torch.inference_mode()
def benchmark(planner, data, rgb):
    x, past, actual, future = evaluation_batch(data, 45, planner.model)
    # The goal is explicit. No intermediate targets or actual commands enter ranking.
    result = planner.rank(x, past, future[:, -1])
    proposed = result["candidates"]
    errors = ((proposed - actual[:, None]) / planner.model.scale).abs().mean((2, 3))
    idx = torch.arange(len(x), device=x.device)
    chosen = errors[idx, result["index"]]
    active = result["use"]
    predicted = rgb(x[:, -1], past[:, -1], result["selected"])
    policy_rgb = rgb(x[:, -1], past[:, -1], proposed[:, 0])
    elapsed = []
    for step in range(106):
        row = step % len(x)
        sl = slice(row, row + 1)
        t = time.perf_counter()
        plan = planner.rank(x[sl], past[sl], future[sl, -1])
        plan["selected"].cpu()
        if step >= 6:
            elapsed.append(1000 * (time.perf_counter() - t))
    original = result["original"]
    return dict(rolling=replan(planner, data), windows=len(x), accepted=int(active.sum()),
                policy_mae=float(errors[:, 0].mean()),
                limit=planner.limit, original_accepted=int(original.sum()),
                original_mae=float(chosen[original].mean()) if original.any() else None,
                declined_mae=float(chosen[~active].mean()) if (~active).any() else None,
                accepted_policy_mae=float(errors[active, 0].mean()) if active.any() else None,
                hold_mae=float(errors[:, 1].mean()), nearest_mae=float(errors[:, 2].mean()),
                selected_mae=float(chosen.mean()), oracle_mae=float(errors.amin(-1).mean()),
                accepted_mae=float(chosen[active].mean()) if active.any() else None,
                selected_preview_mse=float((predicted - future).square().mean()),
                policy_preview_mse=float((policy_rgb - future).square().mean()),
                hold_preview_mse=float((x[:, -1:] - future).square().mean()),
                planner_median_ms=sorted(elapsed)[49], planner_p95_ms=sorted(elapsed)[94],
                history=planner.model.history, horizon=planner.model.horizon,
                training_candidates=len(planner.keys), candidates_per_case=proposed.size(1))


def recorded_goal(data, net, episode, start):
    if type(episode) is not int or not 0 <= episode < data["rgb"].size(0):
        raise ValueError("invalid episode")
    if type(start) is not int or not net.history <= start < data["rgb"].size(1) - net.horizon:
        raise ValueError("start would cross an episode boundary")
    history = slice(start - net.history + 1, start + 1)
    frames = data["rgb"][episode, history][None].float() / 255
    past = data["actions"][episode, start-net.history:start][None]
    goal = data["rgb"][episode, start+net.horizon][None].float() / 255
    return frames, past, goal


def decision(result, limit):
    accepted_plan = bool(result["use"][0])
    return dict(offline_only=True, accepted=accepted_plan,
                inverse_residual=float(result["residual"][0]), limit=limit,
                decision="candidate" if accepted_plan else "abstain",
                index=int(result["index"][0]), margin=float(result["margin"][0]),
                candidate_scores=result["scores"][0].tolist(),
                head_spread=result["spread"][0].tolist(),
                proposed_controls=result["selected"][0].tolist() if accepted_plan else None)


def read_request(path, model):
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(spec, dict) or not isinstance(spec.get("frames"), list)
            or len(spec["frames"]) != model.history or
            not all(isinstance(x, str) and x.strip() for x in [*spec["frames"], spec.get("goal")])):
        raise ValueError("provide chronological frame paths and a goal path")
    if (not isinstance(spec.get("past"), list) or len(spec["past"]) != model.history or
            any(not isinstance(row, list) or len(row) != model.controls or
                any(type(x) not in (int, float) for x in row) for row in spec["past"])):
        raise ValueError("expected one complete numeric control vector per observed frame")
    def read(name):
        # Preserve the 4:3 aspect ratio used by the ALOHA video converter.
        import numpy as np
        with Image.open(path.parent / name) as image:
            rgb = image.convert("RGB").resize((96, 72), Image.Resampling.BILINEAR)
            return torch.tensor(np.array(rgb), device=model.center.device).permute(2, 0, 1).float() / 255
    frames = torch.stack([read(name) for name in spec["frames"]])[None]
    past = model.center.new_tensor(spec["past"])[None]
    return frames, past, read(spec["goal"])[None]


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/world996/best.pt"))
    p.add_argument("--rgb", type=Path, default=Path("runs/cup_rgb_control/best.pt"))
    p.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--start", type=int, default=19)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--episode", type=int, choices=range(50), default=45)
    modes.add_argument("--request", type=Path)
    modes.add_argument("--benchmark", action="store_true")
    args = p.parse_args(argv)
    device = device_for(args.device)
    net, meta = load_world(args.checkpoint, device)
    data = dataset(args.data, device)
    planner = VisualPlanner(net, meta, data)
    planner.calibrate(data)
    rgb = load_rgb(args.rgb, device, meta)
    if args.benchmark:
        if meta.get("feedback"):
            p.error("benchmark requires a checkpoint before feedback")
        results = benchmark(planner, data, rgb)
        args.out.mkdir(parents=True, exist_ok=False)
    else:
        if args.request:
            frames, past, goal = read_request(args.request, net)
        else:
            frames, past, goal = recorded_goal(data, net, args.episode, args.start)
        result = planner.rank(frames, past, goal)
        preview = rgb(frames[:, -1], past[:, -1], result["selected"])
        results = decision(result, planner.limit)
        args.out.mkdir(parents=True, exist_ok=False)
        triptych = torch.cat((frames[0, -1:].expand_as(preview[0]), preview[0],
                              goal.expand_as(preview[0])), dim=-1)
        images = [Image.fromarray(item).resize((864,216), Image.Resampling.BICUBIC)
                  for item in (triptych.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()]
        images[0].save(args.out / "preview.gif", save_all=True, append_images=images[1:],
                       duration=round(1000 / data["fps"]), loop=0)
        images[-1].save(args.out / "last.png")
    (args.out / "result.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({k: v for k, v in results.items() if k != "proposed_controls"}))


if __name__ == "__main__":
    main()
