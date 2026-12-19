"""Goal-conditioned episodic proposals. No test trajectories are stored or calibrated on."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .action_train import evaluation_batch, load_world
from .episodic import EpisodicLatentMemory
from .planner import VisualPlanner, decision, replan
from .video import dataset


def key_for(net, state, goal):
    """Give history, visual change and recent controls equal cosine weight."""
    parts = (state.code, goal - state.visual, (state.previous - net.center) / net.scale)
    return torch.cat([F.normalize(x, dim=1) for x in parts], 1)


class RecallPlanner(VisualPlanner):
    """Use a training demonstration in the last candidate slot. Never add a ninth option."""

    def __init__(self, model, meta, data, *, capacity=1024, min_score=.8, control_only=False):
        super().__init__(model, meta, data)
        if not 0 < min_score <= 1:
            raise ValueError("require a positive cosine threshold")
        width = model.center.numel() + 2 * model.transition.hidden_size
        self.memory = EpisodicLatentMemory(width, model.controls * model.horizon,
                                           capacity=capacity, temperature=.03, novelty=1.)
        self.source = torch.full((capacity, 2), -1, dtype=torch.long)
        self.min_score = min_score
        self.control_only = control_only
        self.weight = 0.
        self.validation = {}
        if not control_only:
            self._build(data)

    @torch.inference_mode()
    def _build(self, data):
        net = self.model
        # Interleave episodes. Thin by a fixed stride, independently of scores or labels.
        starts = torch.arange(net.history, data["rgb"].size(1) - net.horizon, 4, device=self.device)
        ep = torch.arange(40, device=self.device).repeat(len(starts))
        at = starts.repeat_interleave(40)
        n = min(len(at), self.memory.capacity)
        rows = torch.linspace(0, len(at) - 1, n, device=self.device).round().long()
        for batch in rows.split(64):
            e, t = ep[batch], at[batch]
            hist = t[:, None] + torch.arange(-net.history, 0, device=self.device)
            future = t[:, None] + torch.arange(net.horizon, device=self.device)
            frames = data["rgb"][e[:, None], hist + 1].float() / 255
            past = data["actions"][e[:, None], hist]
            goal = data["rgb"][e, t + net.horizon].float() / 255
            state = net.observe(frames, past)
            keys = key_for(net, state, net.visual(goal[:, None])[:, 0]).cpu()
            values = ((data["actions"][e[:, None], future] - past[:, -1:]) / net.scale).flatten(1).cpu()
            for i, origin in enumerate(torch.stack((e, t), 1).cpu()):
                slot = self.memory.size
                if self.memory.write(keys[i:i+1], values[i:i+1]):
                    self.source[slot] = origin
        self.memory.to(self.device)
        self.source = self.source.to(self.device)

    def refine(self, state, goal_code, candidates):
        if self.control_only:
            # Same slot and mixing grid, but only the original control-history neighbours.
            if self.weight:
                neighbour = candidates[:, 2:6].mean(1)
                candidates[:, -1] = torch.lerp(candidates[:, 0], neighbour, self.weight)
            return candidates, {}
        if not self.memory.size:
            return candidates, {}
        net = self.model
        query = key_for(net, state, goal_code)
        read = self.memory.read(query, k=4, min_score=self.min_score)
        slots = read.indices[:, 0]
        hit = slots >= 0
        origins = self.source[slots.clamp_min(0)].masked_fill(~hit[:, None], -1)
        enabled = hit & (self.weight > 0)
        proposal = state.previous[:, None] + read.value.reshape(-1, net.horizon, net.controls) * net.scale
        blend = torch.lerp(candidates[:, 0], proposal, self.weight).clamp(net.low, net.high)
        candidates[:, -1] = torch.where(enabled[:, None, None], blend, candidates[:, -1])
        return candidates, dict(memory_hit=hit, memory_proposed=enabled, origin=origins,
                                cosine=read.scores[:, 0])

    @torch.inference_mode()
    def calibrate(self, data):
        """Select mixing weight on episodes 40..44. Zero keeps every baseline proposal."""
        frames, past, actual, targets = evaluation_batch(data, 40, self.model)
        self.limit = None
        self.validation = {}
        for weight in (0., .25, .5, 1.):
            self.weight = weight
            result = self.rank(frames, past, targets[:, -1])
            self.validation[weight] = float(((result["selected"] - actual) / self.model.scale).abs().mean())
        self.weight = min(self.validation, key=self.validation.get)
        return super().calibrate(data)

    def describe(self, result):
        if self.limit is None:
            raise ValueError("calibrate the planner first")
        report = decision(result, self.limit)
        report["margin_ok"] = bool(result["margin_ok"][0])
        report["agreement_ok"] = bool(result["agreement_ok"][0])
        hit = "memory_hit" in result and bool(result["memory_hit"][0])
        proposal = hit and bool(result["memory_proposed"][0])
        report["recall"] = dict(entries=self.memory.size, weight=self.weight, hit=hit,
                                nearest=result["origin"][0].tolist() if hit else None,
                                cosine=float(result["cosine"][0]) if hit else None,
                                proposed=proposal, selected=proposal and
                                report["index"] == result["candidates"].size(1) - 1)
        return report


@torch.inference_mode()
def compare(model, meta, data):
    if meta.get("feedback"):
        raise ValueError("use a checkpoint without test feedback")
    recall = RecallPlanner(model, meta, data)
    control = RecallPlanner(model, meta, data, control_only=True)
    base = VisualPlanner(model, meta, data)
    for planner in (base, control, recall):
        planner.calibrate(data)
    frames, past, actual, targets = evaluation_batch(data, 45, model)

    def evaluate(planner):
        r = planner.rank(frames, past, targets[:, -1])
        error = ((r["selected"] - actual) / model.scale).abs().mean((1, 2))
        accepted = r["use"]
        eligible = r["original"].nonzero(as_tuple=True)[0]
        # Fixed coverage diagnostic only. This never changes an actual decision.
        n = len(error) // 3
        lowest = eligible[r["residual"][eligible].argsort()[:n]]
        elapsed = []
        for i in range(35):
            row = slice(i % len(frames), i % len(frames) + 1)
            start = time.perf_counter()
            planner.rank(frames[row], past[row], targets[row, -1])["selected"].cpu()
            if i >= 5:
                elapsed.append(1000 * (time.perf_counter() - start))
        metrics = dict(windows=len(error), candidates=r["candidates"].size(1),
                       mae=float(error.mean()), by_episode=error.view(-1, 5).mean(0).tolist(),
                       lowest_third_mae=float(error[lowest].mean()) if len(lowest) == n else None,
                       median_ms=sorted(elapsed)[14], p95_ms=sorted(elapsed)[28],
                       accepted=int(accepted.sum()), residual_limit=planner.limit,
                       accepted_mae=float(error[accepted].mean()) if accepted.any() else None)
        if "memory_hit" in r:
            chosen = r["memory_proposed"] & (r["index"] == r["candidates"].size(1) - 1)
            metrics.update(hits=int(r["memory_hit"].sum()), proposals=int(r["memory_proposed"].sum()),
                           selected=int(chosen.sum()), accepted_selected=int((chosen & accepted).sum()))
        return metrics

    return dict(entries=recall.memory.size, min_cosine=recall.min_score,
                validation_mae=recall.validation, selected_weight=recall.weight,
                baseline=evaluate(base), recall=evaluate(recall),
                control_blend=dict(**evaluate(control), weight=control.weight, validation_mae=control.validation),
                rolling_baseline=replan(base, data), rolling_recall=replan(recall, data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--checkpoints", nargs="+", type=Path,
                   default=[Path("runs/world996/best.pt"), Path("runs/world-997-0.25/best.pt")])
    p.add_argument("--out", type=Path, default=Path("runs/recall.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    data = dataset(args.data, "cpu")
    report = {str(path.as_posix()): compare(*load_world(path, "cpu"), data) for path in args.checkpoints}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
