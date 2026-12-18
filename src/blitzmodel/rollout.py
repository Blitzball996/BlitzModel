"""Multi-step JEPA dynamics with bootstrapped heads, imagination and risk-aware search."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .jepa import ema


class DynamicsHead(nn.Module):
    def __init__(self, width, actions, features):
        super().__init__()
        self.act = nn.Embedding(actions, width)
        self.cell = nn.GRUCell(width, width)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, features + 1))

    def forward(self, h, a):
        state = self.cell(self.act(a), h)
        output = self.readout(state)
        return state, output[..., :-1], output[..., -1]


class PredictiveEnsemble(nn.Module):
    """Fit complete sequences, with no teacher forcing or lookahead in recurrent steps."""

    def __init__(self, features, actions, width=64, heads=4, mode="ema"):
        super().__init__()
        if mode not in ("ema", "variance", "supervised") or min(width, features, actions, heads) < 1:
            raise ValueError("invalid dynamics configuration")
        self.mode = mode
        self.actions = actions
        self.encoder = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, width),
                                     nn.LayerNorm(width))
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        self.heads = nn.ModuleList(DynamicsHead(width, actions, features) for _ in range(heads))

    def forward(self, initial, actions):
        if actions.ndim != 2 or actions.size(1) == 0 or initial.size(0) != actions.size(0):
            raise ValueError("expected [batch, features] and nonempty [batch, horizon]")
        h = self.encoder(initial)
        paths = []
        for head in self.heads:
            state = h
            steps = []
            for a in actions.unbind(1):
                state, observation, logit = head(state, a)
                steps.append((state, observation, logit))
            paths.append(tuple(torch.stack(x, 1) for x in zip(*steps)))
        return tuple(torch.stack(x) for x in zip(*paths))

    def objective(self, states, actions, labels, bootstrap):
        latent, future, logits = self(states[:, 0], actions)
        targets = states[:, 1:]
        loss = F.binary_cross_entropy_with_logits(logits, labels.expand_as(logits), reduction="none")
        loss = loss + F.smooth_l1_loss(future, targets.expand_as(future), reduction="none").mean(-1)
        regularizer = loss.new_zeros(())
        if self.mode != "supervised":
            target = self.teacher(targets) if self.mode == "ema" else self.encoder(targets)
            loss = loss + 0.25 * (1 - F.cosine_similarity(latent, target[None], dim=-1))
            if self.mode == "variance":
                z = target.flatten(0, 1)
                regularizer = 0.1 * F.relu(1 - (z.var(0, unbiased=False) + 1e-4).sqrt()).mean()
        return (loss.mean(-1) * bootstrap).sum() / bootstrap.sum().clamp_min(1) + regularizer

    def update(self):
        if self.mode == "ema":
            ema(self.encoder, self.teacher, 0.98)


@dataclass(frozen=True)
class Plan:
    actions: tuple[int, ...]
    risk: float
    disagreement: float
    cost: float
    evaluated: int


@torch.inference_mode()
def plan(model, initial, costs, *, horizon=3, beam=8, risk_weight=0.5, early_margin=None):
    """Minimize terminal adverse-outcome probability plus action costs and head disagreement.

    The optional early exit only applies when the caller can safely stop at a shorter horizon.
    """
    if (initial.ndim != 1 or horizon < 1 or beam < 1 or len(costs) != model.actions
            or any(not math.isfinite(v) or v < 0 for v in [*costs, risk_weight])
            or (early_margin is not None and not 0 <= early_margin <= 1)):
        raise ValueError("invalid planning budget or costs")
    device = initial.device
    paths = torch.empty((1, 0), device=device, dtype=torch.long)
    penalty = initial.new_tensor(costs)
    evaluated = 0
    for depth in range(horizon):
        a = torch.arange(model.actions, device=device).repeat(len(paths))
        paths = torch.cat((paths.repeat_interleave(model.actions, 0), a[:, None]), 1)
        evaluated += len(paths)
        _, _, logits = model(initial.expand(len(paths), -1), paths)
        risks = logits[:, :, -1].sigmoid()
        mean, std = risks.mean(0), risks.std(0, unbiased=False)
        value = mean + risk_weight * std + penalty[paths].sum(-1)
        if not torch.isfinite(value).all():
            raise FloatingPointError("invalid plan scores")
        order = value.argsort()
        best = order[0]
        if depth + 1 == horizon or (early_margin is not None and len(order) > 1
                                   and value[order[1]] - value[best] >= early_margin
                                   and std[best] <= 0.05):
            return Plan(tuple(paths[best].tolist()), float(mean[best]), float(std[best]),
                        float(value[best]), evaluated)
        paths = paths[order[:beam]]
