"""Causal action chunks, goal matching and action-conditioned future embeddings."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .jepa import ema


class VisualState(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 32, 1), nn.SiLU(), nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(), nn.Linear(32 * 4 * 6, width), nn.LayerNorm(width))

    def forward(self, frames):
        return self.net(frames.flatten(0, 1) - .5).unflatten(0, frames.shape[:2])


@dataclass
class State:
    code: Tensor
    previous: Tensor
    visual: Tensor


class ActionWorld(nn.Module):
    """A shared history representation feeds policy, forward and inverse heads."""
    def __init__(self, width=128, controls=14, history=3, horizon=8, heads=3):
        super().__init__()
        if min(width, controls, history, horizon, heads) < 1:
            raise ValueError("network dimensions must be positive")
        self.history, self.horizon, self.controls = history, horizon, controls
        self.visual = VisualState(width)
        self.teacher = copy.deepcopy(self.visual).requires_grad_(False)
        self.register_buffer("center", torch.zeros(controls))
        self.register_buffer("scale", torch.ones(controls))
        self.register_buffer("low", torch.zeros(controls))
        self.register_buffer("high", torch.zeros(controls))
        self.encode = nn.Sequential(
            nn.Linear(history * (width + controls), width * 2), nn.LayerNorm(width * 2),
            nn.SiLU(), nn.Linear(width * 2, width), nn.LayerNorm(width))
        self.policy = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, horizon * controls))
        self.transition = nn.GRU(2 * controls, width, batch_first=True)
        self.project = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))
        self.inverse = nn.ModuleList(nn.Sequential(
            nn.Linear(3 * width, width * 2), nn.SiLU(), nn.Dropout(.1),
            nn.Linear(width * 2, controls * horizon)) for _ in range(heads))

    @torch.no_grad()
    def fit_normalization(self, actions):
        train = actions.flatten(0, 1)
        self.center.copy_(train.mean(0))
        self.scale.copy_(train.std(0, unbiased=False).clamp_min(.01))
        self.low.copy_(train.amin(0))
        self.high.copy_(train.amax(0))

    def observe(self, frames, past):
        if frames.shape[:2] != past.shape[:2] or past.shape[1:] != (self.history, self.controls):
            raise ValueError("unaligned frame and action history")
        z = self.visual(frames)
        features = torch.cat((z, (past - self.center) / self.scale), -1)
        return State(self.encode(features.flatten(1)), past[:, -1], z[:, -1])

    def propose(self, state):
        return self.policy(state.code).reshape(-1, self.horizon, self.controls)

    def predict(self, state, actions):
        if actions.shape != (len(state.code), self.horizon, self.controls):
            raise ValueError("expected one complete action sequence per history")
        delta = (actions - state.previous[:, None]) / self.scale
        features = torch.cat(((actions - self.center) / self.scale, delta), -1)
        path, _ = self.transition(features, state.code[None].contiguous())
        return self.project(path)

    def goal_actions(self, state, goal):
        features = torch.cat((state.code, goal, goal - state.visual), -1)
        return torch.stack([head(features).reshape(-1, self.horizon, self.controls)
                            for head in self.inverse])

    def forward(self, frames, past, actions, targets, *, jepa_weight=.25):
        state = self.observe(frames, past)
        truth = (actions - state.previous[:, None]) / self.scale
        policy = F.smooth_l1_loss(self.propose(state), truth)
        goal = self.visual(targets[:, -1:])[:, 0]
        inverse = self.goal_actions(state, goal)
        individual = F.smooth_l1_loss(inverse, truth.expand_as(inverse), reduction="none").mean((-1, -2))
        if self.training:
            keep = torch.rand_like(individual) < .8
            inv_loss = (individual * keep).sum() / keep.sum().clamp_min(1)
        else:
            inv_loss = individual.mean()
        with torch.no_grad():
            teacher = self.teacher(targets)
        path = self.predict(state, actions)
        latent = 1 - F.cosine_similarity(path, teacher, dim=-1).mean()
        # Different time points and recordings must remain distinguishable.
        pred = F.normalize(path[:, -1], dim=-1)
        target = F.normalize(teacher[:, -1], dim=-1)
        contrast = F.cross_entropy(pred @ target.T / .1, torch.arange(len(pred), device=pred.device))
        return policy + inv_loss + jepa_weight * (latent + .2 * contrast)

    @torch.no_grad()
    def update_teacher(self):
        ema(self.visual, self.teacher, .99)

    def score(self, state, goal_frame, options):
        """No identity or candidate position features. Lower scores are preferred."""
        return self.score_features(state, self.visual(goal_frame[:, None])[:, 0], options)

    def score_features(self, state, goal, options):
        b, k, t, d = options.shape
        if (b, t, d) != (len(state.code), self.horizon, self.controls) or k < 2:
            raise ValueError("need at least two compatible candidate sequences")
        inverse = self.goal_actions(state, goal)
        delta = (options - state.previous[:, None, None]) / self.scale
        costs = (delta.unsqueeze(0) - inverse[:, :, None]).abs().mean((-1, -2))
        repeated = State(*(x.repeat_interleave(k, 0) for x in (state.code, state.previous, state.visual)))
        rollout = self.predict(repeated, options.flatten(0, 1)).reshape(b, k, t, -1)
        distance = 1 - F.cosine_similarity(rollout[:, :, -1], goal[:, None], dim=-1)
        return costs, distance

    @torch.no_grad()
    def update_from_feedback(self, state, target, regularization=1.0):
        """One ridge update to the final policy map. Hidden features and dynamics stay fixed."""
        if regularization <= 0 or target.shape != (len(state.code), self.horizon, self.controls):
            raise ValueError("invalid feedback")
        if not torch.isfinite(target).all():
            raise ValueError("feedback must be finite")
        features = self.policy[:-1](state.code).double()
        design = torch.cat((features, torch.ones_like(features[:, :1])), 1)
        residual = ((target - state.previous[:, None]) / self.scale - self.propose(state)).flatten(1).double()
        identity = torch.eye(len(design), dtype=design.dtype, device=design.device)
        delta = design.T @ torch.linalg.solve(design @ design.T + regularization * identity, residual)
        if not torch.isfinite(delta).all():
            raise FloatingPointError("nonfinite feedback update")
        self.policy[-1].weight.add_(delta[:-1].T)
        self.policy[-1].bias.add_(delta[-1])
