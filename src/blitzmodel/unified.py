"""Train a causal, action-conditioned backbone across independent observation spaces."""
from __future__ import annotations

import re
from dataclasses import asdict

import torch
from torch import nn
import torch.nn.functional as F

from .config import BlitzConfig
from .model import BlitzModel
from .train import atomic_save

_RESERVED_DOMAINS = frozenset(dir(nn.ModuleDict()))


def check_name(name):
    if (not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]{0,47}", name)
            or name in _RESERVED_DOMAINS):
        raise ValueError("use a short, unique lower-case domain name")
    return name


def compact():
    return BlitzConfig(vocab_size=3, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2,
                       n_experts=1, top_k=1, ffn_dim=128, recurrent_state_size=64,
                       recurrent_every=2, max_seq_len=8)


class Domain(nn.Module):
    """The local codec decouples sensor units and action dimensions from the backbone."""

    def __init__(self, state_dim, action_dim, width):
        super().__init__()
        if any(type(v) is not int or v not in range(1, 4097) for v in (state_dim, action_dim)):
            raise ValueError("invalid domain dimensions")
        self.dimensions = (state_dim, action_dim)
        for key, size in (("x", state_dim), ("u", action_dim), ("delta", state_dim)):
            self.register_buffer(key + "_center", torch.zeros(size))
            self.register_buffer(key + "_scale", torch.ones(size))
        self.state_encoder = nn.Linear(state_dim, width)
        self.command_encoder = nn.Linear(action_dim, width)
        self.policy = nn.Linear(width, action_dim)
        self.transition = nn.Linear(width, state_dim)
        self.residual = nn.Linear(state_dim + action_dim, state_dim, bias=False)
        nn.init.zeros_(self.residual.weight)

    @torch.no_grad()
    def fit_units(self, x, u, y):
        for key, value in (("x", x), ("u", u), ("delta", y-x)):
            getattr(self, key + "_center").copy_(value.mean(0))
            getattr(self, key + "_scale").copy_(value.std(0, unbiased=False).clamp_min(.001))


class SharedWorld(nn.Module):
    """State precedes action in a causal sequence. Targets are visible only to the loss."""

    def __init__(self, domains, config=None):
        super().__init__()
        self.core = BlitzModel(config or compact())
        self.domains = nn.ModuleDict()
        for name, shape in domains.items():
            self.add(name, *shape)

    def add(self, name, state_dim, action_dim):
        if check_name(name) in self.domains:
            raise ValueError("duplicate domain")
        self.domains[name] = Domain(state_dim, action_dim, self.core.config.d_model).to(self.core.embedding.weight)

    def trainable(self, selected, *, joint=False):
        names = set(selected)
        if not names or not names.issubset(self.domains):
            raise ValueError("select known training domains")
        if joint and names != set(self.domains):
            raise ValueError("joint updates require replay from every domain")
        self.requires_grad_(False)
        if joint:
            self.core.requires_grad_(True)
            # Input vectors replace tokens. This small core has no language objective.
            self.core.embedding.requires_grad_(False)
        for name in names:
            self.domains[name].requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, name, x, u=None):
        d = self.domains[name]
        if x.ndim != 2 or x.size(1) != d.dimensions[0]:
            raise ValueError("incorrect observation shape")
        state = (x - d.x_center) / d.x_scale
        tokens = [d.state_encoder(state)]
        if u is not None:
            if u.shape != (len(x), d.dimensions[1]):
                raise ValueError("incorrect command shape")
            command = (u - d.u_center) / d.u_scale
            tokens.append(d.command_encoder(command))
        embeds = torch.stack(tokens, 1)
        ids = torch.zeros(embeds.shape[:2], device=x.device, dtype=torch.long)
        result = self.core(ids, inputs_embeds=embeds)
        z = result.hidden_states
        action = d.u_center + d.policy(z[:, 0]) * d.u_scale
        nxt = None
        if u is not None:
            delta = d.transition(z[:, 1]) + d.residual(torch.cat((state, command), -1))
            nxt = x + d.delta_center + delta * d.delta_scale
        return action, nxt, result.router_loss

    def loss(self, name, x, u, y):
        d = self.domains[name]
        action, nxt, balance = self(name, x, u)
        policy = F.smooth_l1_loss((action - u) / d.u_scale, torch.zeros_like(u))
        dynamics = F.smooth_l1_loss((nxt - y) / d.delta_scale, torch.zeros_like(y))
        return policy + dynamics + .01 * balance

    @torch.inference_mode()
    def rollout(self, name, x, actions):
        if actions.ndim != 3 or not 1 <= actions.size(1) <= 128:
            raise ValueError("use [batch, 1..128 steps, action dimensions]")
        if not torch.isfinite(x).all() or not torch.isfinite(actions).all():
            raise ValueError("nonfinite input")
        path = []
        for u in actions.unbind(1):
            _, x, _ = self(name, x, u)
            path.append(x)
        path = torch.stack(path, 1)
        if not torch.isfinite(path).all():
            raise ValueError("unstable rollout")
        return path

    def save(self, path, history):
        atomic_save(dict(format="blitz-shared-v1", config=asdict(self.core.config),
                         domains={n: d.dimensions for n, d in self.domains.items()},
                         history=history, weights=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        item = torch.load(path, map_location="cpu", weights_only=True)
        if item.get("format") != "blitz-shared-v1":
            raise ValueError("expected a shared world checkpoint")
        world = cls(item["domains"], BlitzConfig(**item["config"]))
        world.load_state_dict(item["weights"])
        return world.eval(), item["history"]
