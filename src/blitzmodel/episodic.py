"""Small CPU-friendly episodic latent memory for streaming world models.

The memory stores detached latent observations and retrieves a short weighted
summary by cosine similarity. It is deliberately separate from model weights
so writes are reversible, inspectable, and cheap during inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MemoryRead:
    """Result of a memory lookup."""

    value: Tensor
    scores: Tensor
    indices: Tensor


class EpisodicLatentMemory(nn.Module):
    """Bounded key/value memory with novelty-gated writes.

    Keys and values are detached on write. This keeps the module out of the
    optimizer and makes it suitable for low-latency test-time memory.
    """

    def __init__(self, key_dim: int, value_dim: int | None = None, capacity: int = 256,
                 temperature: float = 0.07, novelty: float = 0.97):
        super().__init__()
        value_dim = key_dim if value_dim is None else value_dim
        if min(key_dim, value_dim, capacity) < 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("memory dimensions and temperature must be positive")
        if not 0 <= novelty <= 1:
            raise ValueError("novelty must be between zero and one")
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.capacity = capacity
        self.temperature = temperature
        self.novelty = novelty
        self.register_buffer("keys", torch.zeros(capacity, key_dim))
        self.register_buffer("values", torch.zeros(capacity, self.value_dim))
        self.register_buffer("steps", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("valid", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer("clock", torch.zeros((), dtype=torch.long))

    @property
    def size(self) -> int:
        return int(self.valid.sum().item())

    @torch.no_grad()
    def write(self, keys: Tensor, values: Tensor, importance: Tensor | None = None) -> int:
        """Write a batch and return the number of entries accepted."""
        if keys.ndim != 2 or values.ndim != 2 or keys.shape[0] != values.shape[0]:
            raise ValueError("keys and values must be aligned matrices")
        if keys.shape[1] != self.key_dim or values.shape[1] != self.value_dim:
            raise ValueError("memory feature dimensions do not match")
        if importance is not None and (importance.shape != (len(keys),) or not torch.isfinite(importance).all()):
            raise ValueError("importance must have one finite value per entry")
        keys, values = keys.detach().to(self.keys), values.detach().to(self.values)
        if (not torch.isfinite(keys).all() or not torch.isfinite(values).all()
                or (keys.norm(dim=-1) == 0).any()):
            raise ValueError("memory writes must be finite with nonzero keys")
        accepted = 0
        for i in range(len(keys)):
            key = F.normalize(keys[i].detach(), dim=0)
            if self.size:
                active = self.valid
                similarity = self.keys[active] @ key
                if float(similarity.max()) >= self.novelty:
                    continue
            if importance is not None and float(importance[i]) <= 0:
                continue
            self.clock += 1
            if self.size < self.capacity:
                slot = int((~self.valid).nonzero(as_tuple=False)[0])
            else:
                # FIFO among accepted writes. Importance gates admission only.
                age = self.clock - self.steps
                slot = int(torch.where(self.valid, age, torch.tensor(-1, device=age.device)).argmax())
            self.keys[slot].copy_(key)
            self.values[slot].copy_(values[i].detach())
            self.steps[slot].copy_(self.clock)
            self.valid[slot] = True
            accepted += 1
        return accepted

    @torch.no_grad()
    def read(self, query: Tensor, k: int = 4, *, min_score: float = -1.) -> MemoryRead:
        """Retrieve up to ``k`` entries. Empty memory returns zero summaries."""
        if query.ndim != 2 or query.shape[1] != self.key_dim or k < 1:
            raise ValueError("query must be [batch, key_dim] and k must be positive")
        if not query.is_floating_point() or not torch.isfinite(query).all() or not -1 <= min_score <= 1:
            raise ValueError("invalid query or cosine threshold")
        batch = len(query)
        if not self.size:
            empty = query.new_zeros(batch, self.value_dim)
            return MemoryRead(empty, query.new_zeros(batch, 0),
                              torch.empty(batch, 0, dtype=torch.long, device=query.device))
        active = self.valid
        precision = torch.float64 if query.dtype == torch.float64 else torch.float32
        x = query.to(precision)
        keys = self.keys[active].to(x)
        values = self.values[active].to(x)
        similarity = F.normalize(x, dim=-1) @ F.normalize(keys, dim=-1).T
        count = min(k, keys.shape[0])
        scores, indices = similarity.topk(count, dim=-1)
        keep = (scores >= min_score) & (x.norm(dim=-1, keepdim=True) > 0)
        # Sorted by score, so rejected entries cannot steal mass from valid ones.
        weights = F.softmax(scores / self.temperature, dim=-1) * keep
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        summary = (weights.unsqueeze(-1) * values[indices]).sum(1)
        slots = active.nonzero(as_tuple=True)[0].to(query.device)[indices]
        return MemoryRead(summary.to(query), scores.to(query), slots.masked_fill(~keep, -1))

    @torch.no_grad()
    def forget(self, slot: int) -> None:
        if type(slot) is not int or not 0 <= slot < self.capacity:
            raise ValueError("invalid memory slot")
        self.keys[slot].zero_()
        self.values[slot].zero_()
        self.steps[slot].zero_()
        self.valid[slot] = False

    @torch.no_grad()
    def clear(self) -> None:
        self.keys.zero_()
        self.values.zero_()
        self.valid.zero_()
        self.steps.zero_()
        self.clock.zero_()
