"""Timestamped object binding, explicit modality masking and joint contrastive learning."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import math
import threading

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Observation:
    object_id: str
    modality: str
    time: float
    value: torch.Tensor


class Timeline:
    def __init__(self, capacity=1024):
        self.history = deque(maxlen=capacity)
        self.lock = threading.Lock()

    def add(self, sample):
        if (not sample.object_id or sample.modality not in Grounder.names
                or not math.isfinite(sample.time) or not torch.isfinite(sample.value).all()):
            raise ValueError("invalid timestamped observation")
        snapshot = Observation(sample.object_id, sample.modality, sample.time, sample.value.detach().clone())
        with self.lock:
            self.history.append(snapshot)

    def read(self, object_id, now, window=1.0):
        candidates = {}
        with self.lock:
            history = tuple(self.history)
        for o in history:
            if o.object_id == object_id and 0 <= now - o.time <= window:
                old = candidates.get(o.modality)
                if old is None or old.time <= o.time:
                    candidates[o.modality] = o
        if not candidates:
            raise LookupError("no current observation for this object")
        return {k: v.value.clone() for k, v in candidates.items()}


class Grounder(nn.Module):
    """Bind supplied streams to the event space of an existing BlitzFoundation."""
    names = ("text", "audio", "image", "video", "event")

    def __init__(self, event_dim=8, width=64):
        super().__init__()
        self.text = nn.Embedding(259, width, padding_idx=0)
        self.audio = nn.Sequential(nn.Conv1d(1, 32, 80, 40), nn.GELU(), nn.Conv1d(32, width, 5, 2),
                                   nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.image = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.GELU(),
                                   nn.Conv2d(32, width, 3, 2, 1), nn.GELU(),
                                   nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(width * 4, width))
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.event = nn.Linear(event_dim, width)
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 1)
        self.to_event = nn.Linear(width, event_dim)

    def forward(self, **streams):
        if not streams or set(streams) - set(self.names):
            raise ValueError("expected one or more known streams")
        embeddings = {}
        for name, x in streams.items():
            if name == "video":
                b, t = x.shape[:2]
                z = self.image(x.flatten(0, 1)).reshape(b, t, -1)
                z = self.temporal(z)[0][:, -1]
            elif name == "text":
                z = self.text(x).sum(1) / x.ne(0).sum(1, keepdim=True).clamp_min(1)
            elif name == "audio":
                z = self.audio(x[:, None])
            else:
                z = getattr(self, name)(x)
            embeddings[name] = self.norm(z)
        stack = torch.stack(list(embeddings.values()), 1)
        pooled = (self.gate(stack).softmax(1) * stack).sum(1)
        return self.to_event(pooled), embeddings

    def alignment_loss(self, identities, **streams):
        _, embeddings = self(**streams)
        same = identities[:, None].eq(identities[None])
        positives = same.float() / same.sum(1, keepdim=True)
        terms = []
        for key, value in embeddings.items():
            for other, target in embeddings.items():
                if key != other:
                    scores = F.normalize(value) @ F.normalize(target).T / 0.1
                    terms.append(F.cross_entropy(scores, positives))
        if not terms:
            raise ValueError("alignment requires two or more streams")
        return torch.stack(terms).mean()

    def condition(self, model, input_ids, **streams):
        events, _ = self(**streams)
        return model(input_ids, events=events, images=streams.get("image"))
