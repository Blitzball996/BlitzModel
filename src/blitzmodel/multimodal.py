"""Position-aware frame encoder and fixed-slot observation fusion."""
from __future__ import annotations

import torch
from torch import nn


class ImageObservationEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, p = c.d_model, c.patch_size
        self.patch = nn.Conv2d(3, d, p, stride=p)
        self.position = nn.Parameter(torch.empty(1, (c.image_size // p) ** 2, d))
        nn.init.normal_(self.position, std=0.02)
        self.block = nn.TransformerEncoderLayer(
            d, c.n_heads, 2 * d, dropout=0., activation="gelu", batch_first=True, norm_first=True)
        self.pool = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)

    def forward(self, frame):
        x = self.patch(frame).flatten(2).transpose(1, 2) + self.position
        x = self.block(x)
        return self.norm((self.pool(x).softmax(1) * x).sum(1))


class ObservationEncoder(nn.Module):
    def __init__(self, config, event_dim):
        super().__init__()
        d = config.d_model
        self.image = ImageObservationEncoder(config)
        self.event = nn.Sequential(nn.Linear(event_dim, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.gate = nn.Linear(2 * d, 2)
        self.norm = nn.LayerNorm(d)

    def forward(self, reference, images=None, events=None, image_mask=None, event_mask=None):
        b, t, d = reference.shape
        streams, masks = [], []
        for value, mask, encoder, rank in ((images, image_mask, self.image, 4),
                                            (events, event_mask, self.event, 2)):
            if value is None:
                streams.append(reference.new_zeros(b, t, d))
                masks.append(torch.zeros(b, t, dtype=torch.bool, device=reference.device))
                continue
            if value.ndim == rank:
                value = value.unsqueeze(1)
            if value.ndim != rank + 1 or value.size(0) != b or value.size(1) not in (1, t):
                raise ValueError("observations must be static or one per position")
            if mask is None:
                mask = torch.ones(b, 1, dtype=torch.bool, device=value.device)
            mask = mask.reshape(b, -1).expand(b, t)
            encoded = encoder(value.flatten(0, 1)).reshape(b, -1, d).expand(-1, t, -1)
            streams.append(encoded.masked_fill(~mask[..., None], 0))
            masks.append(mask)
        available = torch.stack(masks, -1)
        scores = self.gate(torch.cat(streams, -1)).float().masked_fill(~available, -1e9)
        weights = scores.softmax(-1).to(reference.dtype)
        fused = sum(weights[..., i:i + 1] * x for i, x in enumerate(streams))
        present = available.any(-1)
        return self.norm(fused).masked_fill(~present[..., None], 0), present
