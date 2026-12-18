"""Bounded, action-conditioned RGB prediction. Each call emits exactly one frame."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Scene:
    reference: Tensor
    frame: Tensor
    memory: Tensor
    last_action: Tensor
    step: int = 0

    def detach(self):
        return Scene(self.reference.detach(), self.frame.detach(), self.memory.detach(),
                     self.last_action.detach(), self.step)


class StreamModel(nn.Module):
    """Predict a backward displacement field, reference gate and RGB residual per pixel."""

    def __init__(self, controls=14, width=48, recurrence=True):
        super().__init__()
        self.controls = controls
        self.width = width
        self.recurrence = recurrence
        self.register_buffer("center", torch.zeros(controls))
        self.register_buffer("scale", torch.ones(controls))
        self.encode = nn.Sequential(nn.Conv2d(8, width // 2, 5, 2, 2), nn.SiLU(),
                                    nn.Conv2d(width // 2, width, 3, 2, 1), nn.SiLU())
        self.command = nn.Sequential(nn.Linear(controls * 2, width), nn.SiLU(),
                                     nn.Linear(width, 2 * width))
        self.update = nn.Sequential(nn.Conv2d(width * 2, width, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(width, width * 2, 3, padding=1))
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(width, 6 * 16, 1), nn.PixelShuffle(4))
        # Small initial displacements stabilize autoregressive training.
        nn.init.normal_(self.head[-2].weight, std=0.002)
        nn.init.zeros_(self.head[-2].bias)

    @torch.no_grad()
    def normalize_from_training(self, controls):
        self.center.copy_(controls.mean((0, 1)))
        self.scale.copy_(controls.std((0, 1), unbiased=False).clamp_min(.01))

    def start(self, frame, previous):
        if frame.ndim != 4 or frame.size(1) != 3 or frame.size(2) % 4 or frame.size(3) % 4:
            raise ValueError("expected [B,3,H,W] with H and W divisible by four")
        if previous.shape != (frame.size(0), self.controls):
            raise ValueError("previous command shape does not match RGB batch")
        b, _, h, w = frame.shape
        return Scene(frame, frame, frame.new_zeros(b, self.width, h // 4, w // 4), previous)

    @staticmethod
    def coordinates(frame):
        h, w = frame.shape[-2:]
        x = (torch.arange(w, device=frame.device, dtype=torch.float32) + .5) * (2 / w) - 1
        y = (torch.arange(h, device=frame.device, dtype=torch.float32) + .5) * (2 / h) - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((xx, yy), 0)[None].expand(len(frame), -1, -1, -1)

    def advance(self, scene, action, coords=None):
        if action.shape != scene.last_action.shape:
            raise ValueError("expected one continuous action per example")
        coords = self.coordinates(scene.frame) if coords is None else coords
        x = self.encode(torch.cat((scene.frame, scene.reference, coords), 1))
        diff = (action - scene.last_action) / self.scale
        control = torch.cat(((action - self.center) / self.scale, diff), 1).clamp(-8., 8.)
        gain, offset = self.command(control).chunk(2, 1)
        x = x * (1 + gain[:, :, None, None]) + offset[:, :, None, None]
        old = scene.memory if self.recurrence else torch.zeros_like(scene.memory)
        gate, content = self.update(torch.cat((old, x), 1)).chunk(2, 1)
        memory = old + gate.sigmoid() * (content.tanh() - old)
        raw = self.head(memory).float()
        flow = raw[:, :2].tanh() * .24
        grid = (coords + flow).permute(0, 2, 3, 1)
        moved = F.grid_sample(scene.frame.float(), grid, mode="bilinear", padding_mode="border",
                              align_corners=False)
        gate = (raw[:, 2:3] - 3).sigmoid()
        rgb = moved + gate * (scene.reference - moved) + .3 * raw[:, 3:].tanh()
        return Scene(scene.reference, rgb.clamp(0, 1), memory, action, scene.step + 1)

    def forward(self, frame, previous, actions):
        if actions.ndim != 3 or actions.size(1) < 1:
            raise ValueError("expected at least one action")
        scene = self.start(frame, previous)
        coords = self.coordinates(frame)
        frames = []
        for act in actions.unbind(1):
            scene = self.advance(scene, act, coords)
            frames.append(scene.frame)
        return torch.stack(frames, 1)


def window(dataset, episodes, start, horizon):
    # Previous and subsequent commands must belong to the same episode.
    if horizon < 1 or start.shape != episodes.shape:
        raise ValueError("invalid time window")
    if start.device.type == "cpu" and ((start < 1).any() or
            (start + horizon >= dataset["rgb"].size(1)).any()):
        raise ValueError("window outside episode")
    t = start[:, None] + torch.arange(horizon + 1, device=start.device)
    idx = episodes[:, None]
    frames = dataset["rgb"][idx, t].float() / 255.
    acts = dataset["actions"]
    return frames[:, 0], acts[episodes, start - 1], acts[idx, t[:, :-1]], frames[:, 1:]


def prediction_loss(predicted, targets, initial):
    # The target is used only for weighting and supervision, never in model.forward().
    motion = (targets - initial[:, None]).abs().mean(2, keepdim=True)
    weight = 1 + 8 * (motion / .15).clamp(max=1)
    error = predicted - targets
    pixels = ((error.square() + 1e-6).sqrt() * weight).mean()
    edges = error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean()
    return pixels + .25 * edges
