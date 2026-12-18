"""Stop-gradient teacher and action-conditioned latent prediction."""
import copy

import torch
from torch import nn
import torch.nn.functional as F


@torch.no_grad()
def ema(online, target, decay):
    for src, dst in zip(online.parameters(), target.parameters(), strict=True):
        dst.lerp_(src, 1 - decay)


class JEPAObjective(nn.Module):
    def __init__(self, d_model, latent_dim=None, ema_decay=0.996):
        super().__init__()
        latent_dim = latent_dim or d_model
        self.online_projector = nn.Sequential(
            nn.Linear(d_model, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
        self.target_projector = copy.deepcopy(self.online_projector).requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
        self.ema_decay = ema_decay

    def update_target(self):
        ema(self.online_projector, self.target_projector, self.ema_decay)

    def predict(self, context):
        return F.normalize(self.predictor(self.online_projector(context)).float(), dim=-1)

    @torch.no_grad()
    def project_target(self, target):
        return F.normalize(self.target_projector(target).float(), dim=-1)

    def forward(self, context, target, mask=None):
        if context.shape != target.shape:
            raise ValueError("expected aligned JEPA inputs")
        prediction = self.predict(context)
        loss = 2 - 2 * (prediction * self.project_target(target)).sum(-1)
        if mask is None:
            return loss.mean(), prediction
        return (loss * mask).sum() / mask.sum().clamp_min(1), prediction
