"""Only current observations enter the causal backbone and policy."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .jepa import JEPAObjective, ema
from .model import BlitzModel, BlitzOutput
from .multimodal import ObservationEncoder


@dataclass
class FoundationOutput:
    language: BlitzOutput
    observation_latent: Tensor
    jepa_loss: Tensor | None
    action_logits: Tensor
    outcome_logits: Tensor
    predicted_future: Tensor
    target_future: Tensor | None
    future_mask: Tensor | None


class BlitzFoundation(nn.Module):
    def __init__(self, backbone: BlitzModel, event_dim=None, jepa_latent_dim=None):
        super().__init__()
        self.backbone = backbone
        c = backbone.config
        d = c.d_model
        self.observation_encoder = ObservationEncoder(c, event_dim or c.event_dim)
        self.target_observation_encoder = copy.deepcopy(self.observation_encoder).requires_grad_(False)
        self.target_text = copy.deepcopy(backbone.embedding).requires_grad_(False)
        self.jepa = JEPAObjective(d, jepa_latent_dim, c.ema_decay)
        self.fuse = nn.Linear(d, d, bias=False)
        self.policy = nn.Linear(d, c.num_actions)
        self.action = nn.Embedding(c.num_actions + 1, d, padding_idx=0)
        self.transition = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.outcome = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))

    def imagine(self, hidden, actions):
        act = self.action((actions + 1).clamp_min(0))
        state = self.transition(torch.cat((hidden, act), -1))
        return self.jepa.predict(state), self.outcome(state).squeeze(-1)

    def forward(self, input_ids, target_input_ids=None, images=None, events=None, *,
                image_mask=None, event_mask=None, future_images=None, future_events=None,
                future_image_mask=None, future_event_mask=None, actions=None, valid_mask=None,
                recurrent_state=None):
        text = self.backbone.embedding(input_ids)
        if images is not None or events is not None:
            obs, _ = self.observation_encoder(text, images, events, image_mask, event_mask)
            text = text + 0.1 * self.fuse(obs)
        lang = self.backbone(input_ids, recurrent_state, inputs_embeds=text, valid_mask=valid_mask)
        h = lang.hidden_states
        last = h[:, -1] if valid_mask is None else h[
            torch.arange(h.size(0), device=h.device), valid_mask.long().sum(1) - 1]
        policy = self.policy(last)
        if actions is None:
            actions = input_ids.new_full((len(input_ids),), -1)
        prediction, outcome = self.imagine(last, actions)
        loss = target = mask = None
        if future_images is not None or future_events is not None:
            with torch.no_grad():
                obs, present = self.target_observation_encoder(
                    last[:, None], future_images, future_events, future_image_mask, future_event_mask)
                target = self.jepa.project_target(obs[:, 0])
                mask = present[:, 0]
            errors = 2 - 2 * (prediction * target).sum(-1)
            loss = (errors * mask).sum() / mask.sum().clamp_min(1)
        elif target_input_ids is not None:
            # Optional aligned text targets for direct callers. The trainer never
            # substitutes the next byte for an absent future observation.
            mask = target_input_ids >= 0
            loss, _ = self.jepa(h, self.target_text(target_input_ids.clamp_min(0)), mask)
        return FoundationOutput(lang, h, loss, policy, outcome, prediction, target, mask)

    @torch.no_grad()
    def update_target(self):
        ema(self.observation_encoder, self.target_observation_encoder, self.jepa.ema_decay)
        ema(self.backbone.embedding, self.target_text, self.jepa.ema_decay)
        self.jepa.update_target()
