"""Sum over supervised positions before normalization across microbatches."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class ObjectiveWeights:
    language: float = 1.0
    jepa: float = 0.25
    action: float = 1.0
    outcome: float = 1.0
    router: float = 0.01

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for x in vars(self).values()):
            raise ValueError("loss weights must be nonnegative and finite")


def counts(batch):
    return torch.stack(((batch["labels"] != -100).sum(),
                        (batch["future_event_mask"] | batch["future_image_mask"]).sum(),
                        (batch["actions"] != -100).sum(),
                        (batch["outcomes"] != -100).sum(),
                        (batch["labels"] != -100).sum()))


def run_batch(model, batch):
    inputs = {k: v for k, v in batch.items() if k not in ("labels", "outcomes")}
    out = model(**inputs, valid_mask=batch["labels"].ne(-100))
    logits = out.language.logits
    labels = batch["labels"]
    a = batch["actions"]
    outcomes = batch["outcomes"]
    mask = outcomes.ne(-100)
    n = counts(batch)
    losses = torch.stack((
        F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="sum"),
        out.jepa_loss * n[1],
        F.cross_entropy(out.action_logits.float(), a, reduction="sum"),
        (F.binary_cross_entropy_with_logits(out.outcome_logits.float(),
                                            outcomes.clamp_min(0), reduction="none") * mask).sum(),
        out.language.router_loss * n[4],
    ))
    correct = (out.action_logits.argmax(-1) == a).sum()
    brier = ((out.outcome_logits.float().sigmoid() - outcomes.clamp_min(0)).square() * mask).sum()
    return losses, n, correct, brier, out
