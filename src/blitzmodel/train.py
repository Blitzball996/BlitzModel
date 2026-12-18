from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from .config import BlitzConfig
from .model import BlitzModel


def synthetic_batch(batch_size: int, seq_len: int, vocab_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), device=device)
    return tokens[:, :-1], tokens[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/blitz_tiny.yaml")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config = BlitzConfig(**raw["model"])
    train = raw.get("training", {})
    seed = int(train.get("seed", 996))
    random.seed(seed)
    torch.manual_seed(seed)
    device_name = train.get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    model = BlitzModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train.get("learning_rate", 3e-4)), weight_decay=float(train.get("weight_decay", 0.1)))
    steps = int(args.steps or train.get("steps", 100))
    model.train()
    for step in range(steps):
        inputs, targets = synthetic_batch(int(train.get("batch_size", 4)), int(train.get("seq_len", 128)), config.vocab_size, device)
        output = model(inputs)
        loss = F.cross_entropy(output.logits.reshape(-1, config.vocab_size), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0:
            print(f"step={step + 1} loss={loss.item():.4f} device={device}")


if __name__ == "__main__":
    main()
