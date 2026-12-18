from __future__ import annotations

import argparse
import random
import time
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
    parser.add_argument("--save", type=Path, default=None, help="write a checkpoint after training")
    parser.add_argument("--compile", action="store_true", help="enable torch.compile when supported")
    args = parser.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config = BlitzConfig(**raw["model"])
    train = raw.get("training", {})
    seed = int(train.get("seed", 996))
    random.seed(seed)
    torch.manual_seed(seed)
    device_name = train.get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    if device.type == "cuda":
        # These settings improve matmul throughput on Ampere and newer GPUs.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = BlitzModel(config).to(device)
    if args.compile:
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train.get("learning_rate", 3e-4)), weight_decay=float(train.get("weight_decay", 0.1)))
    steps = int(args.steps or train.get("steps", 100))
    amp = bool(train.get("amp", device.type == "cuda")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log_every = max(1, int(train.get("log_every", 10)))
    started = time.perf_counter()
    model.train()
    for step in range(steps):
        inputs, targets = synthetic_batch(int(train.get("batch_size", 4)), int(train.get("seq_len", 128)), config.vocab_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            output = model(inputs)
            loss = F.cross_entropy(output.logits.reshape(-1, config.vocab_size), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step == 0 or (step + 1) % log_every == 0:
            elapsed = max(time.perf_counter() - started, 1e-6)
            tokens = (step + 1) * int(train.get("batch_size", 4)) * int(train.get("seq_len", 128))
            memory = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            print(f"step={step + 1} loss={loss.item():.4f} tokens_per_sec={tokens / elapsed:.0f} peak_gb={memory:.2f} device={device}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": config.__dict__, "steps": steps}, args.save)
        print(f"checkpoint={args.save}")


if __name__ == "__main__":
    main()
