"""Train, validate and resume a BlitzFoundation with single-device or torchrun DDP."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
import yaml

from .config import BlitzConfig
from .data import TOKENIZER, VOCAB, load_data
from .model import BlitzModel
from .objectives import ObjectiveWeights, counts, run_batch
from .system import BlitzFoundation


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    return device


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != 2 or saved.get("tokenizer") != TOKENIZER:
        raise ValueError("incompatible checkpoint or tokenizer, expected Blitz v2")
    return saved


def restore(saved, device):
    c = BlitzConfig(**saved["config"])
    model = BlitzFoundation(BlitzModel(c))
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def rng_state(device):
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def batches(size, batch_size, seed, position, rank, world):
    """Epoch permutations. A saved global example offset skips no data on resume."""
    while True:
        epoch, offset = divmod(position, size)
        order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        while offset < size:
            end = offset + batch_size * world
            if end <= size:
                yield order[offset + rank:end:world]
                position = end + epoch * size
                offset = end
            else:
                indices = order[offset:]
                while len(indices) < batch_size * world:
                    epoch += 1
                    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
                    offset = min(len(order), batch_size * world - len(indices))
                    indices.extend(order[:offset])
                yield indices[rank::world]
                position = epoch * size + offset


def move(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def metrics(sums, totals):
    return {name: round(float(v / n), 6) if n else None
            for name, v, n in zip(vars(ObjectiveWeights()), sums, totals)}


@torch.inference_mode()
def evaluate(model, dataset, batch_size, device):
    """Score each held-out item once, in full precision including the teacher."""
    model.eval()
    totals = torch.zeros(5, dtype=torch.long, device=device)
    sums = torch.zeros(5, dtype=torch.float64, device=device)
    extra = torch.zeros(6, dtype=torch.float64, device=device)
    target_sum = torch.zeros(model.backbone.config.d_model, device=device, dtype=torch.float64)
    loader = DataLoader(dataset, batch_size=batch_size, generator=torch.Generator().manual_seed(0))
    for batch in loader:
        batch = move(batch, device)
        losses, n, correct, brier, out = run_batch(model, batch)
        sums += losses.double()
        totals += n
        extra[0] += correct
        extra[1] += brier
        mask = out.future_mask
        target_sum += (out.target_future * mask[:, None]).sum(0)
        # Compare matched actions with another valid action under the same observation.
        a = batch["actions"]
        valid = a.ge(0)
        other = (a + 1) % model.backbone.config.num_actions
        last = batch["labels"].ne(-100).sum(1) - 1
        hidden = out.language.hidden_states[torch.arange(len(a), device=device), last]
        prediction, outcome = model.imagine(hidden, other)
        delta = ((out.predicted_future - prediction) * out.target_future).sum(-1)
        extra[2] += (delta * (valid & mask)).sum()
        extra[3] += (valid & mask).sum()
        known = batch["outcomes"].ge(0)
        extra[4] += ((outcome.sigmoid() - batch["outcomes"].clamp_min(0)).square() * known).sum()
        extra[5] += known.sum()
    if not torch.isfinite(sums).all():
        raise FloatingPointError("non-finite validation loss")
    s, n, e = sums.tolist(), totals.tolist(), extra.tolist()
    result = metrics(s, n)
    result.update(tokens=n[0], futures=n[1], actions=n[2], outcomes=n[3],
                  bits_per_token=round(s[0] / n[0] / math.log(2), 6),
                  action_accuracy=e[0] / n[2] if n[2] else None,
                  outcome_brier=e[1] / n[3] if n[3] else None,
                  alternative_brier=e[4] / e[5] if e[5] else None,
                  future_cosine_advantage=e[2] / e[3] if e[3] else None,
                  target_variance=max(0., 1 - float((target_sum / n[1]).square().sum())) if n[1] else None)
    return result


def datasets(args, c, tr):
    seq = int(tr.get("seq_len", c.max_seq_len))
    if not 1 <= seq <= c.max_seq_len or c.vocab_size != VOCAB:
        raise ValueError(f"require 1 <= seq_len <= max_seq_len and vocab_size={VOCAB}")
    return load_data(args.data, val_path=args.val_data, seq_len=seq, event_dim=c.event_dim,
                     image_size=c.image_size, num_actions=c.num_actions, seed=int(tr.get("seed", 996)),
                     val_fraction=float(tr.get("val_fraction", 0.1)))


def train(args, rank, world):
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    c = BlitzConfig(**raw["model"])
    c.validate()
    tr = raw["training"]
    steps = int(tr.get("steps", 100) if args.steps is None else args.steps)
    bs, acc = int(tr.get("batch_size", 4)), int(tr.get("accumulate", 1))
    every, log = int(tr.get("eval_every", 100)), int(tr.get("log_every", 10))
    seed, warmup = int(tr.get("seed", 996)), int(tr.get("warmup", 0))
    if min(bs, acc, steps, log, every) < 1 or warmup < 0 or args.workers < 0:
        raise ValueError("batch size, steps, accumulation and intervals must be positive")
    device = device_for(args.device or tr.get("device", "auto"))
    train_set, val, fingerprint = datasets(args, c, tr)
    if args.jepa_weight is not None:
        tr.setdefault("weights", {})["jepa"] = args.jepa_weight
    weights = ObjectiveWeights(**tr.get("weights", {}))
    lr = float(tr.get("learning_rate", 3e-4))
    if not 0 < lr < math.inf or not any(vars(weights).values()):
        raise ValueError("require positive learning rate and at least one objective")
    amp = device.type == "cuda" and tr.get("amp", True)
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    signature = dict(config=asdict(c), fingerprint=fingerprint, world=world,
                     training={k: v for k, v in tr.items() if k not in ("steps", "log_every", "eval_every")},
                     precision=str(dtype) if amp else "fp32")
    random.seed(seed)
    torch.manual_seed(seed)
    saved = load_checkpoint(args.resume) if args.resume else None
    if saved and saved["signature"] != signature:
        raise ValueError("resume mismatch in data, split, training, model or world size")
    model = restore(saved, device) if saved else BlitzFoundation(BlitzModel(c)).to(device)
    if args.init_from:
        init = load_checkpoint(args.init_from)
        if init["config"] != asdict(c):
            raise ValueError("init-from needs identical architecture")
        model.load_state_dict(init["model"])
        del init
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(tr.get("weight_decay", 0.1)),
                                  fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp and dtype == torch.float16))
    step = position = skipped = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        step, position = saved["steps"], saved["position"]
        if steps <= step:
            raise ValueError(f"--steps is a total and must exceed {step} to resume")
    network = torch.compile(model) if args.compile else model
    if world > 1:
        network = DistributedDataParallel(network, device_ids=[device.index] if device.type == "cuda" else None,
                                          broadcast_buffers=False, find_unused_parameters=True)
    torch.manual_seed(seed + rank)
    if saved:
        state = saved["rng"][rank]
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)
        del saved
    sampler = batches(len(train_set), bs, seed, position, rank, world)
    loader = iter(DataLoader(train_set, batch_sampler=sampler, num_workers=args.workers,
                             pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(seed)))
    if rank == 0:
        print(json.dumps(dict(train=len(train_set), validation=len(val), device=str(device), world=world,
                              parameters=sum(p.numel() for p in params), fingerprint=fingerprint,
                              precision=signature["precision"], start=step)), flush=True)
    w = torch.tensor(list(vars(weights).values()), device=device)
    network.train()
    while step < steps:
        started = time.perf_counter()
        parts = [next(loader) for _ in range(acc)]
        position += bs * acc * world
        totals = torch.stack([counts(b) for b in parts]).sum(0).to(device)
        if world > 1:
            dist.all_reduce(totals)
        factor = w * world / totals.clamp_min(1)
        step_lr = lr * min(1., (step + 1) / max(1, warmup))
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(5, device=device)
        for i, batch in enumerate(parts):
            sync = network.no_sync() if world > 1 and i + 1 < acc else nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=dtype, enabled=bool(amp)):
                    losses = run_batch(network, move(batch, device))[0]
                    loss = (losses * factor).sum()
                scaler.scale(loss).backward()
                sums += losses.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaler.is_enabled())
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            skipped += 1
            if skipped >= 16:
                raise FloatingPointError("repeated FP16 overflow")
            continue
        step += 1
        skipped = 0
        model.update_target()
        if step == 1 or step % log == 0 or step == steps:
            if world > 1:
                dist.all_reduce(sums)
            if rank == 0:
                report = metrics(sums.tolist(), totals.tolist())
                report.update(step=step, lr=step_lr, tokens_per_sec=int(totals[0] / (time.perf_counter() - started)),
                              peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else None)
                print(json.dumps(report), flush=True)
        if step % every == 0 or step == steps:
            states = [rng_state(device)]
            if world > 1:
                local = states[0]
                states = [None] * world
                dist.all_gather_object(states, local)
            if rank == 0:
                report = evaluate(model, val, bs, device)
                print(json.dumps(dict(step=step, validation=report)), flush=True)
                atomic_save(dict(format=2, tokenizer=TOKENIZER, steps=step, position=position,
                                 config=asdict(c), training=tr, signature=signature, model=model.state_dict(),
                                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=states,
                                 validation=report), args.save)
                print(f"checkpoint={args.save}", flush=True)
            if world > 1:
                dist.barrier()
            network.train()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/blitz_tiny.yaml")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--val-data", type=Path)
    p.add_argument("--steps", type=int, help="total number of successful optimizer updates")
    p.add_argument("--save", type=Path, required=True)
    initial = p.add_mutually_exclusive_group()
    initial.add_argument("--resume", type=Path)
    initial.add_argument("--init-from", type=Path, help="keep weights but restart on new data")
    p.add_argument("--device")
    p.add_argument("--jepa-weight", type=float, help="override the JEPA coefficient for controlled comparisons")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args(argv)
    if args.save.exists() and (not args.resume or args.resume.resolve() != args.save.resolve()):
        p.error("checkpoint exists, use --resume with this file or choose another --save")
    world, rank = int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("RANK", 0))
    if world > 1:
        backend = "nccl" if torch.cuda.is_available() and args.device != "cpu" and dist.is_nccl_available() else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend)
    try:
        train(args, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
