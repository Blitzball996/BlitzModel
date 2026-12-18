"""Train and compare real-time action-conditioned RGB rollouts on held-out ALOHA episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from PIL import Image
import torch

from .cup_video import REVISION
from .stream import StreamModel, prediction_loss, window
from .train import atomic_save, device_for


def dataset(path, device):
    batch = torch.load(path, map_location="cpu", weights_only=True)
    stride = batch["stride"]
    n = 400 // stride
    if (batch["revision"] != REVISION or batch["rgb"].shape != (50, n, 3, 72, 96)
            or batch["actions"].shape != (50, n, 14) or batch["fps"] != 50 / stride):
        raise ValueError("incompatible video cache")
    for key in ("rgb", "actions"):
        batch[key] = batch[key].to(device)
    return batch


def fixed_windows(data, split, horizon=24):
    device = data["rgb"].device
    first = {"validation": 40, "test": 45}[split]
    episodes = torch.arange(first, first + 5, device=device).repeat_interleave(4)
    start = torch.linspace(1, data["rgb"].size(1) - horizon - 1, 4, device=device).round().long().repeat(5)
    return window(data, episodes, start, horizon)


def compare(pred, target, initial):
    diff = pred.float() - target.float()
    mse = diff.square().mean((0, 2, 3, 4))
    active = (target - initial[:, None]).abs().mean(2, keepdim=True) > .06
    movement = diff.abs().mean(2, keepdim=True)[active]
    return dict(mse=float(mse.mean()), psnr=float(-10 * torch.log10(mse.mean().clamp_min(1e-12))),
                motion_mae=float(movement.mean()) if movement.numel() else None,
                temporal_mae=float(diff.diff(dim=1).abs().mean()),
                mse_by_step=[float(mse[i]) for i in (0, 3, 7, 15, 23)])


@torch.inference_mode()
def control_test(model, data, split, switch=8):
    x, previous, actions, _ = fixed_windows(data, split)
    if not 0 < switch < actions.size(1):
        raise ValueError("switch must lie within the rollout")
    changed = actions.clone()
    changed[:, switch:] = actions.roll(4, dims=0)[:, switch:]
    paired = torch.cat((actions, changed))
    a, b = model(x.repeat(2, 1, 1, 1), previous.repeat(2, 1), paired).chunk(2)
    delta = (a - b).abs()
    return dict(switch_after=switch, prefix_max=float(delta[:, :switch].max()),
                first_changed_mae=float(delta[:, switch].mean()),
                suffix_mae=float(delta[:, switch:].mean()))


@torch.inference_mode()
def evaluate(model, data, split, out=None):
    model.eval()
    x, prev, acts, targets = fixed_windows(data, split)
    generated = model(x, prev, acts)
    if out is not None:
        # Reference, prediction and zero-motion control, first held-out episode.
        comparison = torch.cat([targets[1], generated[1], x[1].expand_as(targets[1])], dim=-1)
        pictures = (comparison.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
        frames = [Image.fromarray(row).resize((864, 216), Image.Resampling.NEAREST) for row in pictures]
        frames[0].save(out / "comparison.gif", save_all=True, append_images=frames[1:],
                       duration=round(1000 / data["fps"]), loop=0)
        panel = Image.new("RGB", (864, 216 * 3))
        for i, step in enumerate((0, 7, 23)):
            panel.paste(frames[step], (0, i * 216))
        panel.save(out / "comparison.png")
    return dict(model=compare(generated, targets, x),
                copy=compare(x[:, None].expand_as(targets), targets, x),
                shifted=compare(model(x, prev, acts.roll(4, dims=0)), targets, x),
                frozen_action=compare(model(x, prev, prev[:, None].expand_as(acts)), targets, x))


@torch.inference_mode()
def performance(model, data, n=256):
    model.eval()
    x, prev, actions, _ = fixed_windows(data, "validation")
    x, prev, acts = x[:1], prev[:1], actions[:1]
    coords = model.coordinates(x)
    first, ticks = [], []
    for i in range(40):
        t = time.perf_counter()
        scene = model.start(x, prev)
        scene = model.advance(scene, acts[:, 0])
        scene.frame.cpu()
        if i >= 8:
            first.append((time.perf_counter() - t) * 1000)
    state = model.start(x, prev)
    for i in range(n):
        t = time.perf_counter()
        state = model.advance(state, acts[:, i % acts.size(1)], coords)
        state.frame.cpu()
        ticks.append((time.perf_counter() - t) * 1000)
    return dict(first_median_ms=statistics.median(first), first_p95_ms=sorted(first)[30],
                frame_p95_ms=sorted(ticks)[int(.95 * (n - 1))], fps=1000 * n / sum(ticks),
                continuous_frames=n, state_bytes=sum(v.numel() * v.element_size() for v in
                (state.reference, state.frame, state.memory, state.last_action)))


def train(args):
    if args.steps < 1 or args.batch < 1 or not 1 <= args.horizon <= 24:
        raise ValueError("require positive steps, batch and horizon <= 24")
    device = device_for(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    data = dataset(args.data, device)
    config = dict(controls=14, width=48, recurrence=not args.no_memory)
    net = StreamModel(**config).to(device)
    net.normalize_from_training(data["actions"][:40])
    optim = torch.optim.AdamW(net.parameters(), lr=.0015)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "best.pt").exists():
        raise FileExistsError("select a fresh --out directory")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    start_time = time.perf_counter()
    best = float("inf")
    history = []
    for step in range(1, args.steps + 1):
        net.train()
        ep = torch.randint(40, (args.batch,), device=device)
        start = torch.randint(1, data["rgb"].size(1) - args.horizon, (args.batch,), device=device)
        x, prev, actions, targets = window(data, ep, start, args.horizon)
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            pred = net(x, prev, actions)
            loss = prediction_loss(pred, targets, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if step % 100 == 0 or step == args.steps:
            val = evaluate(net, data, "validation")["model"]
            history.append(dict(step=step, loss=float(loss.detach()), **val))
            print(json.dumps(history[-1]), flush=True)
            if val["motion_mae"] < best:
                best = val["motion_mae"]
                atomic_save(dict(config=config, weights=net.state_dict(), step=step, revision=REVISION,
                                 stride=data["stride"], fps=data["fps"]), out / "best.pt")
    saved = torch.load(out / "best.pt", map_location=device, weights_only=True)
    net.load_state_dict(saved["weights"])
    result = dict(config=config, params=sum(p.numel() for p in net.parameters()), seed=args.seed,
                  train_steps=args.steps, selected=saved["step"], batch=args.batch, horizon=args.horizon,
                  fps=data["fps"], revision=REVISION, device=str(device), bf16=amp, validation=history,
                  training_seconds=time.perf_counter() - start_time, test=evaluate(net, data, "test", out),
                  switch=control_test(net, data, "test"),
                  perf=performance(net, data), peak_mib=torch.cuda.max_memory_allocated() / 2**20
                  if device.type == "cuda" else None)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({k: result[k] for k in ("params", "selected", "training_seconds", "test", "perf", "peak_mib")}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=996)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--horizon", type=int, default=6)
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--device", default="auto")
    train(p.parse_args())


if __name__ == "__main__":
    main()
