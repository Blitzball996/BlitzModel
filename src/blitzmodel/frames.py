"""Train a conditional frame decoder on real pen displacements. No text-to-video claim."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

from .forecast import pen
from .grounding import Grounder
from .train import atomic_save, device_for


def rasterize(deltas, side=32):
    # Each sample has a fixed origin. A target must never determine the input scale.
    points = deltas.reshape(len(deltas), -1, 2).cumsum(dim=1) * 4 + side / 2
    grid = torch.arange(side, device=deltas.device)
    d2 = ((grid[None, None, :, None] - points[:, :, None, 1, None]).square()
          + (grid[None, None, None, :] - points[:, :, None, 0, None]).square())
    return (-d2 / 2).exp().cummax(1).values


class FrameModel(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.core = Grounder(8, width)
        self.action = nn.Embedding(2, 8)
        self.init = nn.Linear(16, width)
        self.motion = nn.GRUCell(8, width)
        self.decode = nn.Sequential(nn.Linear(width, 32 * 4 * 4), nn.SiLU(),
                                    nn.Unflatten(1, (32, 4, 4)),
                                    nn.ConvTranspose2d(32, 24, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(24, 12, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(12, 1, 4, 2, 1))

    def stream(self, event, action, context, steps=4):
        clip = context[:, :, None].expand(-1, -1, 3, -1, -1)
        fused, _ = self.core(event=event, image=clip[:, -1], video=clip)
        act = self.action(action)
        h = self.init(torch.cat((fused, act), -1))
        for _ in range(steps):
            h = self.motion(act, h)
            yield self.decode(h)[:, 0]

    def forward(self, event, action, context):
        return torch.stack(list(self.stream(event, action, context)), 1)


def inputs(batch):
    states, acts, _ = batch
    current = states[:, 0]
    frames = rasterize(torch.cat((current, states[:, -1]), -1))
    return current, acts[:, 0], frames[:, :4], frames[:, 4:]


@torch.inference_mode()
def evaluate(model, val, out):
    errors = torch.zeros(3, device=val[0].device)
    first = True
    for start in range(0, len(val[0]), 64):
        e, a, context, target = inputs(tuple(v[start:start+64] for v in val))
        actual = model(e, a, context).sigmoid()
        copied = context[:, -1:].expand_as(target)
        predicted = model(e, 1 - a, context).sigmoid()
        errors += torch.stack([(x - target).square().sum() for x in (actual, copied, predicted)])
        if first:
            strip = torch.cat((context[0], target[0], actual[0]), 0).reshape(3, 4, 32, 32)
            strip = strip.transpose(1, 2).reshape(96, 128)
            Image.fromarray((strip.cpu().numpy() * 255).astype("uint8")).resize(
                (640, 480), Image.Resampling.NEAREST).save(out / "comparison.png")
            images = [Image.fromarray((x.cpu().numpy() * 255).astype("uint8")).resize(
                (256, 256), Image.Resampling.NEAREST) for x in torch.cat((context[0], actual[0]))]
            images[0].save(out / "prediction.gif", save_all=True, append_images=images[1:], duration=140, loop=0)
            first = False
    return dict(zip(("mse", "copy_mse", "flipped_mse"), (errors / (len(val[0])*4096)).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/pen"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    torch.manual_seed(996)
    train, val = [tuple(v.to(device) for v in pen(args.data / (key + ".jsonl"))) for key in ("train", "valid")]
    model = FrameModel().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    start = time.perf_counter()
    for step in range(args.steps):
        idx = torch.randint(len(train[0]), (64,), device=device)
        e, a, context, target = inputs(tuple(v[idx] for v in train))
        logits = model(e, a, context)
        loss = F.binary_cross_entropy_with_logits(logits, target) + 5 * F.mse_loss(logits.sigmoid(), target)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if (step + 1) % 200 == 0:
            print(step + 1, float(loss.detach()), flush=True)
    model.eval()
    metrics = evaluate(model, val, args.out)
    metrics.update(seconds=time.perf_counter() - start, steps=args.steps,
                   parameters=sum(p.numel() for p in model.parameters()))
    atomic_save(dict(model=model.state_dict(), metrics=metrics), args.out / "decoder.pt")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    main()
