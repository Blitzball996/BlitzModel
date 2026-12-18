"""Replay held-out robot controls or stream JSON control vectors into a trained RGB model."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

from PIL import Image
import torch

from .cup_video import REVISION
from .stream import StreamModel
from .train import device_for
from .video import dataset, control_test


def commands(lines, controls, device):
    for line in lines:
        values = json.loads(line)
        if (not isinstance(values, list) or len(values) != controls or
                any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e6 for v in values)):
            raise ValueError(f"expected a JSON array of {controls} finite control values")
        yield torch.tensor([values], dtype=torch.float32, device=device)


@torch.inference_mode()
def replay(args):
    device = device_for(args.device)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    data = dataset(args.data, device)
    if (saved["revision"] != REVISION or saved["stride"] != data["stride"]
            or saved["fps"] != data["fps"]):
        raise ValueError("checkpoint and camera time base differ")
    model = StreamModel(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval().to(device)
    if args.control_test:
        print(json.dumps(control_test(model, data, "test")))
        return
    if not 0 <= args.episode < 50 or not 1 <= args.start < data["rgb"].size(1) - 1:
        raise ValueError("episode or start frame out of range")
    rgb, acts = data["rgb"][args.episode], data["actions"][args.episode]
    x = rgb[args.start].float()[None] / 255.
    scene = model.start(x, acts[args.start - 1][None])
    coords = model.coordinates(x)
    if args.stdin:
        source = commands(sys.stdin, model.controls, device)
    else:
        if args.start + args.steps >= len(rgb):
            raise ValueError("replay cannot cross the episode boundary")
        source = (a[None] for a in acts[args.start:args.start + args.steps])
    if args.steps < 1:
        raise ValueError("steps must be positive")
    args.out.mkdir(exist_ok=False, parents=True)
    frame_times = []
    for i, action in enumerate(source):
        start = time.perf_counter()
        scene = model.advance(scene, action, coords)
        output = (scene.frame[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        Image.fromarray(output).save(args.out / f"frame-{i:05d}.png")
        frame_times.append(1000 * (time.perf_counter() - start))
        if args.stdin:
            print(json.dumps(dict(frame=i, milliseconds=frame_times[-1])), flush=True)
        if i + 1 >= args.steps:
            break
    if not frame_times:
        raise ValueError("no commands")
    stats = dict(frames=len(frame_times), first_png_ms=frame_times[0],
                 p95_png_ms=sorted(frame_times)[math.ceil(.95 * len(frame_times))-1],
                 mean_png_ms=statistics.fmean(frame_times), fps=data["fps"])
    (args.out / "timing.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/cup_rgb_control/best.pt"))
    p.add_argument("--data", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--episode", type=int, default=45)
    p.add_argument("--start", type=int, default=19)
    p.add_argument("--steps", type=int, default=24)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--control-test", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--stdin", action="store_true", help="read one 14D interval command per JSON line")
    replay(p.parse_args())


if __name__ == "__main__":
    main()
