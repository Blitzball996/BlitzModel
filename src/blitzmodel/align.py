"""Align full-digit UCI pen traces with class tokens and synthetic Windows speech."""
import argparse
import csv
import hashlib
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from .grounding import Grounder
from .live import synthesize, voice_engine
from .pendigits import SHA256, URL
from .train import atomic_save, device_for


def render(events):
    # All eight points are visible for this recognition task only.
    points = events.reshape(-1, 8, 2) * 12 + 15.5
    t = torch.linspace(0, 1, 6, device=events.device)
    mid = torch.lerp(points[:, :-1, None], points[:, 1:, None], t[None, None, :, None])
    flat = mid.round().long().flatten(1, 2)
    idx = flat[:, :, 0] + 32 * (31 - flat[:, :, 1])
    img = events.new_zeros(len(events), 7, 1024)
    img.scatter_(2, idx.view(len(events), 7, 6), 1.)
    img = F.max_pool2d(img.view(-1, 7, 32, 32), 3, 1, 1)
    return img.cummax(1).values[:, ::2]


def corpus(archive, suffix, device):
    with archive.open("pendigits." + suffix) as f:
        data = torch.tensor([list(map(int, row)) for row in csv.reader(TextIOWrapper(f))], device=device)
    labels = data[:, -1]
    events = data[:, :-1].float() / 50 - 1
    video = torch.cat([render(chunk) for chunk in events.split(256)])
    return labels, events, video


def speech(device):
    bank = []
    with voice_engine() as voice:
        for speed in (-2, 0, 2, 1):
            voice.Rate = speed
            audio = []
            for digit in range(10):
                raw = synthesize(voice, str(digit))
                pcm = torch.frombuffer(bytearray(raw), dtype=torch.int16).float()
                clip = F.interpolate(pcm[None, None], 8000, mode="linear", align_corners=False)
                audio.append(clip[0, 0] / clip.abs().max().clamp_min(1.))
            bank.append(torch.stack(audio))
        name = voice.Voice.GetDescription()
    return torch.stack(bank).to(device), name


def batch(corpus, idx, bank, test=False):
    labels, event, video = (v[idx] for v in corpus)
    clip = video[:, :, None].expand(-1, -1, 3, -1, -1)
    rate = 3 if test else torch.randint(3, labels.shape, device=labels.device)
    streams = dict(audio=bank[rate, labels], text=labels[:, None] + 51, event=event,
                   image=clip[:, -1], video=clip)
    return labels, streams


def logits(views, reference):
    return {name: F.normalize(value) @ F.normalize(reference).T * 10 for name, value in views.items()}


@torch.inference_mode()
def evaluate(net, corpus, bank):
    device = bank.device
    reference = net(text=torch.arange(51, 61, device=device)[:, None])[1]["text"]
    correct = {key: 0 for key in ("image", "video", "event")}
    for idx in torch.arange(len(corpus[0]), device=device).split(128):
        y, data = batch(corpus, idx, bank, test=True)
        for key in correct:
            views = net(**{key: data[key]})[1]
            correct[key] += int((logits(views, reference)[key].argmax(1) == y).sum())
    audio = net(audio=bank[-1])[1]
    spoken = logits(audio, reference)["audio"].argmax(1)
    return dict(**{k: v / len(corpus[0]) for k, v in correct.items()},
                speech_matches=int((spoken == torch.arange(10, device=device)).sum()),
                speech_trials=10, writers_test_rows=len(corpus[0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("runs/alignment"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.steps < 1:
        p.error("positive steps required")
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read(4_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected UCI archive")
    torch.manual_seed(996)
    device = device_for(args.device)
    with ZipFile(BytesIO(data)) as archive:
        train, test = [corpus(archive, key, device) for key in ("tra", "tes")]
    bank, name = speech(device)
    net = Grounder(16).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    classes = torch.arange(51, 61, device=device)[:, None]
    for step in range(args.steps):
        idx = torch.randint(len(train[0]), (64,), device=device)
        y, streams = batch(train, idx, bank)
        reference = net(text=classes)[1]["text"]
        # Train each modality separately against text prototypes. Randomly mask the
        # coordinate input so the fused branch must also reconstruct from visual cues.
        _, views = net(**streams)
        scores = logits(views, reference)
        loss = sum(F.cross_entropy(scores[k], y) for k in ("event", "image", "video", "audio"))
        fused, _ = net(**{k: v for k, v in streams.items() if k in ("image", "video") or step % 2})
        loss = loss + F.mse_loss(fused, streams["event"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    metrics = evaluate(net.eval(), test, bank)
    metrics.update(voice=name, steps=args.steps, parameters=sum(p.numel() for p in net.parameters()))
    atomic_save(dict(model=net.state_dict(), metrics=metrics), args.out / "grounder.pt")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    main()
