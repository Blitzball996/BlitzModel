"""Measure an ordered set of pictures and optionally ask a vision model for descriptions."""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .local_server import llama_server
from .providers import Registry


PROMPT = "Describe this scene in one short sentence."


def _read(path):
    if not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("expected a local image up to 32 MiB")
    with Image.open(path) as source:
        if source.width * source.height > 25_000_000 or getattr(source, "is_animated", False):
            raise ValueError("expected a still image of at most 25 megapixels")
        return ImageOps.exif_transpose(source).convert("RGB")


def _encode(image):
    image.thumbnail((1024, 1024))
    image.info.clear()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def observe(paths: list[Path], *, registry=None, model=None, prompt=PROMPT) -> dict:
    """Use caller order as time order. Descriptions are unverified model hypotheses."""
    if not 1 <= len(paths) <= 64:
        raise ValueError("provide 1 to 64 pictures in time order")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32768:
        raise ValueError("invalid description prompt")
    frames = []
    previous = None
    for index, path in enumerate(map(Path, paths)):
        image = _read(path)
        sample = np.asarray(image.resize((96, 72), Image.Resampling.BILINEAR), dtype=np.float32)
        frame = dict(index=index, source=path.name, width=image.width, height=image.height,
                     mean_rgb=[round(float(v), 3) for v in sample.mean(axis=(0, 1))],
                     rgb_grid=(sample.reshape(4, 18, 6, 16, 3).mean(axis=(1, 3)).transpose(2, 0, 1)
                               .reshape(-1) / 255).tolist(),
                     change=None, semantics="unknown", description=None, model=None)
        if previous is not None:
            delta = np.abs(sample - previous).mean(axis=2)
            frame["change"] = dict(from_index=index - 1,
                                   mean_abs_rgb=round(float(delta.mean()) / 255, 6),
                                   changed_fraction=round(float((delta >= 16).mean()), 6),
                                   size_changed=(frames[-1]["width"], frames[-1]["height"]) != image.size)
        previous = sample
        if registry is None:
            frame["reason"] = "no_vision_model"
        else:
            try:
                result = registry.invoke("vision", {"prompt": prompt, "image": _encode(image)}, model=model)
                frame.update(semantics="hypothesis", description=result["text"], model=result["model"])
            except TimeoutError:
                frame["reason"] = "vision_timeout"
            except (RuntimeError, ValueError):
                frame["reason"] = "vision_unavailable"
        frames.append(frame)
    return dict(order="input", comparison_size=[96, 72], change_threshold=16, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--providers", type=Path)
    source.add_argument("--server", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--timeout", type=float, default=60.)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.allow_remote and not (args.providers and args.model):
        parser.error("remote use requires --providers and --model")
    if (args.weights or args.mmproj) and not args.server:
        parser.error("weights and projector require --server")
    if args.model and not args.providers:
        parser.error("--model selects an entry in --providers")
    if args.server:
        if not (args.weights and args.mmproj):
            parser.error("supply --weights and --mmproj together")
        with llama_server(args.server, args.weights, mmproj=args.mmproj, threads=args.threads) as port:
            registry = Registry()
            registry.register_openai("local-vision", tasks=["vision"], model="blitz-local",
                                     base_url=f"http://127.0.0.1:{port}/v1", max_tokens=96,
                                     timeout=args.timeout)
            result = observe(args.paths, registry=registry, prompt=args.prompt)
    else:
        registry = (Registry.from_file(args.providers, allow_remote=args.allow_remote)
                    if args.providers else None)
        result = observe(args.paths, registry=registry, model=args.model, prompt=args.prompt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
