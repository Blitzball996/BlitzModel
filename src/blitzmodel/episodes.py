"""One transition format for recorded, simulated and user supplied episodes."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from .unified import check_name


def docking():
    from .embodied import run_episode
    for split, seeds in (("train", range(200, 400)), ("test", range(1000, 1032))):
        for seed in seeds:
            rows = run_episode(seed, scenario="gust" if seed % 2 else "nominal")["trajectory"]
            for step in rows:
                yield dict(domain="dock", episode=str(seed), split=split,
                           **{k: step[k] for k in ("observation", "action", "next_observation")})


def video_grid(rgb):
    """Reduce RGB to 4x6 cells per channel. No future actions in the state."""
    return F.adaptive_avg_pool2d(rgb.float() / 255, (4, 6)).flatten(1)


def robot(cache):
    from .video import dataset
    data = dataset(cache, "cpu")
    for ep in [*range(40), *range(45, 50)]:
        grids = video_grid(data["rgb"][ep]).tolist()
        for i in range(len(grids)-1):
            yield dict(domain="robot", episode=str(ep), split="train" if ep < 40 else "test",
                       observation=grids[i], action=data["actions"][ep, i].tolist(),
                       next_observation=grids[i+1])


def records(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"invalid JSON on line {n}") from exc


class SplitSet(dict):
    """Keep episode membership for leakage checks across training runs."""
    def __init__(self):
        super().__init__()
        self.ids = {"train": [], "test": []}

    def manifest(self):
        return {key: sorted({hashlib.sha256(x.encode("utf-8")).hexdigest() for x in values})
                for key, values in self.ids.items()}


def pack(rows):
    groups, splits, shapes = {}, {}, {}
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"expected a transition at {line}")
        name = check_name(row.get("domain"))
        ep, split = row.get("episode"), row.get("split")
        if type(ep) not in (str, int) or not str(ep).strip() or split not in ("train", "test"):
            raise ValueError(f"invalid split or episode at {line}")
        if splits.setdefault((name, str(ep)), split) != split:
            raise ValueError("an episode cannot occur in both train and test")
        values = [row.get(k) for k in ("observation", "action", "next_observation")]
        if any(not isinstance(v, list) or not 1 <= len(v) <= 4096 or
               not all(type(x) in (int, float) and abs(x) < 1e12 for x in v) for v in values):
            raise ValueError(f"expected finite numeric vectors at {line}")
        shape = tuple(map(len, values))
        if shape[0] != shape[-1] or shapes.setdefault(name, shape) != shape:
            raise ValueError(f"inconsistent dimensions at {line}")
        if name not in groups:
            groups[name] = SplitSet()
        groups[name].setdefault(split, []).append(values)
        groups[name].ids[split].append(str(ep))
    if not groups or any(set(g) != {"train", "test"} for g in groups.values()):
        raise ValueError("each domain needs independent train and test episodes")
    for g in groups.values():
        for s, values in g.items():
            g[s] = tuple(torch.tensor(v, dtype=torch.float32) for v in zip(*values))
    return groups


def load_source(source, cache):
    if source == "dock":
        return docking()
    if source == "robot":
        return robot(cache)
    if source == "pen":
        # The observed pen direction separates two groups of four increments.
        return (dict(domain="pen", episode=row["episode_id"], split=split,
                     observation=row["event"], action=[row["action"]],
                     next_observation=row["future_event"])
                for split, file in (("train", "train"), ("test", "valid"))
                for row in records(f"data/pen/{file}.jsonl"))
    return records(source)
