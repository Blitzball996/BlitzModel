"""Seekable UTF-8 documents and aligned observation/action transitions."""
from __future__ import annotations

import hashlib
import json
import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

PAD, BOS, EOS, OFFSET, VOCAB = 0, 1, 2, 3, 259
TOKENIZER = "utf8-bytes-v1"
IGNORE = -100


def encode(text: str) -> list[int]:
    return [v + OFFSET for v in text.encode("utf-8")]


def decode(ids) -> str:
    return bytes(int(v) - OFFSET for v in ids if OFFSET <= v < VOCAB).decode("utf-8", "replace")


def load_image(path, size):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1) / 127.5 - 1.0


@dataclass(frozen=True)
class Row:
    file: Path
    offset: int
    length: int
    size: int
    group: str
    digest: str
    frames: tuple[str, ...]


def _read(raw, path):
    text = raw.decode("utf-8-sig").rstrip("\r\n")
    if path.suffix.lower() == ".jsonl":
        return json.loads(text)
    return {"text": text}


def _frame(path, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("image must be a relative file name")
    resolved = (path.parent / name).resolve()
    if not resolved.is_relative_to(path.parent) or not resolved.is_file():
        raise ValueError(f"missing image or outside dataset: {name}")
    return resolved


def _index(path, seq_len, event_dim, num_actions, hashes):
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() not in (".txt", ".jsonl"):
        raise ValueError("data must be a .txt or .jsonl file")
    rows = []
    keys = {"text", "episode_id", "image", "future_image", "event", "future_event", "action", "outcome"}
    with path.open("rb") as f:
        line = 0
        while True:
            offset = f.tell()
            raw = f.readline()
            if not raw:
                break
            line += 1
            if not raw.strip():
                continue
            try:
                obj = _read(raw, path)
                if not isinstance(obj, dict) or obj.keys() - keys:
                    raise ValueError(f"expected an object with fields from {sorted(keys)}")
                if not isinstance(obj.get("text"), str) or not obj["text"].strip():
                    raise ValueError("missing or empty text")
                size = len(obj["text"].encode())
                if "episode_id" in obj and (not isinstance(obj["episode_id"], str) or not obj["episode_id"].strip()):
                    raise ValueError("episode_id must be a nonempty string")
                if obj.keys() - {"text", "episode_id"} and size + 1 > seq_len:
                    raise ValueError("transition too long, shorten text or increase seq_len")
                for key in ("event", "future_event"):
                    if key in obj:
                        v = obj[key]
                        if (not isinstance(v, list) or len(v) != event_dim or
                                any(type(n) not in (int, float) or not math.isfinite(n) or abs(n) > 1e30 for n in v)):
                            raise ValueError(f"{key} requires {event_dim} finite numbers")
                if "action" in obj and (type(obj["action"]) is not int or not 0 <= obj["action"] < num_actions):
                    raise ValueError(f"action must be an integer in [0,{num_actions})")
                if "outcome" in obj and ("action" not in obj or type(obj["outcome"]) not in (int, float)
                                         or not 0 <= obj["outcome"] <= 1):
                    raise ValueError("outcome requires action and must be in [0,1]")
                frames = []
                for key in ("image", "future_image"):
                    if key in obj:
                        p = _frame(path, obj[key])
                        if p not in hashes:
                            with p.open("rb") as im:
                                hashes[p] = hashlib.file_digest(im, "sha256").hexdigest()
                        frames.append(hashes[p])
                        obj[key] = hashes[p]
                group = obj.pop("episode_id", None)
                canonical = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
                digest = hashlib.sha256(canonical).hexdigest()
                rows.append(Row(path, offset, len(raw), size, group or digest, digest, tuple(frames)))
            except (ValueError, TypeError, OverflowError) as e:
                raise ValueError(f"{path}:{line}: {e}") from e
    if not rows:
        raise ValueError(f"empty corpus: {path}")
    return rows


class Corpus(Dataset):
    def __init__(self, rows, seq_len, event_dim, image_size, with_images):
        self.rows = rows
        self.seq_len = seq_len
        self.event_dim = event_dim
        self.image_size = image_size
        self.with_images = with_images
        self.ends = [0]
        for row in rows:
            self.ends.append(self.ends[-1] + row.size // seq_len + 1)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index) - 1
        row = self.rows[i]
        start = (index - self.ends[i]) * self.seq_len
        with row.file.open("rb") as f:
            f.seek(row.offset)
            obj = _read(f.read(row.length), row.file)
        # Window boundaries share one conditioning byte, never a target.
        raw = obj["text"].encode()
        tokens = ([BOS] if start == 0 else []) + [
            v + OFFSET for v in raw[max(0, start - 1):start + self.seq_len]]
        if start + self.seq_len > len(raw):
            tokens.append(EOS)
        padding = [PAD] * (self.seq_len + 1 - len(tokens))
        result = {
            "input_ids": torch.tensor(tokens[:-1] + padding),
            "labels": torch.tensor(tokens[1:] + [IGNORE] * len(padding)),
            "actions": torch.tensor(obj.get("action", IGNORE), dtype=torch.long),
            "outcomes": torch.tensor(obj.get("outcome", IGNORE), dtype=torch.float32),
        }
        for prefix in ("", "future_"):
            key = prefix + "event"
            result[key + "_mask"] = torch.tensor(key in obj)
            result[key + "s"] = torch.tensor(obj.get(key, [0.] * self.event_dim), dtype=torch.float32)
            key = prefix + "image"
            result[key + "_mask"] = torch.tensor(key in obj)
            if self.with_images:
                result[key + "s"] = (load_image(_frame(row.file, obj[key]), self.image_size)
                                     if key in obj else torch.zeros(3, self.image_size, self.image_size))
        return result


def load_data(path, *, seq_len, event_dim, image_size, num_actions, seed, val_fraction, val_path=None):
    hashes = {}
    args = seq_len, event_dim, num_actions, hashes
    rows = _index(path, *args)
    if val_path is None:
        groups = sorted({r.group for r in rows})
        if len(groups) < 2 or not 0 < val_fraction < 1:
            raise ValueError("need at least two independent documents/episodes and 0 < val_fraction < 1")
        random.Random(seed).shuffle(groups)
        valid = set(groups[:min(len(groups) - 1, max(1, round(len(groups) * val_fraction)))])
        train = [r for r in rows if r.group not in valid]
        val = [r for r in rows if r.group in valid]
    else:
        train, val = rows, _index(val_path, *args)
    def identities(data):
        return {key for r in data for key in (r.group, r.digest, *r.frames)}
    if identities(train) & identities(val):
        raise ValueError("overlap across splits: duplicate record, episode_id or image. Group related rows.")
    fingerprint = hashlib.sha256(TOKENIZER.encode())
    for part in (train, val):
        fingerprint.update(b"\0split")
        for r in part:
            fingerprint.update(r.digest.encode())
            fingerprint.update(hashlib.sha256(r.group.encode()).digest())
    settings = seq_len, event_dim, image_size, bool(hashes)
    return Corpus(train, *settings), Corpus(val, *settings), fingerprint.hexdigest()
