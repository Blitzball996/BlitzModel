from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class BlitzConfig:
    vocab_size: int = 259
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int | None = None
    n_layers: int = 6
    n_experts: int = 4
    top_k: int = 2
    ffn_dim: int | None = None
    max_seq_len: int = 512
    dropout: float = 0.0
    recurrent_state_size: int = 256
    recurrent_every: int = 2
    checkpoint_blocks: bool = False
    event_dim: int = 8
    image_size: int = 64
    patch_size: int = 8
    num_actions: int = 16
    ema_decay: float = 0.996

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BlitzConfig":
        config = cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8"))["model"])
        config.validate()
        return config

    def validate(self) -> None:
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "n_experts", "top_k",
                     "recurrent_state_size", "event_dim", "image_size", "patch_size",
                     "num_actions", "n_kv_heads", "ffn_dim", "max_seq_len"):
            v = getattr(self, name)
            if v is None and name in ("n_kv_heads", "ffn_dim"):
                continue
            if type(v) is not int or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % (2 * self.n_heads) or self.n_heads % (self.n_kv_heads or self.n_heads):
            raise ValueError("RoPE needs even head width and query heads divisible by KV heads")
        if self.top_k > self.n_experts or self.max_seq_len < 8:
            raise ValueError("check top_k, n_experts and max_seq_len")
        if self.image_size % self.patch_size or not 0 <= self.dropout < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("check patch size, dropout and ema_decay")
        if type(self.recurrent_every) is not int or self.recurrent_every == 1 or self.recurrent_every < 0:
            raise ValueError("recurrent_every must be zero (attention only) or >= 2")
