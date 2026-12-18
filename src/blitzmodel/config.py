from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BlitzConfig:
    vocab_size: int = 32000
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    n_experts: int = 4
    top_k: int = 2
    max_seq_len: int = 512
    dropout: float = 0.0
    recurrent_state_size: int = 256

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BlitzConfig":
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data.get("model", {}))

    def validate(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must be between 1 and n_experts")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len is too small")
