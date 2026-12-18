from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - import error is reported by the CLI
    raise RuntimeError("Blitz training needs PyTorch. Install with `pip install -e .`") from exc

from .config import BlitzConfig


@dataclass
class BlitzOutput:
    logits: Tensor
    recurrent_state: Optional[tuple[Optional[Tensor], ...]]
    router_load: Tensor


class GatedRecurrentMemory(nn.Module):
    """Input-dependent recurrent state for streaming and long histories."""

    def __init__(self, d_model: int, state_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_model, state_size * 3)
        self.out_proj = nn.Linear(state_size, d_model)
        self.state_size = state_size

    def forward(self, x: Tensor, state: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        batch, length, _ = x.shape
        h = x.new_zeros(batch, self.state_size) if state is None else state
        outputs = []
        for t in range(length):
            update, candidate, gate = self.in_proj(x[:, t]).chunk(3, dim=-1)
            update = torch.sigmoid(update)
            candidate = torch.tanh(candidate)
            gate = torch.sigmoid(gate)
            h = (1.0 - update) * h + update * candidate
            outputs.append(self.out_proj(gate * h).unsqueeze(1))
        return torch.cat(outputs, dim=1), h


class SparseMoE(nn.Module):
    def __init__(self, d_model: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model)) for _ in range(n_experts)]
        )
        self.n_experts = n_experts
        self.top_k = top_k

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scores = self.router(x)
        values, indices = scores.softmax(dim=-1).topk(self.top_k, dim=-1)
        values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        output = torch.zeros_like(x)
        load = torch.zeros(self.n_experts, device=x.device, dtype=x.dtype)
        for expert_id, expert in enumerate(self.experts):
            selected = indices == expert_id
            if selected.any():
                positions = selected.nonzero(as_tuple=False)
                expert_values = expert(x[positions[:, 0], positions[:, 1]])
                weights = values[positions[:, 0], positions[:, 1], positions[:, 2]]
                output.index_put_((positions[:, 0], positions[:, 1]), expert_values * weights.unsqueeze(-1), accumulate=True)
                load[expert_id] = selected.float().mean()
        return output, load


class HybridBlock(nn.Module):
    def __init__(self, config: BlitzConfig, recurrent: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.recurrent = recurrent
        if recurrent:
            self.sequence = GatedRecurrentMemory(config.d_model, config.recurrent_state_size)
        else:
            self.sequence = nn.MultiheadAttention(config.d_model, config.n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.moe = SparseMoE(config.d_model, config.n_experts, config.top_k)

    def forward(self, x: Tensor, state: Optional[Tensor], mask: Optional[Tensor]) -> tuple[Tensor, Optional[Tensor], Tensor]:
        residual = x
        normalized = self.norm1(x)
        if self.recurrent:
            sequence, state = self.sequence(normalized, state)
        else:
            sequence, _ = self.sequence(normalized, normalized, normalized, attn_mask=mask, need_weights=False)
        x = residual + sequence
        moe, load = self.moe(self.norm2(x))
        return x + moe, state, load


class BlitzModel(nn.Module):
    """Hybrid attention, recurrent memory and sparse experts baseline."""

    def __init__(self, config: BlitzConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [HybridBlock(config, recurrent=(index % 2 == 1)) for index in range(config.n_layers)]
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # The default Embedding initialization is too wide for tied output
        # weights and produces pathological initial logits. Keep the research
        # baseline near the expected random-token loss instead.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear) and module is not self.lm_head:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def causal_mask(self, length: int, device: torch.device) -> Tensor:
        return torch.triu(torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1)

    def forward(
        self,
        input_ids: Tensor,
        recurrent_state: Optional[tuple[Optional[Tensor], ...]] = None,
    ) -> BlitzOutput:
        _, length = input_ids.shape
        x = self.embedding(input_ids)
        mask = self.causal_mask(length, input_ids.device)
        states = list(recurrent_state) if recurrent_state is not None else [None] * len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("recurrent_state must contain one slot per block")
        loads = []
        for index, block in enumerate(self.blocks):
            x, states[index], load = block(x, states[index], mask)
            loads.append(load)
        logits = self.lm_head(self.norm(x))
        router_load = torch.stack(loads) if loads else logits.new_zeros((0, self.config.n_experts))
        return BlitzOutput(logits, tuple(states), router_load)
