"""Causal hybrid sequence model. Each cache entry belongs to one layer."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import BlitzConfig

State = Tensor | tuple[Tensor, Tensor]


@dataclass
class BlitzOutput:
    logits: Tensor
    recurrent_state: tuple[State, ...]
    router_load: Tensor
    hidden_states: Tensor
    router_loss: Tensor


class GroupedAttention(nn.Module):
    def __init__(self, c: BlitzConfig):
        super().__init__()
        self.heads = c.n_heads
        self.kv = c.n_kv_heads or self.heads
        self.width = c.d_model // c.n_heads
        self.qkv = nn.Linear(c.d_model, (self.heads + 2 * self.kv) * self.width, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.dropout = c.dropout
        freqs = 10000.0 ** (-torch.arange(0, self.width, 2).float() / self.width)
        angles = torch.outer(torch.arange(c.max_seq_len).float(), freqs)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def rotate(self, x, start):
        c = self.cos[start:start + x.size(2)].to(x.dtype)
        s = self.sin[start:start + x.size(2)].to(x.dtype)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s), -1)

    def forward(self, x, state, valid):
        # Right padding follows all valid positions and is invisible under causality.
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, -1, self.width).transpose(1, 2).split(
            (self.heads, self.kv, self.kv), dim=1)
        start = state[0].size(2) if state is not None else 0
        if start + t > len(self.cos):
            raise ValueError("context exceeds max_seq_len")
        q, k = self.rotate(q, start), self.rotate(k, start)
        mask = None
        if state is not None:
            k = torch.cat((state[0], k), 2)
            v = torch.cat((state[1], v), 2)
            if t > 1:
                idx = torch.arange(start + t, device=x.device)
                mask = idx[None, :] <= idx[start:, None]
        cache = (k, v)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=start == 0 and t > 1,
            dropout_p=self.dropout if self.training else 0.0, enable_gqa=self.kv != self.heads)
        return self.proj(y.transpose(1, 2).reshape(b, t, d)), cache


class GatedRecurrentMemory(nn.Module):
    """Diagonal affine recurrence h[t] = a[t] h[t-1] + b[t], parallel prefix scan."""

    def __init__(self, c):
        super().__init__()
        self.in_proj = nn.Linear(c.d_model, 3 * c.recurrent_state_size)
        self.out_proj = nn.Linear(c.recurrent_state_size, c.d_model, bias=False)

    def forward(self, x, state, valid):
        forget, candidate, gate = self.in_proj(x).chunk(3, -1)
        a = forget.float().sigmoid()
        b = (1 - a) * candidate.float().tanh()
        if valid is not None:
            a = a.masked_fill(~valid[..., None], 1)
            b = b.masked_fill(~valid[..., None], 0)
        # Associate pairs of affine maps without dividing by vanishing products.
        step = 1
        while step < x.size(1):
            b = torch.cat((b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]), 1)
            a = torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), 1)
            step *= 2
        h = b if state is None else b + a * state[:, None]
        return self.out_proj(gate.sigmoid() * h.to(gate.dtype)), h[:, -1].contiguous()


class Expert(nn.Module):
    def __init__(self, d, inner):
        super().__init__()
        self.up = nn.Linear(d, 2 * inner, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        u, v = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(u) * v)


class SparseMoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.k = c.top_k
        self.n = c.n_experts
        self.router = nn.Linear(c.d_model, self.n, bias=False) if self.n > 1 else None
        inner = c.ffn_dim or (8 * c.d_model + 191) // 192 * 64
        self.experts = nn.ModuleList(Expert(c.d_model, inner) for _ in range(self.n))

    def forward(self, x, valid):
        if self.n == 1:
            return self.experts[0](x), x.new_ones(1), x.new_zeros(())
        flat = x.flatten(0, 1)
        probs = self.router(flat).float().softmax(-1)
        weights, indices = probs.topk(self.k, dim=-1)
        if self.k > 1:
            weights = weights / weights.sum(-1, keepdim=True)
        active = probs.new_ones(len(flat)) if valid is None else valid.flatten().float()
        denom = active.sum().clamp_min(1)
        counts = probs.new_zeros(self.n).scatter_add_(
            0, indices.flatten(), active[:, None].expand_as(indices).flatten())
        load = counts / (denom * self.k)
        balance = self.n * (load * (probs * active[:, None]).sum(0) / denom).sum()
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            rows, slot = torch.where(indices == i)
            contribution = expert(flat[rows]) * weights[rows, slot, None]
            out.index_add_(0, rows, contribution.to(out.dtype))
        return out.view_as(x), load, balance


class HybridBlock(nn.Module):
    def __init__(self, c, recurrent):
        super().__init__()
        self.norm1 = nn.RMSNorm(c.d_model, eps=1e-6)
        self.sequence = GatedRecurrentMemory(c) if recurrent else GroupedAttention(c)
        self.norm2 = nn.RMSNorm(c.d_model, eps=1e-6)
        self.moe = SparseMoE(c)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, state, valid):
        y, cache = self.sequence(self.norm1(x), state, valid)
        x = x + self.dropout(y)
        y, load, loss = self.moe(self.norm2(x), valid)
        return x + self.dropout(y), cache, load, loss


class BlitzModel(nn.Module):
    def __init__(self, config: BlitzConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            HybridBlock(config, config.recurrent_every and (i + 1) % config.recurrent_every == 0)
            for i in range(config.n_layers))
        self.norm = nn.RMSNorm(config.d_model, eps=1e-6)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, recurrent_state=None, *, inputs_embeds=None, valid_mask=None):
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.max_seq_len:
            raise ValueError("expected a nonempty batch of sequences within max_seq_len")
        x = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if recurrent_state is None:
            recurrent_state = [None] * len(self.blocks)
        if len(recurrent_state) != len(self.blocks):
            raise ValueError("recurrent_state must contain one slot per block")
        states, loads, losses = [], [], []
        for block, state in zip(self.blocks, recurrent_state):
            if self.config.checkpoint_blocks and self.training:
                result = checkpoint(block, x, state, valid_mask, use_reentrant=False)
            else:
                result = block(x, state, valid_mask)
            x, cache, load, aux = result
            states.append(cache)
            loads.append(load)
            losses.append(aux)
        hidden = self.norm(x)
        return BlitzOutput(self.lm_head(hidden), tuple(states), torch.stack(loads),
                           hidden, torch.stack(losses).mean())
