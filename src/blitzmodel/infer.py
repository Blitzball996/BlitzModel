"""Cached text decoding or candidate action evaluation on a current observation."""
from __future__ import annotations

import argparse
import json
import math

import torch

from .data import BOS, EOS, PAD, decode, encode, load_image
from .train import device_for, load_checkpoint, restore


@torch.inference_mode()
def generate(model, prompt, max_new_tokens=64, temperature=0., top_k=0, **obs):
    cfg = model.backbone.config
    if temperature < 0 or not math.isfinite(temperature) or top_k < 0 or max_new_tokens < 1:
        raise ValueError("invalid sampling controls")
    ids = [BOS] + encode(prompt)
    if len(ids) + max_new_tokens - 1 > cfg.max_seq_len:
        raise ValueError("prompt plus requested bytes exceeds max_seq_len")
    x = torch.tensor([ids], device=next(model.parameters()).device)
    state = None
    result = []
    for _ in range(max_new_tokens):
        out = model(x, recurrent_state=state, **obs).language
        state = out.recurrent_state
        logits = out.logits[:, -1].float().clone()
        logits[:, [PAD, BOS]] = -torch.inf
        if top_k:
            logits.masked_fill_(logits < logits.topk(min(top_k, cfg.vocab_size)).values[:, -1:], -torch.inf)
        x = (torch.multinomial((logits / temperature).softmax(-1), 1)
             if temperature else logits.argmax(-1, keepdim=True))
        token = x.item()
        if token == EOS:
            break
        result.append(token)
    return decode(result)


@torch.inference_mode()
def rank_actions(model, prompt, candidates, **obs):
    cfg = model.backbone.config
    if not candidates or any(type(i) is not int or not 0 <= i < cfg.num_actions for i in candidates):
        raise ValueError("provide valid candidate action IDs")
    device = next(model.parameters()).device
    x = torch.tensor([[BOS] + encode(prompt)], device=device)
    out = model(x, **obs)
    prior = out.action_logits[0].float().softmax(-1)
    hidden = out.language.hidden_states[:, -1].expand(len(candidates), -1)
    _, scores = model.imagine(hidden, torch.tensor(candidates, device=device))
    results = [dict(action=a, outcome_score=float(score), policy=float(prior[a]))
               for a, score in zip(candidates, scores.sigmoid())]
    return sorted(results, key=lambda r: r["outcome_score"], reverse=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--image")
    p.add_argument("--event", type=float, nargs="+")
    p.add_argument("--actions", type=int, nargs="+")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--top-k", type=int, default=0)
    args = p.parse_args(argv)
    device = device_for(args.device)
    ckpt = load_checkpoint(args.checkpoint)
    if args.actions and (not ckpt["validation"]["outcomes"] or
                         ckpt["training"].get("weights", {}).get("outcome", 1) == 0):
        p.error("ranking needs a trained outcome head and held-out outcomes")
    model = restore(ckpt, device)
    del ckpt
    cfg = model.backbone.config
    obs = {}
    if args.image:
        obs["images"] = load_image(args.image, cfg.image_size)[None].to(device)
    if args.event:
        if len(args.event) != cfg.event_dim or not all(map(math.isfinite, args.event)):
            p.error(f"expected {cfg.event_dim} finite event values")
        obs["events"] = torch.tensor([args.event], device=device)
    if args.actions:
        print(json.dumps(rank_actions(model, args.prompt, args.actions, **obs), indent=2))
    else:
        print(generate(model, args.prompt, args.max_new_tokens, args.temperature, args.top_k, **obs))


if __name__ == "__main__":
    main()
