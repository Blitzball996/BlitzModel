"""Policy-guided shooting in the learned world. Scoring never executes a command."""
from __future__ import annotations

import torch


@torch.inference_mode()
def search(world, domain, x, target, importance, low, high, *, horizon=4, budget=24, seed=0):
    """Sample only a first command, then simulate the learned policy at each subsequent step."""
    if type(horizon) is not int or not 1 <= horizon <= 16 or type(budget) is not int or not 2 <= budget <= 128:
        raise ValueError("use 1..16 simulated steps and 2..128 candidates")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid search seed")
    branch = world.domains[domain]
    n, m = branch.dimensions
    if any(v.shape != (n,) for v in (x, target, importance)) or low.shape != (m,) or high.shape != (m,):
        raise ValueError("invalid state, importance or action bounds")
    if (not torch.isfinite(torch.cat((x, target, importance, low, high))).all() or
            not (low < high).all() or (importance < 0).any() or not importance.any()):
        raise ValueError("invalid goal, weights or bounds")
    generator = torch.Generator(device=x.device).manual_seed(seed)
    policy = world(domain, x[None])[0].clamp(low, high)
    first = low + (high - low) * torch.rand(budget, m, device=x.device, generator=generator)
    first[:1] = policy
    first[1] = torch.zeros_like(low).clamp(low, high)
    cost = x.new_zeros(budget)
    states, actions = [], []
    current = x.expand(budget, -1)
    for t in range(horizon):
        command = first if t == 0 else world(domain, current)[0].clamp(low, high)
        _, current, _ = world(domain, current, command)
        # Weights are supplied in the caller's state units. Final error receives extra weight.
        error = ((current - target).square() * importance).sum(1)
        cost += (2. if t + 1 == horizon else 1.) * error
        states.append(current)
        actions.append(command)
    if not torch.isfinite(cost).all():
        raise ValueError("nonfinite prediction or cost")
    k = int(cost.argmin())
    return dict(first_action=first[k].tolist(), policy_action=policy[0].tolist(),
                imagined_actions=torch.stack(actions, 1)[k].tolist(),
                imagined_states=torch.stack(states, 1)[k].tolist(),
                best=k, score=float(cost[k]), policy_score=float(cost[0]),
                horizon=horizon, budget=budget, executed=False)
