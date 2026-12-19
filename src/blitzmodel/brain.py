"""Bounded local model composition. Text and image responses are data, never executable plans."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re

import torch

from .embodied import run_episode
from .providers import Registry
from .scene import observe, PROMPT
from .search import search
from .unified import SharedWorld


def tensor(value, dim):
    if not isinstance(value, list) or len(value) != dim or any(
            type(v) not in (float, int) or not abs(v) < 1e12 for v in value):
        raise ValueError("expected a finite numeric vector with the configured dimensions")
    return torch.tensor(value, dtype=torch.float32)


class Brain:
    """One source of model capabilities, with a shared numeric world and optional external experts."""

    def __init__(self, world, registry=None, *, frames=(), workbench=None):
        self.world = world.cpu().eval()
        self.registry = registry if registry is not None else Registry()
        self.frames = tuple(frames)
        self.workbench = workbench

    def describe(self):
        return dict(domains={n: dict(observation=d.dimensions[0], action=d.dimensions[1])
                             for n, d in self.world.domains.items()},
                    models=self.registry.capabilities(), simulation_only=True)

    @torch.inference_mode()
    def imagine(self, domain, observation, candidates=None, goal=None):
        if domain not in self.world.domains:
            raise ValueError("unknown domain")
        d = self.world.domains[domain]
        n, m = d.dimensions
        x = tensor(observation, n)[None]
        policy = self.world(domain, x)[0]
        if not torch.isfinite(policy).all():
            raise ValueError("invalid proposal")
        if candidates is None:
            u = policy[:, None]
        else:
            if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 32 or
                    not all(isinstance(row, list) and 1 <= len(row) <= 32 and
                            len(row) == len(candidates[0]) for row in candidates)):
                raise ValueError("provide up to 32 paths with the same horizon of 1..32")
            u = torch.stack([torch.stack([tensor(a, m) for a in row]) for row in candidates])
        if domain == "dock":
            policy = policy.clamp(-1, 1)
            if candidates is None:
                u = policy[:, None]
            if (u.abs() > 1).any():
                raise ValueError("dock command outside [-1,1]")
        path = self.world.rollout(domain, x.expand(len(u), -1), u)
        result = dict(domain=domain, policy=policy[0].tolist(), forecasts=path.tolist(),
                      executed=False, hypothesis=True)
        if goal is not None:
            if not isinstance(goal, list) or len(goal) != n:
                raise ValueError("supply a goal per coordinate, null for ignored dimensions")
            mask = torch.tensor([v is not None for v in goal])
            if not mask.any():
                raise ValueError("empty goal")
            target = tensor([0 if v is None else v for v in goal], n)
            costs = ((path[:, -1] - target) / d.x_scale)[:, mask].square().mean(1)
            if not torch.isfinite(costs).all():
                raise ValueError("invalid distance")
            result.update(costs=costs.tolist(), best=int(costs.argmin()))
        return result

    def plan(self, domain, observation, goal, importance, low, high, *, horizon=4, budget=24, seed=0):
        n, m = self.world.domains[domain].dimensions
        return search(self.world, domain, tensor(observation, n), tensor(goal, n),
                      tensor(importance, n), tensor(low, m), tensor(high, m),
                      horizon=horizon, budget=budget, seed=seed)

    def simulate(self, seed=0, scenario="gust", max_steps=24, policy="shared"):
        if policy not in ("shared", "search"):
            return run_episode(seed, max_steps, scenario=scenario, policy=policy)
        if "dock" not in self.world.domains or self.world.domains["dock"].dimensions != (6, 2):
            raise ValueError("requires a dock domain")
        with torch.inference_mode():
            def controller(obs):
                if policy == "search":
                    return self.plan("dock", obs.tolist(), [*obs[4:].tolist(), 0., 0., 0., 0.],
                                     [1., 1., .25, .25, 0., 0.], [-1., -1.], [1., 1.],
                                     seed=seed)["first_action"]
                x = torch.tensor(obs, dtype=torch.float32)[None]
                return self.world("dock", x)[0][0].clamp(-1, 1).numpy()
            report = run_episode(seed, max_steps, scenario=scenario, controller=controller)
            report["policy"] = policy
            return report

    def call(self, task, payload, *, model=None):
        if not isinstance(payload, dict) or not isinstance(task, str):
            raise ValueError("invalid task")
        if task == "scene":
            if set(payload) - {"prompt"}:
                raise ValueError("frames must be fixed by the operator")
            return observe(list(self.frames), registry=self.registry, model=model,
                           prompt=payload.get("prompt", PROMPT))
        if task == "check":
            if model is not None or set(payload) != {"domain", "observed", "predicted", "previous"}:
                raise ValueError("provide observed, predicted and previous state vectors")
            n = self.world.domains[payload["domain"]].dimensions[0]
            actual, predicted, previous = (tensor(payload[k], n) for k in ("observed", "predicted", "previous"))
            error = float((predicted-actual).abs().mean())
            hold = float((previous-actual).abs().mean())
            return dict(mae=error, hold_mae=hold, improved_over_hold=error < hold)
        if task in ("imagine", "plan", "simulate", "cup", "visual_plan"):
            if model is not None:
                raise ValueError("do not supply an external model for a native action")
            if task == "imagine":
                return self.imagine(**payload)
            if task == "plan":
                return self.plan(**payload)
            if task == "simulate":
                return self.simulate(**payload)
            if self.workbench is None:
                raise ValueError("local workbench required")
            return self.workbench.submit("plan" if task == "cup" else task, payload).result(timeout=60)
        return self.registry.invoke(task, payload, model=model)

    def run(self, steps):
        """Only the caller can declare operations. References can feed data to later operations."""
        if not isinstance(steps, list) or not 1 <= len(steps) <= 16:
            raise ValueError("provide one to sixteen steps")
        names = set()
        for step in steps:
            if (not isinstance(step, dict) or set(step) - {"id", "task", "input", "model", "optional"}
                    or not isinstance(step.get("id"), str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", step["id"])
                    or not isinstance(step.get("task"), str) or step["id"] in names
                    or type(step.get("optional", False)) is not bool):
                raise ValueError("invalid step definition")
            names.add(step["id"])
        results = {}
        for step in steps:
            try:
                args = resolve(step.get("input", {}), results)
                data = self.call(step["task"], args, model=step.get("model"))
                results[step["id"]] = data
            except (ValueError, RuntimeError, TypeError, OSError, KeyError, IndexError) as exc:
                if not step.get("optional"):
                    raise ValueError(f"step {step['id']} failed: {exc}") from exc
                results[step["id"]] = {"unavailable": type(exc).__name__}
        return results


def resolve(node, results):
    if isinstance(node, list):
        return [resolve(v, results) for v in node]
    if not isinstance(node, dict):
        return node
    if set(node) == {"$ref"}:
        if not isinstance(node["$ref"], str):
            raise ValueError("invalid reference")
        value = results
        for key in node["$ref"].split("."):
            if isinstance(value, list) and key.isdecimal():
                value = value[int(key)]
            elif isinstance(value, dict):
                value = value[key]
            else:
                raise ValueError("invalid reference")
        return value
    if set(node) == {"$join"}:
        items = node["$join"]
        if not isinstance(items, list):
            raise ValueError("expected a list of evidence items")
        chunks, size = [], 0
        for item in items:
            value = resolve(item, results)
            chunk = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
            size += len(chunk) + (1 if chunks else 0)
            if size > 32768:
                raise ValueError("evidence exceeds prompt budget")
            chunks.append(chunk)
        return "\n".join(chunks)
    return {k: resolve(v, results) for k, v in node.items()}


def main(argv=None):
    from .local_server import llama_server
    from .tools import Workbench
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--job", type=Path)
    p.add_argument("--frames", type=Path, nargs="+", default=[])
    p.add_argument("--providers", type=Path)
    p.add_argument("--allow-remote", action="store_true")
    p.add_argument("--server", type=Path)
    p.add_argument("--language", type=Path)
    p.add_argument("--vision", type=Path)
    p.add_argument("--mmproj", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if bool(args.vision) != bool(args.mmproj) or (args.vision or args.language) and not args.server:
        p.error("supply --server with --language and/or --vision plus --mmproj")
    if args.out and args.out.exists():
        p.error("choose a new output path")
    torch.set_num_threads(2)
    world, _ = SharedWorld.load(args.checkpoint)
    registry = Registry.from_file(args.providers, allow_remote=args.allow_remote) if args.providers else Registry()
    with ExitStack() as stack:
        tools = Workbench("runs", torch.device("cpu"), recall=True)
        stack.callback(tools.close)
        for task, weights in (("vision", args.vision), ("text", args.language)):
            if weights:
                port = stack.enter_context(llama_server(args.server, weights,
                                           mmproj=args.mmproj if task == "vision" else None))
                registry.register_openai("local-" + task, tasks=[task], model="blitz-local",
                                         base_url=f"http://127.0.0.1:{port}/v1", timeout=60, max_tokens=128)
        brain = Brain(world, registry, frames=args.frames, workbench=tools)
        result = dict(capabilities=brain.describe())
        if args.job:
            job = json.loads(args.job.read_text(encoding="utf-8-sig"))
            result["results"] = brain.run(job)
        output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(output + "\n")
            print(args.out)
        else:
            print(output)


if __name__ == "__main__":
    main()
