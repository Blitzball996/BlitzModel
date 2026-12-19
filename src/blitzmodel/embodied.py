"""Local simulation of feedback control. No device drivers or network transports."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from typing import Protocol

import numpy as np


SCENARIOS = ("nominal", "gust", "jam")
POLICIES = ("model", "open", "pd", "position")
TRAIN_SEEDS = range(32)
TEST_SEEDS = range(10000, 10032)
MAX_STEPS = 128
RESIDUAL_LIMIT = .03


class Environment(Protocol):
    """Return [x, y, vx, vy, goal_x, goal_y] in simulator units."""

    simulation_only: bool

    def reset(self, seed: int) -> None: ...
    def observe(self) -> np.ndarray: ...


class Actuator(Protocol):
    """Apply one bounded command, with an explicit stop even on errors."""

    simulation_only: bool

    def execute(self, action: np.ndarray) -> None: ...
    def stop(self) -> None: ...


def _vector(value, size):
    a = np.array(value, dtype=np.float64, copy=True)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("invalid vector")
    return a


def _within_limits(obs):
    return bool(np.isfinite(obs).all() and np.max(np.abs(obs)) <= 1.
                and np.max(np.abs(obs[2:4])) <= .4)


def _docked(obs):
    return bool(np.linalg.norm(obs[:2] - obs[4:]) <= .045 and np.linalg.norm(obs[2:4]) <= .035)


class DockingSim:
    """A slider with inertia, delayed braking, and optional actuator faults."""

    simulation_only = True

    def __init__(self, scenario="gust"):
        if scenario not in SCENARIOS:
            raise ValueError("unknown scenario")
        self.scenario = scenario
        self.stopped = True

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        start = rng.uniform(-.6, .6, 2)
        for _ in range(32):
            goal = rng.uniform(-.6, .6, 2)
            if np.linalg.norm(goal - start) >= .5:
                break
        else:
            goal = np.where(start < 0, .55, -.55)
        self.state = np.r_[start, rng.uniform(-.015, .015, 2), goal]
        self.impulse = np.array([.075, -.075]) * rng.choice([-1., 1.], 2)
        self.ticks = 0
        self.stopped = False

    def observe(self):
        return self.state.copy()

    def execute(self, action):
        if self.stopped:
            raise RuntimeError("reset before executing")
        a = _vector(action, 2)
        if np.max(np.abs(a)) > 1:
            raise ValueError("action outside [-1,1]")
        self.ticks += 1
        if self.scenario == "jam":
            self.state[2:4] = 0.
            return
        self.state[2:4] = .82 * self.state[2:4] + .055 * a
        if self.scenario == "gust" and self.ticks == 2:
            self.state[2:4] += self.impulse
        self.state[:2] += self.state[2:4]

    def stop(self):
        self.stopped = True


@lru_cache(maxsize=1)
def fit_dynamics():
    """Pool axes and fit [velocity, command] -> [displacement, next velocity]."""
    inputs, labels = [], []
    sim = DockingSim("nominal")
    for seed in TRAIN_SEEDS:
        sim.reset(seed)
        rng = np.random.default_rng(2000 + seed)
        for _ in range(4):
            old = sim.observe()
            a = rng.uniform(-.65, .65, 2)
            sim.execute(a)
            new = sim.observe()
            inputs.extend(np.column_stack((old[2:4], a)))
            labels.extend(np.column_stack((new[:2] - old[:2], new[2:4])))
        sim.stop()
    coef = np.linalg.lstsq(inputs, labels, rcond=None)[0]
    coef.setflags(write=False)
    return coef


def _advance(p, v, a):
    w = fit_dynamics()
    return p + v * w[0, 0] + a * w[1, 0], v * w[0, 1] + a * w[1, 1]


def predict(obs, action):
    p, v = _advance(obs[:2], obs[2:4], action)
    return np.r_[p, v, obs[4:]]


_SEQUENCES = np.array(list(product((-1., -.5, 0., .5, 1.), repeat=4)))


def propose(obs, policy):
    """Independent axis costs allow 625 four-step sequences per axis."""
    p, v, goal = obs[:2], obs[2:4], obs[4:]
    if policy == "position":
        return np.clip(4 * (goal - p), -1., 1.)
    if policy == "pd":
        return np.clip(5 * (goal - p) - 4 * v, -1., 1.)
    if policy not in ("model", "open"):
        raise ValueError("unknown policy")
    cost = np.zeros((len(_SEQUENCES), 2))
    for a in _SEQUENCES.T:
        p, v = _advance(p, v, a[:, None])
        cost += (p - goal) ** 2 + .1 * v ** 2 + .0001 * a[:, None] ** 2
        cost[(np.abs(p) > 1.) | (np.abs(v) > .4)] = np.inf
    cost += 1.5 * (p - goal) ** 2 + 3. * v ** 2
    if not np.isfinite(cost.min(0)).all():
        raise ValueError("no feasible plan")
    return _SEQUENCES[cost.argmin(0), 0]


def run_episode(seed: int = 0, max_steps: int = 24, *, scenario="gust", policy="model",
                environment: Environment | None = None, actuator: Actuator | None = None,
                controller: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:
    """Run one simulation. Record complete measured transitions only, never substitute predictions."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("max_steps must be between 1 and 128")
    if policy not in POLICIES or scenario not in SCENARIOS:
        raise ValueError("unknown policy or scenario")
    if controller is not None:
        if not callable(controller):
            raise ValueError("controller must be callable")
        policy = "custom"
    if (environment is None) != (actuator is None):
        raise ValueError("supply a simulation environment and actuator together")
    if environment is None:
        environment = actuator = DockingSim(scenario)
    else:
        scenario = "custom"
    if any(getattr(adapter, "simulation_only", False) is not True for adapter in (environment, actuator)):
        raise ValueError("only local simulation adapters are supported")
    trajectory = []
    reason = "budget"
    commands = mismatches = 0
    try:
        environment.reset(seed)
        obs = _vector(environment.observe(), 6)
        imagined = obs.copy()
        for i in range(max_steps):
            if not _within_limits(obs):
                reason = "observation_limit"
                break
            if _docked(obs):
                reason = "docked"
                break
            try:
                raw = (controller(obs.copy()) if controller is not None
                       else propose(imagined if policy == "open" else obs, policy))
                action = _vector(raw, 2)
            except ValueError:
                reason = "invalid_plan"
                break
            if np.max(np.abs(action)) > 1.:
                reason = "action_limit"
                break
            predicted = predict(obs, action)
            if not _within_limits(predicted):
                reason = "predicted_limit"
                break
            if policy == "open":
                imagined = predict(imagined, action)
            commands += 1
            actuator.execute(action.copy())
            after = _vector(environment.observe(), 6)
            error = float(np.max(np.abs(after - predicted)))
            mismatches = mismatches + 1 if error > RESIDUAL_LIMIT else 0
            verdict = "match"
            if not _within_limits(after):
                reason = "observation_limit"
            elif not np.array_equal(after[4:], obs[4:]):
                reason = "goal_changed"
            elif mismatches >= 2:
                reason = "repeated_mismatch"
            elif _docked(after):
                reason = "docked"
            elif mismatches:
                verdict = "mismatch"
            if reason != "budget":
                verdict = reason
            trajectory.append(dict(step=i + 1, observation=obs.tolist(), action=action.tolist(),
                                   next_observation=after.tolist(), prediction=predicted.tolist(),
                                   residual=error, check=verdict))
            obs = after
            if reason != "budget":
                break
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError):
        reason = "adapter_error"
    finally:
        try:
            actuator.stop()
        except (OSError, RuntimeError, ValueError):
            reason = "stop_failed"
    return dict(simulation_only=True, seed=seed, scenario=scenario, policy=policy,
                max_steps=max_steps, success=reason == "docked", reason=reason,
                steps=len(trajectory), attempted=commands, trajectory=trajectory)


def benchmark(max_steps=24):
    results = {}
    for scenario in SCENARIOS:
        results[scenario] = {}
        for policy in POLICIES:
            runs = [run_episode(seed, max_steps, scenario=scenario, policy=policy) for seed in TEST_SEEDS]
            results[scenario][policy] = dict(
                successes=sum(r["success"] for r in runs), trials=len(runs),
                mean_steps=sum(r["steps"] for r in runs) / len(runs),
                reasons=dict(Counter(r["reason"] for r in runs)),
                failed_seeds=[r["seed"] for r in runs if not r["success"]])
    return dict(format="docking-sim-v1", simulation_only=True, max_steps=max_steps,
                training_seeds=list(TRAIN_SEEDS), training_transitions=4 * len(TRAIN_SEEDS),
                evaluation_seeds=list(TEST_SEEDS), dynamics=fit_dynamics().tolist(), results=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=24)
    parser.add_argument("--scenario", choices=SCENARIOS, default="gust")
    parser.add_argument("--policy", choices=POLICIES, default="model")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = (benchmark(args.max_steps) if args.benchmark else
              run_episode(args.seed, args.max_steps, scenario=args.scenario, policy=args.policy))
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
