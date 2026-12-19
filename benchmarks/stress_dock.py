"""Fixed exploratory simulator stress suite, run from the repository root.

    python benchmarks/stress_dock.py --out runs/stress-dock.json

The existing expanded shared policy was trained on nominal and step-2 gust
demonstrations (seeds 200..399). No stress cases are used to train or tune it.
All controllers share the standard run_episode safety checks, including the
nominal dynamics predictor. This measures the whole guarded controller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from blitzmodel.embodied import DockingSim, RESIDUAL_LIMIT, run_episode
from blitzmodel.unified import SharedWorld


CHECKPOINT = Path("runs/v3/expanded/world.pt")
POLICIES = ("shared", "model", "pd", "open")
FIRST_SEED = 30000
MAX_STEPS = 24
# The training gust was diagonal, norm ~0.106, at step 2. Cross weaker/stronger
# impulses with early/late timing and eight equally spaced off-diagonal angles.
PULSES = tuple(product((1, 4), (.06, .15), [22.5 + 45 * i for i in range(8)]))
CASES = {
    "reference": (.82, False),
    "shifted_gust": (.82, True),
    "higher_drag": (.70, False),
    "lower_drag": (.94, False),
    "higher_drag_gust": (.70, True),
    "lower_drag_gust": (.94, True),
}


class PerturbedDock(DockingSim):
    """Change only velocity retention and the programmed one-shot impulse."""

    def __init__(self, retention, pulse):
        super().__init__("nominal")
        self.retention = retention
        tick, magnitude, degrees = pulse or (None, 0., 0.)
        self.pulse_tick = tick
        angle = np.deg2rad(degrees)
        self.pulse = magnitude * np.array([np.cos(angle), np.sin(angle)])

    def execute(self, action):
        old_velocity = self.state[2:4].copy()
        super().execute(action)  # keep nominal validation, actuator gain and timing
        correction = (self.retention - .82) * old_velocity
        if self.ticks == self.pulse_tick:
            correction += self.pulse
        self.state[2:4] += correction
        self.state[:2] += correction  # the simulator integrates the new velocity


def summary(runs):
    failures = Counter(r["reason"] for r in runs if not r["success"])
    wins = sum(r["success"] for r in runs)
    return dict(trials=len(runs), successes=wins, success_rate=wins / len(runs),
                failures=dict(sorted(failures.items())),
                mean_steps_all=sum(r["steps"] for r in runs) / len(runs))


@torch.inference_mode()
def evaluate():
    world, _ = SharedWorld.load(CHECKPOINT)
    if world.domains["dock"].dimensions != (6, 2):
        raise ValueError("expected 6 observation and 2 control dimensions")

    def control(obs):
        x = torch.tensor(obs, dtype=torch.float32)[None]
        return world("dock", x)[0][0].clamp(-1, 1).numpy()

    results = {}
    stressed = {p: [] for p in POLICIES}
    for name, (retention, gust) in CASES.items():
        results[name] = {}
        for policy in POLICIES:
            runs = []
            kwargs = dict(controller=control) if policy == "shared" else dict(policy=policy)
            for seed, pulse in enumerate(PULSES, FIRST_SEED):
                sim = PerturbedDock(retention, pulse if gust else None)
                run = run_episode(seed, MAX_STEPS, environment=sim, actuator=sim, **kwargs)
                if not sim.stopped or run["reason"] in ("adapter_error", "stop_failed"):
                    raise RuntimeError(f"simulation error for {name}/{policy}/{seed}")
                runs.append(run)
            results[name][policy] = dict(
                **summary(runs),
                pulses_applied=sum(r["steps"] >= p[0] for r, p in zip(runs, PULSES)) if gust else 0,
                failed_seeds={r["seed"]: r["reason"] for r in runs if not r["success"]})
            if name != "reference":
                stressed[policy].extend(runs)
    with CHECKPOINT.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    return dict(
        format="blitz-dock-stress-v1", simulation_only=True,
        scope="Exploratory fixed perturbations, not used for training or tuning. "
              "32 paired starts reused across cases, not 160 independent starts. "
              "Failures include the standard guard stops, not just policy misses.",
        checkpoint=CHECKPOINT.as_posix(), checkpoint_sha256=digest,
        max_steps=MAX_STEPS, repeated_mismatch_threshold=RESIDUAL_LIMIT,
        seed_assignment="Start at 30000, enumerate the Cartesian product in order, angle fastest. "
                        "Use the same seed-to-pulse assignment for all gust cases and policies.",
        pulse_grid=dict(tick=[1, 4], norm=[.06, .15], angle_degrees=[22.5 + 45*i for i in range(8)]),
        cases={n: dict(velocity_retention=v, gust=g) for n, (v, g) in CASES.items()},
        stress_excluding_reference={p: summary(runs) for p, runs in stressed.items()},
        results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New file for the full report")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output path")
    torch.set_num_threads(1)
    report = evaluate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["stress_excluding_reference"]))
