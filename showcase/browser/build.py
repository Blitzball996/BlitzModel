"""Rebuild two single-file offline pages from the documented reference checkpoint."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SHOW = ROOT.parent
MODEL = SHOW / "model" / "world.pt"


def read(path):
    return path.read_text(encoding="utf-8-sig")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")


def market():
    rows = []
    for line in read(SHOW / "Blitz-市场证据附录.md").splitlines():
        if not line.startswith("| 20") or "www.bilibili.com/video/BV" not in line:
            continue
        when, account, video, *numbers, _ = [a.strip() for a in line.strip("|").split("|")]
        title, url = re.fullmatch(r"\[(.*)\]\((.*)\)", video).groups()
        stats = dict(zip(("seconds", "views", "likes", "saves", "shares"),
                         (int(x.replace(",", "")) for x in numbers), strict=True))
        rows.append(dict(when=when, account=account, title=title, url=url, **stats))
    repos = json.loads(read(ROOT / "market-sample.json"))
    if len(rows) != 22 or len(repos) != 24:
        raise ValueError("Reference sample changed. Review the report text and example counts first.")
    return read(ROOT / "report.html").replace("__VIDEOS__", encode(rows)).replace("__REPOS__", encode(repos))


def experiment():
    import torch
    from blitzmodel.brain import Brain
    from blitzmodel.embodied import TEST_SEEDS, SCENARIOS, fit_dynamics, run_episode
    from blitzmodel.unified import SharedWorld, compact

    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    reference = json.loads(read(SHOW.parent / "benchmarks" / "stress-dock.json"))
    if digest != reference["checkpoint_sha256"]:
        raise ValueError("Reference checkpoint changed. Re-run the benchmark and update the page captions.")
    torch.set_num_threads(2)
    world, _ = SharedWorld.load(MODEL)
    if world.core.config != compact() or world.domains["dock"].dimensions != (6, 2):
        raise ValueError("The browser demo expects a compact two-layer policy.")
    weights = {}
    for name, value in world.state_dict().items():
        if name.startswith(("core.blocks.", "core.norm.", "domains.dock.")):
            key = name.removeprefix("core.").removeprefix("domains.dock.")
            weights[key] = base64.b64encode(value.numpy().astype("<f4").tobytes()).decode("ascii")
    network = dict(weights=weights, dynamics=fit_dynamics().tolist(), sha256=digest)
    js = read(ROOT / "policy.js").replace("__BROWSER_WEIGHTS__", encode(network))
    brain = Brain(world)
    samples = {}
    for seed in TEST_SEEDS:
        samples[seed] = {}
        for scenario in SCENARIOS:
            runs = {k: run_episode(seed, scenario=scenario, policy=k) for k in ("model", "open", "pd")}
            runs["shared"] = brain.simulate(seed=seed, scenario=scenario, policy="shared")
            if len({tuple(v["trajectory"][0]["observation"]) for v in runs.values()}) != 1:
                raise ValueError("Mismatched start conditions")
            trial = {}
            for k, run in runs.items():
                steps = run["trajectory"]
                trial[k] = dict(reason=run["reason"], success=run["success"], steps=run["steps"],
                                points=[steps[0]["observation"]] + [r["next_observation"] for r in steps],
                                actions=[r["action"] for r in steps], errors=[r["residual"] for r in steps])
            samples[seed][scenario] = trial
    return read(ROOT / "experiment.html").replace("__SIM_DATA__", encode(samples)).replace("__POLICY_SCRIPT__", js)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare rendered pages without overwriting files")
    parser.add_argument("--market-only", action="store_true", help="Skip PyTorch and rebuild the market report only")
    args = parser.parse_args()
    pages = {"Blitz-首发方向研究.html": market()}
    if not args.market_only:
        pages["Blitz-交互实验室.html"] = experiment()
    for name, page in pages.items():
        target = SHOW / name
        if args.check:
            if read(target) != page:
                raise SystemExit(f"Page is out of date: {name}")
        else:
            target.write_text(page, encoding="utf-8", newline="\n")
        print(name, len(page.encode("utf-8")), "bytes")
