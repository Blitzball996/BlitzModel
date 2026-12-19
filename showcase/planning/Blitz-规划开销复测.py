"""复测直接使用记忆候选与完整八候选排序的代价。只读，不写入权重或反馈。

在 BlitzModel 项目目录，用该项目的虚拟环境执行此文件。
默认 CPU 两线程，每个模型交替计时，预热十轮，测九十轮。
这是离线诊断。直接混合路径省去了排序与拒答，不能当成机器人控制器。
"""

from pathlib import Path
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path.cwd() / "src"))
from blitzmodel.action_train import evaluation_batch, load_world
from blitzmodel.planner import VisualPlanner
from blitzmodel.recall import RecallPlanner, key_for
from blitzmodel.video import dataset


@torch.inference_mode()
def measure(path, data):
    model, meta = load_world(path, "cpu")
    if meta.get("feedback"):
        raise ValueError("使用未接受测试反馈的原始权重。")
    planner = RecallPlanner(model, meta, data)
    original = VisualPlanner(model, meta, data)
    planner.calibrate(data)
    original.calibrate(data)
    frames, history, truth, future = evaluation_batch(data, 45, model)
    goal = future[:, -1]

    def direct(x, controls, target):
        state = model.observe(x, controls)
        key = key_for(model, state, model.visual(target[:, None])[:, 0])
        read = planner.memory.read(key, k=4, min_score=planner.min_score)
        policy = (state.previous[:, None] + model.propose(state) * model.scale).clamp(model.low, model.high)
        delta = read.value.reshape(-1, model.horizon, model.controls) * model.scale
        mixed = torch.lerp(policy, state.previous[:, None] + delta, planner.weight)
        return torch.where((read.indices[:, 0] >= 0)[:, None, None], mixed.clamp(model.low, model.high), policy)

    def full(x, controls, target):
        return planner.rank(x, controls, target)["selected"]

    ranked = planner.rank(frames, history, goal)
    base = original.rank(frames, history, goal)
    fast = direct(frames, history, goal)
    expected = torch.where(ranked["memory_proposed"][:, None, None],
                           ranked["candidates"][:, -1], ranked["candidates"][:, 0])
    torch.testing.assert_close(fast, expected)

    def error(actions):
        return float(((actions - truth) / model.scale).abs().mean())

    def fallback(report):
        def replace(default):
            return error(torch.where(report["use"][:, None, None], report["selected"], default))
        return dict(accepted=int(report["use"].sum()),
                    hold_last_observed_control=replace(history[:, -1:]),
                    use_clipped_policy=replace(report["candidates"][:, 0]))

    timings = {"direct": [], "full": []}
    for i in range(100):
        row = slice(i % len(frames), i % len(frames) + 1)
        for method in ((direct, full) if i % 2 else (full, direct)):
            start = time.perf_counter()
            method(frames[row], history[row], goal[row])
            elapsed = (time.perf_counter() - start) * 1000
            if i >= 10:
                timings[method.__name__].append(elapsed)
    median = {key: statistics.median(values) for key, values in timings.items()}
    full_mae = error(ranked["selected"])
    direct_mae = error(fast)
    return dict(checkpoint=path, windows=len(frames), independent_recordings=5,
                blend_weight=planner.weight, median_ms=median,
                time_saved_pct=100 * (1 - median["direct"] / median["full"]),
                all_windows_mae=dict(direct=direct_mae, full=full_mae),
                direct_relative_error_increase_pct=100 * (direct_mae / full_mae - 1),
                hypothetical_rejection_fallback=dict(original=fallback(base), recall=fallback(ranked)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    cache = dataset("data/cups/rgb5.pt", "cpu")
    paths = ["runs/world996/best.pt", "runs/world-997-0.25/best.pt"]
    result = {"device": "cpu", "threads": torch.get_num_threads(), "torch": str(torch.__version__),
              "runs": [measure(path, cache) for path in paths]}
    print(json.dumps(result, indent=2, allow_nan=False))
