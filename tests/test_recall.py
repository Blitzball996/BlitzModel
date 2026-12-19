from copy import deepcopy

import pytest
import torch

from blitzmodel.episodic import EpisodicLatentMemory
from blitzmodel.planner import recorded_goal, VisualPlanner
from blitzmodel.recall import compare, RecallPlanner
from blitzmodel.visuomotor import ActionWorld


@pytest.fixture
def small():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(92)
    model = ActionWorld(width=12, history=3, controls=2, horizon=4).eval()
    data = dict(actions=torch.randn(50, 13, 2), rgb=torch.randint(256, (50, 13, 3, 72, 96),
                dtype=torch.uint8), fps=10, revision="test")
    meta = dict(fps=10, revision="test", ranking_weight=.4, margin=.2)
    model.fit_normalization(data["actions"][:40])
    yield model, meta, data
    torch.set_num_threads(threads)


def test_memory_mixed_precision_forget_and_no_match():
    m = EpisodicLatentMemory(2, 1, capacity=2)
    keys = torch.eye(2, dtype=torch.bfloat16)
    assert m.write(keys, torch.tensor([[1.], [2.]], dtype=torch.bfloat16)) == 2
    zero = m.read(torch.zeros(1, 2, dtype=torch.float16))
    assert (zero.indices == -1).all() and torch.isfinite(zero.scores).all() and not zero.value.any()
    m.forget(0)
    out = m.read(keys, min_score=.9)
    assert out.indices.tolist() == [[-1], [1]]
    assert out.value.tolist() == [[0.], [2.]]
    assert m.write(keys[:1].half(), torch.tensor([[3.]])) == 1
    assert m.read(keys, min_score=.9).value.tolist() == [[3.], [2.]]
    m.clear()
    assert all(not v.any() for v in m.state_dict().values())
    with pytest.raises(ValueError):
        m.write(keys, keys[:, :1], torch.tensor([1., float("nan")]))
    with pytest.raises(ValueError):
        m.read(keys.float().fill_(float("inf")))
    with pytest.raises(ValueError):
        EpisodicLatentMemory(2, 0)


def test_memory_inputs_never_include_test_actions_or_future_frames(small):
    net, meta, data = small
    left = RecallPlanner(net, meta, data, capacity=40)
    left.calibrate(data)
    args = recorded_goal(data, net, 45, 3)
    original = left.rank(*args)
    other = deepcopy(data)
    other["rgb"][45:, 4:7].zero_()
    other["actions"][45:, 3:] = 777
    right = RecallPlanner(net, meta, other, capacity=40)
    right.calibrate(other)
    second = right.rank(*recorded_goal(other, net, 45, 3))
    assert left.validation == right.validation
    assert left.limit == right.limit and left.memory.size <= 40
    assert left.source[left.memory.valid, 0].max() < 40
    torch.testing.assert_close(left.memory.values, right.memory.values)
    for k in ("scores", "candidates", "selected", "origin"):
        torch.testing.assert_close(original[k], second[k])
    with pytest.raises(ValueError):
        compare(net, dict(meta, feedback=["45:3"]), data)


def test_recall_uses_only_one_slot_and_respects_abstention(small):
    net, meta, data = small
    planner = RecallPlanner(net, meta, data)
    base = VisualPlanner(net, meta, data)
    inputs = recorded_goal(data, net, 0, 3)
    plain = base.rank(*inputs)
    torch.testing.assert_close(planner.rank(*inputs)["scores"], plain["scores"])
    planner.weight = .5
    planner.limit = -1.
    result = planner.rank(*inputs)
    summary = planner.describe(result)
    assert not summary["accepted"] and summary["proposed_controls"] is None
    assert summary["recall"]["nearest"] == [0, 3] and summary["recall"]["proposed"]
    assert result["candidates"].shape == plain["candidates"].shape
    torch.testing.assert_close(result["candidates"][:, :-1], plain["candidates"][:, :-1])
    assert not torch.allclose(result["candidates"][:, -1], plain["candidates"][:, -1])
    planner.memory.clear()
    torch.testing.assert_close(planner.rank(*inputs)["scores"], plain["scores"])


def test_memory_miss_keeps_unmodified_proposals(small):
    net, meta, data = small
    planner = RecallPlanner(net, meta, data, min_score=.99999)
    planner.weight = 1.
    inputs = recorded_goal(data, net, 49, 4)
    result = planner.rank(*inputs)
    assert not result["memory_hit"].any()
    plain = VisualPlanner(net, meta, data).rank(*inputs)
    torch.testing.assert_close(result["candidates"], plain["candidates"])
