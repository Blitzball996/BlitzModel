import copy

import pytest
import torch

from blitzmodel.action_train import candidates, load_world, sample
from blitzmodel.adaptation import adjust
from blitzmodel.planner import VisualPlanner, decision, recorded_goal, replan
from blitzmodel.train import atomic_save
from blitzmodel.visuomotor import ActionWorld
from blitzmodel.counterfactual import evaluate as evaluate_counterfactual


@pytest.fixture
def world():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(4)
    net = ActionWorld(width=16, history=3, controls=2, horizon=4).eval()
    data = dict(actions=torch.randn(50, 16, 2), rgb=torch.randint(256, (50, 16, 3, 72, 96),
                dtype=torch.uint8), fps=10, revision="local")
    net.fit_normalization(data["actions"][:40])
    meta = dict(fps=10, revision="local", ranking_weight=.4, margin=.2)
    yield net, data, meta
    torch.set_num_threads(previous)


def test_no_hidden_future_inputs(world):
    net, data, meta = world
    images, past, goal = recorded_goal(data, net, 45, 5)
    assert torch.equal(past[0], data["actions"][45, 2:5])
    planner = VisualPlanner(net, meta, data)
    result = planner.rank(images, past, goal)
    data["actions"][45, 5:] = 125
    data["rgb"][45, 6:9] = 0
    new = VisualPlanner(net, meta, data)
    second = new.rank(*recorded_goal(data, net, 45, 5))
    for key in ("candidates", "selected", "scores"):
        torch.testing.assert_close(result[key], second[key])
    with pytest.raises(ValueError):
        recorded_goal(data, net, 45, 12)
    with pytest.raises(ValueError):
        recorded_goal(data, net, -1, 4)
    new.limit = -1
    refused = decision(new.rank(images, past, goal), new.limit)
    assert refused["decision"] == "abstain" and refused["proposed_controls"] is None


def test_training_alignment_and_gradients(world):
    net, data, _ = world
    ep = torch.arange(5)
    x, past, truth, targets = sample(data, ep, torch.full((5,), 5), net.history, net.horizon)
    torch.testing.assert_close(x[0, -1], data["rgb"][0, 5] / 255)
    torch.testing.assert_close(targets[0, 0], data["rgb"][0, 6] / 255)
    torch.testing.assert_close(truth[0], data["actions"][0, 5:9])
    options, labels = candidates(past, truth)
    torch.testing.assert_close(options[ep, labels], truth)
    state = net.observe(x, past)
    first = net.score(state, targets[:, -1], options)
    second = net.score(state, targets[:, -1], options.flip(1))
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b.flip(-1))
    net.train()
    net(x, past, truth, targets).backward()
    for part in (net.policy, net.transition, net.visual, net.inverse):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters())
    assert all(p.grad is None for p in net.teacher.parameters())


def test_reversible_updates(world, tmp_path):
    net, data, meta = world
    initial = copy.deepcopy(net.state_dict())
    path = tmp_path / "original.pt"
    atomic_save(dict(format="action-world-v1", state=initial, config=dict(width=16, history=3,
                     controls=2, horizon=4), **meta), path)
    x, past, truth, _ = sample(data, torch.arange(4), torch.full((4,), 4), 3, 4)
    state = net.observe(x, past)
    target = (truth - state.previous[:, None]) / net.scale
    before = (net.propose(state) - target).square().sum()
    adjust(net, (x, past, truth))
    assert (net.propose(state) - target).square().sum() < before
    for key, value in net.state_dict().items():
        if not torch.equal(value, initial[key]):
            assert key in {"policy.2.weight", "policy.2.bias"}
    restored, _ = load_world(path, "cpu")
    for key, value in restored.state_dict().items():
        assert torch.equal(value, initial[key])


def test_offline_replanning(world):
    net, data, meta = world
    planner = VisualPlanner(net, meta, data)
    planner.calibrate(data)
    report = replan(planner, data)
    assert report["windows"] == 15 and report["updates"] == 60
    assert report["hold_previous"] > 0
    assert 0 <= report["accepted"] <= 60


def test_counterfactual_keeps_swapped_error_unscored(world):
    net, data, _ = world
    result = evaluate_counterfactual(net, data, first=45, count=5, stride=4)
    assert result["windows"] > 0
    assert len(result["truth_error_by_step"]) == net.horizon
    assert result["swapped_counterfactual_error"] is None
    assert result["action_swap_sensitivity"] >= 0
