"""Inspect the actual diagnostic inputs, including cyclic group boundaries."""
from unittest.mock import patch

import pytest
import torch

from blitzmodel.action_train import assess, evaluation_batch
from blitzmodel.counterfactual import evaluate
from blitzmodel.visuomotor import ActionWorld


@pytest.fixture
def recordings():
    # Each scalar identifies both the recording and its time, with no ties.
    marks = torch.arange(7)[:, None] * 20 + torch.arange(15)[None, :]
    data = dict(rgb=marks.byte()[:, :, None, None, None].expand(-1, -1, 3, 8, 8),
                actions=marks.float().unsqueeze(-1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = ActionWorld(width=8, controls=1, history=2, horizon=3).eval()
    model.fit_normalization(data["actions"])
    return model, data


def test_wrong_goal_keeps_time_across_all_groups(recordings):
    model, data = recordings
    batch = evaluation_batch(data, 1, model)
    with patch.object(model, "score", wraps=model.score) as score:
        assess(model, batch, weight=.4)
    original, swapped = score.call_args_list
    assert original.args[0] is swapped.args[0]
    assert original.args[2] is swapped.args[2]
    expected = torch.stack([data["rgb"][episode, t + 3]
                            for t in (2, 6, 10) for episode in (5, 1, 2, 3, 4)])
    torch.testing.assert_close(swapped.args[1], expected.float() / 255)


def test_swapped_actions_come_from_same_start_in_next_recording(recordings):
    model, data = recordings
    with patch.object(model, "predict", wraps=model.predict) as predict:
        report = evaluate(model, data, first=2, count=3, stride=3)
    original, swapped = predict.call_args_list
    assert original.args[0] is swapped.args[0]
    expected = torch.stack([data["actions"][episode, t:t+3]
                            for episode in (3, 4, 2) for t in (2, 5, 8, 11)])
    torch.testing.assert_close(swapped.args[1], expected)
    assert report["windows"] == len(expected)
    assert report["swapped_counterfactual_error"] is None


@pytest.mark.parametrize("first,count,stride", [(-1, 3, 3), (1, 1, 3), (5, 3, 3), (2, 3, 0)])
def test_invalid_swap_groups_are_rejected(recordings, first, count, stride):
    model, data = recordings
    with pytest.raises(ValueError, match="episodes"):
        evaluate(model, data, first=first, count=count, stride=stride)
