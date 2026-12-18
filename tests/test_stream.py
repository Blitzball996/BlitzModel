import pytest
import torch

from blitzmodel.stream import StreamModel, prediction_loss, window
from blitzmodel.replay import commands


def test_streaming_command_validation():
    stream = commands(["[1, 2]", "[1, NaN]"], 2, torch.device("cpu"))
    assert next(stream).tolist() == [[1., 2.]]
    with pytest.raises(ValueError):
        next(stream)
    with pytest.raises(ValueError):
        next(commands(["[1]"], 2, torch.device("cpu")))


def test_stream_matches_batch_and_reacts_only_after_command():
    torch.manual_seed(213)
    model = StreamModel(controls=3, width=8)
    initial = torch.rand(2, 3, 16, 20)
    previous = torch.randn(2, 3)
    actions = torch.randn(2, 4, 3)
    expected = model(initial, previous, actions)
    state = model.start(initial, previous)
    for i in range(4):
        state = model.advance(state, actions[:, i])
        torch.testing.assert_close(state.frame, expected[:, i])
        assert state.memory.shape == (2, 8, 4, 5)
    actions2 = actions.clone()
    actions2[:, 2:] *= -1
    changed = model(initial, previous, actions2)
    torch.testing.assert_close(expected[:, :2], changed[:, :2])
    assert (changed[:, 2:] - expected[:, 2:]).abs().mean() > 0
    prediction_loss(expected, torch.rand_like(expected), initial).backward()
    assert model.command[0].weight.grad.abs().sum() > 0
    assert state.detach().memory.grad_fn is None
    with pytest.raises(ValueError):
        model.start(initial[:, :, :-1], previous)


def test_window_alignment():
    a = torch.arange(20).reshape(2, 10, 1).float()
    rgb = a[..., None, None].expand(-1, -1, 3, 4, 4).byte()
    x, last, control, target = window({"rgb": rgb, "actions": a}, torch.tensor([1, 0]),
                                      torch.tensor([1, 6]), 3)
    assert last[:, 0].tolist() == [10., 5.]
    assert control[:, :, 0].tolist() == [[11., 12., 13.], [6., 7., 8.]]
    torch.testing.assert_close(target[:, :, 0, 0, 0] * 255, control[:, :, 0] + 1)
    torch.testing.assert_close(x[:, 0, 0, 0] * 255, control[:, 0, 0])
