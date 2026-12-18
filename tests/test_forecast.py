import sqlite3

import pytest
import torch
from blitzmodel.experience import ExperienceStore
from blitzmodel.rollout import PredictiveEnsemble, plan
from blitzmodel.grounding import Observation, Timeline, Grounder
from blitzmodel.frames import FrameModel, rasterize
from blitzmodel.forecast import cups, pen
import json


def test_no_second_impact_and_unseen_combinations():
    train, test = cups()
    assert not set(map(tuple, train[0][:, 0].tolist())) & set(map(tuple, test[0][:, 0].tolist()))
    for states, _, y in (train, test):
        landed = states[:, 2, 4] == 0
        assert landed.any()
        torch.testing.assert_close(states[landed, 2], states[landed, 3])
        torch.testing.assert_close(y[landed, 1], y[landed, 2])


def test_pen_tie(tmp_path):
    path = tmp_path / "pen.jsonl"
    path.write_text(json.dumps(dict(event=[0]*8, action=1, outcome=0,
                                    future_event=[0.1, 0, 0.2, 0, -0.3, 0, 0, 0])))
    assert pen(path)[2][0, -1] == 0


def test_memory_revision_survives_restart(tmp_path):
    p = tmp_path / "db.sqlite"
    m = ExperienceStore(p)
    args = ("cup", "A", [0., 1.], [1, 0])
    old = m.record(*args, 1., "receipt1")
    m = ExperienceStore(p)
    assert m.adapt(*args, .5)[0] > .5
    key = m.record(*args, 0., "corrected", replaces=old)
    posterior, used = m.adapt(*args, .5)
    assert posterior < .5 and used == [key]
    assert m.adapt("other", *args[1:], .5) == (.5, [])
    with pytest.raises(ValueError):
        m.record("other", *args[1:], 1., "bad", replaces=key)
    with pytest.raises(sqlite3.IntegrityError):
        m.record(*args, 1., "repeated", replaces=old)
    m.remember("cup", "A", "color", "blue", "note")
    m.remember("cup", "A", "color", "green", "camera")
    assert m.facts("cup", "A")[0]["revision"] == 2


@pytest.mark.parametrize("mode", ["ema", "variance", "supervised"])
def test_rollout_causality(mode):
    m = PredictiveEnsemble(3, 2, 8, 2, mode)
    s, a = torch.randn(3, 4, 3), torch.zeros(3, 3, dtype=torch.long)
    before = m(s[:, 0], a)[2]
    a[:, -1] = 1
    after = m(s[:, 0], a)[2]
    torch.testing.assert_close(before[:, :, :2], after[:, :, :2])
    assert not torch.allclose(before, after)
    m.objective(s, a, torch.ones(3, 3), torch.ones(2, 3)).backward()
    assert m.encoder[0].weight.grad.abs().sum() > 0
    assert m.teacher[0].weight.grad is None
    assert plan(m, s[0, 0], [0, 10]).actions == (0, 0, 0)
    assert plan(m, s[0, 0], [0, 1], beam=1).evaluated == 6


def test_time_and_identity():
    timeline = Timeline()
    for key, t in (("a", 1.), ("a", 2.), ("b", 1.5)):
        timeline.add(Observation(key, "event", t, torch.tensor([t])))
    assert timeline.read("a", 1.5)["event"].item() == 1.
    with pytest.raises(LookupError):
        timeline.read("a", 4.)


def test_alignment_and_decoder():
    m = Grounder()
    loss = m.alignment_loss(torch.tensor([1, 2]), text=torch.ones(2, 4, dtype=torch.long),
                            audio=torch.randn(2, 1600), image=torch.randn(2, 3, 32, 32))
    assert torch.isfinite(loss)
    loss.backward()
    assert m.audio[0].weight.grad is not None
    e = torch.randn(2, 8)
    frames = rasterize(e)
    full = rasterize(torch.cat([e, torch.randn_like(e)], -1))
    torch.testing.assert_close(frames, full[:, :4])
    assert FrameModel()(e, torch.tensor([0, 1]), frames).shape == (2, 4, 32, 32)
