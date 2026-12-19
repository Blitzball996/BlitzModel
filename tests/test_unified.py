"""Validate training boundaries, causal inputs, closed-loop integration and model chaining."""
import json
from pathlib import Path

import pytest
import torch

from blitzmodel.brain import Brain, resolve
from blitzmodel.episodes import pack, records
from blitzmodel.providers import Registry, _openai_result
from blitzmodel.unified import SharedWorld
from blitzmodel.world_train import train, paired_commands


@pytest.fixture(autouse=True)
def small_batches():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield
    torch.set_num_threads(previous)


def samples(name, reverse=False):
    return [dict(domain=name, episode=f"trial-{i}", split="train" if (i < 3) != reverse else "test",
                 observation=[float(i), float(i*i)], action=[i/4], next_observation=[i+1., i*i+.5])
            for i in range(5)]


def test_user_data_and_contamination(tmp_path):
    path = tmp_path / "custom.jsonl"
    values = samples("custom")
    path.write_text("\n".join(map(json.dumps, values)), encoding="utf8")
    data = pack(records(path))
    assert data["custom"]["test"][0].shape == (2,2)
    with pytest.raises(ValueError, match="both"):
        pack(values + [dict(values[0], split="test")])
    for bad in ({"action": []}, {"observation": [float("nan"), 2.]}, {"domain": "forward"},
                {"episode": ""}, {"observation": [False, 1.]}, {"split": "other"}):
        with pytest.raises(ValueError):
            pack(values + [dict(values[0], **bad)])


def test_policy_cannot_see_the_command_and_state_can():
    world = SharedWorld({"dock": (6,2)}).eval()
    x, u = torch.randn(4,6), torch.randn(4,2)
    a, y, _ = world("dock", x, u)
    b, z, _ = world("dock", x, -u)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(world("dock", x)[0], a)
    assert not torch.allclose(y,z)
    rollout = world.rollout("dock", x, torch.stack((u,-u), 1))
    torch.testing.assert_close(rollout[:, 0], y)
    world.loss("dock", x, u, x+.2).backward()
    for layer in (world.core.blocks[0], world.domains["dock"].transition, world.domains["dock"].policy):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())


def test_expand_preserves_backbone_old_heads_and_split_history(tmp_path):
    args = dict(steps=3, batch=4, seed=1)
    old, _ = train(pack(samples("alpha")), output=tmp_path/"a", **args)
    ckpt = tmp_path/"a"/"world.pt"
    new, report = train(pack(samples("beta")), init=ckpt, output=tmp_path/"b", **args)
    assert report["frozen_tensors_verified"] and report["frozen_domains"] == ["alpha"]
    assert all(torch.equal(p, new.state_dict()[k]) for k,p in old.state_dict().items())
    assert set(new.domains) == {"alpha", "beta"}
    with pytest.raises(ValueError, match="explicitly"):
        train(pack(samples("alpha")), init=ckpt, output=tmp_path/"c", **args)
    with pytest.raises(ValueError, match="split changed"):
        train(pack(samples("alpha", True)), init=ckpt, update_existing=True, output=tmp_path/"c", **args)
    with pytest.raises(ValueError, match="every domain"):
        train(pack(samples("beta")), init=ckpt, joint=True, output=tmp_path/"c", **args)
    with pytest.raises(FileExistsError):
        train(pack(samples("alpha")), output=tmp_path/"a", **args)


def test_domain_name_cannot_shadow_module_state():
    from blitzmodel.unified import check_name
    for reserved in ("training", "forward", "get_submodule"):
        with pytest.raises(ValueError):
            check_name(reserved)
    assert check_name("new_task_2") == "new_task_2"


def test_swaps_stay_at_corresponding_episode_step():
    data = torch.arange(6).view(-1,1)
    swapped, different = paired_commands(["a","a","a","b","b","c"], data)
    assert swapped[:,0].tolist() == [3,4,2,5,1,0]
    assert different.tolist() == [True, True, False, True, True, True]


def test_multi_model_composition_never_runs_generated_commands():
    registry = Registry()
    registry.register("captioner", ["caption"], lambda t,p: {"result": {"$ref": "no.file"}})
    registry.register("writer", ["text"], lambda t,p: {"text": p["prompt"]})
    brain = Brain(SharedWorld({"custom": (2,1)}), registry)
    result = brain.run([
        {"id":"a","task":"caption"},
        {"id":"b","task":"text","input":{"prompt":{"$join":["evidence",{"$ref":"a.result"}]}}},
        {"id":"c","task":"unknown","optional":True},
    ])
    assert "no.file" in result["b"]["text"] and result["c"]["unavailable"] == "ValueError"
    with pytest.raises(ValueError):
        brain.run([{"id":"x","task":"simulate","input":{"seed":{"$ref":"x.seed"}}}])
    with pytest.raises(ValueError):
        resolve({"$join": ["x"*32000, "y"*1000]}, {})
    with pytest.raises(ValueError):
        _openai_result("text", {"choices":[{"finish_reason":"length", "message":{"content":"partial"}}]})


def test_search_is_bounded_and_nonexecuting():
    brain = Brain(SharedWorld({"dock": (6, 2)}))
    args = dict(domain="dock", observation=[0]*6, goal=[1]*6, importance=[1,1,0,0,0,0],
                low=[-1,-1], high=[1,1], horizon=3, budget=8)
    plan = brain.plan(**args)
    assert not plan["executed"] and plan["score"] <= plan["policy_score"]
    assert len(plan["imagined_states"]) == 3
    assert plan == brain.plan(**args)
    for bad in (dict(budget=129), dict(horizon=0), dict(importance=[0]*6), dict(low=[1,2])):
        with pytest.raises(ValueError):
            brain.plan(**{**args, **bad})
    assert brain.simulate(max_steps=2, policy="search")["simulation_only"]
    result = brain.imagine("dock", [0]*6, [[[0,0]],[[1,1]]], [0,0,None,None,None,None])
    assert result["best"] in (0,1) and not result["executed"]
    with pytest.raises(ValueError):
        brain.imagine("dock", [0]*6, [[[2,2]]])


def test_visual_prediction_and_audit_only_use_their_inputs(tmp_path):
    from PIL import Image
    from blitzmodel.episodes import video_grid
    import numpy as np
    paths = [tmp_path/"now.png", tmp_path/"later.png"]
    frame = torch.randint(0, 256, (1, 3, 72, 96), dtype=torch.uint8)
    Image.fromarray(frame[0].permute(1, 2, 0).numpy()).save(paths[0])
    Image.fromarray(np.zeros((72, 96, 3), dtype="uint8")).save(paths[1])
    brain = Brain(SharedWorld({"robot": (72,14)}), frames=paths)
    job = json.loads((Path(__file__).parents[1]/"configs"/"scene-forecast.json").read_text())
    original = brain.run(job)
    grid = original["seen"]["frames"][0]["rgb_grid"]
    torch.testing.assert_close(torch.tensor(grid), video_grid(frame)[0])
    Image.new("RGB", (96,72), "white").save(paths[1])
    other = brain.run(job)
    assert original["forecast"] == other["forecast"]
    assert original["compare"] != other["compare"]
