import itertools
import json

from PIL import Image
import pytest
import torch
import yaml

from blitzmodel import BlitzConfig, BlitzModel, BlitzFoundation
from blitzmodel.data import load_data, encode, decode, EOS, BOS
from blitzmodel.infer import generate, rank_actions
from blitzmodel.objectives import run_batch
from blitzmodel.train import batches, main, load_checkpoint, restore, evaluate


@pytest.fixture(autouse=True, scope="module")
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make(**kw):
    torch.manual_seed(75)
    cfg = dict(d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, n_experts=2, top_k=1,
               ffn_dim=64, max_seq_len=32, recurrent_state_size=16, num_actions=2,
               event_dim=2, image_size=16, patch_size=4)
    return BlitzFoundation(BlitzModel(BlitzConfig(**(cfg | kw))))


def corpus(path, **kwargs):
    return load_data(path, seq_len=8, event_dim=2, image_size=16, num_actions=2,
                     seed=3, val_fraction=0.2, **kwargs)


def test_bytes_boundaries_and_no_wrap(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    for text in ("A", "12345678", "一二三四五六", "0" * 16, "123456789"):
        a.write_text(text + "\n", encoding="utf8")
        b.write_text("other", encoding="utf8")
        train, _, _ = corpus(a, val_path=b)
        assert decode(encode(text)) == text
        labels, inputs = [], []
        for row in train:
            mask = row["labels"] != -100
            labels.extend(row["labels"][mask].tolist())
            inputs.extend(row["input_ids"][mask].tolist())
            assert not row["input_ids"][~mask].any()
        assert labels == encode(text) + [EOS]
        assert inputs == [BOS] + encode(text)


def test_split_and_rejections(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    rows = [dict(text=str(i), episode_id=str(i // 2)) for i in range(12)]
    a.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    train, val, digest = corpus(a)
    assert not {r.group for r in train.rows} & {r.group for r in val.rows}
    assert corpus(a)[2] == digest
    for row in [rows[0], dict(text="unseen", episode_id="0"), dict(text="1", episode_id="x")]:
        b.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="overlap"):
            corpus(a, val_path=b)
    for bad in [dict(event=[1]), dict(image="../outside.png"), dict(action=-1),
                dict(outcome=0), dict(future_event=[1, float("nan")]), dict(typo=1)]:
        a.write_text(json.dumps(dict(text="a", **bad)))
        with pytest.raises(ValueError, match="a.jsonl:1"):
            corpus(a)


def test_incremental_cache_and_future_isolation():
    m = make().eval()
    x = torch.randint(3, 259, (2, 12))
    e = torch.randn(2, 12, 2)
    full = m(x, events=e)
    left = m(x[:, :5], events=e[:, :5])
    right = m(x[:, 5:], events=e[:, 5:], recurrent_state=left.language.recurrent_state)
    torch.testing.assert_close(torch.cat((left.language.logits, right.language.logits), 1),
                               full.language.logits, atol=2e-6, rtol=2e-5)
    x[:, 5:] = 8
    e[:, 5:] = 22
    torch.testing.assert_close(m(x, events=e).language.logits[:, :5], left.language.logits)
    with pytest.raises(ValueError, match="static"):
        m(x, events=e[:, :4])
    with pytest.raises(ValueError, match="max_seq_len"):
        m(x.repeat(1, 3))


def test_teacher_isolation_actions_and_gradients():
    m = make().train()
    x = torch.randint(3, 259, (2, 8))
    frames = torch.randn(2, 3, 16, 16)
    e = torch.randn(2, 2)
    a = torch.tensor([1, 0])
    first = m(x, images=frames, events=e, actions=a, future_images=-frames)
    second = m(x, images=frames, events=e, actions=a, future_images=frames)
    third = m(x, images=frames, events=e, actions=1 - a, future_images=-frames)
    torch.testing.assert_close(first.predicted_future, second.predicted_future)
    torch.testing.assert_close(first.action_logits, third.action_logits)
    torch.testing.assert_close(first.language.logits, third.language.logits)
    assert not torch.allclose(first.target_future, second.target_future)
    assert not torch.allclose(first.predicted_future, third.predicted_future)
    assert not torch.allclose(first.outcome_logits, third.outcome_logits)
    assert not torch.allclose(first.language.logits, m(x, events=e).language.logits)
    assert not torch.allclose(first.language.logits, m(x, images=frames).language.logits)
    first.jepa_loss.backward()
    assert m.backbone.embedding.weight.grad.abs().sum() > 0
    assert m.observation_encoder.image.patch.weight.grad.abs().sum() > 0
    assert m.action.weight.grad.abs().sum() > 0
    assert not any(p.grad is not None for p in m.target_observation_encoder.parameters())
    assert not any(p.requires_grad for p in m.jepa.target_projector.parameters())
    before = m.target_text.weight.clone()
    with torch.no_grad():
        m.backbone.embedding.weight.add_(1)
    m.update_target()
    torch.testing.assert_close(m.target_text.weight, before + (1 - m.jepa.ema_decay))


def test_padding_and_router_gradients():
    m = make(checkpoint_blocks=True)
    x = torch.tensor([[1, 2, 3, 0, 0]])
    p = m(x, valid_mask=x.ne(0))
    plain = m(x[:, :3])
    torch.testing.assert_close(plain.action_logits, p.action_logits)
    torch.testing.assert_close(plain.language.router_load, p.language.router_load)
    torch.testing.assert_close(p.language.router_load.sum(1), torch.ones(2))
    p.language.logits.square().mean().backward()
    assert m.backbone.blocks[0].moe.router.weight.grad.abs().sum() > 0


def test_images_and_masked_losses(tmp_path):
    a = tmp_path / "a.jsonl"
    for i in range(4):
        Image.new("RGB", (16, 16), (i * 60, 15, 0)).save(tmp_path / f"{i}.png")
    a.write_text("\n".join(json.dumps(dict(text=f"x{i}", image=f"{i}.png",
                                            action=i % 2, outcome=1., future_event=[i, 0]))
                           for i in range(4)))
    train, _, _ = corpus(a)
    batch = next(iter(torch.utils.data.DataLoader(train, batch_size=3)))
    m = make()
    losses, n, *_ = run_batch(m, batch)
    assert n.tolist() == [9, 3, 3, 3, 9]
    assert torch.isfinite(losses).all()
    losses.sum().backward()
    assert m.policy.weight.grad.abs().sum() > 0
    assert m.outcome[-1].weight.grad.abs().sum() > 0
    batch["future_event_mask"].fill_(False)
    batch["actions"].fill_(-100)
    batch["outcomes"].fill_(-100)
    losses = run_batch(m, batch)[0]
    assert losses[1:4].tolist() == [0., 0., 0.]


def test_distributed_sampler_resume():
    for size in (1, 3, 8, 19):
        for rank in (0, 1):
            full = list(itertools.islice(batches(size, 4, 12, 0, rank, 2), 11))
            resumed = list(itertools.islice(batches(size, 4, 12, 24, rank, 2), 8))
            assert full[3:] == resumed
            assert all(len(b) == 4 for b in full)


def test_training_exact_resume_and_inference(tmp_path):
    cfg = tmp_path / "local.yaml"
    cfg.write_text(yaml.safe_dump(dict(model=vars(make(dropout=0.1).backbone.config),
                                       training=dict(batch_size=2, seq_len=8, accumulate=2, seed=3,
                                                     device="cpu", val_fraction=0.2))))
    path = tmp_path / "train.txt"
    path.write_text("sample a\nsample b\nhi\nmore samples\nhello\n")
    common = ["--data", str(path), "--config", str(cfg)]
    full, split = str(tmp_path / "full.pt"), str(tmp_path / "split.pt")
    main(common + ["--steps", "4", "--save", full])
    main(common + ["--steps", "2", "--save", split])
    main(common + ["--steps", "4", "--save", split, "--resume", split])
    a, b = load_checkpoint(full), load_checkpoint(split)
    assert b["steps"] == 4 and b["position"] == 16
    for k, v in a["model"].items():
        torch.testing.assert_close(v, b["model"][k], atol=0, rtol=0)
    model = restore(b, torch.device("cpu"))
    assert evaluate(model, corpus(path)[1], 2, torch.device("cpu")) == b["validation"]
    assert b["validation"]["jepa"] is None
    assert isinstance(generate(model, "hi", 3), str)
    assert len(rank_actions(model, "hi", [1, 0])) == 2
    path.write_text("changed\nmore\nrecords")
    with pytest.raises(ValueError, match="mismatch"):
        main(common + ["--steps", "5", "--save", split, "--resume", split])
