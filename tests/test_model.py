import pytest


def test_config_validation():
    torch = pytest.importorskip("torch")
    from blitzmodel.config import BlitzConfig
    config = BlitzConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, n_experts=2, top_k=1, max_seq_len=16, recurrent_state_size=32)
    config.validate()


def test_forward_shape():
    torch = pytest.importorskip("torch")
    from blitzmodel.config import BlitzConfig
    from blitzmodel.model import BlitzModel
    config = BlitzConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, n_experts=2, top_k=1, max_seq_len=16, recurrent_state_size=32)
    model = BlitzModel(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    output = model(tokens)
    assert output.logits.shape == (2, 8, config.vocab_size)
    assert output.router_load.shape == (config.n_layers, config.n_experts)
    assert output.recurrent_state is not None
    assert len(output.recurrent_state) == config.n_layers


def test_initial_random_loss_is_well_scaled():
    torch = pytest.importorskip("torch")
    from blitzmodel.config import BlitzConfig
    from blitzmodel.model import BlitzModel
    config = BlitzConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, n_experts=2, top_k=1, max_seq_len=16, recurrent_state_size=32)
    model = BlitzModel(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    targets = torch.randint(0, config.vocab_size, (2, 8))
    loss = torch.nn.functional.cross_entropy(model(tokens).logits.reshape(-1, config.vocab_size), targets.reshape(-1))
    assert 3.0 < loss.item() < 6.0


def test_foundation_combines_language_and_jepa_objectives():
    torch = pytest.importorskip("torch")
    from blitzmodel import BlitzConfig, BlitzFoundation, BlitzModel
    config = BlitzConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, n_experts=2, top_k=1, max_seq_len=16, recurrent_state_size=32)
    foundation = BlitzFoundation(BlitzModel(config), event_dim=6)
    current = torch.randint(0, config.vocab_size, (2, 8))
    future = torch.randint(0, config.vocab_size, (2, 8))
    events = torch.randn(2, 8, 6)
    output = foundation(current, target_input_ids=future, events=events)
    assert output.jepa_loss is not None
    assert torch.isfinite(output.jepa_loss)
    output.jepa_loss.backward()
    foundation.update_target()
