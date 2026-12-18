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
