import torch

from blitzmodel.episodic import EpisodicLatentMemory


def test_memory_retrieves_and_rejects_duplicates():
    memory = EpisodicLatentMemory(2, 2, capacity=2, novelty=.95)
    keys = torch.tensor([[1., 0.], [0., 1.]])
    values = torch.tensor([[10., 0.], [0., 20.]])
    assert memory.write(keys, values) == 2
    assert memory.write(keys[:1], values[:1]) == 0
    read = memory.read(torch.tensor([[.99, .01]]), k=2)
    assert read.indices.shape == (1, 2)
    assert float(read.value[0, 0]) > float(read.value[0, 1])


def test_memory_is_bounded_and_serializable(tmp_path):
    memory = EpisodicLatentMemory(3, 1, capacity=2, novelty=1.)
    memory.write(torch.eye(3), torch.arange(3.).view(3, 1))
    assert memory.size == 2
    path = tmp_path / "memory.pt"
    torch.save(memory.state_dict(), path)
    restored = EpisodicLatentMemory(3, 1, capacity=2, novelty=1.)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.size == 2
    torch.testing.assert_close(restored.read(torch.tensor([[1., 0., 0.]])).value,
                               memory.read(torch.tensor([[1., 0., 0.]])).value)


def test_empty_memory_and_validation():
    memory = EpisodicLatentMemory(2)
    result = memory.read(torch.zeros(3, 2))
    assert result.value.shape == (3, 2)
    assert result.indices.shape == (3, 0)
    try:
        memory.write(torch.ones(1, 3), torch.ones(1, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("dimension mismatch must be rejected")
