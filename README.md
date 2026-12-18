# BlitzModel

Blitz is a research project for a cognitive foundation model that can maintain state, use tools, supervise other language models, verify evidence, learn from outcomes, and adapt its compute to task difficulty.

The repository starts with a runnable hybrid research baseline

- alternating causal attention and gated recurrent memory
- sparse top-k feed-forward experts
- explicit recurrent state for streaming inference
- Python and PyTorch for training
- a small C++ runtime interface for low-latency orchestration

This is an initial research scaffold. It is not a claim of frontier performance or consciousness. Every capability must be measured against reproducible baselines.

## Layout

```text
configs/                 experiment configurations
src/blitzmodel/        PyTorch research model and training loop
tests/                   model and configuration tests
runtime/                 C++17 runtime shell for model orchestration
```

## Requirements

Training needs Python 3.11 or newer, PyTorch 2.4 or newer, and a CUDA-capable GPU for useful experiments. A single GPU is enough for smoke tests. Serious pretraining needs a multi-GPU machine or cluster, high-throughput storage, a versioned dataset, experiment tracking, checkpoint storage, and a held-out evaluation suite.

The first useful experiment is intentionally small

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m blitzmodel.train --config configs/blitz_tiny.yaml --steps 100
python -m blitzmodel.train --config configs/blitz_tiny.yaml --steps 100 --save checkpoints/tiny.pt
```

The C++ runtime shell can be built independently

```powershell
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build --config Release
```

## Performance strategy

Python remains the training control plane because PyTorch, distributed training and data tooling are strongest there. The hot runtime path should use C++ with CUDA or an exported ONNX/TensorRT engine. The model itself must be benchmarked before claiming a faster implementation. A C++ wrapper around a slow model is not automatically faster.

The roadmap is to add fused kernels, quantized inference, paged state, batch scheduling, CUDA Graphs, and model-specific export after the baseline has correctness tests and speed measurements.

The current trainer uses CUDA mixed precision, TF32 where available, gradient clipping, checkpoint saving, token throughput reporting, and peak GPU memory reporting. Its default data is random synthetic data for a smoke test only. It is not a language pretraining corpus and its loss must not be used as a capability claim.

## Roadmap

1. Validate the hybrid baseline on synthetic next-token and streaming-memory tasks.
2. Add event, tool, evidence and outcome tokens.
3. Add a model registry, goal graph, verifier and rollback protocol in the C++ runtime.
4. Add multimodal adapters and a latent state prediction objective.
5. Add sparse experts, test-time memory and verifiable reinforcement learning.
6. Scale only after controlled ablations show a real gain.

## Research rule

Blitz will report capability by task, compute budget, data version, model version, latency, memory and energy. A single benchmark score will never be treated as proof that the system understands the world or exceeds every other model.
