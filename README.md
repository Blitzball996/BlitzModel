# BlitzModel

**[Start here · 中文交付总览](showcase/README.md)** · [File index](showcase/FILES.zh-CN.md) · [Download the project](https://github.com/Blitzball996/BlitzModel/archive/refs/heads/master.zip)

Extract the archive and open `showcase/Blitz-交互实验室.html` in a browser. Choose **亲自推一把** to change the direction and strength of a push, then compare four controllers offline. The simulation runs locally and has no hardware connection.

[Shared world model and task branches](FOUNDATION.zh-CN.md) · [Closed-loop simulator](EMBODIED.zh-CN.md) · [Scene observation](SCENE.zh-CN.md) · [Model adapters](PROVIDERS.zh-CN.md) (Chinese guides)

[Local Chinese dialogue and episodic planning](DIALOGUE.zh-CN.md) · [Paired simulator interventions](INTERVENTIONS.zh-CN.md)

With trained assets available, run `python -m blitzmodel.dialogue --session runs/local-chat/last-request.json --memory runs/local-chat/feedback.sqlite`. Planning and reversible feedback run on CPU. Free-form writing uses an optional separate local language model.

[Visual planning and feedback](PLANNING.zh-CN.md) covers shared visual representations, action retrieval, held-out replay and reversible policy updates.

[2026 public reference models](FRONTIER.zh-CN.md) · [Real robot RGB training and replay](VIDEO.zh-CN.md)

[多步预测、五模态实验与并发实测](LAB.zh-CN.md) · [论文与实现边界](RESEARCH.zh-CN.md)

The new local experiments cover simulated interventions, memory corrections, multimodal digit recognition, pen frame prediction and cancellable Windows speech. The trained checkpoints are task-specific. See the linked report for controls and limits.

[中文首页](README.zh-CN.md) · [训练教程](TRAINING.md) · [代码原理](CODE_GUIDE.zh-CN.md) · [实验记录](EXPERIMENTS.md)

BlitzModel is a trainable research system for predicting observations and action outcomes alongside language. It accepts local UTF-8 documents, images, numeric events and aligned transitions. Only current observations enter its causal policy. A moving-average teacher encodes future observations during training.

The sequence model alternates rotary grouped-query attention with gated diagonal recurrence. Its feed-forward layers route tokens to top-k SwiGLU experts. The trainer supports gradient accumulation, mixed precision, torchrun DDP, validation, checkpoint recovery and weight transfer. Cached decoding and one-step candidate ranking run from local checkpoints. The [C++17 runtime](runtime/README.md) provides separate host callbacks for routing and checking receipts.

## Reproduce the pen-motion experiment

Use Python 3.11+ with a matching PyTorch 2.6+ build. From an activated environment run

```powershell
python -m pip install -e ".[test,pendigits]"
python -m pytest -q
python -m blitzmodel.pendigits
python -m blitzmodel.train --config configs/blitz_local.yaml --data data/pen/train.jsonl --val-data data/pen/valid.jsonl --steps 400 --save checkpoints/pen.pt
python -m blitzmodel.evaluate --checkpoint checkpoints/pen.pt --data data/pen/train.jsonl --val-data data/pen/valid.jsonl
```

The optional converter fetches the [UCI pen dataset](https://doi.org/10.24432/C5MG6K) and checks its SHA-256. The [reference checkpoint](showcase/model/README.md) contains a small shared model for three tasks. Raw training data, private feedback and third-party model files are excluded. The reported single-seed result concerns a short handwriting forecast. General language, physical reasoning, robotics and large-scale performance remain unmeasured. The C++ runtime needs host-supplied adapters and independent evidence.
