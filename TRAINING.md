# BlitzModel 训练说明

## 当前状态

仓库当前是可运行的研究基线，不是已经训练完成的前沿基础模型。`configs/blitz_tiny.yaml` 的默认随机数据只用于验证前向、反向、混合精度、检查点和 GPU 运行链路。

## 本机已经验证的环境

- GPU：NVIDIA GeForce RTX 4070 SUPER，约 12 GB 显存
- 系统内存：约 64 GB
- CUDA：13.0 runtime
- PyTorch：2.14.1+cu130
- 训练方式：CUDA mixed precision、TF32、gradient clipping

验证命令

```powershell
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m blitzmodel.train --config configs/blitz_tiny.yaml --steps 2 --save checkpoints/smoke.pt
```

## 从随机数据走向真正训练所需的东西

### 数据

需要有许可证、来源和版本记录的数据管线。第一版建议覆盖高质量文本、代码和测试、数学与可执行程序、工具调用轨迹、失败恢复轨迹、屏幕和图像事件，以及经过编译器、求解器或模拟器验证的合成样本。

每个样本至少记录来源、语言、领域、质量分数、重复簇、污染标签、许可证、token 数和生成方式。必须准备不参与训练的隐藏评测集。

### 算力

4070 SUPER 适合 256 到数亿参数的架构实验、量化推理和小数据训练。它无法单机训练 1B 以上模型到有竞争力的基础能力，也无法训练多模态世界级基础模型。

一个现实的预算分层是

- 研究底座：单张 12 GB GPU 或少量消费级 GPU，300M 到 1B，做数据和架构消融
- 小型产品模型：多张 24 到 80 GB GPU，1B 到 7B，做工具、代码和推理后训练
- 稀疏主模型：多机多卡、NVLink 或高速网络、分布式检查点和高吞吐数据存储
- 前沿级预训练：需要大规模 GPU 集群、长期稳定训练、容错、网络和数据工程

具体 GPU 小时不能在没有数据规模、token 数、序列长度、有效 FLOPs 和目标 loss 的情况下诚实估算。训练记录必须包含这些字段，以及能耗和每个能力域的提升。

### 软件和系统

训练控制面使用 Python、PyTorch、分布式数据加载和实验追踪。模型运行时使用 C++、CUDA、ONNX Runtime 或 TensorRT。C++ 主要负责调度、状态、内存、工具和低延迟服务，矩阵计算交给成熟的 CUDA kernel。把 Python 改写成 C++ 本身不会让模型更强，也不会自动提高 GPU 吞吐。

真正的性能优化顺序应当是

1. 正确性和基线评测
2. 数据读取与 GPU 利用率
3. mixed precision、TF32、梯度累积和 checkpointing
4. fused kernels、FlashAttention 或高效 attention 实现
5. 分布式并行、通信和负载均衡
6. 量化、KV cache、paged state 和 CUDA Graph
7. 针对实际瓶颈做 C++/CUDA 扩展

## 不应做的结论

随机合成数据的 loss 下降不代表模型理解世界。一个架构原型通过单次 benchmark 也不等于超过所有前沿模型。Blitz 的每次声明都要绑定数据版本、模型版本、训练预算、推理预算、工具权限和隐藏测试集。
