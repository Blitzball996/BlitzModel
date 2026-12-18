# BlitzModel

Blitz 是一个认知基础模型研究项目。目标是让系统维护状态、使用工具、监督其他语言模型、验证证据、从结果中学习，并根据任务难度调整计算量。

当前仓库包含一个可以运行的混合研究基线

- 交替使用因果注意力和门控递归记忆
- 稀疏 top-k 前馈专家
- 面向流式推理的显式递归状态
- Python 与 PyTorch 训练
- 用于低延迟编排的 C++17 运行时外壳

这是第一版研究骨架，不代表已经达到前沿性能，也不代表机器已经拥有意识。每项能力都必须通过可复现实验和强基线验证。

## 目录

```text
configs/                 实验配置
src/blitzmodel/        PyTorch 模型与训练循环
tests/                   模型与配置测试
runtime/                 C++17 模型编排运行时
```

## 训练条件

训练需要 Python 3.11 或更高版本、PyTorch 2.4 或更高版本。单张 GPU 可以运行冒烟测试，真正预训练需要多 GPU 或集群、高吞吐存储、版本化数据集、实验追踪、检查点存储和独立评测集。

第一次实验可以这样运行

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e .
python -m blitzmodel.train --config configs/blitz_tiny.yaml --steps 100
python -m blitzmodel.train --config configs/blitz_tiny.yaml --steps 100 --save checkpoints/tiny.pt
```

C++ 运行时可以单独构建

```powershell
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build --config Release
```

## 性能路线

训练控制面使用 Python，因为 PyTorch、分布式训练和数据工具更成熟。低延迟运行时使用 C++，模型计算接入 CUDA 或导出的 ONNX/TensorRT 引擎。必须先完成正确性测试和基准测试，再决定是否使用融合内核、量化、分页状态、CUDA Graph 和批调度。

当前训练脚本已经支持 CUDA 混合精度、可用时的 TF32、梯度裁剪、检查点保存、token 吞吐和显存峰值统计。默认数据只是随机合成数据，用来验证训练闭环，不能代表语言预训练语料，也不能用它的 loss 宣称模型能力。

## 路线图

1. 在合成 next-token 和流式记忆任务上验证基线
2. 加入事件、工具、证据和结果 token
3. 在 C++ 运行时加入模型注册、目标图、验证器和回滚协议
4. 加入多模态适配器和潜状态预测目标
5. 加入稀疏专家、测试时记忆和可验证强化学习
6. 只有消融实验显示真实收益后再扩大规模
