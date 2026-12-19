# 研究来源与工程取舍

后续的[全项目对标表](FRONTIER.zh-CN.md)补充了实时世界模型、视频控制和语音等方向。新的 [RGB 模型](VIDEO.zh-CN.md) 会递归使用自己预测的像素，下表中四帧解码器指早期的笔迹模型。

为每条路线标明实际采用的部分和未完成的部分。前沿论文的模型规模、数据量、任务与硬件各异，论文分数没有转移到 Blitz。实测结果见[本地实验](LAB.zh-CN.md)。

| 方向与原文 | 公开实现 | 本项目的取舍 |
| --- | --- | --- |
| [V-JEPA 2 与 2-AC](https://arxiv.org/abs/2506.09985) | [Meta 仓库，含 2.1 更新](https://github.com/facebookresearch/vjepa2) | 单步路径用 EMA 教师，三步路径递推潜在状态、显式条件化动作并搜索。没有大规模视频遮挡预训练、2.1 密集表征或机器人实机验证 |
| [LeWorldModel](https://arxiv.org/abs/2603.19312) | [本地对照](src/blitzmodel/rollout.py) | `variance` 让未来编码器接收梯度，给低方差维度附加惩罚。论文采用高斯分布约束，本地没有复现该分布检验或完整像素训练 |
| [Qwen3-Omni](https://arxiv.org/abs/2509.17765) | [官方代码](https://github.com/QwenLM/Qwen3-Omni) | 采用流式分段和可中断输出。识别和发音依赖 Windows，生成文字依赖另行提供的服务。没有训练端到端 Thinker 与 Talker 或音频编码器解码器系统 |
| [BAGEL](https://arxiv.org/abs/2505.14683) | [统一模型实现](https://github.com/ByteDance-Seed/Bagel) | 对齐网络和帧解码器复用架构，权重分别训练，没有统一的交错语料预训练、流匹配或开放词汇生图 |
| [Kimi Linear](https://arxiv.org/abs/2510.26692) | [官方说明与实现入口](https://github.com/MoonshotAI/Kimi-Linear) | 主干交替采用 GQA 和门控对角递归。`recurrent_every=0` 可关掉递归。未实现 KDA、MLA 或专用分块内核 |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | [官方推理实现](https://github.com/deepseek-ai/DeepSeek-V3/tree/main/inference) | 采用 top-k SwiGLU 专家加负载损失。`n_experts=1, top_k=1` 走稠密路径。没有无辅助损失均衡、专家并行或 FP8 大规模配方 |
| [Self Forcing](https://arxiv.org/abs/2506.08009) | [官方视频生成代码](https://github.com/guandeh17/Self-Forcing) | 训练和推理都从已知输入递推隐藏状态。四帧解码器不把预测像素作为下一帧输入，没有视频扩散蒸馏和 KV 流式生成 |
| [Titans](https://arxiv.org/abs/2501.00663) 与 [Avalanche](https://arxiv.org/abs/2104.00405) | [持续学习库](https://github.com/ContinualAI/avalanche) | 优先采用可追溯的 SQLite 记录、重启后检索、纠错和距离加权校准。当前没有神经长期记忆写入、持续参数回放和遗忘率基准 |
| [ACT](https://arxiv.org/abs/1603.08983) 与 [递归深度推理](https://arxiv.org/abs/2502.05171) | [递归预训练实现](https://github.com/seal-rg/recurrent-pretraining) | 先用二次模型评估，不确定的候选交给多头模型。可调搜索宽度。没有训练可学习停止器，未证明阈值最优 |

## 反事实评测边界

[模拟杯的干预评测](INTERVENTIONS.zh-CN.md)可以用模拟器的解析概率核对每组动作的效应和决策成本。该结果只适用于指定的模拟规则。实拍录像仍只有一个实际发生的未来。

`blitzmodel.counterfactual` 固定同一段观测历史，交换未来动作块，并用动作条件状态转移计算潜状态敏感度。它还报告真实记录动作的开放环误差和逐步漂移。交换动作没有真实未来观测，所以结果中的 `swapped_counterfactual_error` 保持为空。当前实验因此只能证明模型对动作输入有响应，不能证明它已经学会了反事实世界预测。下一步需要带干预标签的模拟器或真实机器人录像。

## 如何读实验

三种训练目标可在同一步数下切换。显式监督、慢更新教师和可求导的未来编码器分别评估，没有把互斥的目标同时打开。二次模型在两次杯子实验中的概率误差更小，所以保留为可调用的低成本预测路径。关于 GQA 与递归、稠密与稀疏主干的同预算结论仍需额外实验。

杯子实验只支持对模拟器定义的动作进行比较。真实世界检验需要独立的实物视频、标定动作、观测时间戳、成功与失败记录、不同环境中的干预数据，以及未参与调参的盲测。通用对话还需授权语料、模型权重和独立的长任务评测。没有这些证据时，无法得出超过前沿通用模型或能源效率领先的结论。
