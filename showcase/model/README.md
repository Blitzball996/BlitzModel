# 三分支模型卡

[返回总览](../README.md) · [权重文件](world.pt) · [最后一轮训练指标](metrics.json) · [多任务对照](../../benchmarks/shared-world.json) · [压力测试](../../benchmarks/stress-dock.json)

| 项目 | 内容 |
| --- | --- |
| 版本 | `blitz-shared-v1`，对应代码 `eac350c` 的 `runs/v3/expanded/world.pt` |
| SHA-256 | `71dabe08f2591019efc9ccf4995c81269ee653b768d866756222a12aa5591baa` |
| 文件大小 | 1,207,671 字节。含 98,511 个参数、归一化信息、训练阶段与训练集和测试集的回合编号摘要 |
| 模型结构 | 宽度 64、两层、单专家。第一位置预测动作，第二位置根据给定动作预测状态变化 |
| 训练 | 种子 996。停靠与录像联合训练 600 步，每任务每步 64 条。新增笔迹分支 400 步，冻结旧分支与主干 |
| 适合 | 模拟控制、特定数据分布的离线预测、研究冻结旧分支的效果 |
| 限制 | 无开放世界理解、语言生成或实机安全保证。录像只处理 4×6 个颜色格，不可将输出直接发送给真实设备 |

### 数据来源与处理

- **dock** 来自[本项目模拟器](../../src/blitzmodel/embodied.py)。收集 200 至 399 号起点的专家动作，1000 至 1031 号起点用于预测评估。模拟环境的简化规律有利于传统控制器。
- **robot** 使用 [LeRobot ALOHA static cups open](https://huggingface.co/datasets/lerobot/aloha_static_cups_open) 的[固定版本说明](https://huggingface.co/datasets/lerobot/aloha_static_cups_open/blob/d793c969cf716001dcca18a0842c3d7e9de9e41b/README.md)，数据卡标注 MIT。原项目见 [Zhao 等人的 ALOHA 论文](https://arxiv.org/abs/2304.13705)。训练录像编号 0–39，测试编号 45–49。将相邻帧的颜色网格与 14 维控制量对齐。
- **pen** 使用 E. Alpaydin 与 F. Alimoglu 的 [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K)，来源为 [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注。将原始笔尖坐标转换成位移和方向标签。重复使用过的验证集无法充当新的盲测集。

仓库不附原始录像、笔迹文件、外部大模型或用户反馈。上面的数据许可对应各自数据源。实验室页面内嵌同一权重的停靠推理参数。训练清单保留回合编号摘要，以检查续训时是否混用训练与测试回合。

### 核验和运行

在仓库根目录运行以下 PowerShell 命令。加载器使用 PyTorch 的 `weights_only=True`。请先核对下载文件的摘要。

```powershell
Get-FileHash -Algorithm SHA256 showcase/model/world.pt
.\.venv\Scripts\python.exe -m blitzmodel.lab --checkpoint showcase/model/world.pt
```

训练细节见[分支训练](../../FOUNDATION.zh-CN.md)。保留参考文件不动，微调时选用新的 `--out` 路径。
