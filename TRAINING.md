# 在 Windows 上训练 BlitzModel

训练共享世界模型、单独升级一个分支或导入自己的状态与动作记录，请使用[多任务训练指南](FOUNDATION.zh-CN.md)。只练模拟停靠可以直接在 CPU 上运行。

已有权重时可直接运行[本机中文对话和情景记忆](DIALOGUE.zh-CN.md)。使用现有录像权重构建检索库，无需重新训练。模拟杯训练完成后可以[比较同一起点不同动作的后果](INTERVENTIONS.zh-CN.md)。

[视觉规划教程](PLANNING.zh-CN.md)讲解如何用实拍数据联合训练视觉编码器、动作策略和潜在状态预测器，以及怎样用三段新示范更新策略。

带动作的实拍彩色视频请使用[机器人视频训练教程](VIDEO.zh-CN.md)，该入口会按整段录像划分数据。

要训练多步预测器、五种输入的对齐模型、四帧解码器或运行语音测试，请看[新实验教程](LAB.zh-CN.md)。下文对应通用数据入口与单步训练器。

## 先运行已有权重

已经在本机完成笔迹实验时，打开 PowerShell，用下面的命令检查成绩。全新克隆仓库请先完成下一节。

```powershell
Set-Location G:\CMakePJ\BlitzModel
$py = ".\.venv\Scripts\python.exe"
& $py -m blitzmodel.evaluate --checkpoint checkpoints/pen_v2.pt --data data/pen/train.jsonl --val-data data/pen/valid.jsonl
& $py -m blitzmodel.infer --checkpoint checkpoints/pen_v2.pt --prompt "Pen motion" --event 0.1 0.05 0.15 0.1 0.2 0.05 0.2 0.05 --actions 0 1
```

这份权重只学过笔迹。`action=1` 表示下一步向右，`0` 表示没有向右。`outcome_score` 估计再接下来的四次移动合起来是否向右。它不会凭这份训练学会中文聊天。

## 在新环境开始

需要 Python 3.11 以上和 PyTorch 2.6 以上。NVIDIA 显卡请按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 在虚拟环境中选择支持本机驱动的版本。已有可用环境请保留。下面命令均在仓库根目录运行。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[test,pendigits]"
& $py -c "import torch; print(torch.__version__,torch.cuda.is_available())"
& $py -m pytest -q
```

最后一项为 True 时可以使用 CUDA。CPU 也能跑小配置。只训练自己的数据可以省略 `pendigits` 依赖。

## 复现单卡实验

第一条命令从 UCI 获取带许可的原始轨迹，核对压缩包哈希后生成本地文件。第二条训练到 200 步，第三条接着训练到总共 400 步。这里用新文件名，避免覆盖已有结果。

```powershell
& $py -m blitzmodel.pendigits
$task = @("--config","configs/blitz_local.yaml","--data","data/pen/train.jsonl","--val-data","data/pen/valid.jsonl")
& $py -m blitzmodel.train @task --steps 200 --save checkpoints/repeat.pt
& $py -m blitzmodel.train @task --steps 400 --resume checkpoints/repeat.pt --save checkpoints/repeat.pt
& $py -m blitzmodel.train @task --steps 400 --jepa-weight 0 --save checkpoints/control.pt
& $py -m blitzmodel.compare --data data/pen/train.jsonl --val-data data/pen/valid.jsonl --first checkpoints/repeat.pt --second checkpoints/control.pt --pen
```

`--steps` 是累计更新次数。训练脚本不会静默覆盖已经存在的目标文件。每次验证完成后写入最新检查点，包含权重、教师、优化器、精度缩放、随机状态、样本位置、配置、分词版本和数据指纹。旧的随机训练检查点无法直接加载。

## 用你自己的数据

在 `data` 目录放入有权用于训练的 UTF-8 文件。避免放入个人信息、访问凭据和商业机密。先按来源、场景或时间留出独立验证集。不要把同一个视频的相邻帧分到两边。

**文字**。每行一篇独立短文，至少两个不同文档。长文自动切块，字节编号可逆，窗口边界不会把结尾接到开头。省略 `--val-data` 时按组划分。只用文字时，动作、结果和未来指标显示 null。

```powershell
& $py -m blitzmodel.train --config configs/blitz_tiny.yaml --data data/text.txt --steps 1000 --save checkpoints/text.pt
& $py -m blitzmodel.infer --checkpoint checkpoints/text.pt --prompt "太阳" --max-new-tokens 48 --temperature 0.7 --top-k 20
```

字节模型每个汉字常占多个位置。训练不足时输出可能包含乱码。这个入口适合验证语料训练，1000 步不能保证流畅对话。

**真实经历**。用 JSONL，每行一个完整对象。下例展示字段格式，需要换成你自己的观测、图片和动作，放入多条独立记录。图片路径相对 JSONL 所在目录。

```json
{"episode_id":"trial-001","text":"杯子靠近桌边","image":"frames/001.png","event":[0.2,0.1,0,0,0,0,0,0],"action":1,"future_image":"frames/002.png","future_event":[0.4,0.1,0,0,0,0,0,0],"outcome":0}
```

| 字段 | 怎么填 |
| --- | --- |
| text | 必填。只能写动作前已知的信息，不能写动作答案或后果 |
| episode_id | 同一次经历使用同一个非空字符串 |
| image、event | 可选的当前图和定长读数，默认 8 个数。建议用训练集统计量归一化 |
| action | 实际记录的动作编号，从 0 到 num_actions 减 1 |
| future_image、future_event | 可选的未来图或读数。提供至少一项才会产生 JEPA 监督 |
| outcome | 可选的结果标签，0 到 1，必须同时有 action。建议 1 代表目标达成 |

图像或事件记录的文字长度加一个开头标记不能超过 `seq_len`，长度按 UTF-8 字节计算。多帧视频需要先按时间切成图像对。固定预测时间间隔并明确动作表和传感器顺序。训练时不能将后续画面写到当前字段。相同记录、图片文件内容和经历编号跨集合会触发错误，近似重复仍需自行按来源分组。

```powershell
& $py -m blitzmodel.train --config configs/blitz_tiny.yaml --data data/train.jsonl --val-data data/valid.jsonl --steps 1000 --save checkpoints/world.pt
& $py -m blitzmodel.evaluate --checkpoint checkpoints/world.pt --data data/train.jsonl --val-data data/valid.jsonl
& $py -m blitzmodel.infer --checkpoint checkpoints/world.pt --prompt "杯子靠近桌边" --image data/frames/001.png --event 0.2 0.1 0 0 0 0 0 0 --actions 0 1
```

验证命令核对原始数据指纹。用同架构迁移到新数据时，在训练命令增加 `--init-from checkpoints/text.pt`，选择新的 `--save`。这会重新开始优化器和步数。加入旧样本回放并复测旧任务，才能判断是否遗忘。

## 看懂成绩和显存

- 重点看 `validation`。`action_accuracy` 越高越好，`outcome_brier` 是预测概率和实际结果的均方差，越低越好。`alternative_brier` 把记录的动作换成下一个编号，仍用原始结果打分，只用于敏感性检查。
- `jepa` 是预测与目标特征的距离。结合 `target_variance` 和下游任务看。目标几乎没有差异时，距离很低也可能没有学到有用的东西。
- `tokens_per_sec` 只统计当前打印步的有效目标。`peak_gib` 来自 PyTorch 显存分配器，不含整张显卡的所有开销。
- 显存不足先减小 `batch_size`，相应增加 `accumulate`。有效样本数等于每卡批量乘累积次数再乘进程数。仍不足就缩短 `seq_len`、降低图像尺寸或启用 `checkpoint_blocks`。
- 约 9.8 亿权重的配置仅按每参数 16 字节估算，训练参数、梯度和 Adam 两组状态约 14.6 GiB，另有教师、激活与临时分配。12 GB 显卡请先用 local 或 tiny。普通 DDP 每卡都保留完整模型。
- 多卡 Linux 可用 `torchrun --standalone --nproc_per_node=2 -m blitzmodel.train --config configs/blitz_tiny.yaml --data data/text.txt --save checkpoints/ddp.pt`。本次只验证了单卡 CUDA。DDP、编译加速和 1B 规模需要在目标设备单独验收。

## 代码入口

[大白话原理](CODE_GUIDE.zh-CN.md) · [实验记录](EXPERIMENTS.md) · [C++ 构建和回执验证](runtime/README.md)
