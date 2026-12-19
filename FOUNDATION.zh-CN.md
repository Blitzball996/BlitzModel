# 一套核心怎样学习不同任务

[联合训练](src/blitzmodel/world_train.py) · [可插拔分支](src/blitzmodel/unified.py) · [模拟环境](EMBODIED.zh-CN.md) · [场景观察](SCENE.zh-CN.md) · [外部模型](PROVIDERS.zh-CN.md) · [实测数据](benchmarks/shared-world.json)

## 先选你想做的事

在项目根目录使用已经安装项目的 Python。下方演示使用[随项目提供的三分支权重](showcase/model/README.md)。后文从零训练的命令把新权重写入 runs 目录。Git 仓库不包含原始训练集、个人反馈或第三方可执行程序。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m blitzmodel.lab --checkpoint showcase/model/world.pt
& $py -m blitzmodel.brain --checkpoint showcase/model/world.pt --job configs/loop.json
```

本机菜单 1 比较不同控制方式，2 看卡住后的处理，3 看图，4 选择分支训练，5 比较两条动作的预测，6 加载另一份权重。通过命令行传入 `--server`、`--vision`、`--mmproj` 可启用本地图文模型。不传时只做图像测量。另一个入口 [dialogue](DIALOGUE.zh-CN.md) 继续负责中文反馈和旧版录像规划，原有实验和权重可以独立使用。

| 方向 | 给它什么 | 它能返回什么 | 还不能说明什么 |
| --- | --- | --- | --- |
| dock | 滑块位置、速度、目标，共 6 个数 | 两个控制量，或给定动作后的下一状态 | 没有实机传感器和执行器验证 |
| robot | 画面压成 4×6 个彩色格子，共 72 个数 | 14 维示范动作估计和下一步色块 | 不是高清物理预测，动作不得直接发给设备 |
| pen | 连续四段笔尖位移，共 8 个数 | 向右的趋势分数，以及给定方向后的四段位移 | 输出为回归值，未标定为概率 |
| scene | 一张或多张本地图片 | 变化比例、RGB 网格和可选语义猜测 | 单张图片无法验证接触、材质或完整空间关系 |
| 自定义领域 | 同一场景内连续记录的状态、动作和结果 | 加入新输入输出分支，复用主干 | 需要自己定义单位、动作、评价标准和训练分布 |
| 其他模型 | 注册的模型别名和输入格式 | 文本、图文描述、向量、图片及可扩展 Python 接口 | 未知协议、音频和视频服务需要相应适配器 |

### 大白话理解模型

不同任务各有一套“读入数字”和“写出结果”的小网络，中间共用相同的注意力与递归网络。先送入当前状态，第一位置只看现在，猜下一步怎么做。再送入一个假设动作，第二位置可以看状态和动作，估计会发生什么。真实的下一状态只用于计算训练误差。训练时即使提供正确的动作，策略也不能偷看它。自动测试专门检查了这一点。

两个任务一起训练时，每步每个任务各取一个小批量，平均损失。共享主干复用现有 BlitzModel 的因果网络，实测使用 64 维、两层、单专家，另有一条线性路径帮助预测变化。可使用 `--config` 更换 BlitzConfig。这个分支学习数值状态与动作，不承担中文预训练，旧的 BlitzFoundation 多模态 JEPA 和视觉规划器仍可独立训练。Qwen、SmolVLM 属于可替换的外部专家，参数量单独计算。

给它一个目标后有三种用法。直接读策略，按指定候选进行多步预测，或调用 `plan` 自主采样第一步再用策略推演后续。`plan` 必须给出数值目标、逐维重要性和动作上下界。程序比较沿途和终点的加权距离，最后一步额外加权。实际模拟只用第一步，再观察新状态。它只能在给定状态空间、训练范围、候选数和步数内搜索，无法对任意开放问题自动给出正确目标。

## 从零复现与按方向升级

没有任何原始录像时，可以只运行停靠。项目根目录下用全新输出目录运行。所有示例默认 CPU，需要 NVIDIA 加速时加 `--device cuda`。

```powershell
& $py -m blitzmodel.world_train --source dock --steps 600 --closed-loop --out runs/my-dock
& $py -m blitzmodel.brain --checkpoint runs/my-dock/world.pt --job configs/loop.json
```

复现全套需要按[视频教程](VIDEO.zh-CN.md)准备 `data/cups/rgb5.pt`，按[训练教程](TRAINING.md)准备 `data/pen/train.jsonl` 与 `valid.jsonl`。笔迹数据来源为 [UCI Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K)，变换方式见 [pendigits.py](src/blitzmodel/pendigits.py)。

```powershell
& $py -m blitzmodel.world_train --source dock robot --steps 600 --closed-loop --device cuda --out runs/v3/shared996
& $py -m blitzmodel.world_train --source pen --steps 400 --init runs/v3/shared996/world.pt --closed-loop --device cuda --out runs/v3/expanded
& $py -m blitzmodel.world_train --source dock robot --steps 600 --seed 997 --closed-loop --device cuda --out runs/v3/shared997
& $py -m blitzmodel.world_train --source dock --steps 600 --closed-loop --device cuda --out runs/v3/dock
& $py -m blitzmodel.world_train --source robot --steps 600 --device cuda --out runs/v3/robot
& $py -m blitzmodel.world_eval --root runs/v3 --out runs/v3/audit.json
```

想继续打磨已存在的笔迹分支，可以只运行下方这一条。训练器加载原权重，重新建立优化器，并检查前后冻结张量是否逐个相同。它属于新一轮微调，未恢复之前优化器的动量。输出目录已存在时拒绝覆盖。

```powershell
& $py -m blitzmodel.world_train --source pen --init runs/v3/expanded/world.pt --update-existing --steps 200 --out runs/my-pen
```

新领域用 JSONL，一行一次真实发生的状态变化。任意名称都应从小写英文字母开始，后续可含数字和下划线。在同一领域内，动作和状态各自维度必须固定，当前及下一状态维度必须相同。以下两行只展示格式，训练时应准备足够多的独立回合。

```json
{"domain":"cursor","episode":"recording-1","split":"train","observation":[0.1,0.2],"action":[0.02,-0.01],"next_observation":[0.12,0.19]}
{"domain":"cursor","episode":"recording-2","split":"test","observation":[0.3,0.4],"action":[0.01,0.05],"next_observation":[0.31,0.45]}
```

```powershell
& $py -m blitzmodel.world_train --source data/my-cursor.jsonl --init runs/v3/expanded/world.pt --steps 300 --out runs/with-cursor
```

- 首次联合训练会更新共享参数。载入旧权重新增分支时，默认只训练新分支。要更新已选的旧分支需加 `--update-existing`。加 `--joint` 允许改主干，要求同时提供所有旧领域的数据。联合更新后要重测旧任务。
- 每个回合的行按发生顺序写入。以独立录像、用户或场景拆分，保持回合编号跨轮稳定。训练器比较每次保存的回合编号摘要，拒绝同一领域同一编号跨训练与测试。改名复制、同源相邻片段和人为泄漏无法自动识别。测试集不要用于调参。
- 对动作做模仿学习需要高质量示范。如果输入随机或失败动作，它也会学习这些动作。当前训练器没有自动区分专家和随机示范。新任务的上线门槛、物理约束、执行器协议和安全审核需要单独设计。

## 怎样让一个任务调用多个模型

[任务执行入口](src/blitzmodel/brain.py)只执行用户指定的结构化步骤，最多 16 步。`$ref` 引用前一步输出，`$join` 把证据整理成有限长度的提示。图像和回答作为数据传递，模型不能添加新步骤、指定程序或自行授权硬件。判断是否调用哪个已登记模型按能力与登记顺序进行，显式别名优先。默认没有远程调用。使用可选步骤时，超时或不可用会写入状态，其余步骤仍可继续。缺少必需证据就报错，避免继续编造结果。

- [loop.json](configs/loop.json) 在同一起点比较闭环与开环，再从同一真实历史推演两个备选动作，最后模拟卡住。
- [scene-forecast.json](configs/scene-forecast.json) 需要两张间隔 0.1 秒的同一相机图片。第一张的 72 维颜色网格用于预测，第二张只参与事后误差核对。这里用预测的动作，训练报告里的下一步误差则已知实际动作，两者不能直接对比。
- [multimodel.json](configs/multimodel.json) 调用图文模型，独立运行一次模拟。文字模型只翻译图像描述，模拟结果单独读取 `experiment`。图文描述仅为猜测，不会传给执行器。指定 `--providers` 时可用[登记表](PROVIDERS.zh-CN.md)接其他服务。
- [模拟器](EMBODIED.zh-CN.md)暴露环境观测、执行、停止和控制策略接口。训练后的共享策略与搜索策略只在二维模拟器中执行。硬件接入仍需真实驱动、单位标定、通讯监护、硬限位、独立急停和授权试验。本项目入口拒绝非模拟适配器。

```powershell
& $py -m blitzmodel.brain --checkpoint runs/v3/expanded/world.pt --job configs/scene-forecast.json --frames before.png after.png
& $py -m blitzmodel.brain --checkpoint runs/v3/expanded/world.pt --job configs/multimodel.json --frames runs/scene/robot-full.png --server "G:\Models\llama_cuda_12.4\llama-server.exe" --vision runs/scene/Qwen3-VL-2B-Instruct-Q8_0.gguf --mmproj runs/scene/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf --language "G:\CMakePJ\CloseCrab\models\qwen2.5-1.5b-instruct-q5_k_m.gguf"
```

## 结果与不足

实测 RTX 4070 SUPER 12 GB。两组共享模型各 97,150 个参数，每个领域每步 64 条，600 步。仅优化循环分别约 21.83 秒与 16.71 秒。笔迹分支再训练 400 步约 6.74 秒，新增 1,361 个参数，总数 98,511。审计确认先前的 46 个参数与缓冲张量逐个完全相同。单独训练两模型的参数合计 175,678；共享模型少约 44.7%，训练数据、计算预算和收敛表现并不因此相同。

| 下一状态平均绝对误差 | 沿用当前状态 | 线性回归 | 单独训练 996 | 共享 996 | 共享 997 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 停靠，32 段 232 步 | .041435 | .004249 | .005510 | .005614 | .005570 |
| 录像，5 段 395 步 | .005168 | .005516 | .004235 | .004466 | .004492 |

停靠用模拟器专家示范，训练起点 200–399，测试 1000–1031。录像用第 0–39 段训练，45–49 段测试，按时间取相邻帧。录像指标只反映低分辨率颜色格的变化。各领域量纲不同，误差不可横比。新增笔迹分支的误差为 .20521，线性回归为 .17760。共享模型有存储优势，但这组结果未证明多任务训练有正迁移。将同一步的动作换到其他回合只用于诊断对动作的敏感度，未执行的动作没有真实后果标签。

| 32 个独立侧推起点 | 停靠成功 | 平均步数，含失败 |
| --- | ---: | ---: |
| 共享神经策略 | 32 | 7.53 |
| 共享模型采样推演 | 32 | 7.53 |
| 小型动力学闭环规划 | 32 | 7.66 |
| 传统 PD 控制 | 32 | 12.06 |
| 只走原先规划的路线 | 0 | 23.69 |

闭环评测起点 10000–10031 与训练分开。模拟器内所有方法都共用动作范围、预判越界及失配停止检查。卡住时均未完成停靠，连续两步失配后停止。受扰测试和训练使用相同的侧推规则，尚未测试未知动力学、实机或任意现实场景。更贵的搜索在此项测试未改善成功率。完整结果见[可审计记录](benchmarks/shared-world.json)。

### 换阻力、方向和时机之后

[追加压力测试](benchmarks/stress_dock.py)沿用已有权重，另取 30000–30031 这 32 个起点。将速度保留系数改为 0.70、0.82、0.94，在第 1 或 4 步施加不同方向和大小的推力，另设无推力组。去掉常规无推力参照后，每种方法共 160 次。共享策略成功 153 次，闭环规划 150 次，PD 149 次，开环规划 1 次。共享策略有 7 次连续偏差触发保护停机，均按失败计算。同一起点用于五组，样本相关，不能据此宣布某种方法显著领先。见[逐组失败编号及复现参数](benchmarks/stress-dock.json)。

```powershell
& $py benchmarks/stress_dock.py --out runs/stress-dock.json
```
