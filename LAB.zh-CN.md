# 从一条经历到三步规划

[研究依据](RESEARCH.zh-CN.md) · [完整指标](benchmarks/local.json) · [原训练器](TRAINING.md)

## 在已有环境运行

本机的权重放在 `runs` 下，原有权重仍在 `checkpoints`。模型权重、训练数据和经验库不随 Git 分发。第一次克隆请先读下方复现步骤。

```powershell
Set-Location G:\CMakePJ\BlitzModel
$py = ".\.venv\Scripts\python.exe"
& $py -m blitzmodel.tools --request configs/tools.json
& $py -m blitzmodel.decide --folder runs/final-cup996 --material glass --height 4 --surface tile
```

[工具请求](configs/tools.json) 把三项独立工作交给专用线程。第一项用完整的手写轨迹识别数字。第二项根据过去的位移和下一步方向，生成一张 PNG 和一个四帧 GIF 到 `runs/outputs`。第三项比较八个三步动作序列。识别与预测使用不同格式的输入，例子里的两条轨迹互相独立。工具不执行真实物理动作。

## 杯子怎么学

在[模拟器](src/blitzmodel/forecast.py)里，四种材质、五档高度、三种地面组成 60 种场景。固定留出其中 12 种组合。每种场景有 8 个三步方案，每个方案独立模拟 32 次。训练 12,288 条，验证 3,072 条。动作 1 是尝试接，0 是等待。尝试接住有失败概率。接住和落地都是终止状态。高度是相对档位，模拟系数未经现实标定。

模型读取材质、高度、地面与初始状态。[四个预测头](src/blitzmodel/rollout.py)各自用随机抽取的训练子集，从当前状态往前推演。每一步只读先前模拟出的状态和指定动作。训练时用实际后续状态和结果评分。四个头的分歧可用来提醒不确定性，不能当作校准过的置信区间。

`decide` 的排序分数等于最终摔碎概率加每次尝试的成本 0.08，再加预测头分歧的一半。分数越小越好。`--mode adaptive` 先跑二次逻辑回归，最佳与次佳差距小于 0.03 时换成四头 EMA 模型。简单路径不提供头间分歧。也可直接指定 `quadratic`、`ema`、`variance` 或 `supervised`。阈值是工程默认值。下表里的规划结果使用固定 EMA 路径，以便对照。

给一次实际观测反馈，可以这样做。下面是模拟记录，1 表示破碎。第二次记录会覆盖第一次对预测的影响，原始证据仍保留在本机。

```powershell
$cup = @("--folder","runs/final-cup996","--material","glass","--height","4","--surface","tile","--memory","runs/my.sqlite","--object","glass-A")
& $py -m blitzmodel.decide @cup --actions 0 0 0 --observed 1 --evidence "trial-01"
& $py -m blitzmodel.decide @cup
```

纠正一条错误记录时，再带上 `--replaces` 和之前输出的 `record` 编号，提供完整的相同场景、动作、新结果及新证据。请勿把同一条证据当作多次实验录入。SQLite 按业务范围、对象、动作序列隔离，最近 32 条内按距离加权。`remember` 与 `facts` 保存带来源和版本的知识。这里更新的是风险估计，不会改动基础网络权重。

## 从头复现

使用 Python 3.11 以上及支持本机显卡的 PyTorch。以下命令在 Windows 仓库根目录运行，`live` 依赖含 Windows 语音及 NVIDIA 功耗采样。新环境先按[安装说明](TRAINING.md)建好虚拟环境。训练器会写入指定输出目录，复跑要保留旧实验时请换目录。训练流程不会监听麦克风。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[test,pendigits,live]"
& $py -m blitzmodel.pendigits
foreach ($seed in 996,997) {
    & $py -m blitzmodel.forecast --task cup --steps 500 --seed $seed --out "runs/final-cup$seed"
    & $py -m blitzmodel.forecast --task pen --steps 500 --seed $seed --out "runs/final-pen$seed"
}
& $py -m blitzmodel.align --steps 1000 --out runs/alignment
& $py -m blitzmodel.frames --steps 800 --out runs/frames
& $py -m pytest -q
```

[UCI 手写数字轨迹](https://doi.org/10.24432/C5MG6K) 来自 E. Alpaydin 与 F. Alimoglu，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。`pendigits` 和 `align` 各自下载并校验公开 ZIP。前者从原始坐标提取前缀和未来位移，后者用已归一化的完整数字做识别，两者不能混用。分组遵循原作者按书写者隔离的训练和测试文件。测试文件在本项目反复用于评估，未保留新的盲测集。

## 对照结果

下表是最后一步的 Brier 均方概率误差，越低越好。三种神经预测器都用 500 步、批量 128、相同模型宽度和初始化种子。参数相同的编码器配不同目标。计算时间不完全相等。二次逻辑回归在训练集上用 LBFGS 拟合，预算单独计算。两个种子更换了初始化及抽样，保持数据相同。

| 任务与种子 | 二次逻辑回归 | EMA 目标 | 方差约束 | 纯监督 |
| --- | ---: | ---: | ---: | ---: |
| 杯子 996 | .09103 | .09637 | .09710 | .09282 |
| 杯子 997 | .09103 | .09451 | .09898 | .09270 |
| 笔迹 996 | .12287 | .13350 | .13425 | .13047 |
| 笔迹 997 | .12287 | .12821 | .12886 | .11841 |

三步规划选定方案后的实际成本按破碎率加尝试成本计算。EMA 两组均为 0.13990，事后查看验证集得到的最佳固定方案为 0.17635。模拟器提供所有候选方案的重复试验，真实世界没有这种无成本的干预条件。

固定全程等待，每个新场景取前四次结果做校准，只在剩余 28 次上复评。EMA 的误差在种子 996 从 0.16216 降到 0.15003，在 997 从 0.14865 变到 0.14871。样本少时反馈会引入噪声。没有证据支持任何一种学习目标稳定胜出。

## 感知和生成

[对齐训练](src/blitzmodel/align.py)把数字的文字作为十个类别的参照，学习把图像、轨迹帧、坐标和合成语音匹配到对应文字。图像和四帧序列由八个手写点连线绘制。各输入独立评分。92,593 参数的模型在 3,498 条留出记录上，静态图准确率 94.74%，四帧准确率 97.17%，16 维坐标准确率 88.82%。同一 Windows 合成音色用三档语速训练，换一档语速只匹配了 5/10 个数字。只有十个语音测试样本。

[时间线](src/blitzmodel/grounding.py)按调用方传入的对象编号与观测时间选择有效输入。它不会自动跟踪真实物体。数字模型与通用语言主干尚未端到端联合预训练。

[四帧预测器](src/blitzmodel/frames.py)使用 157,278 个参数，输入四段已知位移、对应帧和随后一步的已知水平方向。它生成接下来四帧 32×32 灰度图。留出的 3,169 条样本像素 MSE 为 0.004326，复制最后一帧为 0.004368，翻转动作后为 0.006541。黑色背景占比很高，预测轮廓仍然模糊。`runs/frames/comparison.png` 从上到下是输入、真实未来和预测未来。`prediction.gif` 前四帧为已知输入，后四帧为模型预测。

## 语音和外部模型

```powershell
powershell.exe -NoProfile -NonInteractive -File src\blitzmodel\speech.ps1 -Mode check
& $py -m blitzmodel.live --model YOUR_LOCAL_MODEL --port 11434
```

第一条只在内存中合成三个短语并识别。Windows 限定词表的“你好、停止、继续”本机均匹配。第二条需要本地运行兼容聊天补全流式协议的模型服务，换成它的模型名。键入新内容或空行可中断上一轮，`/quit` 退出。明确加 `--mic` 才会启动系统默认麦克风及中文听写，建议戴耳机，Ctrl+C 退出。本次未启用麦克风，未验证真人回声、自由听写和真实服务。测试使用本机模拟流式服务器，覆盖等待中的中断和下一轮接续。文字写作由外部服务完成，音频由 Windows SAPI 合成。工具入口可加 `--explain-model YOUR_LOCAL_MODEL` 将工具结果交给本地模型解释，不解析模型文本执行命令。

## 单任务与并发

```powershell
& $py -m blitzmodel.latency --text checkpoints/pen_v2.pt --frames runs/frames/decoder.pt --seconds 3 --repeats 30
```

首个字节测试需要[单步训练器](TRAINING.md)的笔迹权重。新训练的权重可通过 `--text` 指定。下表在 RTX 4070 SUPER、PyTorch 2.14.1+cu130、单请求批量 1 上测得。每路先预热 4 次，持续至少 3 秒且至少 30 次。延迟单位为毫秒。视频延迟对应完整四帧，吞吐按帧计，其余按完成请求计。

| 测量内容 | 单路中位 | 单路 P95 | 并发中位 | 并发 P95 | 并发每秒 | 单路板卡 W | 单路分配峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 笔迹模型首个字节 | 14.20 | 19.64 | 36.92 | 41.14 | 26.93 | 63.35 | 17.77 |
| Windows 合成短语到内存 | 4.46 | 5.56 | 5.19 | 6.42 | 193.49 | 63.52 | 42.10 |
| 单张帧特征 | 0.70 | 1.97 | 1.90 | 3.00 | 501.23 | 73.53 | 26.01 |
| 一张笔迹预测 | 2.70 | 4.61 | 5.48 | 6.97 | 180.85 | 73.87 | 42.09 |
| 四帧笔迹预测 | 4.87 | 6.92 | 8.94 | 10.94 | 443.54 | 73.48 | 50.21 |

并发共用一个 GPU，五路各用单独线程。整卡平均功率 65.17 W，3.10 秒粗估约 202 J。PyTorch 分配峰值 83.16 MiB。功耗采样含预热和其他设备负载，未扣空载，未计 CPU 能耗。表中分配峰值含已加载的权重，不等于进程全部显存。

文字测的是 137 万参数笔迹模型对固定前缀的首个字节。视觉测的是四帧预测器的一次特征编码。图片和短序列仅预测笔迹，输入已在显存。语音测的是“收到。”整句合成到内存。没有测从说话到听到回答的全链路、摄像头采集、通用写作、自然图像和高清视频。不能据此判定产品级首响或质量目标达标。
