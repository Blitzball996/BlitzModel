# 让滑块受扰后重新停靠

[模拟器与控制循环](src/blitzmodel/embodied.py) · [逐组统计与失败种子](benchmarks/embodied.json) · [回归测试](tests/test_embodied.py)

滑块带着初速度滑向目标。第二步突然受到侧推时，控制器能否看出偏差，修正方向并停稳？这项实验只在本机的二维数组中运行。每个动作会改变下次观测，没有连接电机、相机或其他设备。

## 先跑一次

```powershell
Set-Location G:\CMakePJ\BlitzModel
$py = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
& $py -m blitzmodel.embodied --seed 10000 --scenario gust --policy model
& $py -m blitzmodel.embodied --seed 10000 --scenario jam --out runs/jam-demo.json
& $py -m blitzmodel.embodied --benchmark --out runs/docking-results.json
& $py -m pytest -q tests/test_embodied.py
```

省略 `--out` 会在终端打印 JSON。用文件输出时请选新路径。第一条实验的第二步标记为 `mismatch`，接下来控制器读取受扰后的状态重新规划。第二条实验中执行器卡住，连着两步预测与观测不符，循环停止。

## 模型学到了什么

1. 取种子 0 至 31，每个无扰动起点执行四步随机指令。汇总 128 条状态转移，两个轴共用同一组系数。用最小二乘从当前速度、当前指令估计单步位移和下一步速度。训练输入只有实测向量，推理不读取模拟器内部参数。
2. 每个轴枚举四步，每步指令可取 −1、−0.5、0、0.5、1，共 625 条序列。代价包含距离平方、速度平方和指令平方，最后一步额外惩罚剩余距离与速度。两轴没有耦合，可以分别求最优解。
3. 执行前，检查观测和指令的维度、有限值与范围，再检查预测的下一状态。两个方向上的位置和目标坐标绝对值不得超过 1，速度分量绝对值不得超过 0.4。各维指令范围为 [−1, 1]。
4. 执行第一步，重新读取状态。位置到目标的欧氏距离不超过 0.045 且速度模长不超过 0.035 时算停稳。单步预测与观测的最大分量差超过 0.03 时记录不符，连续两步不符立即停止。另有坐标越界、目标突变、读取失败和步数上限等停止条件。默认上限 24 步，允许 1 至 128 步。

## 相同起点下的对照

使用留出的 10000 至 10031 共 32 个种子。每种策略都从相同位置、初速度和目标开始。无扰动时按固定线性规律滑动。受扰时第二步在两轴各施加一次方向随机、幅度 0.075 的速度变化。卡住时位置不变，速度归零。表中依次列出成功停靠数和所有回合的平均步数，失败回合也计入步数。

| 策略 | 无扰动 | 第二步受扰 | 执行器卡住 |
| --- | --- | --- | --- |
| 每步重新观察并规划 `model` | 32/32，7.16 步 | 32/32，7.66 步 | 0/32，2 步 |
| 沿用模型预测状态规划 `open` | 32/32，7.16 步 | 0/32，23.69 步 | 0/32，2 步 |
| 比例微分控制 `pd` | 32/32，11.72 步 | 32/32，12.06 步 | 0/32，2 步 |
| 仅用位置误差 `position` | 21/32，23.25 步 | 18/32，23.66 步 | 0/32，2 步 |

`open` 仍会用实测值检查边界、停靠和故障，选动作时只沿用模型推算的位置与速度。`pd` 使用 5 倍位置误差减 4 倍当前速度，`position` 使用 4 倍位置误差，二者都裁至相同动作范围。卡住时四种策略全都因连续偏差而停止，未记为停靠成功。

本实验显示，及时读取新状态足以纠正这里的短时扰动。固定比例微分控制也达到了全部停靠，计算量远低于枚举。步数没有测量运行时间、能耗或设备磨损。留出种子改变了初始条件，没有改变运动定律。该任务提供完整状态，线性拟合与模拟器恰好匹配，不能据此推断摄像头感知、未知摩擦、避障、实机安全或通用具身能力。

## 接入策略和训练数据

```python
import numpy as np
from blitzmodel.embodied import run_episode

def controller(obs):
    return np.clip(5 * (obs[4:] - obs[:2]) - 4 * obs[2:4], -1, 1)

result = run_episode(seed=200, max_steps=24, controller=controller)
for row in result["trajectory"]:
    state, action, measured = row["observation"], row["action"], row["next_observation"]
    print(row["step"], state, action, measured, row["check"])
```

策略回调收到 6 维 NumPy 浮点副本，顺序为位置 x、y，速度 x、y，目标 x、y。它返回两个方向上的指令。每条完整记录还包含 `prediction`、`residual` 和核对结果。训练动力学时使用 `next_observation` 作为目标，避免把模型自己的预测当成测量。采集失败时不补造状态，`attempted` 是尝试发送的指令数，可能比完整转移数 `steps` 大。建议按起点种子划分训练与评测，同一起点的所有扰动和策略留在同一组。默认演示种子 0 属于动力学训练起点。

替换模拟器可实现 `Environment.reset/observe` 和 `Actuator.execute/stop`，以 `environment` 和 `actuator` 成对传给 `run_episode`。两者必须明确声明 `simulation_only = True`，共用同一模拟状态。运行时会在退出路径调用 `stop()`。此标志只检查接口约定，Python 回调应来自可信的本地代码。实际硬件还需独立的标定、限位、失联保护和急停验证，本项目未提供硬件驱动。
