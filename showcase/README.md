# BlitzModel 项目总览

[下载完整项目 ZIP](https://github.com/Blitzball996/BlitzModel/archive/refs/heads/master.zip) · [全部源码、文档和测试的逐文件说明](FILES.zh-CN.md) · [中文项目首页](../README.zh-CN.md) · [English](../README.md)

**想马上试一试**　解压后双击本目录中的 **Blitz-交互实验室.html**。选“亲自推一把”，设起点 10031、方向 250°、推力 0.170，点“按当前设置播放”。再把推力改为 0，对比路线。GitHub 文件页只会显示源代码，HTML 请下载后在浏览器中打开。

![自选推力下，四种策略从相同起点向目标移动](images/experiment.png)

## 按目的找文件

| 入口 | 内容与需要的条件 |
| --- | --- |
| [交互实验室](Blitz-交互实验室.html) | 单文件离线网页。三个预设共 384 条实测轨迹。自选推力时浏览器会现场运行停靠策略。无需 Python |
| [架构与训练指南](Blitz-架构与训练指南.md) | 从安装、使用到新增任务。说明实测参数、失败样例和算力边界 |
| [Blitz-Lab.cmd](Blitz-Lab.cmd) | Windows 研究室。使用[参考模型](model/README.md)模拟、比较动作，或单独训练一个分支 |
| [Start-Blitz.cmd](Start-Blitz.cmd) | 旧版中文规划与反馈。模拟杯和录像功能需要对应的旧版实验文件，见[对话与反馈](Blitz-对话与反馈.md) |
| [首发方向研究](Blitz-首发方向研究.html) | 交互筛选 22 条视频、24 个开源项目，填入试投数据比较效果。保留同目录下的实验室和市场证据文件以便跳转 |
| [市场证据附录](Blitz-市场证据附录.md) | 数据快照、产品披露、来源链接和抽样局限。案例不代表本项目已取得用户或收入 |
| [逐文件索引](FILES.zh-CN.md) | 将仓库根目录里的指南、Python 模块、配置、实验、C++ 运行时和测试按用途分组 |
| [模型卡](model/README.md) · [world.pt](model/world.pt) · [metrics.json](model/metrics.json) | 三分支共享权重、摘要校验与最后一轮新增笔迹分支的指标 |
| [规划开销复测脚本](planning/Blitz-规划开销复测.py) · [结果](planning/Blitz-规划开销结果.json) | 比较直接混合和完整排序的 CPU 时间、误差及拒答代价。须先准备[旧版录像与两份权重](../PLANNING.zh-CN.md) |
| [实验预览](images/experiment.png) · [市场研究预览](images/market.png) | 两个页面的静态截图，便于在 GitHub 上预览 |

## 安装和继续训练

下列 PowerShell 命令在解压后的仓库根目录执行。推荐 Python 3.12。完成安装后可以双击本目录中的启动器。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[test]"
& $py -m blitzmodel.lab --checkpoint showcase/model/world.pt
```

- 在研究室中输入 1 比较控制方式，2 模拟卡住，3 测量自己的图片，4 单独训练，5 推演两个动作，6 更换权重，0 退出。首次运行可用 dock 分支，无需额外数据。录像和笔迹训练需要[另行准备数据](../FOUNDATION.zh-CN.md)。
- 可选本地视觉和语言服务。将环境变量 `BLITZ_SERVER` 指向 llama-server 可执行文件。`BLITZ_VISION` 和 `BLITZ_MMPROJ` 分别指定视觉权重及配套投影器，默认寻找 [场景指南](../SCENE.zh-CN.md)里的 Qwen3-VL 文件。旧版对话的 `BLITZ_LANGUAGE` 指向语言 GGUF。缺少这些文件时仍可打开数值入口。
- [压力测试](../benchmarks/stress-dock.json)另取 32 个起点重复用于五组变化。共享策略 153/160 次成功，闭环规划 150/160，PD 149/160，开环 1/160。这些是二维模拟结果。未接入实机，尚无证据证明显著领先。
- 在仓库根目录运行 `python -m pytest -q` 复测 Python。C++ 构建与测试命令见[运行时说明](../runtime/README.md)。模拟、视觉、笔迹和旧版规划实验使用不同输入，结果不可直接跨任务比较。

## 如何重新生成页面

| 文件 | 用途 |
| --- | --- |
| [build.py](browser/build.py) | 由参考模型、模拟器、市场附录和数据快照生成两份 HTML。加 `--check` 可只检查生成结果，`--market-only` 只处理市场页 |
| [experiment.html](browser/experiment.html) · [policy.js](browser/policy.js) | 实验室页面模板与浏览器版推理、模拟控制。模板中的占位符由生成器替换 |
| [report.html](browser/report.html) · [market-sample.json](browser/market-sample.json) | 市场报告模板与 GitHub 样本计数，视频数据来自同目录上级的证据附录 |
| [check_embodied.py](browser/check_embodied.py) | 切换起点和场景，核对轨迹、时间轴、图层与导出 |
| [check_live.py](browser/check_live.py) | 比较浏览器与 PyTorch 的动作和停机原因，测试自选方向、推力和导出 |
| [check_market.py](browser/check_market.py) | 检查市场样本数量、筛选、排序、计算器和不同屏幕宽度 |
| [.gitattributes](.gitattributes) | 保留 Windows 启动器的换行格式，标记模型与图片为二进制文件 |

```powershell
& $py showcase/browser/build.py
& $py -m pip install playwright
& $py -m playwright install chromium
& $py showcase/browser/check_embodied.py
& $py showcase/browser/check_live.py
& $py showcase/browser/check_market.py
```

如果已安装兼容浏览器，可以用环境变量 `BLITZ_BROWSER` 指定可执行文件。检查截图写入本机 `showcase/browser/checks`。训练输出、个人反馈、原始数据、第三方模型和本机接续备份不随 Git 发送。
