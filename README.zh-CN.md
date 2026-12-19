# BlitzModel

**[交付总览与启动说明](showcase/README.md)** · [逐文件索引](showcase/FILES.zh-CN.md) · [下载完整项目](https://github.com/Blitzball996/BlitzModel/archive/refs/heads/master.zip)

下载后解压，用浏览器打开 `showcase/Blitz-交互实验室.html`。点“亲自推一把”即可离线改变推力，比较四种方法怎样让滑块停稳。停靠实验只在模拟器里运行。

[共享世界模型与分支训练](FOUNDATION.zh-CN.md) · [模拟停靠与故障测试](EMBODIED.zh-CN.md) · [场景观察](SCENE.zh-CN.md) · [调用其他模型](PROVIDERS.zh-CN.md)

[中文对话、反馈纠错与视觉记忆](DIALOGUE.zh-CN.md) · [模拟杯的配对干预与决策成本](INTERVENTIONS.zh-CN.md)

已有本地权重时，运行 `python -m blitzmodel.dialogue --session runs/local-chat/last-request.json --memory runs/local-chat/feedback.sqlite`，输入「玻璃杯 5档 瓷砖」或「看第45段第19帧」。规划支持离线复算，中文写作可选接入独立的本地语言模型。

[从目标画面到八步动作](PLANNING.zh-CN.md)包含离线规划、重规划、拒答和可撤回的反馈训练。

[2026 年全项目对标](FRONTIER.zh-CN.md) · [实拍机器人视频的训练、重放与性能](VIDEO.zh-CN.md)

新增 [多步规划、五模态训练和并发实测](LAB.zh-CN.md) 与 [论文和实现对照](RESEARCH.zh-CN.md)。本机可直接运行工具，复现实验请按教程依次生成权重。

[训练教程](TRAINING.md) · [大白话讲代码](CODE_GUIDE.zh-CN.md) · [实验记录](EXPERIMENTS.md) · [运行时](runtime/README.md)

BlitzModel 同时学习读文字、观察当前状态、估计下一步动作和预测动作之后的变化。可以用本地文本训练，也可以加入有时间关系的图片、事件和动作记录。只提供文字时，训练器不会编造画面或动作。

**第一次使用**请打开[训练教程](TRAINING.md)。已有训练文件可直接跳到“用你自己的数据”。仓库附[共享模型参考权重与数据来源](showcase/model/README.md)，不含原始训练集、个人反馈或第三方大模型。

| 配置 | 可训练参数 | 用途 |
| --- | ---: | --- |
| [local](configs/blitz_local.yaml) | 1,367,302 | 单卡笔迹对照实验，两个动作 |
| [tiny](configs/blitz_tiny.yaml) | 12,057,876 | 文字和图像轨迹训练，16 个动作 |
| [base_1b](configs/blitz_base_1b.yaml) | 980,361,236 | 大显存设备上的扩展配置，尚未完成预训练 |

参数统计按可学习权重去重，排除了冻结教师。使用稀疏专家可以减少每次激活的专家数，所有专家的参数和训练状态仍需要存储。

在 3,169 条不同书写者来源的验证轨迹上，小配置预测下一步是否向右的准确率为 91.29%。简单延续上一步方向为 87.91%。同样训练 400 步，关闭 JEPA 后准确率也是 91.29%，后续运动的概率误差较大。详见[实验条件与局限](EXPERIMENTS.md)。

当前已验证单卡训练、缓存推理、续训、三步模拟规划、跨重启的经验修订与按候选动作估分。尚无通用语言预训练权重、长程规划、稳定的持续参数学习或 CloseCrab 实机接入。手写轨迹分数不能用于宣称通用智能、意识或世界排名。
