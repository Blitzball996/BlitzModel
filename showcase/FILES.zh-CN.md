# BlitzModel 文件索引

[交付总览](README.md) · [文档](#文档) · [安装与配置](#安装与配置) · [Python 源码](#python-源码) · [实验记录](#实验记录) · [C++ 运行时](#c-运行时) · [Python 测试](#python-测试)

本页按用途列出提交 `eac350c` 跟踪的 **112 个文件**。表内路径从仓库根目录算起，点击可打开对应文件。`showcase/` 后续新增的交付物由同级 [交付总览](README.md) 单独标注。

第一次运行可先看中文项目首页和训练教程。想核对实验结论，可从实验记录找到原始指标，再查对应的评测程序。仓库内的配置和结果文件不含本机训练权重或原始数据集。

## 文档

### 入门与实验记录

| 文件 | 用途 |
| --- | --- |
| [`README.zh-CN.md`](../README.zh-CN.md) | 中文项目首页，汇总模型配置、可复现结果和能力边界。 |
| [`README.md`](../README.md) | 英文项目首页，附笔迹训练命令与 C++ 运行时入口。 |
| [`TRAINING.md`](../TRAINING.md) | 在 Windows 配置训练环境，准备数据，训练、续训并评估模型。 |
| [`CODE_GUIDE.zh-CN.md`](../CODE_GUIDE.zh-CN.md) | 从杯子示例追踪数据、模型、损失和权重更新之间的关系。 |
| [`EXPERIMENTS.md`](../EXPERIMENTS.md) | 记录笔迹预测的训练条件、基线与验证结果。 |
| [`FOUNDATION.zh-CN.md`](../FOUNDATION.zh-CN.md) | 说明共享主干如何学习不同任务，以及如何增添或单独更新任务分支。 |
| [`LAB.zh-CN.md`](../LAB.zh-CN.md) | 介绍杯子三步规划、笔迹预测、多模态识别和本机延迟实验。 |

### 感知、规划与对话

| 文件 | 用途 |
| --- | --- |
| [`VIDEO.zh-CN.md`](../VIDEO.zh-CN.md) | 用 ALOHA 实拍录像训练动作条件视频预测器，并比较回放误差与速度。 |
| [`PLANNING.zh-CN.md`](../PLANNING.zh-CN.md) | 给定目标图比较八步动作，解释拒答、重新规划和可撤回的反馈。 |
| [`INTERVENTIONS.zh-CN.md`](../INTERVENTIONS.zh-CN.md) | 用相同起点比较模拟杯子不同动作的破碎概率和决策代价。 |
| [`EMBODIED.zh-CN.md`](../EMBODIED.zh-CN.md) | 用二维滑块介绍闭环停靠、侧推纠偏和执行器卡住时的停机。 |
| [`SCENE.zh-CN.md`](../SCENE.zh-CN.md) | 说明如何测量一组图片的变化，并区分测量结果与视觉模型推测。 |
| [`DIALOGUE.zh-CN.md`](../DIALOGUE.zh-CN.md) | 演示中文离线对话、经验记录、修正与撤回。 |
| [`PROVIDERS.zh-CN.md`](../PROVIDERS.zh-CN.md) | 说明如何注册、选择和串联不同模型，配置服务地址与超时。 |

### 研究资料

| 文件 | 用途 |
| --- | --- |
| [`RESEARCH.zh-CN.md`](../RESEARCH.zh-CN.md) | 梳理研究来源，逐项说明代码采用的部分和未复现的内容。 |
| [`FRONTIER.zh-CN.md`](../FRONTIER.zh-CN.md) | 汇总各研究方向的公开对照、证据和当前缺口。 |

## 安装与配置

### 构建、依赖和持续集成

| 文件 | 用途 |
| --- | --- |
| [`pyproject.toml`](../pyproject.toml) | 定义 Python 包、基础与可选依赖，包含 Windows 语音脚本的打包设置。 |
| [`.github/workflows/validate.yml`](../.github/workflows/validate.yml) | 推送或创建拉取请求时，在 Ubuntu 运行 Python 测试，在 Windows 构建并测试 C++。 |
| [`.gitignore`](../.gitignore) | 排除虚拟环境、数据、运行目录、权重、数据库和本地构建产物。 |

### 模型与研究配置

| 文件 | 用途 |
| --- | --- |
| [`configs/blitz_local.yaml`](../configs/blitz_local.yaml) | 本地笔迹实验使用的小型网络，包含四层主干和两个专家。 |
| [`configs/blitz_tiny.yaml`](../configs/blitz_tiny.yaml) | 六层、四专家的训练配置，用于较小规模的多模态实验。 |
| [`configs/blitz_base_1b.yaml`](../configs/blitz_base_1b.yaml) | 约十亿参数的扩展配置，仅定义结构，未附预训练权重。 |
| [`configs/frontier.json`](../configs/frontier.json) | 按方向列出供版本核查的论文、模型和代码仓库标识。 |

### 调用示例

| 文件 | 用途 |
| --- | --- |
| [`configs/loop.json`](../configs/loop.json) | 对同一起点比较共享策略和开环控制，推演侧推前的备选动作，并测试卡住场景。 |
| [`configs/multimodel.json`](../configs/multimodel.json) | 组合看图、模拟停靠和可选的视觉描述中译步骤。 |
| [`configs/providers.example.json`](../configs/providers.example.json) | 注册一个本机回环地址上的文本模型，指定模型名、生成上限与超时。 |
| [`configs/scene-forecast.json`](../configs/scene-forecast.json) | 将首帧的颜色网格送入机器人分支预测，再用第二帧核对。 |
| [`configs/tools.json`](../configs/tools.json) | 批量调用笔迹识别、下一段画面预测和杯子规划工具。 |
| [`configs/visual_plan.json`](../configs/visual_plan.json) | 给出两组实拍录像编号与起始帧，用于离线视觉规划。 |

## Python 源码

### 序列主干与训练目标

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/__init__.py`](../src/blitzmodel/__init__.py) | 导出 BlitzConfig、BlitzModel、BlitzFoundation 和 JEPAObjective。 |
| [`src/blitzmodel/config.py`](../src/blitzmodel/config.py) | 定义并校验主干、注意力、专家与序列长度等参数。 |
| [`src/blitzmodel/model.py`](../src/blitzmodel/model.py) | 实现分组查询注意力、门控递归、稀疏专家和逐层推理缓存。 |
| [`src/blitzmodel/multimodal.py`](../src/blitzmodel/multimodal.py) | 编码图像位置，将不同观测压入固定数量的表示向量。 |
| [`src/blitzmodel/system.py`](../src/blitzmodel/system.py) | 将当前观测接入因果主干和策略，组合状态预测与语言输出。 |
| [`src/blitzmodel/jepa.py`](../src/blitzmodel/jepa.py) | 用指数移动平均更新教师网络，按动作预测未来潜在表示。 |
| [`src/blitzmodel/objectives.py`](../src/blitzmodel/objectives.py) | 汇总各监督位置的损失和计数，处理微批次间的归一化。 |

### 数据、训练与推理

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/data.py`](../src/blitzmodel/data.py) | 读取可定位的 UTF-8 文本和对齐的图像、事件及动作记录。 |
| [`src/blitzmodel/pendigits.py`](../src/blitzmodel/pendigits.py) | 将 UCI 手写数字坐标转换成轨迹样本，按书写者划分数据。 |
| [`src/blitzmodel/train.py`](../src/blitzmodel/train.py) | 运行单设备或分布式训练、验证、原子保存与断点恢复。 |
| [`src/blitzmodel/evaluate.py`](../src/blitzmodel/evaluate.py) | 在与原训练过程一致的留出语料上重新评估权重。 |
| [`src/blitzmodel/compare.py`](../src/blitzmodel/compare.py) | 对同一批验证记录做配对比较，加入运动延续基线。 |
| [`src/blitzmodel/infer.py`](../src/blitzmodel/infer.py) | 使用缓存生成文本，或在当前观测下为候选动作评分。 |
| [`src/blitzmodel/frontier.py`](../src/blitzmodel/frontier.py) | 查询指定的 arXiv、GitHub 和 Hugging Face 来源，检查版本变化。 |

### 共享世界模型与闭环控制

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/episodes.py`](../src/blitzmodel/episodes.py) | 将停靠、录像、笔迹和自定义数据统一为状态转移样本，校验分组并记录划分摘要。 |
| [`src/blitzmodel/unified.py`](../src/blitzmodel/unified.py) | 定义共享主干和各任务的编码、策略、状态转移及参数冻结规则。 |
| [`src/blitzmodel/world_train.py`](../src/blitzmodel/world_train.py) | 执行多任务联合训练或指定分支训练，测量状态误差与动作误差。 |
| [`src/blitzmodel/world_eval.py`](../src/blitzmodel/world_eval.py) | 复核训练与测试划分、重算指标、比对旧参数并回放五种停靠策略。 |
| [`src/blitzmodel/search.py`](../src/blitzmodel/search.py) | 在有限候选预算内推演动作序列，按目标误差选出方案。 |
| [`src/blitzmodel/embodied.py`](../src/blitzmodel/embodied.py) | 实现二维停靠模拟器、控制器、反馈检查和保护停机。 |

### 模拟杯子、笔迹与经验记忆

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/forecast.py`](../src/blitzmodel/forecast.py) | 构造杯子和笔迹实验，拟合多步预测器与二次逻辑回归基线。 |
| [`src/blitzmodel/rollout.py`](../src/blitzmodel/rollout.py) | 使用多预测头递推未来状态，结合风险、分歧与动作成本搜索。 |
| [`src/blitzmodel/decide.py`](../src/blitzmodel/decide.py) | 比较八条杯子动作方案，可按分差选择预测器并使用已有反馈。 |
| [`src/blitzmodel/interventions.py`](../src/blitzmodel/interventions.py) | 计算模拟器中的理论破碎概率，评估成对干预效应与规划后悔值。 |
| [`src/blitzmodel/experience.py`](../src/blitzmodel/experience.py) | 按对象在 SQLite 保存经验，支持证据修订和少样本概率校正。 |
| [`src/blitzmodel/episodic.py`](../src/blitzmodel/episodic.py) | 在有容量限制的键值记忆中按相似度检索，支持去重、遗忘与清空。 |

### 多模态与视频预测

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/grounding.py`](../src/blitzmodel/grounding.py) | 按时间和对象关联观测，处理缺失模态并进行联合对比学习。 |
| [`src/blitzmodel/align.py`](../src/blitzmodel/align.py) | 将笔迹、数字类别和 Windows 合成语音等输入对齐。 |
| [`src/blitzmodel/frames.py`](../src/blitzmodel/frames.py) | 用真实笔迹位移训练小型条件解码器，预测后续笔迹画面。 |
| [`src/blitzmodel/cup_video.py`](../src/blitzmodel/cup_video.py) | 获取指定版本的 ALOHA 杯子数据，将视频帧与控制记录按时间对齐。 |
| [`src/blitzmodel/stream.py`](../src/blitzmodel/stream.py) | 实现逐帧动作条件 RGB 预测和训练窗口损失。 |
| [`src/blitzmodel/video.py`](../src/blitzmodel/video.py) | 训练实拍视频预测器，在整段留出的录像上对比误差和运行性能。 |
| [`src/blitzmodel/replay.py`](../src/blitzmodel/replay.py) | 回放已记录的控制向量，或读取 JSON 动作序列驱动视频预测器。 |

### 视觉动作与规划

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/visuomotor.py`](../src/blitzmodel/visuomotor.py) | 由视觉历史和已发生的动作构造共享状态，预测动作块与未来视觉表示。 |
| [`src/blitzmodel/action_train.py`](../src/blitzmodel/action_train.py) | 训练视觉策略与正向、逆向预测器，评估目标和动作的匹配。 |
| [`src/blitzmodel/planner.py`](../src/blitzmodel/planner.py) | 从训练轨迹库提出候选，比较目标、筛选动作并生成离线预览。 |
| [`src/blitzmodel/recall.py`](../src/blitzmodel/recall.py) | 检索与历史和目标相近的训练示范，用验证集校准最后一个候选的混合权重。 |
| [`src/blitzmodel/adaptation.py`](../src/blitzmodel/adaptation.py) | 利用少量示范调整策略输出层，比较回放前后对旧场景的影响。 |
| [`src/blitzmodel/counterfactual.py`](../src/blitzmodel/counterfactual.py) | 交换同一时刻不同录像的动作块，测量潜状态变化和实际轨迹上的预测漂移。 |

### 应用、工具与模型连接

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/lab.py`](../src/blitzmodel/lab.py) | 中文交互控制台，支持模拟、看图、分支训练、动作比较和权重切换。 |
| [`src/blitzmodel/brain.py`](../src/blitzmodel/brain.py) | 执行调用方定义的多步任务，解析结果引用，连接原生推演与外部模型。 |
| [`src/blitzmodel/providers.py`](../src/blitzmodel/providers.py) | 注册可信回调或兼容接口，校验任务、输入输出、服务地址和超时。 |
| [`src/blitzmodel/tools.py`](../src/blitzmodel/tools.py) | 提供本地白名单工具，处理识别、帧预测、模拟杯子与视觉规划。 |
| [`src/blitzmodel/dialogue.py`](../src/blitzmodel/dialogue.py) | 解析中文规划请求，保存可重放输入并支持反馈修正和可选文本生成。 |
| [`src/blitzmodel/scene.py`](../src/blitzmodel/scene.py) | 按顺序测量图片及变化，可另行获取视觉模型描述。 |
| [`src/blitzmodel/local_server.py`](../src/blitzmodel/local_server.py) | 启停本机 CPU 版 llama.cpp 服务，检查就绪状态并回收子进程。 |

### 语音与性能

| 文件 | 用途 |
| --- | --- |
| [`src/blitzmodel/live.py`](../src/blitzmodel/live.py) | 管理可中断的本地流式对话、语音队列和可选麦克风输入。 |
| [`src/blitzmodel/speech.ps1`](../src/blitzmodel/speech.ps1) | 使用 Windows 语音组件进行短语自检或麦克风听写。 |
| [`src/blitzmodel/latency.py`](../src/blitzmodel/latency.py) | 测量推理输出和短语合成的实际耗时，按可用条件采集功耗。 |

## 实验记录

### 多任务、仿真与经验

| 文件 | 用途 |
| --- | --- |
| [`benchmarks/shared-world.json`](../benchmarks/shared-world.json) | 记录联合与单任务复评、分支扩展后的冻结参数核对和闭环停靠结果。 |
| [`benchmarks/embodied.json`](../benchmarks/embodied.json) | 记录标准停靠模拟中的控制策略、起始种子、成功与停止原因。 |
| [`benchmarks/stress_dock.py`](../benchmarks/stress_dock.py) | 按固定起点和侧推、阻力组合运行探索性停靠压力测试。 |
| [`benchmarks/stress-dock.json`](../benchmarks/stress-dock.json) | 保存上述压力测试的权重摘要、分组成功率、失败原因及失败种子。 |
| [`benchmarks/interventions.json`](../benchmarks/interventions.json) | 列出模拟杯子的理论风险、各策略选择、动作效应误差与后悔值。 |
| [`benchmarks/local.json`](../benchmarks/local.json) | 汇总杯子和笔迹多步预测、多模态对齐、帧解码及延迟实测。 |

### 视频、规划与来源

| 文件 | 用途 |
| --- | --- |
| [`benchmarks/robot-video.json`](../benchmarks/robot-video.json) | 记录机器人录像预测、动作变化对照、输出与延迟测量。 |
| [`benchmarks/visual-planning.json`](../benchmarks/visual-planning.json) | 汇总视觉动作训练、目标规划、错配目标对照与反馈更新实验。 |
| [`benchmarks/recall.json`](../benchmarks/recall.json) | 比较两个种子下加入示范检索前后的视觉规划结果。 |
| [`benchmarks/counterfactual.json`](../benchmarks/counterfactual.json) | 记录同时间动作交换敏感度和真实动作下的逐步误差，替代动作没有实拍标签。 |
| [`benchmarks/revisions.json`](../benchmarks/revisions.json) | 保存公开研究来源的检查时间、版本和核对状态。 |

## C++ 运行时

| 文件 | 用途 |
| --- | --- |
| [`runtime/README.md`](../runtime/README.md) | 给出 C++17 编译、测试和宿主程序集成说明。 |
| [`runtime/CMakeLists.txt`](../runtime/CMakeLists.txt) | 定义 CMake 构建目标、示例程序与 CTest 测试。 |
| [`runtime/include/blitz/runtime.hpp`](../runtime/include/blitz/runtime.hpp) | 声明适配器、观测、提案、回执和结果核验的宿主接口。 |
| [`runtime/src/runtime.cpp`](../runtime/src/runtime.cpp) | 实现候选路由、任务历史、待核验提案和回执检查。 |
| [`runtime/src/main.cpp`](../runtime/src/main.cpp) | 用本地回调演示运行时调用，无需外部模型或网络。 |
| [`runtime/tests/runtime_test.cpp`](../runtime/tests/runtime_test.cpp) | 测试候选路由、任务记忆、证据、回放防护和异常处理。 |

## Python 测试

### 训练、数据与研究来源

| 文件 | 用途 |
| --- | --- |
| [`tests/test_model.py`](../tests/test_model.py) | 检查配置、前向张量形状、初始损失及语言与 JEPA 目标。 |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | 检查数据边界、缓存、未来信息隔离、梯度、分布式采样和断点恢复。 |
| [`tests/test_unified.py`](../tests/test_unified.py) | 检查分割污染、旧分支保留、策略因果性、多模型组合、有限搜索与复评。 |
| [`tests/test_frontier.py`](../tests/test_frontier.py) | 检查来源白名单、版本变化和个别来源失败时的处理。 |

### 预测、控制与记忆

| 文件 | 用途 |
| --- | --- |
| [`tests/test_forecast.py`](../tests/test_forecast.py) | 检查杯子首次撞击、笔迹方向、经验修订、因果推演与模态对齐。 |
| [`tests/test_interventions.py`](../tests/test_interventions.py) | 检查理论干预概率、模拟样本分组、效应差和决策成本。 |
| [`tests/test_embodied.py`](../tests/test_embodied.py) | 检查停靠动力学、受扰恢复、异常保护和结果导出。 |
| [`tests/test_episodic.py`](../tests/test_episodic.py) | 检查记忆去重、容量上限、空查询与序列化恢复。 |
| [`tests/test_recall.py`](../tests/test_recall.py) | 检查混合精度记忆、遗忘、检索未命中和拒答时的候选处理。 |

### 图像、视频与视觉规划

| 文件 | 用途 |
| --- | --- |
| [`tests/test_action_world.py`](../tests/test_action_world.py) | 检查视觉输入隔离、训练对齐、可撤回更新和离线重规划。 |
| [`tests/test_aligned_swaps.py`](../tests/test_aligned_swaps.py) | 检查替换动作和目标是否来自不同录像的相同步骤。 |
| [`tests/test_scene.py`](../tests/test_scene.py) | 检查图片顺序、视觉描述的推测标记和模型失败后的测量保留。 |
| [`tests/test_stream.py`](../tests/test_stream.py) | 检查逐帧与批量推理一致性、动作生效时刻和训练窗口对齐。 |

### 对话、模型接口和语音

| 文件 | 用途 |
| --- | --- |
| [`tests/test_dialogue.py`](../tests/test_dialogue.py) | 检查请求重放、拒答、生成文本隔离以及反馈的纠正和撤回。 |
| [`tests/test_live.py`](../tests/test_live.py) | 检查并行队列、流式服务、中断恢复、二次模型导出和工具边界。 |
| [`tests/test_local_language.py`](../tests/test_local_language.py) | 检查流式响应完整性、总时限和本地服务子进程的清理。 |
| [`tests/test_providers.py`](../tests/test_providers.py) | 检查兼容接口映射、凭据隔离、远程授权、超时和无效输出。 |
