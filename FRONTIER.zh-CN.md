# BlitzModel 全项目对标

本轮核对日期为 2026 年 12 月 18 日。[37 项来源](configs/frontier.json)含论文、公开仓库和模型卡。[版本快照](benchmarks/revisions.json)用于追踪变化。下列项目是公开参照，未加载它们的权重做同台测试。发布时间、作者自报成绩、实际可复现能力分开看。未发布的模型不参与排行。

## 能力与证据

| 方向 | 采用的公开参照 | 当前交付与同台比较仍缺的证据 |
| --- | --- | --- |
| 世界理解与评测 | [WorldAA](https://arxiv.org/abs/2612.13258)、[配套评测框架](https://github.com/MassLab-SII/WorldAAKit)、[V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) | 按观测、状态转移、动作选择和结果预测分别计分。已完成小型模拟规划和真实录像预测，未跑 WorldAA 协议与视频问答 |
| 长时记忆与空间一致性 | [Nostos](https://arxiv.org/abs/2612.04759)、[EVOKE](https://arxiv.org/abs/2608.13546)、[Echo-Infinity](https://arxiv.org/abs/2606.04527)、[Matrix-Game 3.5](https://arxiv.org/abs/2608.29910) | 保留参考图与定长空间状态，增加关闭递归记忆的对照。当前没有位姿、三维地图、返回旧地点或长时间遮挡后的物体重识别测试 |
| 实时视频与动作 | [WorldPlay2](https://arxiv.org/abs/2609.35560)、[Causal Forcing++](https://arxiv.org/abs/2605.15141)、[Helios](https://arxiv.org/abs/2603.04379)、[Vidu S2](https://arxiv.org/abs/2609.11638) | 逐帧接收 14 维命令，训练时反馈自己的预测，支持中途切换。采用卷积、位移场和残差，没有扩散蒸馏或通用文生视频。Helios 的论文使用 H100，分辨率和任务都与本机不同 |
| 具身操作与闭环 | [UNITAS](https://arxiv.org/abs/2610.12099)、[OmniDreams 与 FlashDreams](https://github.com/NVIDIA/flashdreams) | 录像给定命令，模型预测结果。下一步应测未知物体、跨摄像头和闭环任务成功率。没有操作真实机器人 |
| 语音对话 | [AmphionLive](https://github.com/AmphionTeam/AmphionLive)、[MoshiRAG](https://github.com/kyutai-labs/moshi-rag)、[Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) | Windows 语音和本地模型服务分离，验证了取消已连接的流式请求。仍缺真人双讲、回声消除、抢话误触率和端到端语音首响 |
| 音画联合生成 | [SenseNova-Realita](https://github.com/OpenSenseNova/SenseNova-Realita)、[OmniForcing](https://arxiv.org/abs/2603.11647) | 分离式并发基准。未训练音画联合解码器，未验证口型同步和说话人的长期一致性 |
| 语言主干与写作 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)、[Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 可切换的稠密或稀疏专家、混合序列层、语言训练器和本地流式客户端。未完成通用预训练及中英文盲评。不能用笔迹首字节时间代表对话 |
| 图像理解与生成 | [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)、[BAGEL](https://github.com/ByteDance-Seed/Bagel) | 本地已训练数字识别和笔迹预测。尚缺开放词汇图文配对、编辑验证、提示遵循和同分辨率生图延迟 |
| 长期知识与持续学习 | [DolphinBench](https://github.com/mem0ai/dolphinbench)、[Hermit](https://github.com/Infini-AI-Lab/hermit)、[Avalanche](https://github.com/ContinualAI/avalanche)、[Titans](https://arxiv.org/abs/2501.00663) | 可追踪证据的本地记忆和少量反馈校准。两组实验收益不稳定。还需测跨会话矛盾覆盖、旧任务遗忘率、错误写入和撤回 |
| 工具与多步决策 | [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)、[AWS UAEF](https://github.com/awslabs/uaef)、[递归推理](https://github.com/seal-rg/recurrent-pretraining) | 八种模拟方案、可选二次模型、工具白名单和 C++ 独立回执检查。尚缺真实外部服务、CloseCrab 闭环和多轮任务验收 |
| 吞吐和推理成本 | [vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang)、[Kimi Linear](https://github.com/MoonshotAI/Kimi-Linear) | 已有增量缓存、分组查询、门控递归和分流执行。未实现分页 KV、连续批处理、专用稀疏内核或推测解码，未做同参数同数据的跨引擎对比 |

## 如何更新

```powershell
Set-Location G:\CMakePJ\BlitzModel
$py = ".\.venv\Scripts\python.exe"
& $py -m blitzmodel.frontier
& $py -m blitzmodel.frontier --domain world --out runs/world-revisions.json
```

命令只读取登记来源的公开元数据。GitHub 追踪默认分支提交，Hugging Face 追踪模型 revision，arXiv 追踪摘要指纹。变化记录为 changed，首次出现为 new，失败为 unavailable。摘要未变时正文修订可能漏检，默认分支变动也可能只是文档更新。新增研究需要人工审核后加入清单。检查器不会下载或执行第三方模型，也不会静默覆盖参考快照。

## 判断进展

先固定测试集、资源、分辨率、批量、外部工具权限与任务要求，再并列报告质量、首响应、持续吞吐和能耗。外部服务应单独列账。当前可审查的证据有[实拍视频](VIDEO.zh-CN.md)、[多任务实验](LAB.zh-CN.md)和[原始架构对照](RESEARCH.zh-CN.md)。不同架构的潜在收益仍需同预算复验。
