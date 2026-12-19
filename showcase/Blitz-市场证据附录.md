# Blitz 市场证据附录

**资料截止 2026 年 12 月 19 日**　覆盖可玩世界与交互视频、视频创作、机器人、电脑与手机操作、长期记忆、本地推理六个方向。

**可核对的结论**　可玩世界有短期吸引大量体验者的先例，创作工具已有按产品披露的收入，办公助手有实际使用数据。中文视频样本中，同一款手机助手的两条实测相隔一天发布，累计播放相差约 2,052 倍。仅凭题材无法推断首发传播规模。

| 章节 | 证据能回答的问题 | 主要限制 |
| --- | --- | --- |
| 一、22 条 B 站视频 | 哪些内容获得播放、点赞和收藏 | 未知独立观众数、曝光分母和投放费用 |
| 二、24 个 GitHub 仓库 | 开发者在哪些项目留下了公开关注或派生记录 | 同一账号可能关注多个仓库，无法推算用户量 |
| 三、产品使用与收入 | 哪些产品披露过试用、活跃或营收 | 产品总量无法拆成单项功能贡献 |
| 四、技术与商业边界 | 实验成功率、硬件条件、用户回落与成本假设 | 需要用 Blitz 自己的试验衡量效果 |

## 一、B 站单条视频记录

2026-12-19 读取 B 站公开视频页。按产品名与功能检索，挑选同一产品、同一账号、相近日期及可核对原始计数的案例。发布日期按北京时间换算。各表保留页面累计数，标题简写，点击即可打开原页。千播收藏为收藏人数除以播放量再乘 1,000，保留一位小数。

### 同一款手机助手与同一位创作者

| 发布日 | 账号 | 视频原页（标题简写） | 秒 | 播放 | 点赞 | 收藏 | 转发 | 千播收藏 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-09-14 | 秋芝2046 | [豆包手机助手实测](https://www.bilibili.com/video/BV1RjYB6DEYZ/) | 438 | 1,050,588 | 20,683 | 6,350 | 1,097 | 6.0 |
| 2026-09-15 | AppSo | [豆包手机助手实测](https://www.bilibili.com/video/BV187e76WEZj/) | 170 | 512 | 11 | 5 | 2 | 9.8 |
| 2026-10-12 | 秋芝2046 | [Agent 视觉创作全流程](https://www.bilibili.com/video/BV1Nyp96pEGD/) | 964 | 600,604 | 12,433 | 17,261 | 1,702 | 28.7 |

秋芝2046 的手机助手实测播放量约为其视觉创作教程的 1.75 倍。按未舍入的计数计算，教程每千播放收藏约为手机助手实测的 4.75 倍。播放和收藏得出了不同排序，二者都无法反映有多少人实际安装或付费。

### 品牌账号的发布样本

| 发布日 | 账号 | 视频原页（标题简写） | 秒 | 播放 | 点赞 | 收藏 | 转发 | 千播收藏 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-09-07 | Unitree宇树科技 | [世界模型驱动机器人格斗](https://www.bilibili.com/video/BV1A5bK6FEwb/) | 39 | 491,877 | 11,409 | 1,431 | 1,330 | 2.9 |
| 2026-09-10 | Unitree宇树科技 | [通用人形基础模型开源](https://www.bilibili.com/video/BV1EiYT6qELn/) | 169 | 1,039,265 | 9,330 | 2,630 | 1,475 | 2.5 |
| 2026-09-14 | 豆包 | [豆包手机助手消费者版](https://www.bilibili.com/video/BV11AY961E2o/) | 626 | 499,508 | 29,005 | 4,190 | 2,808 | 8.4 |
| 2026-09-28 | 可灵AI | [全能班底，你和可灵（可灵 4.0）](https://www.bilibili.com/video/BV1sQaL6vEWD/) | 114 | 3,977 | 99 | 33 | 51 | 8.3 |
| 2026-10-22 | XGIMI极米投影 | [极米记得可穿戴记忆产品](https://www.bilibili.com/video/BV1bPnp6hEJZ/) | 189 | 34,198 | 105 | 100 | 47 | 2.9 |

按页面上的账号名称归类。前四条均发布于 2026 年 9 月，另列 10 月的记忆硬件。宇树同一账号中，基础模型开源片的播放约为格斗片的 2.11 倍，点赞却更少。格斗片同时涉及机器人和世界模型，豆包也同时介绍任务执行与记忆，无法将互动量归因于单一功能。

### 同一账号的六条短视频

| 发布日 | 账号 | 视频原页（标题简写） | 秒 | 播放 | 点赞 | 收藏 | 转发 | 千播收藏 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-03-31 | EverAI酱 | [智谱 AutoGLM](https://www.bilibili.com/video/BV1esZpYMEuC/) | 62 | 217 | 5 | 3 | 2 | 13.8 |
| 2025-05-26 | EverAI酱 | [可灵 2.1 大师版](https://www.bilibili.com/video/BV1EGjUz4EBA/) | 80 | 5,218 | 71 | 64 | 29 | 12.3 |
| 2025-08-06 | EverAI酱 | [谷歌 Genie 3](https://www.bilibili.com/video/BV1wVtwz8Ek6/) | 54 | 645 | 17 | 7 | 4 | 10.9 |
| 2025-12-19 | EverAI酱 | [混元 WorldPlay 实测](https://www.bilibili.com/video/BV1RtqDBdE5u/) | 45 | 7,446 | 170 | 122 | 56 | 16.4 |
| 2026-01-18 | EverAI酱 | [PixVerse R1 实测](https://www.bilibili.com/video/BV1YKkxBYE8M/) | 99 | 1,447 | 40 | 44 | 7 | 30.4 |
| 2026-06-18 | EverAI酱 | [阿里 HappyOyster 实测](https://www.bilibili.com/video/BV1vAjP61Ea2/) | 84 | 1,458 | 41 | 45 | 16 | 30.9 |

四条涉及交互世界的内容分别介绍 Genie 3、WorldPlay、PixVerse R1 及 HappyOyster，播放量从 645 到 7,446，中位数为 1,452.5。可灵 2.1 测试的播放超过其中三条。发布时间横跨一年多，账号规模、内容形式和产品热度可能变化，样本不能代表整个品类。

### 科普、实测与教程

| 发布日 | 账号 | 视频原页（标题简写） | 秒 | 播放 | 点赞 | 收藏 | 转发 | 千播收藏 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-08-26 | 动动枪DongDongGun | [世界模型可以玩游戏了？](https://www.bilibili.com/video/BV1SY8965EWe/) | 486 | 331,027 | 12,275 | 3,953 | 315 | 11.9 |
| 2026-09-24 | 设计师言炎 | [PixVerse R2 互动视频](https://www.bilibili.com/video/BV13shZ6cEwb/) | 162 | 963 | 9 | 20 | 8 | 20.8 |
| 2026-09-02 | 量子位Daily | [Atlas 世界模型](https://www.bilibili.com/video/BV1n8tJ6aERx/) | 89 | 59,804 | 955 | 960 | 596 | 16.1 |
| 2026-09-29 | AIlazy俊 | [Hindsight 记忆实测](https://www.bilibili.com/video/BV1f4aJ6MEeX/) | 474 | 6,307 | 123 | 223 | 30 | 35.4 |
| 2026-09-30 | 锋奈徳 | [Hindsight 本地记忆](https://www.bilibili.com/video/BV1RAad68ECk/) | 309 | 639 | 15 | 22 | 1 | 34.4 |
| 2026-08-22 | 杰森的效率工坊 | [Basic Memory 长期记忆教程](https://www.bilibili.com/video/BV1QN8C6XE9A/) | 909 | 30,253 | 855 | 2,628 | 253 | 86.9 |
| 2026-07-30 | Anson-樱与晓 | [自制记忆伙伴](https://www.bilibili.com/video/BV1bR3x6DErW/) | 147 | 15,566 | 686 | 1,101 | 38 | 70.7 |
| 2025-12-10 | 阿众的工具库 | [开源手机助手复现](https://www.bilibili.com/video/BV1EJmtBcEDV/) | 143 | 24,209 | 663 | 1,110 | 182 | 45.9 |

**核对方法**　从各原页的 `description` 读取视频播放量、点赞数、收藏人数、转发人数和视频作者，从 `video:release_date` 和 `video:duration` 读取发布时间及时长。页面缓存和计数会更新。以上案例未按发布后相同天数截取，也未控制账号粉丝、付费投放、推荐量与完播率。抖音和视频号没有取得与本表同口径的单条播放记录，未合并统计。

## 二、GitHub 开发者关注样本

采样时间为 **2026-12-19 11:32:57 至 11:35:46 UTC**，对应北京时间 19:32:57 至 19:35:46。每组各取 4 个公开仓库，逐项链接和时刻见下表。组内按 Star 降序列出。Star 与 Fork 中位数分别按各自排序后居中的两个数取平均。

| 方向 | Star 中位数 | Fork 中位数 | Star 范围 |
| --- | ---: | ---: | ---: |
| 电脑、浏览器与手机操作 | 54,348.5 | 5,021 | 26,810～123,883 |
| 世界模型与表征学习 | 4,029 | 448.5 | 1,650～12,646 |
| 视频生成 | 15,577.5 | 2,148.5 | 11,769～20,284 |
| 机器人学习与仿真 | 11,974.5 | 3,389 | 7,426～29,566 |
| 长期记忆 | 29,724.5 | 3,100 | 1,825～70,711 |
| 本地推理与计算框架 | 87,038.5 | 12,087.5 | 23,530～190,694 |

**解释范围**　Star 记录用户对仓库的标星，Fork 统计派生仓库。二者均无法换算为活跃开发者、独立安装、终端用户或收入。研究代码、通用框架和应用仓库的受众不同。创建日早晚、组织知名度、同系列多仓库及历史积累也会影响计数。每组 4 个案例属于定向抽样，不能据此估计市场份额或总体排名。

| 方向 | 仓库 | 创建日 | Star | Fork | 采样时刻 UTC |
| --- | --- | --- | ---: | ---: | ---: |
| 电脑、浏览器与手机操作 | [browser-use/browser-use](https://github.com/browser-use/browser-use) | 2024-10-31 | 123,883 | 13,905 | 11:32:57 |
| 电脑、浏览器与手机操作 | [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter) | 2023-07-14 | 69,095 | 5,957 | 11:32:57 |
| 电脑、浏览器与手机操作 | [bytedance/UI-TARS-desktop](https://github.com/bytedance/UI-TARS-desktop) | 2025-01-19 | 39,602 | 4,085 | 11:32:57 |
| 电脑、浏览器与手机操作 | [zai-org/Open-AutoGLM](https://github.com/zai-org/Open-AutoGLM) | 2025-12-08 | 26,810 | 4,079 | 11:32:57 |
| 世界模型与表征学习 | [NVIDIA/cosmos](https://github.com/NVIDIA/cosmos) | 2024-12-30 | 12,646 | 994 | 11:33:10 |
| 世界模型与表征学习 | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | 2025-04-25 | 5,029 | 612 | 11:33:10 |
| 世界模型与表征学习 | [Tencent-Hunyuan/HunyuanWorld-1.0](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0) | 2025-07-18 | 3,029 | 285 | 11:33:10 |
| 世界模型与表征学习 | [Tencent-Hunyuan/HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay) | 2025-12-10 | 1,650 | 150 | 11:33:11 |
| 视频生成 | [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) | 2025-07-28 | 20,284 | 2,870 | 11:33:22 |
| 视频生成 | [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) | 2025-02-25 | 17,749 | 4,305 | 11:33:22 |
| 视频生成 | [zai-org/CogVideo](https://github.com/zai-org/CogVideo) | 2022-05-29 | 13,406 | 1,427 | 11:33:23 |
| 视频生成 | [Lightricks/LTX-Video](https://github.com/Lightricks/LTX-Video) | 2024-11-20 | 11,769 | 1,308 | 11:33:23 |
| 机器人学习与仿真 | [huggingface/lerobot](https://github.com/huggingface/lerobot) | 2024-01-26 | 29,566 | 6,289 | 11:33:36 |
| 机器人学习与仿真 | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | 2024-10-21 | 15,048 | 2,716 | 11:33:36 |
| 机器人学习与仿真 | [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab) | 2022-11-16 | 8,901 | 4,062 | 11:35:46 |
| 机器人学习与仿真 | [openvla/openvla](https://github.com/openvla/openvla) | 2024-06-13 | 7,426 | 889 | 11:33:37 |
| 长期记忆 | [mem0ai/mem0](https://github.com/mem0ai/mem0) | 2023-06-20 | 70,711 | 8,472 | 11:33:49 |
| 长期记忆 | [getzep/graphiti](https://github.com/getzep/graphiti) | 2024-08-08 | 33,678 | 3,493 | 11:33:49 |
| 长期记忆 | [letta-ai/letta](https://github.com/letta-ai/letta) | 2023-10-11 | 25,771 | 2,707 | 11:33:50 |
| 长期记忆 | [langchain-ai/langmem](https://github.com/langchain-ai/langmem) | 2025-01-21 | 1,825 | 215 | 11:33:50 |
| 本地推理与计算框架 | [ollama/ollama](https://github.com/ollama/ollama) | 2023-06-26 | 190,694 | 19,710 | 11:34:03 |
| 本地推理与计算框架 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 2023-03-10 | 139,826 | 27,425 | 11:34:03 |
| 本地推理与计算框架 | [tinygrad/tinygrad](https://github.com/tinygrad/tinygrad) | 2020-10-18 | 34,251 | 4,465 | 11:34:05 |
| 本地推理与计算框架 | [mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) | 2023-04-29 | 23,530 | 2,196 | 11:34:05 |

## 三、产品使用与收入

### 首次试用与创作工具

- 2024-12-19，Decart 在[公司新闻稿](https://news.pressrelease.com/news/decart-raises-32m-to-pioneer-real-time-generative-ai-22489250)中称，Oasis 上线三天多达到首个 100 万独立用户，相关社交内容获得数亿次播放。[CTech 于 2025-04-30 的采访报道](https://www.calcalistech.com/ctechnews/article/6rn7vscw2)确认其为免费体验。两条来源描述同一次发布。独立用户和播放量为企业口径，未披露去重方法、留存或付费率。
- 快手于 2026-01-13 发布[可灵 AI 年化收入运行率公告](https://ir.kuaishou.com/zh-hans/news-releases/news-release-details/kelingainianhuashouruyunxingluzai2025nian12yueda24yimeijin/)。截至 2025 年 12 月，可灵全球创作者超过 6,000 万，累计生成超过 6 亿条视频，当月收入超过 2,000 万美元。累计创作者、生成量和当月付费人数是三个口径，没有公开足够信息计算付费率。
- 快手于 2026-05-27 发布[2026 年一季度未经审计财报](https://ir.kuaishou.com/news-releases/news-release-details/kuaishou-technology-announces-first-quarter-2026-unaudited)。可灵当季收入超过 6.5 亿元人民币，同比增长超过 300%。这是创作产品整体的实际营收口径。未拆分实时互动部分、成本或利润。
- Google 于 2025-11-25 发布 [Flow 视频编辑更新](https://blog.google/innovation-and-ai/models-and-research/google-labs/flow-refine-videos/)，称自 5 月上线累计生成视频超过 5 亿条。2026-02-25 的 [Flow 新版公告](https://blog.google/innovation-and-ai/models-and-research/google-labs/flow-updates-february-2026/) 则为图片和视频合计超过 15 亿件。口径改变，无法据此计算视频产量增长率。

### 办公代理、长期记忆与本地模型

| 日期与出处 | 可核对的数字或现象 | 不能从中推出什么 |
| --- | --- | --- |
| 2026-12-15，[OpenAI Enterprise Signals](https://openai.com/signals/enterprise-data/) 与[同期分析](https://openai.com/index/enterprise-ai-in-2027/) | 2026-11-15 至 21 日，在使用强度最高 10% 和中间 10% 的企业中，至少 3 天使用浏览器或电脑操作工具的周活用户占比分别为 15% 和 2%。分组依据是每位活跃用户的输出词元数。 | 仅覆盖符合条件的 OpenAI 企业客户，存在选择效应。不可外推到全部企业，也不能把所有代理任务都计作界面操作。 |
| 2026-12-01，QuestMobile [中国办公 AI Agent 行业研究报告](https://www.questmobile.com.cn/research/report/2127325080446926850/) | 2026 年 10 月中国 AI 效率办公各应用形态合计月活 1.93 亿，较 7 月增长 84.4%。 | 包含多类办公入口，未给出可直接用于本项目的跨应用唯一 GUI 用户数、付费数。 |
| 2026-11-18，腾讯 [2026 年第三季度业绩公告](https://www.tencent.com/wp-content/uploads/2026/11/E700_3Qresults.pdf#page=3) | 腾讯披露 WorkBuddy 日活超过 1,000 万。 | 涵盖多种功能，无法单独推算有多少人在用屏幕操作、按任务付费，或做过跨天复用。 |
| 2026-03-19，阿里巴巴 [Alibaba Reports Solid Progress in AI + Cloud](https://www.alibabagroup.com/en-US/document-1971445322303406080) | 公司称千问在春节期间促成近 2 亿笔订单，含购物、出行及娱乐等。同期披露 Qwen 家族截至 1 月 21 日在 Hugging Face 累计下载超过 10 亿次。 | 订单有生态服务集成支持，不能当成纯视觉点击成功次数或订阅收入。模型下载不能当成用户数。 |
| 2026-06-04，OpenAI [Dreaming](https://openai.com/index/chatgpt-memory-dreaming/) | 记忆系统设计面向数亿规模的用户，免费版新记忆方案的服务计算需求约降至原先五分之一。 | 未给出可归因于记忆功能的新增用户、付费率或次周留存。 |
| 2026-05-20，预印本 [MemConflict](https://arxiv.org/abs/2605.20926) | 评测 6 套长期记忆系统。检索支持证据与最后答对可能脱节，长历史、干扰和隐含查询会加大难度。 | 功能测试不能证明市场需求。适合指导测试改口、撤回、偏好冲突、跨天纠错。 |
| 2026-08-20，Google [Inside the Gemmaverse](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-one-billion-downloads/) | Gemma 全家族累计下载超过 10 亿次。 | 统计跨模型、跨部署环境，包含云端和开发用途。 |
| 2026-12-19 读取，[Google AI Edge Gallery 商店页](https://play.google.com/store/apps/details?hl=en_US&id=com.google.ai.edge.gallery)，页面标注应用更新于 2026-12-16 | Google Play 显示下载档位为 100 万次以上，支持下载模型后本地推理。 | 这是商店下载量级，未披露成功加载率、月活、付费和不同设备占比。 |
| 2026-12-19 读取，[Hugging Face 模型下载统计规则](https://huggingface.co/docs/hub/models-download-stats) | 特定文件的 GET 和 HEAD 请求均可计入下载。 | 不能用模型下载次数代表独立开发者数、实际安装数或真实运行时长。 |

## 四、技术与商业边界

### 已公开的能力与对应条件

- Google 在 2026-11-18 的 [Project Genie 新版公告](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/genie-4-now-available-project-genie/)中公布实时文字改世界、原生声音和社区作品展示，先向符合条件的 Ultra 订阅者推出。订阅入口只能证明该功能被打包，独立付费意愿仍未知。
- 爱诗科技于 2026-04-01 推出 [PixVerse R1 共享世界和个性化数字人](https://pixverse.ai/zh/blog/pixverse-updates-r1-real-time-world-model)，2026-09-22 公布 [R2 与实时游戏引擎](https://pixverse.ai/zh/blog/pixverse-introduces-r2-real-time-world-model)。企业所称超过 1.5 亿用户覆盖整个平台，R2 单独用户量未披露。
- Skywork 的 [Matrix-Game 4.0 发布日志](https://github.com/SkyworkAI/Matrix-Game/blob/main/README.md)于 2026-10-16 公布 [5070 Ti 与 5080 推理配置](https://github.com/SkyworkAI/Matrix-Game/blob/main/Matrix-Game-4/README.md)。游戏引擎负责输入与物理，模型渲染。固定提示词配合 SageAttention，RTX 5070 Ti 上 864×480 模型稳态吞吐约每秒 58 帧，排除视频输入输出。不能外推到 RTX 4070 SUPER 或完整交互延迟。这也说明仅做引擎加神经渲染已有开源竞争。
- 2026-07-22 发布在 arXiv 的 [HOST 机器人单次示范学习预印本](https://arxiv.org/abs/2607.20033)报告在双臂平台对 50 项新任务各试 20 次，单条人类示范视频平均 29 秒完成技能获取，平均成功率 62%。实验使用了预训练模型、相机与双臂平台。单次示范仅指为每项新技能提供的一段人类视频。
- 国际机器人联合会于 2026-09-24 公布 [World Robotics 2026](https://ifr.org/ifr-press-releases/news/five-million-robots-now-operate-in-factories-globally)。2025 年全球在用工业机器人约 500 万台，中国当年新增约 35.4 万台。说明有部署基础，无法推算有多少设备采用单次示范学习。
- 截至 2026-12-19，[豆包 SAEP 开发文档](https://o.doubao.com/SAEP_Protocol/saep-access-documentation)说明第三方应用可以限制具体页面和操作。桌面或手机助手的任务成功率应注明操作权限与允许的应用范围。

### 用户回落与服务成本

- [《华尔街日报》2026-04-05 转载版，第 4 页](https://www.tovima.com/wp-content/uploads/2026/04/03/WSJ_050426_.pdf#page=4)援引 Similarweb 估计，Sora 全球用户数由上线后约 100 万的峰值回落至不足 50 万。原文未说明活跃统计周期，不能标作日活或月活。[OpenAI 发布页](https://openai.com/index/sora-2/)原发于 2025-09-30，后注明 Sora 产品于 2026-04-26 停止提供。上述信息无法确定停运原因。
- [TechCrunch 于 2023-02-13 报道的 Apptopia 数据](https://techcrunch.com/2023/02/13/the-ai-photo-app-trend-has-already-fizzled-new-data-shows/)显示，包含 Lensa、Remini、美图等的一组照片应用从 2022 年 12 月中旬单日约 430 万下载、约 180 万美元内购支出，回落至次年 2 月 12 日的约 95.2 万下载和 50.7 万美元支出。跨度近两个月。这里衡量的是一组应用的下载与内购估值，无法解释单个产品用户的留存。
- [Decart 对优化栈的说明](https://decart.ai/optimization-engine)在 2026-12-19 读取时宣称充分利用算力可将实时视频生成降到每秒 0.01 美元。若仅用这个数字做敏感性演算，1 万人各生成 60 秒就需 6,000 美元，这项算例未另计闲置、重试和分发费用。这是厂商给出的特定条件与假设流量相乘，无法当成本机费用、Oasis 账单或可购买报价。

**用于决策时**　建议在同一渠道和相同预算下，分别记录每千次曝光带来的成功体验人数、分享带来的新增体验者、七天内主动复用及每次成功的服务成本。现有公开资料没有提供跨六个方向的统一实验，无法据此估计 Blitz 的传播概率。
