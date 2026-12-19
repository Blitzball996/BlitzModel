# 观察一张图片或一组连续照片

[场景观察入口](src/blitzmodel/scene.py)把可重复测量的像素变化单独列出。可选的视觉语言模型为每张图写一段描述，描述只作为待核实的猜测。

## 不加载模型也能比较前后变化

在仓库根目录运行。示例路径是本机已提取的机器人录像帧，可以换成自己的图片。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m blitzmodel.scene runs/language/local-sample/17.png runs/language/local-sample/18.png runs/language/local-sample/19.png
```

参数顺序就是时间顺序。每次可输入 1 至 64 张静态图，每张不超过 32 MiB、2500 万像素。程序按 EXIF 方向校正图像，缩放至 96×72 再比较。输出 `frames` 中各字段的含义如下。

| 字段 | 如何理解 |
| --- | --- |
| mean_rgb | 缩小后红、绿、蓝三个通道各自的平均值，范围 0 至 255 |
| change.mean_abs_rgb | 相邻两帧对应像素的三个通道绝对差取平均，再除以 255。第一帧的 change 为空 |
| change.changed_fraction | 三个通道的平均绝对差达到 16 的像素比例 |
| change.size_changed | 对比的两张图校正后尺寸是否不同 |
| semantics | unknown 表示没有语义判断，hypothesis 表示描述来自模型、尚未核实 |

本机示例中，第 17 帧到第 18 帧有 5.83% 的像素达到阈值，第 18 帧到第 19 帧有 4.43%。曝光、相机位置、缩放和场景本身都能影响帧差。不能仅凭帧差定位物体、判断运动原因或确认动作执行成功。模型逐帧处理，未在这里做跨帧对象跟踪。

## 启用本机视觉模型

复现实验使用 [SmolVLM-256M-Instruct 固定版本](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/tree/b9e4379657e1450d04d02eec8e345667265b0a00) 的两个 Q8 文件，共约 279 MB，权重未纳入仓库。主模型和视觉投影器必须配套。以下是本机文件的 SHA-256。

| 文件 | SHA-256 |
| --- | --- |
| SmolVLM-256M-Instruct-Q8_0.gguf | `2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65` |
| mmproj-SmolVLM-256M-Instruct-Q8_0.gguf | `7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd` |

```powershell
& $py -m blitzmodel.scene runs/language/local-sample/19.png --server "G:\Models\llama_cuda_12.4\llama-server.exe" --weights runs/scene/SmolVLM-256M-Instruct-Q8_0.gguf --mmproj runs/scene/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf --timeout 90
```

这条命令临时启动仅绑定回环地址的 4 线程 CPU 服务，退出时释放。llama.cpp 8508 处理此 GGUF 的原模板会遗漏图像标记。保留带 `SmolVLM` 的权重文件名，启动器会使用保留该标记的模板。模型调用前图片最长边缩至最多 1024 像素并重新编码为 PNG。

先做简单对照。两张 256×256 的纯色图配同一条提问 `Name only the main color in the picture.`，模型在红图上回答 Red，蓝图上回答 Blue。该对照只说明模型能区分这两个样本的主色。

实测第 19 帧尺寸为 96×72，平均 RGB 为 [117.306, 117.732, 119.266]。模型生成的英文描述称有三个人坐在椅子上，和桌面双臂机器人画面不符。这个例子验证了本机图文调用能完成，也暴露了小模型误识别的问题。不能把它的描述直接写成事实或据此执行设备控制。

为检查分辨率的影响，从本机 ALOHA cups 高机位原录像另取同一帧，保存在 `runs/scene/robot-full.png`。按零起点计数，第 45 段第 95 帧对应整段视频的第 18095 帧，时间戳 361.90 秒。原图为 640×480，按[视频预处理器](src/blitzmodel/cup_video.py)的 PyAV 方法缩回 96×72 后，与 `19.png` 每个像素完全相同。

只将上面命令的图片路径换成该原图，保留同一模型与默认提问 `Describe this scene in one short sentence.`，只运行一次。模型回答 “In this image, there is a glass object with a black background.” 它仍然漏掉两侧机械臂，且无法从图像确认玻璃材质。这个样本表明提高输入分辨率没有解决此次误识别，仅凭一帧无法估计模型的总体准确率。

## 同一张原图换用 Qwen3-VL 2B

使用 [Qwen3-VL-2B-Instruct 固定版本](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/tree/ea6a11058182570be6436b9a2e4ee7f7b49f908d) 的两份 Q8 文件，总计约 2.28 GB。已核对本机文件字节数和 SHA-256，权重保存在 `runs/scene`，不随仓库分发。

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| Qwen3-VL-2B-Instruct-Q8_0.gguf | 1,834,427,296 | `b7802e29f71a9e5b5e3f83f613df898a2204342dcea71a231ea501d481813c39` |
| mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf | 445,053,056 | `69066c8f279ec85ff48ab4059f6ebba0d2932ca57667f2bbdac7d9805bca9e7b` |

```powershell
& $py -m blitzmodel.scene runs/scene/robot-full.png --server "G:\Models\llama_cuda_12.4\llama-server.exe" --weights runs/scene/Qwen3-VL-2B-Instruct-Q8_0.gguf --mmproj runs/scene/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf --timeout 90
```

使用同一个 640×480 原图、同一条英文提问、同一套 CPU 服务和程序。首次回答为 “A robotic arm with two mechanical arms is positioned on a dark surface, holding a small, transparent object in the center.” 这次提到了两条机械臂、暗色桌面和中间的小物体。仅凭此图不能确认是否稳定夹持，描述中的结构关系也有歧义。

再单独启动一次，在同一命令末尾追加 `--prompt "图中有哪些可见物体？它们的相对位置如何？请用一句中文回答，看不清的部分请说不确定。"`。模型回答「图中可见两个机械臂，它们对称地分布在画面的左右两侧，中间夹着一个透明的球体，机械臂的相对位置是左右对称的。」左右位置与画面相符，球体和严格对称的说法没有充分证据。这是两次独立提问，使用同一张图片。结果只能说明本次更换现成模型后识别出了机械臂，不能证明整体准确率提高，也没有对 Blitz 自身权重做训练。

## 换成其他视觉模型

按[模型注册说明](PROVIDERS.zh-CN.md)在自己的配置中登记支持 `vision` 的模型，用 `--providers my-models.json --model 视觉模型别名` 替换本机启动参数。若主动选择远程 HTTPS 模型，还需明确添加 `--allow-remote`，处理后的图片和提示词将发送给该服务。此次未调用外部推理。

```python
from pathlib import Path
from blitzmodel.providers import Registry
from blitzmodel.scene import observe

registry = Registry.from_file("my-models.json")
result = observe([Path("before.jpg"), Path("after.jpg")], registry=registry, model="camera")
print(result["frames"][-1])
```

不传注册表时仍会计算像素指标。若模型请求超时、服务调用失败或未找到对应能力，单帧结果保留指标并给出 `reason`。启动文件缺失或图片损坏则报错。运行 `python -m pytest -q tests/test_scene.py` 可以复查顺序、变化、语义降级和投影器参数。
