# 让不同模型共用一个调用入口

先在 [配置示例](configs/providers.example.json) 中核对本机端口和服务器公布的模型名。示例假设本机已有监听 8080 端口的兼容服务。加载配置只登记能力，不会联网探测模型，也不会启动程序。

```python
from blitzmodel.providers import Registry

registry = Registry.from_file("configs/providers.example.json")
print(registry.capabilities())
answer = registry.invoke("text", {"prompt": "写一句今天的实验记录"}, model="qwen")
print(answer["text"])
```

`name` 是本机别名，`model` 是服务端模型名。每个模型的 `tasks` 只填它真正支持的能力。省略调用时的 `model` 会按登记顺序使用第一个能做这项任务的本地模型。指定不兼容的模型会报错。结果始终带有 `model` 和 `task`，调用失败不会自动换模型或发往云端。

| 任务 | 输入字段 | 协议路径 | 输出字段 |
| --- | --- | --- | --- |
| text | prompt | /v1/chat/completions | text |
| vision | prompt、image | /v1/chat/completions | text |
| embedding | prompt | /v1/embeddings | embedding 浮点数组 |
| image | prompt | /v1/images/generations | image 和 mime |

图片字段是 PNG 或 JPEG 文件的纯 base64，编码后最多 8 MiB，最多 1677 万像素。只接受返回 `b64_json` 的生图服务，不会下载返回的链接。图文输入会在内部构造成 data URL。映射依据见 [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create)、[Embeddings](https://platform.openai.com/docs/api-reference/embeddings/create) 和 [Images](https://platform.openai.com/docs/api-reference/images/create)。服务需要支持相应的非流式请求和参数。

## 没有常驻服务时

使用已安装的 llama.cpp 和本机权重，以下路径应改成自己的可信文件。程序退出时会释放自己启动的子进程。

```python
from blitzmodel.providers import Registry
from blitzmodel.local_server import llama_server

with llama_server(r"D:\llama\llama-server.exe", r"D:\models\qwen2.5-1.5b-instruct-q5_k_m.gguf") as port:
    r = Registry()
    r.register_openai("qwen", tasks=["text"], model="blitz-local",
                      base_url=f"http://127.0.0.1:{port}/v1", max_tokens=48, timeout=45)
    print(r.invoke("text", {"prompt": "写一条观察记录，桌上放着蓝色杯子。"}))
```

实测 llama.cpp 8508 和 Qwen2.5-1.5B-Instruct Q5_K_M 可在本机 CPU 生成中文。图文测试见[场景观察](SCENE.zh-CN.md)。嵌入和图片生成仅通过本机模拟 HTTP 测试，没有验证真实模型的效果。运行 `python -m pytest -q tests/test_providers.py` 可复查请求格式、超时及拒绝边界。

[多模型示例](configs/multimodel.json)中的 `summary` 只接收第一张图的视觉描述，输出未经核实的中文译文。此前把图像描述与独立模拟结果一起交给小模型时，它曾误称图中的机械臂已成功停靠。现在模拟结果单独保存在 `experiment` 字段。判断二维滑块是否停稳及使用了多少步，请直接读取 `experiment.success` 和 `experiment.steps`。译文仍可能有误，模拟结果也不能证明真实机械臂完成了动作。

## 接自己的 Python 模型

```python
def classify(task, payload):
    return {"label": my_model.predict(payload["values"])}

registry.register("my-classifier", ["classify"], classify, timeout=2)
print(registry.invoke("classify", {"values": [1.2, 3.4]}))
```

回调由可信应用代码注册，需返回 JSON 字典。自定义任务由回调检查字段及副作用。配置不能加载 Python 代码。这个接口没有为回调提供沙箱，不能把不受信任的脚本当模型运行。

每个别名一次只处理一个请求，默认 30 秒，最高 300 秒。超时抛出 `TimeoutError`，占用中或响应无效抛出 `RuntimeError`，输入或能力不匹配抛出 `ValueError`。已超时的 Python 回调可能继续在后台运行，直到返回前同一别名都会拒绝新请求，其他别名仍可用。需要强制中止的模型应放到独立进程。

## 远程服务的开关

默认接受回环地址。远程需要操作者在可信配置中写明 HTTPS 服务的 `base_url`（以 `/v1` 结束），在加载配置时指定 `allow_remote=True`，调用时再明确指定别名。需要鉴权时只配置 `api_key_env`，值为环境变量名。禁止把密钥写在配置或 URL 中。程序关闭环境代理和跳转。不要允许模型修改配置或代选外部地址。向远程模型发起请求会将提示词及输入图像发送给该服务，可能产生费用。本次没有调用外部推理服务。
