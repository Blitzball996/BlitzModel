import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading

from PIL import Image
import pytest

from blitzmodel.providers import Registry


def picture(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (3, 2), "blue").save(buf, fmt)
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def provider(tmp_path):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers.get("Authorization")))
            if body["model"] == "redirect":
                self.send_response(302)
                self.send_header("Location", "/wrong")
                self.end_headers()
                return
            if self.path == "/v1/embeddings":
                out = {"data": [{"embedding": [0.25, -1]}]}
            elif self.path == "/v1/images/generations":
                out = {"data": [{"b64_json": picture()}]}
            else:
                out = {"choices": [{"message": {"content": "蓝色"}, "finish_reason": "stop"}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            path = tmp_path / "providers.json"
            item = dict(name="local", tasks=["text", "vision", "embedding", "image"], model="upstream",
                        api_key_env="BLITZ_TEST_KEY", base_url=f"http://127.0.0.1:{server.server_port}/v1")
            path.write_text(json.dumps({"models": [item]}), encoding="utf8")
            yield path, requests, item
        finally:
            server.shutdown()
            thread.join(2)


def test_openai_mapping_and_secret_boundary(provider, monkeypatch):
    path, requests, item = provider
    monkeypatch.setenv(item["api_key_env"], "test-secret")
    registry = Registry.from_file(path)
    public = json.dumps(registry.capabilities())
    assert all(s not in public for s in ("test-secret", item["api_key_env"], item["base_url"]))
    data = {"prompt": "颜色"}
    assert registry.invoke("text", data, model="local") == dict(text="蓝色", task="text", model="local")
    assert requests[0][1]["messages"] == [{"role": "user", "content": "颜色"}]
    for fmt in ("PNG", "JPEG"):
        image = picture(fmt)
        assert registry.invoke("vision", dict(data, image=image))["text"] == "蓝色"
        parts = requests[-1][1]["messages"][0]["content"]
        assert parts[0]["image_url"]["url"] == f"data:image/{fmt.lower()};base64,{image}"
    assert registry.invoke("embedding", data)["embedding"] == [.25, -1.]
    assert requests[-1][:2] == ("/v1/embeddings", dict(input="颜色", model="upstream", encoding_format="float"))
    assert registry.invoke("image", data)["image"] == picture()
    assert requests[-1][:2] == ("/v1/images/generations", dict(prompt="颜色", model="upstream", n=1))
    assert all(auth == "Bearer test-secret" for _, _, auth in requests)
    monkeypatch.delenv(item["api_key_env"])
    with pytest.raises(RuntimeError):
        registry.invoke("text", data)
    assert len(requests) == 5


def test_no_redirect_or_url_injection(provider, monkeypatch):
    _, requests, item = provider
    monkeypatch.setenv(item["api_key_env"], "local-secret")
    registry = Registry()
    registry.register_openai(**dict(item, model="redirect"))
    with pytest.raises(RuntimeError):
        registry.invoke("text", {"prompt": "hello"})
    for field in ("url", "base_url", "model", "command"):
        with pytest.raises(ValueError):
            registry.invoke("text", {"prompt": "x", field: "https://example.invalid"})
    with pytest.raises(RuntimeError):
        registry.invoke("vision", {"prompt": "x", "image": "https://example.invalid/image.png"})
    assert len(requests) == 1


def test_remote_requires_dual_opt_in_and_no_inline_secret(tmp_path):
    item = dict(name="offsite", model="sample", tasks=["text"], base_url="https://example.invalid/v1")
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": [item]}))
    with pytest.raises(ValueError):
        Registry.from_file(path)
    registry = Registry.from_file(path, allow_remote=True)
    with pytest.raises(ValueError):
        registry.invoke("text", {"prompt": "do not send"})
    for url in ("http://example.invalid/v1", "https://key@example.invalid/v1", "https://example.invalid/v1?k=x"):
        with pytest.raises(ValueError):
            Registry(allow_remote=True).register_openai(**dict(item, base_url=url))
    path.write_text(json.dumps({"models": [dict(item, api_key="redacted")]}))
    with pytest.raises(ValueError):
        Registry.from_file(path, allow_remote=True)


def test_blocked_callback_is_bounded_and_isolated():
    release = threading.Event()
    registry = Registry()
    registry.register("busy", ["text"], lambda *_: release.wait(4), timeout=.05)
    registry.register("classifier", ["classify"], lambda task, data: {"label": data["value"]})
    try:
        with pytest.raises(TimeoutError):
            registry.invoke("text", {"prompt": "x"})
        with pytest.raises(RuntimeError, match="busy"):
            registry.invoke("text", {"prompt": "x"})
        assert registry.invoke("classify", {"value": "cup"})["label"] == "cup"
        with pytest.raises(ValueError):
            registry.invoke("classify", {}, model="busy")
        with pytest.raises(ValueError):
            registry.register("busy", ["text"], lambda *_: {})
    finally:
        release.set()


def test_invalid_outputs_rejected():
    registry = Registry()
    registry.register("broken", ["embedding", "image", "text"], lambda *_: {
        "embedding": [float("nan")], "image": "https://example.invalid", "text": " "})
    for task in ("embedding", "image", "text"):
        with pytest.raises(RuntimeError):
            registry.invoke(task, {"prompt": "x"})
