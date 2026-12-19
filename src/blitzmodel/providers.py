"""Operator-registered model adapters. Requests carry data, never connection settings."""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
from typing import Callable

import httpx
from PIL import Image


_TASKS = {"text", "vision", "embedding", "image"}
_MAX_JSON = 12 * 1024 * 1024


def _image_type(encoded):
    if not isinstance(encoded, str) or len(encoded) > 8 * 1024 * 1024:
        raise ValueError("expected a base64 image of at most 8 MiB encoded")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as im:
            if im.width * im.height > 4096 ** 2 or getattr(im, "is_animated", False):
                raise ValueError("expected a single bounded image")
            mime = Image.MIME[im.format]
            im.verify()
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as im:
            im.load()
        return mime
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid or oversized PNG/JPEG") from exc


def _copy_json(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    try:
        wire = json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("expected JSON-compatible data") from exc
    if len(wire) > _MAX_JSON:
        raise ValueError("model data too large")
    return json.loads(wire)


def _result(task, data):
    if not isinstance(data, dict):
        raise ValueError("expected a model result object")
    if task in ("text", "vision"):
        text = data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 262144:
            raise ValueError("expected non-empty bounded text")
        return {"text": text}
    if task == "embedding":
        vector = data.get("embedding")
        if (not isinstance(vector, list) or not 1 <= len(vector) <= 65536
                or not all(type(v) in (int, float) and math.isfinite(v) for v in vector)):
            raise ValueError("expected a finite embedding vector")
        return {"embedding": [float(v) for v in vector]}
    if task == "image":
        return {"image": data.get("image"), "mime": _image_type(data.get("image"))}
    return _copy_json(data)


def _request(task, payload, model, max_tokens):
    prompt = payload["prompt"]
    if task == "embedding":
        return "/embeddings", dict(model=model, input=prompt, encoding_format="float")
    if task == "image":
        return "/images/generations", dict(model=model, prompt=prompt, n=1)
    content = prompt
    if task == "vision":
        image = payload["image"]
        content = [{"type": "image_url", "image_url": {"url": f"data:{_image_type(image)};base64,{image}"}},
                   {"type": "text", "text": prompt}]
    return "/chat/completions", dict(model=model, stream=False, max_tokens=max_tokens,
                                     temperature=0, messages=[dict(role="user", content=content)])


async def _post(url, body, api_key_env, timeout):
    headers = {"Accept-Encoding": "identity"}
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key or not key.strip():
            raise RuntimeError("model credential not configured")
        headers["Authorization"] = f"Bearer {key}"
    async with asyncio.timeout(timeout), httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=timeout) as client:
        async with client.stream("POST", url, json=body, headers=headers) as response:
            if not response.is_success or response.headers.get("Content-Encoding", "identity") != "identity":
                raise RuntimeError("unexpected model response")
            raw = bytearray()
            async for chunk in response.aiter_raw():
                if len(raw) + len(chunk) > _MAX_JSON:
                    raise ValueError("model response too large")
                raw.extend(chunk)
    return json.loads(raw)


def _openai_result(task, response):
    if not isinstance(response, dict) or "error" in response:
        raise ValueError("invalid provider response")
    if task == "embedding":
        return {"embedding": response["data"][0]["embedding"]}
    if task == "image":
        return {"image": response["data"][0]["b64_json"]}
    choice = response["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("incomplete or non-text completion")
    return {"text": choice["message"]["content"]}


@dataclass
class _Adapter:
    tasks: tuple[str, ...]
    callback: Callable
    timeout: float
    protocol: str
    remote: bool
    slot: threading.Lock = field(default_factory=threading.Lock)


class Registry:
    """Choose the first compatible local adapter or an explicitly named adapter."""

    def __init__(self, *, allow_remote=False):
        self._models = {}
        self._allow_remote = allow_remote is True

    @classmethod
    def from_file(cls, path, *, allow_remote=False):
        config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or set(config) != {"models"} or not isinstance(config["models"], list):
            raise ValueError("expected a models list")
        registry = cls(allow_remote=allow_remote)
        for item in config["models"]:
            if not isinstance(item, dict) or item.pop("protocol", "openai") != "openai":
                raise ValueError("configuration accepts openai adapters only")
            try:
                registry.register_openai(**item)
            except TypeError:
                raise ValueError("unexpected or missing model fields") from None
        return registry

    def capabilities(self):
        return [dict(name=name, tasks=list(m.tasks), protocol=m.protocol, remote=m.remote,
                     timeout=m.timeout) for name, m in self._models.items()]

    def _add(self, name, tasks, callback, timeout, protocol, remote):
        def valid(value):
            return isinstance(value, str) and re.fullmatch(r"[\w][\w.-]{0,63}", value)
        if not valid(name) or name in self._models:
            raise ValueError("invalid or duplicate model name")
        if not isinstance(tasks, (list, tuple)) or not tasks or not all(map(valid, tasks)):
            raise ValueError("provide a list of task names")
        if not callable(callback) or type(timeout) not in (float, int) or not 0 < timeout <= 300:
            raise ValueError("invalid callback or timeout")
        self._models[name] = _Adapter(tuple(dict.fromkeys(tasks)), callback, float(timeout), protocol, remote)

    def register(self, name, tasks, callback, *, timeout=30.):
        """Register trusted application code. The callback receives (task, payload)."""
        self._add(name, tasks, callback, timeout, "python", False)

    def register_openai(self, name, *, tasks, model, base_url, timeout=30.,
                        max_tokens=512, api_key_env=None):
        if not isinstance(model, str) or not model.strip() or len(model) > 256:
            raise ValueError("invalid upstream model")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be in 1..4096")
        if api_key_env is not None and (not isinstance(api_key_env, str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", api_key_env)):
            raise ValueError("expected an environment variable name")
        if not isinstance(base_url, str):
            raise ValueError("expected a base URL")
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL:
            raise ValueError("invalid base URL") from None
        if (not url.host or url.scheme not in ("http", "https") or url.userinfo or url.query
                or url.fragment or url.raw_path.rstrip(b"/") != b"/v1"):
            raise ValueError("expected an HTTP(S) origin with /v1 and no credentials or query")
        if url.host == "localhost":
            url = url.copy_with(host="127.0.0.1")
        remote = url.host not in ("127.0.0.1", "::1")
        if remote and (not self._allow_remote or url.scheme != "https"):
            raise ValueError("remote models require explicit opt-in and HTTPS")
        if not isinstance(tasks, (tuple, list)) or any(not isinstance(t, str) or t not in _TASKS for t in tasks):
            raise ValueError("unsupported OpenAI-compatible task")

        def call(task, payload):
            path, body = _request(task, payload, model, max_tokens)
            response = asyncio.run(_post(url.copy_with(path="/v1" + path), body, api_key_env, timeout))
            return _openai_result(task, response)

        self._add(name, tasks, call, timeout, "openai", remote)

    def invoke(self, task: str, payload: dict, *, model: str | None = None) -> dict:
        if not isinstance(task, str) or (model is not None and not isinstance(model, str)):
            raise ValueError("task and model must be names")
        name = model if model is not None else next(
            (n for n, m in self._models.items() if not m.remote and task in m.tasks), None)
        adapter = self._models.get(name)
        if adapter is None or task not in adapter.tasks:
            raise ValueError("no matching registered model")
        data = _copy_json(payload)
        if task in _TASKS:
            expected = {"prompt", "image"} if task == "vision" else {"prompt"}
            prompt = data.get("prompt")
            if (set(data) != expected or not isinstance(prompt, str)
                    or not prompt.strip() or len(prompt) > 32768):
                raise ValueError("expected a bounded prompt and only task-specific fields")
        if not adapter.slot.acquire(blocking=False):
            raise RuntimeError("model already busy")
        outcome = queue.Queue(maxsize=1)

        def run():
            try:
                if task == "vision" and adapter.protocol == "python":
                    _image_type(data["image"])
                result = _result(task, adapter.callback(task, data))
                status = "ok"
            except (TimeoutError, httpx.TimeoutException):
                status, result = "timeout", None
            except BaseException:
                # Never forward exception text, which may include credentials or prompts.
                status, result = "error", None
            finally:
                adapter.slot.release()
            outcome.put((status, result))

        # One in-flight call per adapter, including a timed-out Python callback that
        # cannot be killed safely. A wedged adapter cannot accumulate worker threads.
        try:
            threading.Thread(target=run, daemon=True).start()
        except BaseException:
            adapter.slot.release()
            raise
        try:
            status, result = outcome.get(timeout=adapter.timeout)
        except queue.Empty:
            status = "timeout"
        if status == "timeout":
            raise TimeoutError(f"model {name} exceeded its deadline")
        if status != "ok":
            raise RuntimeError(f"model {name} failed or returned an invalid result")
        return {**result, "model": name, "task": task}
