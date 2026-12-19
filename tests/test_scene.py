import base64
import io
import json
from unittest.mock import Mock

from PIL import Image
import pytest

from blitzmodel import local_server
from blitzmodel.providers import Registry
from blitzmodel.scene import observe


def test_measures_change_in_input_order_without_guessing(tmp_path):
    white = tmp_path / "b.png"
    black = tmp_path / "a.png"
    Image.new("RGB", (20, 10), "white").save(white)
    Image.new("RGB", (20, 10), "black").save(black)
    result = observe([white, white, black])
    first, repeat, last = json.loads(json.dumps(result, allow_nan=False))["frames"]
    assert first["source"] == "b.png" and first["change"] is None
    assert first["mean_rgb"] == [255, 255, 255]
    assert repeat["change"]["changed_fraction"] == 0
    assert last["change"] == dict(from_index=1, mean_abs_rgb=1, changed_fraction=1, size_changed=False)
    assert last["semantics"] == "unknown" and last["description"] is None
    with pytest.raises(ValueError):
        observe([])


def test_vision_description_is_only_a_hypothesis(tmp_path):
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (1600, 800), "blue").save(path)
    registry = Registry()

    def predict(task, payload):
        assert task == "vision" and payload["prompt"] == "what?"
        with Image.open(io.BytesIO(base64.b64decode(payload["image"]))) as im:
            assert im.size == (1024, 512) and im.format == "PNG"
        return {"text": "Possibly a blue object."}

    registry.register("test", ["vision"], predict)
    frame = observe([path], registry=registry, prompt="what?")["frames"][0]
    assert frame["description"] == "Possibly a blue object."
    assert frame["model"] == "test" and frame["semantics"] == "hypothesis"
    assert frame["width"] == 1600


def test_vision_failure_keeps_measurements(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (10, 10), "red").save(path)
    registry = Registry()

    def timeout(task, data):
        raise TimeoutError()

    registry.register("slow", ["vision"], timeout)
    frame = observe([path], registry=registry)["frames"][0]
    assert frame["reason"] == "vision_timeout" and frame["mean_rgb"] == [255, 0, 0]
    assert frame["description"] is None
    missing = observe([path], registry=registry, model="missing")["frames"][0]
    assert missing["reason"] == "vision_unavailable"


def test_projector_is_explicit_and_cpu_only(monkeypatch, tmp_path):
    files = [tmp_path / name for name in ("server.exe", "SmolVLM.gguf", "projector.gguf")]
    for path in files:
        path.touch()
    start = Mock()
    start.return_value.poll.return_value = None
    monkeypatch.setattr(local_server.subprocess, "Popen", start)
    monkeypatch.setattr(local_server, "_wait_ready", Mock())
    with local_server.llama_server(*files[:2], mmproj=files[2]):
        args = start.call_args.args[0]
        assert args[args.index("--mmproj") + 1] == str(files[2].resolve())
        assert "--no-mmproj-offload" in args
        assert "{{ m.content }}" in args[args.index("--chat-template") + 1]
    start.return_value.terminate.assert_called_once()
