from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import subprocess
import threading
import time
from unittest.mock import Mock

import pytest

from blitzmodel import local_server
from blitzmodel.live import Turn, local_chat


@contextmanager
def chat_response(*events, keep_alive=False):
    requests = []
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for event in events:
                    payload = event if isinstance(event, str) else json.dumps(event)
                    self.wfile.write(f"data: {payload}\n\n".encode())
                until = time.monotonic() + 3
                while keep_alive and time.monotonic() < until and not stop.wait(.01):
                    self.wfile.write(b": keep-alive\n\n")
            except OSError:
                pass  # The client may finish on a stop event or expire mid-stream.

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = 2
        worker = threading.Thread(target=server.handle_request, daemon=True)
        worker.start()
        try:
            yield server.server_port, requests
        finally:
            stop.set()
            worker.join(3)


TEXT = {"choices": [{"delta": {"content": "杯子"}}]}


@pytest.mark.parametrize("marker", ["[DONE]", {"choices": [{"finish_reason": "stop"}]},
                                     {"choices": [{"finish_reason": "length"}]}])
def test_chat_finishes_without_waiting_for_disconnect(marker):
    with chat_response(TEXT, marker, keep_alive=True) as (port, requests):
        assert list(local_chat("桌上有什么", "local", Turn(), port, timeout=2, max_tokens=8)) == ["杯子"]
        assert requests[0]["temperature"] == 0
        assert requests[0]["max_tokens"] == 8


@pytest.mark.parametrize("events", [
    (TEXT,), ("[DONE]",), ({"choices": [{"delta": {"content": " \n "}}]}, "[DONE]"),
    (TEXT, {"choices": [{"finish_reason": "bogus"}]}),
    (TEXT, {"error": {"message": "offline"}}, "[DONE]"),
    ({"choices": [{"delta": {"content": 1}}]}, "[DONE]"),
])
def test_chat_rejects_missing_or_incomplete_text(events):
    with chat_response(*events) as (port, _):
        with pytest.raises(ValueError):
            list(local_chat("问", "local", Turn(), port))


def test_heartbeats_cannot_extend_total_deadline():
    with chat_response(TEXT, keep_alive=True) as (port, _):
        start = time.monotonic()
        stream = local_chat("问", "local", Turn(), port, timeout=.5)
        assert next(stream) == "杯子"
        with pytest.raises(TimeoutError):
            next(stream)
        assert time.monotonic() - start < 2


@pytest.mark.parametrize("kwargs", [{"timeout": float("nan")}, {"timeout": 0},
                                     {"max_tokens": 0}, {"max_tokens": 1.5}])
def test_chat_validates_limits_before_request(kwargs):
    with pytest.raises(ValueError):
        list(local_chat("问", "local", Turn(), **kwargs))


def fake_process(monkeypatch, tmp_path):
    executable = tmp_path / "llama server.exe"
    model = tmp_path / "本地模型.gguf"
    executable.touch()
    model.touch()
    start = Mock()
    start.return_value.poll.return_value = None
    monkeypatch.setattr(local_server.subprocess, "Popen", start)
    return executable, model, start


def test_local_server_uses_private_child_and_cleans_up_on_error(monkeypatch, tmp_path):
    executable, model, start = fake_process(monkeypatch, tmp_path)
    ready = Mock()
    monkeypatch.setattr(local_server, "_wait_ready", ready)
    with pytest.raises(ValueError, match="consumer"):
        with local_server.llama_server(executable, model) as port:
            child = start.return_value
            assert ready.call_args.args[:2] == (child, port)
            args = start.call_args.args[0]
            assert args[:3] == [str(executable.resolve()), "-m", str(model.resolve())]
            for flag, expected in [("--host", "127.0.0.1"), ("--port", str(port)), ("-ngl", "0"),
                                   ("-np", "1"), ("-c", "2048"), ("--alias", "blitz-local")]:
                assert args[args.index(flag) + 1] == expected
            assert start.call_args.kwargs["shell"] is False
            assert start.call_args.kwargs["stdout"] == subprocess.DEVNULL
            raise ValueError("consumer")
    child.terminate.assert_called_once()
    child.wait.assert_called_once()
    child.kill.assert_not_called()


def test_startup_timeout_reaps_unresponsive_child(monkeypatch, tmp_path):
    executable, model, start = fake_process(monkeypatch, tmp_path)
    child = start.return_value
    child.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 3), 0]
    connection = Mock()
    connection.return_value.request.side_effect = ConnectionRefusedError
    monkeypatch.setattr(local_server, "HTTPConnection", connection)
    with pytest.raises(TimeoutError):
        with local_server.llama_server(executable, model, startup_timeout=.02):
            pytest.fail("server should not be ready")
    child.terminate.assert_called_once()
    child.kill.assert_called_once()
    assert child.wait.call_count == 2
