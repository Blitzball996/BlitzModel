import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import json

from blitzmodel.live import Lanes, Turn, local_chat
from blitzmodel.forecast import baseline
from blitzmodel.decide import quadratic
from blitzmodel.tools import Workbench
from blitzmodel.frames import FrameModel
from blitzmodel.grounding import Grounder
import pytest
import torch


def test_interrupt_and_independent_lanes():
    lanes = Lanes()
    try:
        turn = lanes.turn
        blocked = lanes.submit("video", turn.cancelled.wait, 2.)
        assert lanes.submit("vision", lambda: "frame").result(1) == "frame"
        assert not blocked.done()
        fresh = lanes.interrupt()
        assert blocked.result(1) and not fresh.cancelled.is_set()
    finally:
        lanes.close()


def test_local_sse():
    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions" and body["stream"]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n')
    with HTTPServer(("127.0.0.1", 0), Server) as server:
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        assert list(local_chat("prompt", "local", Turn(), server.server_port)) == ["hello"]
        t.join(2)


def test_interrupt_idle_response():
    received = threading.Event()
    release = threading.Event()

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            received.set()
            release.wait(5)
    with HTTPServer(("127.0.0.1", 0), Server) as server:
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        lanes = Lanes()
        try:
            stream = local_chat("prompt", "local", lanes.turn, server.server_port)
            worker = lanes.submit("text", list, stream)
            assert received.wait(2)
            lanes.interrupt()
            assert worker.result(2) == []
            assert lanes.submit("text", lambda: "ready").result(1) == "ready"
        finally:
            release.set()
            t.join(2)
            lanes.close()


def test_quadratic_export(tmp_path):
    a = torch.tensor([[0], [1], [0], [1]])
    x = torch.zeros(4, 2, 2)
    data = x, a, a.float()
    path = tmp_path / "base.pt"
    score = baseline(data, data, path)
    pred = quadratic(torch.load(path, weights_only=True), x[:, 0], a)
    assert abs(float((pred - a[:, 0]).square().mean()) - score) < 1e-9


def test_local_tool_boundaries(tmp_path):
    runner = Workbench(tmp_path, torch.device("cpu"))
    try:
        with pytest.raises(ValueError):
            runner.submit("shell", {})
        with pytest.raises(ValueError):
            runner.submit("plan", dict(material=-1, height=2, surface=0)).result()
        runner.models.update(alignment=Grounder(16), frames=FrameModel())
        digit = runner.submit("recognize", dict(coordinates=[0.]*16, object_id="a", timestamp=1.))
        frames = runner.submit("predict", dict(event=[0.]*8, action=1))
        assert 0 <= digit.result()["digit"] <= 9
        assert "video" in runner.timeline.read("a", 1.)
        assert (tmp_path / "outputs" / frames.result()["image"]).exists()
    finally:
        runner.close()
