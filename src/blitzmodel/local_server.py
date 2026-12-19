"""Run one short-lived, CPU-only llama.cpp server on the loopback interface."""

from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
import math
from pathlib import Path
import socket
import subprocess
import time


def _wait_ready(process, port, deadline):
    while True:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"llama-server exited during startup (code {code})")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("llama-server startup deadline exceeded")
        connection = HTTPConnection("127.0.0.1", port, timeout=min(.5, remaining))
        try:
            connection.request("GET", "/health")
            with connection.getresponse() as response:
                if response.status == 200 and process.poll() is None and time.monotonic() < deadline:
                    return
        except (OSError, HTTPException):
            pass  # The listener may not have opened yet.
        finally:
            connection.close()
        time.sleep(max(0., min(.1, deadline - time.monotonic())))


@contextmanager
def llama_server(executable, weights, *, threads=4, startup_timeout=60., mmproj=None):
    """Yield a ready port and reap only the child started by this call."""
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    if (type(startup_timeout) not in (int, float) or not math.isfinite(startup_timeout)
            or startup_timeout <= 0):
        raise ValueError("startup_timeout must be a finite positive number")
    executable, weights = Path(executable).resolve(), Path(weights).resolve()
    for path in (executable, weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    args = [str(executable), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
            "-t", str(threads), "--device", "none", "-ngl", "0", "-c", "2048", "-np", "1",
            "--alias", "blitz-local"]
    if mmproj is not None:
        projector = Path(mmproj).resolve()
        if not projector.is_file():
            raise FileNotFoundError(projector)
        args.extend(["--mmproj", str(projector), "--no-mmproj-offload"])
        # In llama.cpp b8508 the SmolVLM GGUF's typed template drops the media
        # marker. Render the already-assembled content string without replacing it.
        if "smolvlm" in weights.name.lower():
            template = ("<|im_start|>{% for m in messages %}{{ m.role | capitalize }}:"
                        "{{ m.content }}<end_of_utterance>\n{% endfor %}Assistant:")
            args.extend(["--jinja", "--chat-template", template])
    deadline = time.monotonic() + startup_timeout
    process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, shell=False,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        _wait_ready(process, port, deadline)
        yield port
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
