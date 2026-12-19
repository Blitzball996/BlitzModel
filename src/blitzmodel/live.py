"""Cancellable Windows speech and isolated local inference queues. No microphone on import."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import asyncio
import httpx
import json
import math
from pathlib import Path
import ssl
import subprocess
import threading
import time


@dataclass
class Turn:
    cancelled: threading.Event = field(default_factory=threading.Event)

    def stop(self):
        self.cancelled.set()


class Lanes:
    def __init__(self):
        self.workers = {name: ThreadPoolExecutor(1, thread_name_prefix=name)
                        for name in ("voice", "text", "vision", "image", "video")}
        self.lock = threading.Lock()
        self.turn = Turn()
        self.pending = {}

    def interrupt(self):
        with self.lock:
            self.turn.stop()
            self.turn = Turn()
            return self.turn

    def submit(self, lane, callback, *args):
        with self.lock:
            previous = self.pending.get(lane)
            if previous is not None and not previous.running():
                previous.cancel()
            task = self.workers[lane].submit(callback, *args)
            self.pending[lane] = task
            return task

    def close(self):
        self.interrupt()
        for worker in self.workers.values():
            worker.shutdown(wait=True, cancel_futures=True)


def local_chat(prompt, model, turn, port=11434, *, timeout=30., max_tokens=512):
    """Stream text from loopback. The deadline covers the entire turn, including heartbeats."""
    if (not isinstance(prompt, str) or not prompt.strip() or not isinstance(model, str)
            or not model.strip() or type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("local model, prompt and valid port required")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    deadline = time.monotonic() + timeout

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("local chat exceeded the turn deadline")
        return seconds

    async def receive(write):
        # Only HTTP loopback is allowed. Avoid loading a CA bundle on every turn.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        async with httpx.AsyncClient(timeout=None, trust_env=False, verify=context,
                                     follow_redirects=False) as client:
            body = dict(model=model, stream=True, max_tokens=max_tokens, temperature=0,
                        messages=[dict(role="user", content=prompt)])
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            async with client.stream("POST", url, json=body) as response:
                response.raise_for_status()
                has_text = False
                async for line in response.aiter_lines():
                    if turn.cancelled.is_set():
                        return
                    remaining()
                    if not line.startswith("data:"):
                        continue
                    item = line[5:].strip()
                    if item == "[DONE]":
                        break
                    event = json.loads(item)
                    if not isinstance(event, dict) or "error" in event:
                        raise ValueError("invalid local chat event or server error")
                    choices = event.get("choices", [])
                    if not isinstance(choices, list) or (choices and not isinstance(choices[0], dict)):
                        raise ValueError("invalid local chat choices")
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta", {})
                    if not isinstance(delta, dict):
                        raise ValueError("invalid local chat delta")
                    content = delta.get("content")
                    if content is not None and not isinstance(content, str):
                        raise ValueError("invalid local chat text")
                    if content:
                        has_text |= bool(content.strip())
                        write(content)
                    reason = choice.get("finish_reason")
                    if reason in ("stop", "length"):
                        break
                    if reason is not None:
                        raise ValueError("unsupported local chat finish reason")
                else:
                    raise ValueError("local chat stream ended without a completion marker")
                if not has_text:
                    raise ValueError("local chat returned no text")

    async def stream():
        queue = asyncio.Queue()
        reader = asyncio.create_task(receive(queue.put_nowait))
        reader.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while not turn.cancelled.is_set():
                interval = min(.02, remaining())
                try:
                    value = await asyncio.wait_for(queue.get(), timeout=interval)
                except TimeoutError:
                    continue
                if turn.cancelled.is_set():
                    return
                if value is None:
                    await reader
                    break
                yield value
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    with asyncio.Runner() as runner:
        chunks = stream()
        try:
            while not turn.cancelled.is_set():
                try:
                    yield runner.run(anext(chunks))
                except StopAsyncIteration:
                    break
        finally:
            runner.run(chunks.aclose())


@contextmanager
def voice_engine():
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    try:
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        for token in voice.GetVoices():
            if "Huihui" in token.GetDescription():
                voice.Voice = token
                break
        yield voice
    finally:
        pythoncom.CoUninitialize()


def synthesize(voice, text):
    import win32com.client
    stream = win32com.client.Dispatch("SAPI.SpMemoryStream")
    voice.AudioOutputStream = stream
    voice.Speak(text, 16)
    return bytes(stream.GetData())


def speak(turn, text):
    if turn.cancelled.is_set():
        return False
    with voice_engine() as voice:
        if turn.cancelled.is_set():
            return False
        voice.Speak(text, 17)
        while not voice.WaitUntilDone(10):
            if turn.cancelled.is_set():
                voice.Speak("", 19)
                return False
        return True


def microphone(lanes, respond):
    command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
               str(Path(__file__).with_name("speech.ps1")), "-Mode", "listen"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf8") as listener:
        try:
            for line in listener.stdout:
                msg = json.loads(line)
                turn = lanes.interrupt()
                prompt = msg.get("text", "").strip()
                if prompt:
                    print(f"\n> {prompt}", flush=True)
                    lanes.submit("text", respond, turn, prompt)
            if listener.wait() != 0:
                raise RuntimeError("speech recognition stopped")
        finally:
            if listener.poll() is None:
                listener.terminate()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=11434)
    p.add_argument("--mic", action="store_true", help="enable the Windows default microphone and dictation")
    args = p.parse_args()
    lanes = Lanes()
    def respond(turn, prompt):
        try:
            buffer = ""
            voice_tasks = []
            for token in local_chat(prompt, args.model, turn, args.port):
                if turn.cancelled.is_set():
                    return
                print(token, end="", flush=True)
                buffer += token
                if any(s in token for s in "。！？.!?\n") or len(buffer) >= 100:
                    voice_tasks.append(lanes.workers["voice"].submit(speak, turn, buffer))
                    buffer = ""
            if buffer and not turn.cancelled.is_set():
                voice_tasks.append(lanes.workers["voice"].submit(speak, turn, buffer))
            for f in voice_tasks:
                f.result()
        except Exception as exc:
            print(f"local dialogue: {exc}", flush=True)
    try:
        if args.mic:
            return microphone(lanes, respond)
        while True:
            prompt = input("\n> ").strip()
            turn = lanes.interrupt()
            if prompt == "/quit":
                break
            if prompt:
                lanes.submit("text", respond, turn, prompt)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        lanes.close()


if __name__ == "__main__":
    main()
