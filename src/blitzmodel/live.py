"""Cancellable Windows speech and isolated local inference queues. No microphone on import."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import asyncio
import httpx
import json
from pathlib import Path
import ssl
import subprocess
import threading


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


def local_chat(prompt, model, turn, port=11434):
    """Stream a loopback OpenAI-compatible server. Model output is never executed."""
    if not prompt.strip() or not model.strip() or not 1 <= port <= 65535:
        raise ValueError("local model, prompt and valid port required")
    async def receive(write):
        # Only HTTP loopback is allowed. Avoid loading a CA bundle on every turn.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        async with httpx.AsyncClient(timeout=30, trust_env=False, verify=context,
                                     follow_redirects=False) as client:
            body = dict(model=model, stream=True, max_tokens=512,
                        messages=[dict(role="user", content=prompt)])
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            async with client.stream("POST", url, json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    item = line[5:].strip()
                    if item == "[DONE]":
                        break
                    choices = json.loads(item).get("choices", [])
                    content = choices[0].get("delta", {}).get("content") if choices else None
                    if content:
                        write(content)

    async def stream():
        queue = asyncio.Queue()
        reader = asyncio.create_task(receive(queue.put_nowait))
        reader.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while not turn.cancelled.is_set():
                try:
                    value = await asyncio.wait_for(queue.get(), timeout=.02)
                except TimeoutError:
                    continue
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
