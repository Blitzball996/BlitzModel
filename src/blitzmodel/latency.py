"""Measure completed output tensors and full short-phrase SAPI synthesis, not training rates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import threading
import time

import torch

from .data import BOS, encode
from .frames import FrameModel, inputs
from .forecast import pen
from .live import synthesize, voice_engine
from .train import device_for, load_checkpoint, restore
from .stream import StreamModel
from .video import dataset, fixed_windows


class Power:
    def __init__(self):
        self.samples = []
        self.stop = threading.Event()
        self.reader = None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            self.device = nv.nvmlDeviceGetHandleByIndex(0)
            nv.nvmlDeviceGetPowerUsage(self.device)
            self.reader = threading.Thread(target=self.collect, daemon=True)
        except Exception:
            self.reader = None

    def collect(self):
        while not self.stop.is_set():
            try:
                self.samples.append(self.nv.nvmlDeviceGetPowerUsage(self.device) / 1000)
            except Exception:
                break
            self.stop.wait(.05)

    def measure(self, fn):
        if self.reader:
            self.reader.start()
        begin = time.perf_counter()
        try:
            values = fn()
        finally:
            self.stop.set()
            if self.reader:
                self.reader.join()
                self.nv.nvmlShutdown()
        seconds = time.perf_counter() - begin
        avg = statistics.fmean(self.samples) if self.samples else None
        return dict(results=values, wall_s=seconds, power_samples=len(self.samples),
                    board_w=avg, board_j=seconds * avg if avg else None)


@torch.inference_mode()
def benchmark(args):
    torch.set_num_threads(1)
    device = device_for("cuda:0")
    model = restore(load_checkpoint(args.text), device)
    frame = FrameModel().to(device)
    frame.load_state_dict(torch.load(args.frames, weights_only=True, map_location=device)["model"])
    frame.eval()
    val = pen(args.data)
    event, action, context, _ = inputs(tuple(v[:64].to(device) for v in val))
    image = context[:, -1:, :, :].expand(-1, 3, -1, -1).contiguous()
    prompt = torch.tensor([[BOS] + encode("Pen")], device=device)
    if args.rgb:
        saved = torch.load(args.rgb, map_location="cpu", weights_only=True)
        camera = dataset(args.camera, device)
        if saved["revision"] != camera["revision"] or saved["stride"] != camera["stride"]:
            raise ValueError("RGB dataset and model differ")
        stream_model = StreamModel(**saved["config"])
        stream_model.load_state_dict(saved["weights"])
        stream_model.to(device).eval()
        start, previous, controls, _ = fixed_windows(camera, "validation")
        coords = stream_model.coordinates(start[:1])
    torch.cuda.synchronize()
    def group(names):
        barrier = threading.Barrier(len(names), timeout=30)
        @torch.inference_mode()
        def worker(name):
            stream = torch.cuda.Stream() if name != "speech" else None
            scope = voice_engine() if name == "speech" else nullcontext()
            with scope as voice, torch.cuda.stream(stream):
                scene = None
                def process(i):
                    nonlocal scene
                    idx = slice(i % len(event), i % len(event) + 1)
                    if name == "speech":
                        audio = synthesize(voice, "收到。")
                        if len(audio) < 64:
                            raise RuntimeError("no speech output")
                    elif name == "text":
                        model(prompt, events=event[idx]).language.logits[0, -1].argmax().item()
                    elif name == "vision":
                        frame.core(image=image[idx])[0].cpu()
                    elif name == "image":
                        next(frame.stream(event[idx], action[idx], context[idx], 1)).sigmoid().cpu()
                    elif name == "rgb":
                        pos = i % controls.size(1)
                        row = (i // controls.size(1)) % len(controls)
                        if pos == 0:
                            scene = stream_model.start(start[row:row+1], previous[row:row+1])
                        scene = stream_model.advance(scene, controls[row:row+1, pos], coords)
                        scene.frame.cpu()
                    elif name == "video":
                        frame(event[idx], action[idx], context[idx]).sigmoid().cpu()
                for i in range(4):
                    process(i)
                barrier.wait()
                elapsed = []
                begin = time.perf_counter()
                while len(elapsed) < args.repeats or time.perf_counter() - begin < args.seconds:
                    tick = time.perf_counter()
                    process(len(elapsed))
                    elapsed.append((time.perf_counter() - tick) * 1000)
                duration = time.perf_counter() - begin
                return dict(n=len(elapsed), median_ms=statistics.median(elapsed),
                            p95_ms=sorted(elapsed)[int(.95 * (len(elapsed)-1))],
                            outputs_s=len(elapsed) * (4 if name == "video" else 1) / duration)
        with ThreadPoolExecutor(len(names)) as pool:
            return dict(zip(names, pool.map(worker, names)))
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  size=32, batch=1, frames_per_clip=4, warmups=4)
    names = ["text", "vision", "image", "video", "speech"]
    if args.rgb:
        report["rgb_config"] = {"width": 96, "height": 72, "horizon": 24}
        names.append("rgb")
    for name in names + ["concurrent"]:
        torch.cuda.reset_peak_memory_stats()
        result = Power().measure(lambda: group(names if name == "concurrent" else [name]))
        result["torch_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report[name] = result
        print(name, json.dumps(result), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", default="checkpoints/pen_v2.pt")
    p.add_argument("--frames", default="runs/frames/decoder.pt")
    p.add_argument("--rgb", type=Path, help="also measure an action-conditioned RGB checkpoint")
    p.add_argument("--camera", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--data", default="data/pen/valid.jsonl")
    p.add_argument("--out", type=Path, default=Path("runs/latency.json"))
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--seconds", type=float, default=3.)
    args = p.parse_args()
    if args.repeats < 1 or args.seconds <= 0:
        p.error("positive repeats and seconds required")
    benchmark(args)


if __name__ == "__main__":
    main()
