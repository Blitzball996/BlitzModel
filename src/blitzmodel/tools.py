"""Local, allowlisted inference tools for precomputed observations. No arbitrary paths in calls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import uuid

import torch
from PIL import Image

from .align import logits, render
from .decide import select
from .frames import FrameModel, rasterize
from .grounding import Grounder, Timeline, Observation
from .live import local_chat, Turn
from .train import device_for


def _vector(value, n):
    if not isinstance(value, list) or len(value) != n or not all(
            type(v) in (int, float) and -1 <= v <= 1 for v in value):
        raise ValueError(f"expected {n} normalized values in [-1,1]")
    return value


class Workbench:
    """Only local model operations are callable. Language model text cannot authorize side effects."""

    def __init__(self, folder, device, camera=Path("data/cups/rgb5.pt"), *, recall=False,
                 memory=None, observation=None):
        self.root = Path(folder)
        self.camera = camera
        self.device = device
        self.recall = recall
        self.memory = memory
        self.observation = observation
        self.timeline = Timeline()
        self.lock = threading.Lock()
        self.models = {}
        self.pool = {name: ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
                     for name in ("recognize", "predict", "plan", "visual_plan")}

    def close(self):
        for pool in self.pool.values():
            pool.shutdown()

    def submit(self, name, arguments):
        if name not in self.pool or not isinstance(arguments, dict):
            raise ValueError("unsupported local tool")
        return self.pool[name].submit(getattr(self, name), **arguments)

    def _model(self, name):
        with self.lock:
            if name not in self.models:
                if name == "alignment":
                    model, key = Grounder(16), "grounder"
                else:
                    model, key = FrameModel(), "decoder"
                path = self.root / name / (key + ".pt")
                saved = torch.load(path, map_location="cpu", weights_only=True)
                model.load_state_dict(saved["model"])
                self.models[name] = model.to(self.device).eval()
            return self.models[name]

    @torch.inference_mode()
    def recognize(self, object_id, timestamp, coordinates, view="video"):
        if not isinstance(object_id, str) or not object_id.strip() or view not in ("video", "image", "event"):
            raise ValueError("supply an object ID and a known view")
        event = torch.tensor([_vector(coordinates, 16)], device=self.device, dtype=torch.float32)
        clip = render(event)[:, :, None].expand(-1, -1, 3, -1, -1)
        streams = {"video": clip, "image": clip[:, -1], "event": event}
        self.timeline.add(Observation(object_id, view, timestamp, streams[view].cpu()))
        model = self._model("alignment")
        reference = model(text=torch.arange(51, 61, device=self.device)[:, None])[1]["text"]
        embeddings = model(**{view: streams[view]})[1]
        scores = logits(embeddings, reference)[view].softmax(1)[0]
        return dict(object_id=object_id, view=view, digit=int(scores.argmax()),
                    score=float(scores.max()), timestamp=timestamp)

    @torch.inference_mode()
    def predict(self, event, action):
        if type(action) is not int or action not in (0, 1):
            raise ValueError("next movement must be 0 or 1")
        model = self._model("frames")
        current = torch.tensor([_vector(event, 8)], device=self.device, dtype=torch.float32)
        context = rasterize(current)
        future = model(current, torch.tensor([action], device=self.device), context).sigmoid()
        frames = [Image.fromarray(x) for x in (future[0].cpu().numpy() * 255).astype("uint8")]
        folder = self.root / "outputs"
        folder.mkdir(exist_ok=True, parents=True)
        prefix = uuid.uuid4().hex
        frames[0].save(folder / (prefix + ".png"))
        frames[0].save(folder / (prefix + ".gif"), save_all=True,
                       append_images=frames[1:], duration=140, loop=0)
        return dict(image=prefix + ".png", video=prefix + ".gif", size=32, predicted_frames=len(frames))

    @torch.inference_mode()
    def visual_plan(self, episode=None, start=None):
        from .planner import VisualPlanner, decision, load_world, read_request, recorded_goal
        from .video import dataset
        external = episode is None and start is None
        if external and self.observation is None:
            raise ValueError("请先用 --observation 指定自己的观测文件。")
        if "visual_plan" not in self.models:
            model, meta = load_world(self.root / "world996" / "best.pt", self.device)
            data = dataset(self.camera, self.device)
            if self.recall:
                from .recall import RecallPlanner
                planner = RecallPlanner(model, meta, data)
            else:
                planner = VisualPlanner(model, meta, data)
            planner.calibrate(data)
            self.models["visual_plan"] = (planner, data)
        planner, data = self.models["visual_plan"]
        inputs = (read_request(self.observation, planner.model) if external
                  else recorded_goal(data, planner.model, episode, start))
        result = planner.rank(*inputs)
        return planner.describe(result) if self.recall else decision(result, planner.limit)

    @staticmethod
    def cup_state(material, height, surface):
        if (type(material) is not int or material not in range(4)
                or type(surface) is not int or surface not in range(3)
                or type(height) is not int or height not in range(1, 6)):
            raise ValueError("invalid simulation levels")
        return ([int(i == material) for i in range(4)] + [height / 5]
                + [int(i == surface) for i in range(3)] + [0., 0.])

    def plan(self, material, height, surface):
        observation = self.cup_state(material, height, surface)
        return select(self.root / "final-cup996", observation, memory=self.memory, object_id="dialogue-cup")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs"))
    p.add_argument("--camera", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--device", default="auto")
    p.add_argument("--recall", action="store_true", help="use training-only episodic visual proposals")
    p.add_argument("--explain-model", help="optional local server model name")
    p.add_argument("--port", type=int, default=11434)
    p.add_argument("--request", required=True, type=Path, help="JSON array of calls")
    args = p.parse_args()
    calls = json.loads(args.request.read_text(encoding="utf-8-sig"))
    if not isinstance(calls, list) or not 1 <= len(calls) <= 32:
        p.error("provide 1 to 32 calls")
    tools = Workbench(args.folder, device_for(args.device), args.camera, recall=args.recall)
    try:
        futures = [tools.submit(c["tool"], c["arguments"]) for c in calls]
        result = [f.result() for f in futures]
    finally:
        tools.close()
    print(json.dumps(result, indent=2))
    if args.explain_model:
        prompt = "Explain these offline model outputs. Respect abstentions. No real-world effects.\n"
        for token in local_chat(prompt + json.dumps(result), args.explain_model, Turn(), args.port):
            print(token, end="", flush=True)


if __name__ == "__main__":
    main()
