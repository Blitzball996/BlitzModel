"""Convert the pinned LeRobot ALOHA cups dataset into aligned RGB and control tensors."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import torch

from .train import atomic_save


REVISION = "d793c969cf716001dcca18a0842c3d7e9de9e41b"
BASE = "https://huggingface.co/datasets/lerobot/aloha_static_cups_open/resolve/" + REVISION + "/"
FILES = {
    "data/chunk-000/file-000.parquet": "6c02a49ecd2fc047bf269e26bb76f9b19e64e3f468c731f855aa4a7cf0123964",
    "meta/episodes/chunk-000/file-000.parquet": "bef9464f78ab53603fdf67a1f39fa498a389831d2cba118faf906bff5239a7e7",
    "videos/observation.images.cam_high/chunk-000/file-000.mp4": "681a1081eb3c8324ee449927da2c043517dee628a3f34c9229f0414476a112ff",
}


def fetch(root, key):
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == FILES[key]:
                return path
        raise ValueError(f"{path} hash mismatch, use a fresh directory")
    print("downloading", key, flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        digest = hashlib.sha256()
        with urlopen(BASE + key, timeout=100) as response, temp.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                file.write(chunk)
        if digest.hexdigest() != FILES[key]:
            raise ValueError("unexpected file digest")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def prepare(root, stride):
    import av
    import pyarrow.parquet as pq
    controls, metadata, video = [fetch(root, key) for key in FILES]
    table = pq.read_table(controls)
    episodes = pq.read_table(metadata)
    starts = np.arange(50) * 400
    np.testing.assert_array_equal(episodes["dataset_from_index"].to_numpy(), starts)
    np.testing.assert_array_equal(episodes["dataset_to_index"].to_numpy(), starts + 400)
    np.testing.assert_allclose(episodes["videos/observation.images.cam_high/from_timestamp"].to_numpy(),
                               starts / 50, atol=.005)
    np.testing.assert_array_equal(table["episode_index"].to_numpy(), np.repeat(np.arange(50), 400))
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.tile(np.arange(400), 50))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.tile(np.arange(400)/50, 50), atol=.001)
    x = torch.tensor(table["action"].to_pylist(), dtype=torch.float32).reshape(50, 400, 14)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite action")
    frames = np.empty((20000 // stride, 72, 96, 3), dtype=np.uint8)
    count = 0
    with av.open(str(video)) as container:
        container.streams.video[0].codec_context.thread_type = "AUTO"
        for frame in container.decode(video=0):
            if count >= 20000 or abs(frame.time - count / 50) > .005:
                raise ValueError(f"misaligned camera stream at {count}")
            if count % stride == 0:
                frames[count // stride] = frame.reformat(width=96, height=72, format="rgb24").to_ndarray()
            count += 1
    if count != 20000:
        raise ValueError("incomplete RGB stream")
    rgb = torch.from_numpy(frames).reshape(50, -1, 72, 96, 3).permute(0, 1, 4, 2, 3).contiguous()
    # Transition t -> t+1 consumes the commands within that interval only.
    actions = x.reshape(50, -1, stride, 14).mean(2)
    result = dict(rgb=rgb, actions=actions, fps=50 / stride, revision=REVISION, stride=stride)
    output = root / f"rgb{stride}.pt"
    atomic_save(result, output)
    print(output, tuple(rgb.shape), tuple(actions.shape))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/cups"))
    p.add_argument("--stride", type=int, choices=[1, 2, 4, 5, 8, 10], default=5)
    args = p.parse_args()
    prepare(args.root, args.stride)


if __name__ == "__main__":
    main()
