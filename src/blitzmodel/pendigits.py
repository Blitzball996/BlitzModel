"""Reproducible writer-disjoint motion forecast from UCI's raw UNIPEN coordinates.

E. Alpaydin and F. Alimoglu, Pen-Based Recognition of Handwritten Digits,
UCI Machine Learning Repository, https://doi.org/10.24432/C5MG6K
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Transformation: first continuous stroke, fixed prefix, velocities and direction labels.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
SHA256 = "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64"


def transitions(raw, split):
    for index, segment in enumerate(raw.split(".SEGMENT DIGIT")[1:]):
        stroke = segment.partition(".PEN_DOWN")[2].partition(".PEN_UP")[0]
        points = [(int(x), int(y)) for x, y in re.findall(r"(?m)^[ \t]*(-?\d+)[ \t]+(-?\d+)[ \t]*\r?$", stroke)]
        if len(points) < 18:
            continue

        def velocities(first):
            return [(points[i][axis] - points[i - 1][axis]) / 20.0
                    for i in range(first, first + 4) for axis in (0, 1)]

        # Prefix ends at point 12. The observed action is 12 -> 13.
        # The next four increments and outcome begin after this action.
        yield dict(text="Pen motion", episode_id=f"{split}-{index}",
                   event=velocities(9), future_event=velocities(14),
                   action=int(points[13][0] > points[12][0]),
                   outcome=int(points[17][0] > points[13][0]))


def main(argv=None):
    from unlzw3 import unlzw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/pen"))
    parser.add_argument("--archive", type=Path, help="use an existing official zip")
    args = parser.parse_args(argv)
    if args.archive:
        blob = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            blob = response.read(4_000_000)
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("unexpected UCI archive hash, check the source before use")
    args.out.mkdir(exist_ok=True, parents=True)
    seen = set()
    with ZipFile(BytesIO(blob)) as archive:
        for ext, split in (("tra", "train"), ("tes", "valid")):
            raw = unlzw(archive.read(f"pendigits-orig.{ext}.Z")).decode("latin1")
            rows = []
            for row in transitions(raw, split):
                key = tuple(row["event"] + [row["action"]] + row["future_event"])
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
            if not rows:
                raise ValueError("no usable trajectories")
            path = args.out / (split + ".jsonl")
            payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
            if path.exists() and path.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"{path} has different contents, select a new --out")
            path.write_text(payload, encoding="utf-8")
            print(json.dumps(dict(split=split, rows=len(rows),
                                  majority=max(sum(r["action"] == i for r in rows) for i in (0, 1)) / len(rows),
                                  persistence=sum((r["event"][-2] > 0) == r["action"] for r in rows) / len(rows),
                                  follow_action_brier=sum(r["action"] != r["outcome"] for r in rows) / len(rows))))
    print(__doc__)


if __name__ == "__main__":
    main()
