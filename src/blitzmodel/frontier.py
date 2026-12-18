"""Check known public research sources without fetching model weights or executing repository code."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


def endpoint(key):
    kind, _, name = key.partition(":")
    if kind == "arxiv" and re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", name):
        return f"https://arxiv.org/abs/{name}"
    if not re.fullmatch(r"[A-Za-z0-9_-][\w.-]*/[A-Za-z0-9_-][\w.-]*", name, re.ASCII):
        raise ValueError("invalid research identifier")
    if kind == "hf":
        return f"https://huggingface.co/api/models/{name}"
    if kind == "github":
        return f"https://api.github.com/repos/{name}/commits/HEAD"
    raise ValueError("unsupported source")


def revision(key):
    request = Request(endpoint(key), headers={"User-Agent": "BlitzModel-public-research/1.0"})
    with urlopen(request, timeout=12) as response:
        body = response.read(4_000_000)
    if key.startswith("arxiv:"):
        match = re.search(rb'<blockquote class="abstract[^>]*>(.*?)</blockquote>', body, re.S)
        if not match:
            raise ValueError("missing paper abstract")
        content = b" ".join(match[1].split())
        return "abstract-sha256:" + hashlib.sha256(content).hexdigest()
    sha = json.loads(body)["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("missing revision")
    return sha


def check(keys, reference, lookup=revision, delay=time.sleep):
    results = {}
    last_paper = None
    for key in keys:
        if key.startswith("arxiv:"):
            now = time.monotonic()
            if last_paper is not None:
                delay(max(0, 3.1 - (now - last_paper)))
            last_paper = time.monotonic()
        try:
            value = lookup(key)
        except (OSError, ValueError, KeyError) as exc:
            results[key] = {"status": "unavailable", "error": str(exc)[:120]}
        else:
            previous = reference.get(key, {}).get("revision")
            status = "new" if previous is None else "same" if previous == value else "changed"
            results[key] = {"revision": value, "status": status}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=Path("configs/frontier.json"))
    p.add_argument("--baseline", type=Path, default=Path("benchmarks/revisions.json"))
    p.add_argument("--out", type=Path, default=Path("runs/frontier.json"))
    p.add_argument("--domain")
    args = p.parse_args()
    if args.out.resolve() in {args.baseline.resolve(), args.sources.resolve()}:
        p.error("output would overwrite a reference")
    sources = json.loads(args.sources.read_text(encoding="utf8"))
    if args.domain and args.domain not in sources:
        p.error("unknown domain")
    keys = [key for name, entries in sources.items() if not args.domain or name == args.domain for key in entries]
    baseline = json.loads(args.baseline.read_text(encoding="utf8"))["sources"] if args.baseline.exists() else {}
    rows = check(keys, baseline)
    report = {"checked": datetime.now(timezone.utc).isoformat(), "sources": rows}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in rows.items() if v["status"] != "same"}, indent=2))
    if any(v["status"] == "unavailable" for v in rows.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
