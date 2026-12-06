"""Package the NAT-01 WAV-equivalent clips into one offline comparison page."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from .m14_ruler import DEFAULT_OUT, read_json


def build(root, output):
    manifest = read_json(root / "manifest.json")
    trials = []
    for row in manifest["trials"]:
        item = {k: row[k] for k in ("key", "lang", "speaker", "uid", "text", "quick")}
        item["audio"] = {
            name: base64.b64encode((root / "audio" / row["key"] / f"{name}.flac").read_bytes()).decode("ascii")
            for name in manifest["systems"]
        }
        trials.append(item)
    data = {"schema": manifest["schema"], "systems": manifest["systems"], "trials": trials}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    working = output.with_suffix(".tmp")
    working.write_text(template.replace("__DATA__", payload, 1), encoding="utf-8")
    working.replace(output)
    print(f"{len(trials)} trials, {output.stat().st_size:,} bytes: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_OUT, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.root, args.output)


if __name__ == "__main__":
    main()
