"""Check both listening pages, WAV payloads and paired measurements together."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

from tools.naturalness.cyber_r3.common import read, sha
from .listening import DELIVERY, inspect_audio
from .report import DEST


def _entries(path: Path):
    text = path.read_text(encoding="utf-8")
    prefix = '<script id="samples" type="application/json">'
    start = text.index(prefix) + len(prefix)
    end = text.index("</script>", start)
    if "/*RECORDINGS*/" in text or text.count(prefix) != 1:
        raise ValueError("Expected one fully populated playlist")
    return json.loads(text[start:end]), text[:start] + text[end:]


def _identity(r):
    return r["area"], r["set"], r["speaker"], r["uid"], r["text"]


def _validate(path: Path, ledger, embedded=False):
    rows, source = _entries(path)
    seen = set()
    expected = {
        k
        for k, item in ledger.items()
        if not embedded
        or item["area"] == "reference"
        or item["set"] == "scenes"
        or (item["area"] == "studio" and item["set"] == "room24")
    }
    if len({_identity(r) for r in rows}) != len(rows):
        raise ValueError("Repeated listening group")
    for group in rows:
        expected_count = {"studio": 3, "reference": 3, "clone": 2}[group["area"]]
        if len(group["tracks"]) != expected_count:
            raise ValueError("Incomplete listening group")
        for t in group["tracks"]:
            k = t["file"]
            if k in seen or k not in expected or Path(k).name != k:
                raise ValueError(f"Unexpected file {k}")
            seen.add(k)
            r = ledger[k]
            if _identity(r) != _identity(group) or t["frames"] != r["frames"]:
                raise ValueError(f"Different labels for {k}")
            if embedded:
                prefix = "data:audio/wav;base64,"
                if not t["src"].startswith(prefix):
                    raise ValueError(f"External dependency for {k}")
                b = base64.b64decode(t["src"][len(prefix) :], validate=True)
            else:
                if t["src"] != "audio/" + k:
                    raise ValueError("Unexpected recording path")
                b = (path.parent / "audio" / k).read_bytes()
            if hashlib.sha256(b).hexdigest() != r["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {k}")
            _, p = inspect_audio(b, r["frames"])
            if p != t["peaks"]:
                raise ValueError(f"Waveform preview differs for {k}")
    if seen != expected:
        raise ValueError(f"Missing {len(expected - seen)} clips")
    print(path.name, len(rows), "groups", len(seen), "PCM24 recordings verified", flush=True)
    return source


def verify(dest: Path = DELIVERY, scores: Path = DEST):
    all_items = read(dest / "Full" / "audio-index.json")
    ledger = {r["file"]: r for r in all_items}
    if len(ledger) != len(all_items):
        raise ValueError("Repeated file names")
    full = _validate(dest / "Full" / "Start.html", ledger)
    inline = _validate(dest / "Listening-R4.html", ledger, True)
    if full != inline:
        raise ValueError("The two players use different code")
    measures = read(scores / "metrics.json")
    with (scores / "utterances.csv").open(encoding="utf-8-sig", newline="") as f:
        results = list(csv.DictReader(f))
    listen = {(r["set"], r["variant"], r["speaker"], r["uid"], r["text"], r["sha256"]) for r in all_items}
    scored = {(r["corpus"], r["variant"], r["sp"], r["uid"], r["text"], r["sha256"]) for r in results}
    if listen != scored or len(listen) != len(results) or measures["files"] != len(results):
        raise ValueError("Mismatch between listening tracks and per-utterance evaluation")
    for v, m in measures["pooled"]["all"].items():
        rows = [r for r in results if r["corpus"] != "scenes" and r["variant"] == v]
        if len(rows) != m["count"] or any(sum(int(r[k]) for r in rows) != m[k] for k in ("n", "edits")):
            raise ValueError(f"Inconsistent count or CER for {v}")
    by_hash = {r["sha256"]: k for k, r in ledger.items()}
    for reel in read(dest / "excerpts.json"):
        p = dest / reel["file"]
        if sha(p) != reel["sha256"]:
            raise ValueError("Changed excerpt")
        pcm, _ = inspect_audio(p.read_bytes(), reel["frames"])
        originals = []
        for entry in reel["clips"]:
            name = by_hash[entry["sha256"]]
            original = ledger[name]
            if (entry["text"], entry["sp"], entry["uid"]) != (
                original["text"],
                original["speaker"],
                original["uid"],
            ):
                raise ValueError("Incorrect excerpt label")
            originals.append(
                inspect_audio((dest / "Full" / "audio" / name).read_bytes(), original["frames"])[0]
            )
        if pcm != bytes(72 * reel["pause_ms"]).join(originals):
            raise ValueError("Excerpt is not a bit-exact concatenation with silence")
    for demo in read(dest / "dialogues.json"):
        path = dest / demo["file"]
        if sha(path) != demo["sha256"]:
            raise ValueError("Changed dialogue demo")
        pcm, _ = inspect_audio(path.read_bytes(), demo["frames"])
        end = 0
        for i, t in enumerate(demo["turns"]):
            gap = 24 * demo["gap_ms"] if i else 0
            if t["offset"] != end + gap or any(pcm[end * 3 : (end + gap) * 3]):
                raise ValueError("Changed dialogue timing")
            end = t["offset"] + t["frames"]
        if end != demo["frames"]:
            raise ValueError("Missing dialogue samples")
    print("All audio hashes, excerpts and character counts agree.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--scores", type=Path, default=DEST)
    a = p.parse_args()
    verify(a.dest, a.scores)
