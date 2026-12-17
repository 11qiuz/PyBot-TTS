"""Standalone W68d verifier. Python standard library. Never extracts an archive."""

from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path, PureWindowsPath
import re
from zipfile import ZipFile
import wave

DOCS = "PyBot-TTS/docs/phrase_study/"
TOOLS = "PyBot-TTS/tools/naturalness/phrase_study/"
SOUND = "Downloads/PyBotTTS-Performance/"
PREVIOUS = "048610af580c3450dec46f66cc53e8260830a6fb2d38aa3395df37f975eafb28"
MARK = DOCS + "stage-w68d.json"


def digest(f):
    h = sha256()
    for b in iter(lambda: f.read(1048576), b""):
        h.update(b)
    return h.hexdigest()


def sha(p):
    with p.open("rb") as f:
        return digest(f)


def manifest(data):
    seen = set()
    out = {}
    for line in data.decode("utf8").splitlines():
        h, _, name = line.partition("  ")
        p = PureWindowsPath(name)
        key = name.casefold()
        if (
            not re.fullmatch("[0-9a-f]{64}", h)
            or p.anchor
            or not name
            or p.as_posix() != name
            or ".." in p.parts
            or key == "sha256.txt"
            or key in seen
            or any(s in name for s in (":", "\0", "\\"))
            or any(v != v.rstrip(" .") for v in p.parts)
        ):
            raise ValueError("Unsafe or duplicate member")
        seen.add(key)
        out[name] = h
    if not out or list(out) != sorted(out):
        raise ValueError("Unsorted index")
    return out


def pcm_hash(raw):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as q:
        q.setparams((1, 3, 24000, 0, "NONE", "not compressed"))
        q.writeframes(raw)
    return sha256(stream.getvalue()).hexdigest()


def frames(z, key):
    with wave.open(io.BytesIO(z.read(key)), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 3, 24000):
            raise ValueError("Expected raw mono PCM24 at 24 kHz")
        raw = f.readframes(f.getnframes())
        if not any(raw) or len(raw) != 3 * f.getnframes():
            raise ValueError("Empty or truncated audio")
        return raw


def audio(z, index, meta):
    panels = {}
    for name in index:
        if name.startswith(DOCS) and name.endswith("-audio.json"):
            for row in json.loads(z.read(name)):
                if row["file"] in panels or row["kind"] != "text":
                    raise ValueError("Unexpected audio source")
                panels[row["file"]] = row
    for group in json.loads(z.read(DOCS + "confusion.json"))["groups"].values():
        row = group["audio"]
        if row["file"] in panels or row["kind"] != "text":
            raise ValueError("Unexpected lexical audio")
        panels[row["file"]] = row
    if sorted(int(k.split("-")[0]) for k in panels) != list(range(98, 119)):
        raise ValueError("Incomplete panels")
    rows = list(csv.DictReader(io.StringIO(z.read(DOCS + "takes.csv").decode("utf-8-sig"))))
    k = 0
    samples = 0
    sources = set()
    for name, q in sorted(panels.items(), key=lambda p: int(p[0].split("-")[0])):
        p = SOUND + name
        if index.get(p) != q["sha256"]:
            raise ValueError("Missing panel " + p)
        raw = frames(z, p)
        off = 0
        for j, t in enumerate(q["takes"], 1):
            gap = 0 if j == 1 else 16800
            if any(raw[off * 3 : (off + gap) * 3]):
                raise ValueError("Audible gap")
            off += gap
            a, b = off, off + t["frames"]
            ref = rows[k]
            if (
                t["start"] != a
                or b <= a
                or ref["file"] != name
                or int(ref["take"]) != j
                or ref["label"] != t["label"]
                or ref["condition"] != "text"
                or int(ref["start_sample"]) != a
                or int(ref["samples"]) != b - a
                or ref["file_sha256"] != q["sha256"]
                or ref["input_sha256"] != t["input_sha256"]
                or pcm_hash(raw[a * 3 : b * 3]) != t["output_sha256"]
                or ref["output_sha256"] != t["output_sha256"]
            ):
                raise ValueError("Take mismatch " + p)
            sources.add(t["input_sha256"])
            k += 1
            off = b
        samples += off
        if off != q["frames"] or off * 3 != len(raw):
            raise ValueError("Wrong panel length")
    singles = meta["singles"]
    keys = {SOUND + name for name in panels}
    for name, h in singles.items():
        file = SOUND + "renders/" + name
        q = json.loads(z.read(file + ".json"))
        p = file + ".wav"
        keys.add(p)
        if (
            index.get(p) != h
            or h != q["sha256"]
            or q["source"] != "text"
            or h not in sources
            or len(data := frames(z, p)) != q["frames"] * 3
            or q["seed"] != 6391
            or q["sample_rate"] != 24000
        ):
            raise ValueError("Bad individual take " + name)
        prev = 0
        for u in q["units"]:
            if not prev <= u["start"] <= u["rime"] <= u["end"] <= q["frames"]:
                raise ValueError("Invalid word timing")
            prev = u["end"]
        for c in q.get("catches", []):
            u = q["units"][c["unit"] - 1]
            if not u["rime"] <= c["center"] < u["end"]:
                raise ValueError("Misaligned catch")
        last = 0
        for e in q.get("events", []):
            a, b, i = e["start"], e["end"], e["after"]
            if (
                not last <= a < b <= q["frames"]
                or (b - a) != 24 * e["ms"]
                or (i > 0 and q["units"][i - 1]["end"] > a)
                or (i < len(q["units"]) and q["units"][i]["start"] < b)
                or pcm_hash(data[3 * a : 3 * b]) != e["sha256"]
            ):
                raise ValueError("Cue overlap or corruption")
            last = b
        for e in q["rests"]:
            audible = sum(
                x["end"] - x["start"] for x in q.get("events", []) if x["after"] == e["after"]
            )
            if e.get("event_samples", 0) != audible or (
                "quiet" in e and sum(b - a for a, b in e["quiet"]) != e["requested"]
            ):
                raise ValueError("Cue duration mismatch")
            if (
                not 0 <= e["start"] <= e["stop"] <= q["frames"]
                or e["stop"] - e["start"] - audible != e["requested"]
            ):
                raise ValueError("Unexpected pause")
        for e in q.get("lengths", []):
            if (
                e["end"] - e["start"] != 24 * e["target_ms"]
                or e["start"] != q["units"][e["first"] - 1]["rime" if e["nucleus"] else "start"]
                or e["end"] != q["units"][e["last"] - 1]["end"]
            ):
                raise ValueError("Unexpected requested length")
    if (
        keys != {n for n in index if n.endswith(".wav")}
        or len(singles) != 30
        or len(rows) != k
        or k != 54
        or samples != meta["panel_frames"]
    ):
        raise ValueError("Audio inventory mismatch")
    return dict(panels=len(panels), takes=k, singles=len(singles))


def verify(path, known=None):
    p = Path(path)
    expected = known
    if expected is None:
        h, name = p.with_suffix(".zip.sha256").read_text(encoding="ascii").strip().split("  ")
        if name != p.name:
            raise ValueError("Wrong filename in checksum")
        expected = h
    if not re.fullmatch("[0-9a-f]{64}", expected) or sha(p) != expected:
        raise ValueError("Archive SHA256 mismatch")
    with ZipFile(p) as z:
        if sum(t.file_size for t in z.infolist()) > 160 * 1024**2:
            raise ValueError("Unexpected archive size")
        index = manifest(z.read("SHA256.txt"))
        if z.namelist() != [*index, "SHA256.txt"]:
            raise ValueError("Reordered or duplicate member")
        for k, h in index.items():
            if not k.startswith((DOCS, TOOLS, SOUND)) and k != "恢复说明.txt":
                raise ValueError("Unexpected path")
            with z.open(k) as fp:
                if digest(fp) != h:
                    raise ValueError("Checksum failure " + k)
        meta = json.loads(z.read(MARK))
        if (
            meta["name"] != "W68d"
            or meta["parent"] != PREVIOUS
            or meta["parent_stage"]
            != "3b78896a2270c708edf308acee58f4b7ab0cf3fba7ec338c10540e14064ea0fd"
            or meta["snapshot"]
            != {k: h for k, h in index.items() if k not in (MARK, "恢复说明.txt")}
        ):
            raise ValueError("Incorrect stage")
        for name, h in meta["locks"].items():
            handle = json.loads(z.read(DOCS + name + "-lock.json"))
            if (
                handle["sha256"] != h
                or sha256(json.dumps(handle["inputs"], sort_keys=True).encode()).hexdigest() != h
            ):
                raise ValueError("Lock mismatch")
            for key, v in handle["inputs"].items():
                if key in index and index[key] != v:
                    raise ValueError("Input drift " + key)
            out = DOCS + name + ".json"
            if out in index:
                r = json.loads(z.read(out))
                if r["version"] != h or ("table" in r and index[out[:-5] + ".csv"] != r["table"]):
                    raise ValueError("Bad output " + name)
        if (
            len(meta["locks"]) != 21
            or any(DOCS + k in index for k in ("dialog.json", "strong-audio.json"))
            or {DOCS + n + "-lock.json" for n in meta["locks"]}
            != {n for n in index if n.endswith("-lock.json")}
            or meta["superseded"] != {"dialog": "dialog_check", "strong": "strong_check"}
        ):
            raise ValueError("Unexpected studies")
        files = manifest(z.read(DOCS + "input.sha256"))
        if len(files) != meta["distinct_inputs"]:
            raise ValueError("Input inventory mismatch")
        for name in meta["locks"]:
            q = json.loads(z.read(DOCS + name + "-lock.json"))
            if any(files.get(k) != h for k, h in q["inputs"].items()):
                raise ValueError("Missing lock inputs")
        if any(
            name.lower().endswith(
                (".npz", ".npy", ".pkl", ".mp3", ".flac", ".ogg", ".pth", ".onnx")
            )
            for name in index
        ):
            raise ValueError("Unexpected material in archive")
        return dict(
            stage=meta["name"],
            entries=len(index),
            locks=len(meta["locks"]),
            sha256=expected,
            **audio(z, index, meta),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    print(json.dumps(verify(args.file, args.sha256), indent=2))
