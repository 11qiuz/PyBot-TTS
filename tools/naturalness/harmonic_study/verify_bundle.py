"""Independent W52d ZIP and audio verification. Python standard library only. No extraction."""

from __future__ import annotations
import argparse
from pathlib import Path, PureWindowsPath
import csv
import io
import json
from hashlib import sha256
import re
import wave
from zipfile import ZipFile

DOCS = "PyBot-TTS/docs/harmonic_study/"
TOOLS = "PyBot-TTS/tools/naturalness/harmonic_study/"
SOUNDS = "Downloads/PyBotTTS-Welt-Harmonics/"
PARENT = "Downloads/PyBotTTS-Welt/PyBotTTS-Welt-W42a.zip"
PREVIOUS = "1944252d657bc28cb77aec892b381c19823d7b94066fdf1ab062abb1cb42fc19"
META = DOCS + "stage-w52d.json"


def digest(stream):
    h = sha256()
    for buf in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(buf)
    return h.hexdigest()


def manifest(data):
    out = {}
    seen = set()
    for line in data.decode("utf8").splitlines():
        h, _, key = line.partition("  ")
        p = PureWindowsPath(key)
        if (
            not re.fullmatch("[0-9a-f]{64}", h)
            or not key
            or p.anchor
            or p.as_posix() != key
            or ".." in p.parts
            or ":" in key
            or "\0" in key
            or key.casefold() == "sha256.txt"
            or key.casefold() in seen
            or any(q.rstrip(" .") != q for q in p.parts)
        ):
            raise ValueError("Unsafe or duplicate member")
        seen.add(key.casefold())
        out[key] = h
    if not out or sorted(out) != list(out):
        raise ValueError("Unordered index")
    return out


def check_entries(z):
    files = manifest(z.read("SHA256.txt"))
    if z.namelist() != [*files, "SHA256.txt"]:
        raise ValueError("Unexpected archive layout")
    for key, h in files.items():
        with z.open(key) as stream:
            if digest(stream) != h:
                raise ValueError("Digest mismatch " + key)
    return files


def audio_hash(raw):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 3, 24000, 0, "NONE", "not compressed"))
        f.writeframes(raw)
    return sha256(buf.getvalue()).hexdigest()


def verify_audio(z, files, meta):
    items = csv.DictReader(io.StringIO(z.read(DOCS + "takes.csv").decode("utf-8-sig")))
    grouped = {}
    counts = {"text": 0, "same_utterance": 0}
    for row in items:
        key = SOUNDS + row["file"]
        if files.get(key) != row["file_sha256"]:
            raise ValueError("Missing audio or mismatched digest")
        grouped.setdefault(key, []).append(row)
        counts[row["condition"]] += 1
    single = json.loads(z.read(DOCS + "rain.json"))
    one = SOUNDS + single["file"]
    if files.get(one) != single["sha256"] or single["type"] != "text":
        raise ValueError("New sentence changed")
    if (
        set(grouped) | {one} != {k for k in files if k.endswith(".wav")}
        or counts != meta["takes"]
        or len(grouped) != meta["panels"]
    ):
        raise ValueError("Listening index mismatch")
    frames = 0
    for key in (*grouped, one):
        with wave.open(io.BytesIO(z.read(key)), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 3, 24000):
                raise ValueError("PCM format")
            if key == one:
                if f.getnframes() != single["frames"] or not any(f.readframes(single["frames"])):
                    raise ValueError("Missing single take")
                continue
            frames += f.getnframes()
            for j, item in enumerate(grouped[key], 1):
                d = 0 if j == 1 else 16800
                if (
                    int(item["take"]) != j
                    or int(item["start_sample"]) != f.tell() + d
                    or any(f.readframes(d))
                ):
                    raise ValueError("Unexpected order or spacing")
                n = int(item["samples"])
                raw = f.readframes(n)
                if (
                    n <= 0
                    or len(raw) != 3 * n
                    or not any(raw)
                    or audio_hash(raw) != item["output_sha256"]
                ):
                    raise ValueError("Take digest mismatch")
            if f.tell() != f.getnframes():
                raise ValueError("Unexpected trailing audio")
    if frames != meta["frames"]:
        raise ValueError("Wrong total duration")


def verify(path, known=None):
    p = Path(path)
    with p.open("rb") as f:
        signature = digest(f)
    if known is not None:
        if signature != known.lower():
            raise ValueError("ZIP SHA-256 mismatch")
    elif p.with_suffix(".zip.sha256").read_text(encoding="ascii") != f"{signature}  {p.name}\n":
        raise ValueError("External digest mismatch")
    with ZipFile(p) as z:
        files = check_entries(z)
        if files.get(PARENT) != PREVIOUS or z.read(PARENT + ".sha256").decode(
            "ascii"
        ).split() != [PREVIOUS, PARENT.split("/")[-1]]:
            raise ValueError("Unexpected parent")
        with ZipFile(io.BytesIO(z.read(PARENT))) as old:
            ancestor = check_entries(old)
        state = json.loads(z.read(META))
        for key in (
            DOCS + "README.md",
            DOCS + "listening.md",
            TOOLS + "README.md",
            TOOLS + "say.py",
            TOOLS + "archive.py",
            TOOLS + "verify_bundle.py",
            SOUNDS + "00-先读我.txt",
            "恢复说明.txt",
        ):
            if key not in files:
                raise ValueError("Missing entry " + key)
        cache = manifest(z.read(DOCS + "local-cache.sha256"))
        if (
            len(cache) != state["cache_files"]
            or len(state["locks"]) != 23
            or state["incomplete"] != ["diction"]
        ):
            raise ValueError("Study count")
        for k, h in state["snapshot"].items():
            if files.get(k) != h:
                raise ValueError("Snapshot mismatch " + k)
        for name, token in state["locks"].items():
            data = json.loads(z.read(DOCS + name + "-lock.json"))
            inputs = data["inputs"]
            if (
                token != data["sha256"]
                or sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() != token
            ):
                raise ValueError("Wrong input lock " + name)
            for k, h in inputs.items():
                if files.get(k, ancestor.get(k, cache.get(k))) != h:
                    raise ValueError("Missing input digest " + k)
            if name in state["incomplete"]:
                if DOCS + name + ".json" in files:
                    raise ValueError("A stopped study was counted")
                continue
            r = json.loads(z.read(DOCS + name + ".json"))
            if r["version"] != token or (
                "table" in r and r["table"] != files.get(DOCS + name + ".csv")
            ):
                raise ValueError("Inconsistent experiment " + name)
            for case, h in r.get("cases", {}).items():
                if cache.get(".cache/harmonic_study/" + name + "/" + case + ".json") != h:
                    raise ValueError("Case hash mismatch")
        verify_audio(z, files, state["audio"])
    return dict(
        files=len(files),
        predecessor=len(ancestor),
        locks=len(state["locks"]),
        panels=state["audio"]["panels"],
        takes=state["audio"]["takes"],
        single=1,
        bytes=p.stat().st_size,
        sha256=signature,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    print(json.dumps(verify(args.path, args.sha256), indent=2))
