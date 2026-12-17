"""Verify the W42a snapshot including both ancestor bundles without extracting files.

Works as a standalone script using only the Python standard library.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import re
import wave
from zipfile import ZipFile

DOC = "PyBot-TTS/docs/register_study/"
SOUND = "Downloads/PyBotTTS-Welt/"
TOOLS = "PyBot-TTS/tools/naturalness/register_study/"
STAGE_SHA = "70bc40bb9ef99a15393f98166d5550d0cff44cbec9555f3aa22f88f59a93b7fa"
PARENTS = {
    "Downloads/PyBotTTS-C0-Prediction/PyBotTTS-C0-Prediction.zip": (
        "cdefa620ca31eb2180a55dcaff4badd8a1e6cc57c4cdc8b487b1602c8e30f1f4",
        915,
    ),
    "Downloads/PyBotTTS-C0-Solver/PyBotTTS-C0-Solver.zip": (
        "b372615b731c32f2bb6fa951290658132870a33193d3284ac613c5b5d788ba13",
        31,
    ),
}


def checksum(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def parse(data):
    checks = {}
    unique = set()
    for line in data.decode("utf8").splitlines():
        h, sep, name = line.partition("  ")
        p = PureWindowsPath(name)
        if (
            not re.fullmatch(r"[a-f0-9]{64}", h)
            or not sep
            or not name
            or p.anchor
            or ".." in p.parts
            or p.as_posix() != name
            or ":" in name
            or "\0" in name
            or name.casefold() == "sha256.txt"
            or name.casefold() in unique
            or any(x.rstrip(" .") != x for x in p.parts)
        ):
            raise ValueError("Unsafe or duplicate member")
        unique.add(name.casefold())
        checks[name] = h
    if not checks or list(checks) != sorted(checks):
        raise ValueError("Incorrect index")
    return checks


def contents(z):
    entries = parse(z.read("SHA256.txt"))
    if z.namelist() != [*entries, "SHA256.txt"]:
        raise ValueError("Unexpected archive layout")
    for k, h in entries.items():
        with z.open(k) as src:
            if checksum(src) != h:
                raise ValueError("Bad member " + k)
    return entries


def audio(z, entries, stats):
    index = csv.DictReader(io.StringIO(z.read(DOC + "takes.csv").decode("utf-8-sig")))
    table = {}
    count = {}
    for r in index:
        key = SOUND + r["file"]
        if entries.get(key) != r["file_sha256"]:
            raise ValueError("Audio digest " + key)
        table.setdefault(key, []).append(r)
        count[r["condition"]] = count.get(r["condition"], 0) + 1
    if (
        set(table) != {k for k in entries if k.startswith(SOUND) and k.endswith(".wav")}
        or count != stats["takes"]
        or len(table) != stats["files"]
    ):
        raise ValueError("Unlisted listening file or missing take")
    frames = 0
    for key, lines in table.items():
        data = io.BytesIO(z.read(key))
        with wave.open(data, "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 3, 24000):
                raise ValueError("PCM format")
            frames += f.getnframes()
            for i, line in enumerate(lines, 1):
                if int(line["take"]) != i:
                    raise ValueError("Take order")
                n = int(line["samples"])
                gap = int(line["start_sample"]) - f.tell()
                if gap not in ((13200, 16800) if i > 1 else (0,)) or any(f.readframes(gap)):
                    raise ValueError("Gap")
                buf = f.readframes(n)
                if n < 1 or len(buf) != 3 * n or not any(buf):
                    raise ValueError("Audio truncation")
            if f.tell() != f.getnframes():
                raise ValueError("Extra audio")
    if frames != stats["frames"]:
        raise ValueError("Audio length mismatch")


def verify(path, known=None):
    path = Path(path)
    with path.open("rb") as f:
        h = checksum(f)
    if known is not None:
        if known.lower() != h:
            raise ValueError("ZIP SHA-256 mismatch")
    elif (
        path.with_suffix(path.suffix + ".sha256").read_text(encoding="ascii")
        != f"{h}  {path.name}\n"
    ):
        raise ValueError("External digest mismatch")
    with ZipFile(path) as z:
        entries = contents(z)
        if entries.get(DOC + "stage-w42a.json") != STAGE_SHA:
            raise ValueError("Wrong snapshot")
        state = json.loads(z.read(DOC + "stage-w42a.json"))
        for key in (
            DOC + "README.md",
            DOC + "listening.md",
            TOOLS + "README.md",
            TOOLS + "archive.py",
            TOOLS + "verify_bundle.py",
            "恢复说明.txt",
        ):
            if key not in entries:
                raise ValueError("Missing documentation " + key)
        for k, v in state["numerical"].items():
            if entries.get(k) != v:
                raise ValueError("Wrong coefficients " + k)
        for k, v in (("local-cache.sha256", "local_sha256"), ("takes.csv", "takes_sha256")):
            if entries.get(DOC + k) != state[v]:
                raise ValueError("Different manifest")
        for k, h0 in state["documents"]["studies"].items():
            r = json.loads(z.read(DOC + k + "-lock.json"))
            obj = {s: r[s] for s in ("inputs", "parents")}
            if (
                r["sha256"] != h0
                or hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest() != h0
            ):
                raise ValueError("Incorrect study " + k)
            for name, wanted in obj["inputs"].items():
                if (name in entries or name.startswith((DOC, TOOLS))) and entries.get(
                    name
                ) != wanted:
                    raise ValueError("Changed archived study input " + name)
        audio(z, entries, state["audio"])
        for k, (target, n) in PARENTS.items():
            if entries.get(k) != target or z.read(k + ".sha256").decode("ascii").split() != [
                target,
                Path(k).name,
            ]:
                raise ValueError("Wrong predecessor " + k)
            with ZipFile(io.BytesIO(z.read(k))) as parent:
                if len(contents(parent)) != n:
                    raise ValueError("Incomplete predecessor " + k)
    return dict(
        files=len(entries),
        audio=state["audio"]["files"],
        takes=sum(state["audio"]["takes"].values()),
        ancestors=sum(n for _, n in PARENTS.values()),
        bytes=path.stat().st_size,
        sha256=h,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256")
    a = p.parse_args()
    print(json.dumps(verify(a.path, a.sha256), indent=2))
