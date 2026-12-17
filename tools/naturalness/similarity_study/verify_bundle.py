"""Portable integrity check of the W85b/SV9 local incremental archive. Python stdlib."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import wave
from zipfile import ZipFile


CODA = "PyBot-TTS/docs/coda_study/stage-w85b.json"
SIM = "PyBot-TTS/docs/similarity_study/stage-sv9.json"
PARENT = "a8810cea80412d7ee99d9dcec5940d0aedc06b128c6865135e17eed6f31ed772"
PARENT_STAGE = "06c0423d77b6813e040a6d9356c96816447829780c06e4b5e4710cf3d07932dc"
AUDIT = "PyBot-TTS/docs/similarity_study/results/audit.json"
LIST = "members.sha256"
NOTE = "00-先读我.txt"
PORTABLE = "verify_bundle.py"
ALLOWED = {".md", ".json", ".py", ".wav", ".txt", ".sha256", ".csv", ".html"}
DIRECTORIES = (
    "PyBot-TTS/docs/coda_study/",
    "PyBot-TTS/docs/similarity_study/",
    "PyBot-TTS/tools/naturalness/coda_study/",
    "PyBot-TTS/tools/naturalness/similarity_study/",
    "Downloads/PyBotTTS-Coda/",
    "Downloads/PyBotTTS-Similarity/",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def checkname(k):
    parts = PurePosixPath(k)
    if (
        any(a in k for a in ("\\", ":", "\n", "\r", "\0"))
        or parts.is_absolute()
        or parts.as_posix() != k
        or ".." in parts.parts
    ):
        raise ValueError("Unsafe archive member")
    require(
        k in (NOTE, LIST, PORTABLE) or (k.startswith(DIRECTORIES) and parts.suffix in ALLOWED), k
    )
    if k.endswith(".wav"):
        require(
            k.startswith(("Downloads/PyBotTTS-Coda/", "Downloads/PyBotTTS-Similarity/Blind/")), k
        )
    else:
        require(
            not k.startswith(
                ("Downloads/PyBotTTS-Coda/factor/", "Downloads/PyBotTTS-Coda/renders/")
            )
            or k.endswith(".json"),
            k,
        )


def manifest(raw):
    out = {}
    for row in raw.decode("utf-8").splitlines():
        h, k = row.split("  ", 1)
        checkname(k)
        require(
            re.fullmatch("[0-9a-f]{64}", h) and k not in out and k != LIST,
            "Invalid checksum list",
        )
        out[k] = h
    require(
        list(out) == sorted(out) and len(set(x.casefold() for x in out)) == len(out),
        "Unordered or repeated paths",
    )
    return out


def read_check(read, contents=None):
    ids = manifest(read(LIST))
    if contents is not None:
        require(
            set(contents) == set(ids) | {LIST} and len(contents) == len(ids) + 1,
            "Inventory mismatch",
        )
    for k, h in ids.items():
        data = read(k)
        require(hashlib.sha256(data).hexdigest() == h, "Changed " + k)
        if k.endswith(".wav"):
            with wave.open(io.BytesIO(data), "rb") as f:
                require(
                    (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 24000, 3)
                    and f.getnframes() > 0,
                    k,
                )
                require(len(f.readframes(f.getnframes())) == 3 * f.getnframes(), k)
    a, b = (json.loads(read(x)) for x in (CODA, SIM))
    require(
        a["name"] == "W85b" and b["name"] == "SV9" and a["parent"] == b["parent"] == PARENT,
        "Wrong stage",
    )
    require(b["coda"] == ids[CODA] and b["audit"] == ids[AUDIT], "Wrong link")
    audit = json.loads(read(AUDIT))
    require(
        a["parent_stage"] == b["parent_stage"] == audit["parent"] == PARENT_STAGE
        and audit["prior"] == PARENT
        and audit["code"] == ids["PyBot-TTS/tools/naturalness/similarity_study/audit.py"]
        and all(ids[k] == r["sha256"] for k, r in audit["locks"].items()),
        "Broken link between measurements, code, inputs or prior stage",
    )
    expected = {}
    for d in (a, b):
        require(not set(expected) & set(d["snapshot"]), "Conflicting files")
        expected.update(d["snapshot"])
    require(
        {k: v for k, v in ids.items() if k not in (CODA, SIM, PORTABLE, NOTE)} == expected,
        "Mismatched snapshot",
    )
    require(
        ids[PORTABLE] == ids["PyBot-TTS/tools/naturalness/similarity_study/verify_bundle.py"],
        "Different verifier",
    )
    clips = [k for k in ids if k.endswith(".wav")]
    blind = [k for k in clips if "/Blind/" in k]
    require(
        len(clips) == audit["coda"]["wavs"] + audit["blind"]["wavs"] == 74
        and sorted(int(PurePosixPath(x).name[:3]) for x in blind) == list(range(135, 152)),
        "Missing listening groups",
    )
    for home, answer in (
        ("PyBotTTS-Coda", "coda_study/factor-key.json"),
        ("PyBotTTS-Similarity", "similarity_study/answer-key.json"),
    ):
        data = json.loads(read("PyBot-TTS/docs/" + answer))
        entries = (
            data["auditions"] if "auditions" in data else {r["file"]: r for r in data["items"]}
        )
        group = "Downloads/" + home + "/Blind/"
        require(
            {group + k for k in entries} == {k for k in blind if k.startswith(group)},
            "Incomplete blind key",
        )
        for name, q in entries.items():
            require(
                q["sha256"] == ids["Downloads/" + home + "/Blind/" + name],
                "Changed listening order",
            )
    return dict(files=len(ids) + 1, audio=len(clips), blind=len(blind))


def folder(root):
    root = root.resolve()

    def read(k):
        checkname(k)
        path = root / k
        require(path == path.resolve() and path.is_file(), k)
        return path.read_bytes()

    return read_check(read)


def archive(path, checksum=None):
    if checksum is not None:
        require(sha(path) == checksum.lower(), "ZIP digest mismatch")
    with ZipFile(path) as z:
        files = z.infolist()
        require(
            len(files) < 1000 and sum(x.file_size for x in files) < 512 * 1024 * 1024,
            "Out-of-scope size",
        )
        for x in files:
            checkname(x.filename)
            require(not x.is_dir() and not stat.S_ISLNK(x.external_attr >> 16), x.filename)
        return read_check(z.read, z.namelist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path(__file__).parent)
    parser.add_argument("--sha256", help="Digest from a separately retained record")
    args = parser.parse_args()
    if args.source.is_dir():
        if args.sha256:
            parser.error("--sha256 applies to a ZIP file")
        result = folder(args.source)
    else:
        result = archive(args.source, args.sha256)
        print("SHA-256", sha(args.source))
    print("Verified", result)


if __name__ == "__main__":
    main()
