"""Local-only evidence store. Safe to import in isolation from either engine or judges."""

from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WORK = REPO.parent
DOCS = REPO / "docs/similarity_study"
CACHE = WORK / ".cache/similarity_study"
OUT = WORK / "Downloads/PyBotTTS-Similarity"
R52 = WORK / ".cache/cyber_r52"
R3 = WORK / ".cache/cyber_r3"
F5 = WORK / ".cache/cloud_out/p9_f5_targets"
P9 = REPO / "exp_20_pybot_larynx/samples/zh_nat_p9/heldout_manifest.json"
LOCAL = REPO / "docs/source_study/local-sources.json"
NAMES = {"welt": "Welt", "huo": "藿藿", "zhuang": "庄方怡"}
SP = tuple(NAMES)
OTHER = ("ssb0073", "ssb0005", "sparkle")
RECORDING = Path.home() / "Music/clonewav"
STAGE = REPO / "docs/segment_study/stage-w79d.json"
PIN = "06c0423d77b6813e040a6d9356c96816447829780c06e4b5e4710cf3d07932dc"
OLD = "02e72d0e197ba6bc776582dd87b190116eb92579a7a9f3944a2ca5d35add57bd"
CODE = REPO / "tools/naturalness"
DIRECT = REPO / "docs/gates/cyber_r52"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def serial(o):
    return json.dumps(
        o, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def token(data):
    return hashlib.sha256(serial(data).encode()).hexdigest()


def rel(p):
    return p.relative_to(WORK).as_posix()


def local_path(s):
    if s not in SP[1:]:
        raise ValueError("Unknown single prompt")
    return RECORDING / (NAMES[s] + "1.wav")


def checked(root, key):
    p = root / key
    if p.resolve() != p or not p.is_relative_to(root) or p.relative_to(root).as_posix() != key:
        raise ValueError("Unsafe location " + key)
    return p


def store(p, b):
    if p.resolve() != p or not p.is_relative_to(WORK):
        raise ValueError("Unsafe destination")
    if p.exists():
        if p.read_bytes() != b:
            raise ValueError("Output changed " + str(p))
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
        tmp.write(b)
    if p.exists():
        raise FileExistsError(p)
    os.rename(tmp.name, p)


def save(p, o):
    store(
        p,
        (
            json.dumps(o, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
        ).encode(),
    )


def lock(name, files, record=False, external=None):
    p = DOCS / (name + "-lock.json")
    members = set(
        [HERE / "__init__.py", HERE / "study.py", DOCS / (name + "-protocol.md"), *files]
    )
    if any(not a.is_relative_to(WORK) or a.resolve() != a for a in members):
        raise ValueError("Unresolved study dependency")
    inputs = dict(files={rel(a): sha(a) for a in sorted(members)}, external=external or {})
    h = token(inputs)
    if record and not p.exists():
        if (DOCS / (name + ".json")).exists() or (CACHE / name).exists():
            raise ValueError("Measurements predate lock")
        save(
            p,
            dict(
                utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sha256=h,
                inputs=inputs,
            ),
        )
    item = read(p)
    if item["sha256"] != h or item["inputs"] != inputs:
        raise ValueError("Frozen inputs changed " + name)
    return h
