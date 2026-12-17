"""Verify W74–79 offline study inputs, results and speech comparisons."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from ..c0_dynamics.corpus import fingerprint, read, digest, WORKSPACE
from ..register_study import playlist
from . import study as st


ORDER = (
    "material",
    "cross",
    "account",
    "sequence",
    "support",
    "last",
    "triples",
    "duets",
    "vowel",
    "low",
    "spread",
    "regions",
    "travel_test",
    "location",
    "gates",
    "edge",
    "contact",
    "frozen",
    "transcribe",
    "studio",
    "solos",
)
LIVE = ("material", "low", "studio", "solos")
AUDIO = ("cross", "last", "transcribe", "studio")


def verify_file(k, h):
    p = WORKSPACE / k
    if (
        not p.is_relative_to(WORKSPACE)
        or p.resolve() != p
        or not p.is_file()
        or p.relative_to(WORKSPACE).as_posix() != k
        or fingerprint(p) != h
    ):
        raise ValueError("Changed input " + k)
    return p


def index():
    locks, hashes = {}, {}

    def note(k, h):
        if k in hashes and hashes[k] != h:
            raise ValueError("Multiple versions of " + k)
        hashes[k] = h

    if {p.stem[:-5] for p in st.DOCS.glob("*-lock.json")} != set(ORDER):
        raise ValueError("Incomplete experiments")
    for name in ORDER:
        lock = read(st.DOCS / (name + "-lock.json"))
        data = read(st.DOCS / (name + ("-audio" if name in AUDIO else "") + ".json"))
        if (
            digest(json.dumps(lock["inputs"], sort_keys=True)) != lock["sha256"]
            or lock["sha256"] != data["version"]
        ):
            raise ValueError("Lock mismatch " + name)
        locks[name] = lock["sha256"]
        for k, h in lock["inputs"].items():
            note(k, h)
        for key, v in data.get("cases", {}).items():
            if not key.isidentifier():
                raise ValueError("Unexpected script name")
            binary = name in ("material", "low")
            f = st.CACHE / name / (key + (".npz" if binary else ".json"))
            note(f.relative_to(WORKSPACE).as_posix(), v["file"] if binary else v)
            if binary:
                continue
            r = read(f)
            if (
                r["version"] != data["version"]
                or r.get("pcm", {}) != data["pcm"][key]
                or st.key(r["sp"], r["uid"]) != key
            ):
                raise ValueError("Changed case " + name + "/" + key)
    for k, h in hashes.items():
        verify_file(k, h)
    return locks, hashes


def listening():
    rows = [q for n in AUDIO for q in read(st.DOCS / (n + "-audio.json"))["files"]]
    if [int(r["file"].split("-")[0]) for r in rows] != list(range(125, 135)):
        raise ValueError("Incomplete panels")
    sources = {}
    for r in rows:
        if r["kind"] != "text":
            raise ValueError("Unexpected material")
        playlist.check(st.DEST, r)
        for t in r["takes"]:
            key = (r["file"], t["label"])
            if key in sources:
                raise ValueError("Duplicate condition")
            sources[key] = t["input_sha256"]
    singles = {}
    for stem, v in read(st.DOCS / "solos.json")["files"].items():
        if not stem.replace("-", "").isdigit():
            raise ValueError("Bad file name")
        p = st.DEST / "renders" / (stem + ".wav")
        f = p.with_suffix(".json")
        q = read(f)
        if (
            p.resolve() != p
            or f.resolve() != f
            or fingerprint(f) != v["receipt"]
            or fingerprint(p) != v["sha256"]
            or v["sha256"] != q["sha256"]
            or q["source"] != "text"
            or q.get("sample_rate", q.get("sr")) != 24000
            or p.stat().st_size != 44 + q["frames"] * 3
            or v["seed"] != q["seed"]
            or sources.get((v["parent"], v["key"])) != q["sha256"]
        ):
            raise ValueError("Unlinked single " + stem)
        for gap in q["rests"]:
            if gap["stop"] - gap["start"] != gap["requested"]:
                raise ValueError("Changed pause")
        singles[stem] = v["sha256"]
    if len(singles) != 32 or len(sources) != 40:
        raise ValueError("Incomplete comparisons")
    return rows, singles


def invoke(name, mode, workers):
    module = name
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        __package__ + "." + module,
        mode,
        "--workers",
        str(workers),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=st.REPO)
    if r.returncode:
        raise RuntimeError(name + " " + mode + "\n" + r.stdout[-3200:].decode("utf8", "replace"))
    print("OK", name, mode, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("index", "audio", "reports", "live", "all"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    args = p.parse_args()
    if args.task != "audio":
        locks, hashes = index()
        print("OK", len(locks), "locks", len(hashes), "inputs", flush=True)
    rows, singles = listening()
    print(
        "OK",
        len(rows),
        "panels",
        sum(len(r["takes"]) for r in rows),
        "takes",
        len(singles),
        "individual exports",
        flush=True,
    )
    if args.task in ("reports", "all"):
        for name in ORDER:
            invoke(name, "report", args.workers)
    if args.task in ("live", "all"):
        for name in LIVE:
            invoke(name, "live", args.workers)


if __name__ == "__main__":
    main()
