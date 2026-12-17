"""Validate all W62–68 locks, regenerated tables and text-only auditions."""

from __future__ import annotations
import argparse
import io
import json
import runpy
import sys
import warnings
from contextlib import redirect_stdout
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import fingerprint, read, digest, WORKSPACE
from ..register_study import playlist
from . import study as st

ORDER = (
    "lines",
    "intent_audit",
    "transfer",
    "takes",
    "tail",
    "schedule",
    "dialog",
    "dialog_check",
    "encounters",
    "confusion",
    "corpus",
    "tone_check",
    "drama",
    "readback",
    "strong",
    "strong_check",
    "regions",
    "breathing",
    "timing",
    "passages",
    "gain",
)
AUDIO = ("takes", "encounters", "strong_check", "passages")
PRIOR = {"dialog": "dialog_check", "strong": "strong_check"}


def invoke(name, action):
    old = sys.argv
    try:
        clean()
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.filterwarnings(
                "ignore", message=".*found in sys.modules after import.*", category=RuntimeWarning
            )
            sys.argv = [name, action]
            runpy.run_module(__package__ + "." + name, run_name="__main__", alter_sys=True)
        clean()
    finally:
        sys.argv = old
    print("OK", name, action, flush=True)


def index():
    locks, hashes = {}, {}

    def expect(k, h):
        if k in hashes and hashes[k] != h:
            raise ValueError("Input drift " + k)
        hashes[k] = h

    if {p.stem[:-5] for p in st.DOCS.glob("*-lock.json")} != set(ORDER):
        raise ValueError("Unexpected lock inventory")
    for name in ORDER:
        p = st.DOCS / (name + "-lock.json")
        lock = read(p)
        if digest(json.dumps(lock["inputs"], sort_keys=True)) != lock["sha256"]:
            raise ValueError("Lock drift")
        for k, h in lock["inputs"].items():
            expect(k, h)
        locks[name] = lock["sha256"]
        result = st.DOCS / (name + ".json")
        if name in PRIOR or name in AUDIO:
            if result.exists() or (st.DOCS / (name + "-audio.json")).exists() != (name in AUDIO):
                raise ValueError("Invalid audio or superseded table")
            continue
        data = read(result)
        if data["version"] != lock["sha256"]:
            raise ValueError("Report drift")
        if name in ("lines", "corpus"):
            for sp, group in data["cases"].items():
                for uid, q in group.items():
                    f = st.CACHE / name / (st.key(sp, uid) + ".npz")
                    expect(f.relative_to(WORKSPACE).as_posix(), q["file"])
        elif name != "confusion":
            for k, h in data["cases"].items():
                f = st.CACHE / name / (k + ".json")
                expect(f.relative_to(WORKSPACE).as_posix(), h)
                r = read(f)
                if (
                    r["version"] != locks[name]
                    or r["pcm"] != data["pcm"][k]
                    or st.key(r["sp"], r["uid"]) != k
                ):
                    raise ValueError("Case drift " + k)
    for k, h in hashes.items():
        path = WORKSPACE / k
        if (
            not path.is_relative_to(WORKSPACE)
            or path.resolve() != path
            or path.relative_to(WORKSPACE).as_posix() != k
            or fingerprint(path) != h
        ):
            raise ValueError("Input drift " + k)
    return locks, hashes


def listening():
    from . import encounters as e, strong, passages

    rows = [r for a in AUDIO for r in read(st.DOCS / (a + "-audio.json"))]
    rows += [v["audio"] for v in read(st.DOCS / "confusion.json")["groups"].values()]
    if sorted(int(v["file"].split("-")[0]) for v in rows) != list(range(98, 119)):
        raise ValueError("Missing listen")
    singles = {}
    names = [f"{sp}-{u}-perform" for sp in st.SP for _, u in e.TRIPLES]
    names += [f"welt-{e.CLOCK[1]}-{k}" for k in e.CLOCK[2]]
    names += ["-".join(group) for cuts in strong.SCENES.values() for group in cuts]
    names += [f"cue-{sp}-{uid}-{k}" for sp, uid, keys in passages.SELECT.values() for k in keys]
    sources = set()
    for r in rows:
        if r["kind"] != "text":
            raise ValueError("Nontext audio")
        playlist.check(st.DEST, r)
        sources.update(t["input_sha256"] for t in r["takes"])
    if len(set(names)) != 30 or sum(len(r["takes"]) for r in rows) != 54:
        raise ValueError("Unexpected track count")
    for name in names:
        wav = st.DEST / "renders" / (name + ".wav")
        doc = read(wav.with_suffix(".json"))
        if (
            fingerprint(wav) != doc["sha256"]
            or doc["sha256"] not in sources
            or doc["source"] != "text"
            or doc["sample_rate"] != 24000
            or doc["seed"] != st.SEED
            or wav.stat().st_size != 44 + 3 * doc["frames"]
        ):
            raise ValueError("Unlinked output " + name)
        for r in doc["rests"]:
            if r["stop"] - r["start"] - r.get("event_samples", 0) != r["requested"]:
                raise ValueError("Pause drift")
        singles[name] = doc["sha256"]
    return rows, singles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("index", "reports", "audio", "live", "all"))
    mode = p.parse_args().task
    if mode != "audio":
        locks, hashes = index()
        print("OK", len(locks), "locks", len(hashes), "inputs", flush=True)
    if mode in ("reports", "all"):
        for name in ORDER:
            invoke(name, "verify" if name in PRIOR else "report")
    rows, singles = listening()
    print(
        "OK",
        len(rows),
        "auditions",
        sum(len(q["takes"]) for q in rows),
        "takes",
        len(singles),
        "receipts",
        flush=True,
    )
    if mode in ("all", "live"):
        for name in ("encounters", "strong_check", "passages"):
            invoke(name, "live")


if __name__ == "__main__":
    main()
