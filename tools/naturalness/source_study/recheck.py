"""W61c. Validate every registered study and the exact pure-text listening set."""

from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import io
import json
import runpy
import sys
import warnings
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import fingerprint, read, digest, WORKSPACE
from ..register_study import playlist
from . import study as st

ORDER = (
    "audit",
    "repair_test",
    "switch_test",
    "texts",
    "rain",
    "rain_check",
    "local",
    "premiere",
    "crossplay",
    "delivery",
    "pauses",
    "time_audio",
    "octave",
    "stability_test",
    "focus_test",
    "focus_audio",
    "length_test",
    "length_audio",
    "locality",
    "room_test",
    "scenes",
)
SHOW = ("rain", "premiere", "crossplay", "time_audio", "focus_audio", "length_audio", "scenes")
SINGLES = (
    "welt-rain",
    "huo-rain",
    "zhuang-rain",
    "station",
    "welt-until",
    "huo-until",
    "zhuang-until",
    "first-train",
    "each-train",
    "welt-return",
    "huo-return",
    "zhuang-return",
    "welt-walk",
    "huo-walk",
    "zhuang-walk",
    "welt-sound",
)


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
    locks = {}
    hashes = {}

    def expect(k, h):
        if k in hashes and hashes[k] != h:
            raise ValueError("Conflicting input " + k)
        hashes[k] = h

    if {q.stem[:-5] for q in st.DOCS.glob("*-lock.json")} != set(ORDER):
        raise ValueError("Unexpected list of studies")
    for name in ORDER:
        lock = read(st.DOCS / (name + "-lock.json"))
        if lock["sha256"] != digest(json.dumps(lock["inputs"], sort_keys=True)):
            raise ValueError("Changed lock " + name)
        locks[name] = lock["sha256"]
        for k, h in lock["inputs"].items():
            expect(k, h)
        p = st.DOCS / (name + ".json")
        if name in SHOW:
            if p.exists() or not (st.DOCS / (name + "-audio.json")).is_file():
                raise ValueError("Unexpected output " + name)
            continue
        result = read(p)
        if result["version"] != lock["sha256"]:
            raise ValueError("Unlinked result " + name)
        if "table" in result:
            if fingerprint(p.with_suffix(".csv")) != result["table"]:
                raise ValueError("Changed table")
            for k, h in result["cases"].items():
                file = st.CACHE / name / (k + ".json")
                expect(file.relative_to(WORKSPACE).as_posix(), h)
                q = read(file)
                if q["version"] != locks[name] or result["pcm"][k] != q.get("pcm", {}):
                    raise ValueError("Changed case " + k)
    for k, h in hashes.items():
        p = WORKSPACE / k
        if p.resolve() != p or p.relative_to(WORKSPACE).as_posix() != k or fingerprint(p) != h:
            raise ValueError("Input drift " + k)
    return locks, hashes


def listening():
    panels = []
    seen = set()
    singles = {}
    for k in SHOW:
        for row in read(st.DOCS / (k + "-audio.json")):
            playlist.check(st.DEST, row)
            if row["file"] in seen or row["kind"] != "text":
                raise ValueError("Unexpected listening file")
            seen.add(row["file"])
            panels.append(row)
    if sorted(int(k[:2]) for k in seen) != list(range(75, 98)):
        raise ValueError("Missing listening file")
    for name in SINGLES:
        p = st.DEST / "renders" / (name + ".wav")
        q = read(p.with_suffix(".json"))
        if fingerprint(p) != q["sha256"] or q["source"] != "text" or q["sample_rate"] != 24000:
            raise ValueError("Bad output " + name)
        if p.stat().st_size != 44 + 3 * q["frames"] or any(
            e["stop"] - e["start"] != e["requested"] for e in q["rests"]
        ):
            raise ValueError("Wrong timing " + name)
        singles[name] = q["sha256"]
    for row in panels:
        for meta, take in zip(row.get("timing", []), row["takes"]):
            if meta.get("source") and singles[meta["source"]] != take["input_sha256"]:
                raise ValueError("Unlinked individual take")
    print(
        len(panels),
        "panels",
        sum(len(q["takes"]) for q in panels),
        "takes",
        len(singles),
        "individual WAVs",
        flush=True,
    )
    return panels, singles


def original():
    from . import perform, local, parts, length_audio as la

    q = (
        parts.RAIN.replace("听，", "听，[停顿 325ms]")
        .replace("了。", "了。[停顿 535ms]", 1)
        .replace("儿，", "儿，[停顿 385ms]")
    )
    for sp in ("welt", "huo", "zhuang"):
        actor = perform.Actor(()) if sp == "welt" else perform.Actor(local.source(sp))
        for name, s in [(sp + "-rain", q)] + ([("station", la.STATION)] if sp == "welt" else []):
            ref = read(st.DEST / "renders" / (name + ".json"))
            if actor.speak(s, strict=True).receipt != ref:
                raise ValueError("W57 take changed")
            print("OK", name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("index", "reports", "audio", "render", "all"))
    mode = p.parse_args().task
    if mode != "audio":
        locks, hashes = index()
        print("OK", len(locks), "locks", len(hashes), "distinct hashes", flush=True)
    if mode in ("reports", "all"):
        for name in ORDER:
            invoke(name, "verify" if name in SHOW else "report")
    if mode in ("audio", "render", "all", "index"):
        listening()
    if mode in ("render", "all"):
        for name in SHOW[1:]:
            invoke(name, "report")
        if mode == "render":
            invoke("rain_check", "report")
        original()


if __name__ == "__main__":
    main()
