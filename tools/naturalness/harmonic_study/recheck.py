"""Recheck study inputs, outputs, models and regenerated speech. No new experiment runs."""

from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import io
import json
import runpy
import sys
import warnings
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import playlist

from . import study as st

ORDER = (
    "factorial",
    "recover",
    "tempo",
    "cross",
    "hint",
    "supervision",
    "directions",
    "predict",
    "skeleton",
    "action_data",
    "chain_fit",
    "recite",
    "evidence",
    "diction",
    "oratory",
    "carve",
    "flow_data",
    "flow_fit",
    "flow_test",
    "bias_audit",
    "response_fit",
    "response_test",
    "pitch_transfer",
)
FITS = ("directions", "chain_fit", "flow_fit", "response_fit")
SOUNDS = (
    "examples",
    "hint_audio",
    "predict_audio",
    "skeleton_audio",
    "recite_audio",
    "oratory_audio",
    "carve_audio",
    "response_audio",
)


def invoke(name, *args):
    old = sys.argv
    try:
        clean()
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            # The driver intentionally executes an already imported module as a CLI.
            warnings.filterwarnings(
                "ignore", message=".*found in sys.modules after import.*", category=RuntimeWarning
            )
            sys.argv = [name, *args]
            runpy.run_module(__package__ + "." + name, run_name="__main__", alter_sys=True)
        clean()
    finally:
        sys.argv = old
    print("OK", name, *args, flush=True)


def reports():
    if {k.split("-lock")[0] for k in (q.name for q in st.DOCS.glob("*-lock.json"))} != set(ORDER):
        raise ValueError("Missing or unexpected lock")
    for name in ORDER:
        if name == "diction":
            invoke(name, "verify")
            if (st.DOCS / "diction.json").exists() or (st.DOCS / "diction.csv").exists():
                raise ValueError("Interrupted run must not have a final score")
            continue
        lock = read(st.DOCS / (name + "-lock.json"))
        result = read(st.DOCS / (name + ".json"))
        if result["version"] != lock["sha256"]:
            raise ValueError("Unlinked output " + name)
        if "cases" in result:
            if result["table"] != fingerprint(st.DOCS / (name + ".csv")):
                raise ValueError("Table changed")
            for k, v in result["cases"].items():
                if fingerprint(st.CACHE / name / (k + ".json")) != v:
                    raise ValueError("Changed observation")
        invoke(name, "check" if name in FITS else "report")


def listening():
    seen = set()
    count = 0
    for file in sorted(st.DOCS.glob("*-audio.json")):
        for row in read(file):
            playlist.check(st.DEST, row)
            if row["file"] in seen:
                raise ValueError("Duplicate listening file")
            seen.add(row["file"])
            count += len(row["takes"])
    if sorted(int(k[:2]) for k in seen) != list(range(52, 75)):
        raise ValueError("Incomplete listening index")
    print(json.dumps(dict(files=len(seen), takes=count)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("reports", "audio", "render", "all"))
    a = p.parse_args()
    if a.task in ("reports", "all"):
        reports()
    if a.task in ("audio", "render", "all"):
        listening()
    if a.task in ("render", "all"):
        for name in SOUNDS:
            invoke(name, "--check")
        invoke("ending_check")
        from . import say

        single = read(st.DOCS / "rain.json")
        path = st.DEST / single["file"]
        if fingerprint(path) != single["sha256"]:
            raise ValueError("Unexpected single take")
        y = say.generate(single["text"], single["seed"], single["style"])
        if len(y) != single["frames"] or say.encode(y) != path.read_bytes():
            raise ValueError("Single take does not reproduce")
        print("OK", single["file"], flush=True)
