"""Isolated SV7 offline scoring with SV4 models. Use no speaker or synthesis imports."""

from __future__ import annotations
from contextlib import contextmanager
import argparse
from unittest.mock import patch
import numpy as np
from . import study as st, registry as reg, judge as ju, observations as ob, crosscheck as ck

NAME = "enrollment"
CHECK = "enroll_check"
FILE = st.DOCS / (NAME + ".json")
ACOUSTIC = st.DOCS / (NAME + "-acoustics.json")
CLIPS = tuple(f"clip{i:02d}" for i in range(12))
ARMS = ("r52", "read")
FULL = ("welt", "native12", "one")


@contextmanager
def export_path():
    original = reg.path

    def path(k):
        return FILE if k == NAME else original(k)

    with patch.object(reg, "path", path):
        yield


def rows():
    d = st.read(FILE)
    if d["version"] != st.read(st.DOCS / "enrollment-lock.json")["sha256"] or d[
        "anchors"
    ] != st.sha(reg.REFS):
        raise ValueError("Manifest origin")
    real = st.read(reg.REFS)
    codes = {r["uid"]: r["sha256"] for r in real if r["sp"] == "welt" and r["arm"] == "prompt"}
    expected = {k: [codes[k]] for k in CLIPS}
    expected["one"] = [r["sha256"] for r in real if r["sp"] == "welt" and r["arm"] == "f5ref"]
    expected["native12"] = [codes[k] for k in CLIPS]
    if d["reference"] != expected or len(expected["one"]) != 1 or len(set(codes.values())) != 12:
        raise ValueError("Prompt mismatch")
    data = d["rows"]
    main = st.read(reg.path("main"))["rows"]
    base = {
        (r["target"], r["uid"], r["arm"]): r
        for r in main
        if r["target"] in FULL and r["arm"] in ARMS
    }
    grid = {
        (source, r["uid"], r["arm"])
        for r in base.values()
        if r["target"] == "welt"
        for source in (*CLIPS, *FULL[1:])
        if source not in CLIPS or r["corpus"] in reg.FOCUS
    }
    matches = 0
    if len(data) != 1176 or len({r["id"] for r in data}) != len(data):
        raise ValueError("Unexpected grid size")
    for r in data:
        k = r["source_id"], r["uid"], r["method"]
        grid.remove(k)
        old = base["welt", k[1], k[2]]
        if (
            any(r[z] != old[z] for z in ("seed", "sp", "uid", "text", "corpus"))
            or r["arm"] != k[0] + "_" + k[2]
            or r["panel"] != NAME
            or r["target"] != "welt"
        ):
            raise ValueError("Mismatched treatment")
        if k in base:
            if r["sha256"] != base[k]["sha256"]:
                raise ValueError("Unmatched dev10 audio")
            matches += 1
    a = st.read(ACOUSTIC)
    if (
        grid
        or matches != 40
        or a["source"] != st.sha(FILE)
        or set(a["signals"]) != {r["sha256"] for r in data}
        or a["code"] != st.sha(st.HERE / "acoustic.py")
    ):
        raise ValueError("Missing observation")
    for r in real + data:
        reg.verify(r)
    return real + data


def tag(record=False):
    ju.insulate()
    if ju.tag() != st.read(st.DOCS / "judge-lock.json")["sha256"]:
        raise ValueError("Judge version")
    files = [
        FILE,
        ACOUSTIC,
        reg.REFS,
        reg.path("main"),
        st.DOCS / "enrollment-lock.json",
        st.DOCS / "judge-lock.json",
        st.CACHE / "measures/main.json",
    ]
    files.extend(
        st.HERE / (k + ".py")
        for k in (
            CHECK,
            "observations",
            "stats",
            "collect",
            "acoustic",
            "crosscheck",
            "enroll_results",
        )
    )
    return st.lock(CHECK, files, record)


def load():
    h = st.read(st.DOCS / (CHECK + "-lock.json"))["sha256"]
    if any(st.read(ju.receipt(NAME, k))["extra"] != h for k in ju.GROUPS):
        raise ValueError("Scoring provenance")
    with export_path():
        return ob.load(NAME)


def write():
    items, v, pred = load()
    with export_path():
        data = ob.enrich(NAME, items, v, pred)
    orig = {
        (r["target"], r["uid"], r["arm"]): r
        for r in st.read(st.CACHE / "measures/main.json")["data"]
        if r["target"] in FULL[1:] and r["arm"] in ARMS
    }
    keys = st.read(FILE)["reference"]
    centers = {
        (k, m): ob.center([v[h][m] for h in values])
        for k, values in keys.items()
        for m in ob.MODELS
    }
    for r in data:
        k = r["source_id"]
        for m in ob.MODELS:
            sim = float(v[r["sha256"]][m] @ centers[k, m])
            r[m + "_input"] = sim
            if (
                k in FULL[1:]
                and abs(sim - r[m + ("_f5ref" if k == "one" else "_prompt")]) > 1e-10
            ):
                raise ValueError("Center mismatch")
        if k in FULL[1:] and r["corpus"] == "dev10":
            old = orig.pop((k, r["uid"], r["method"]))
            if any(r[j] != old[j] for j in ("sha256", "prediction", "n", "edits")) or any(
                not np.isclose(r[m + "_ind"], old[m + "_ind"], atol=1e-10, rtol=0)
                for m in ob.MODELS
            ):
                raise ValueError("Score mismatch")
    if orig:
        raise ValueError("Incomplete replication")
    st.store(ob.DOC / "enrollment-utterances.csv", ob.table(data))
    st.save(
        st.CACHE / "measures/enrollment.json",
        dict(code=st.sha(st.HERE / (CHECK + ".py")), source=st.sha(FILE), data=data),
    )
    print("Wrote", len(data), "rows", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "write"))
    parser.add_argument("--groups", nargs="+", choices=ju.GROUPS, default=ju.GROUPS)
    args = parser.parse_args()
    h = tag(args.task == "record")
    inputs = rows()
    if args.task == "record":
        print(h, len(inputs))
    elif args.task == "write":
        write()
    else:
        # Reuse the immutable scoring implementation and map only its panel name and manifest.
        with patch.object(ck, "STUDY", NAME), patch.object(ck, "FILE", FILE):
            for g in args.groups:
                ck.run(g, h, inputs, verify=args.task == "verify")


if __name__ == "__main__":
    main()
