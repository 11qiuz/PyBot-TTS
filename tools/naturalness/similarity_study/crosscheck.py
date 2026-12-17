"""Scoring for the separate SV5 grid. The main manifest and frozen judges stay intact."""

from __future__ import annotations
import argparse
from collections import defaultdict
import numpy as np

from . import study as st, registry as reg, judge as ju, observations as ob

STUDY = "crossing"
FILE = st.DOCS / (STUDY + ".json")
ACOUSTIC = st.DOCS / "crossing-acoustics.json"
ARMS = (
    "stage",
    "call",
    "urgent",
    "call_raised",
    "call_lowered",
    "urgent_raised",
    "urgent_lowered",
)
METHOD = "crosscheck"


def rows():
    payload = st.read(FILE)
    if payload["version"] != st.read(st.DOCS / "crossing-lock.json")["sha256"] or payload[
        "anchors"
    ] != st.sha(reg.REFS):
        raise ValueError("Wrong materials")
    anchor = st.read(reg.REFS)
    data = payload["rows"]
    ref = st.read(reg.path("main"))["rows"]
    old = {
        (r["target"], r["uid"], r["arm"]): r
        for r in ref
        if r["target"] in st.SP and r["corpus"] in reg.FOCUS and r["arm"] in ARMS
    }
    by = {(r["target"], r["uid"], r["arm"]): r for r in data}
    if (
        len(old) != 198
        or len(data) != 462
        or set(by) != {(s, u, k) for s, u, _ in old for k in ARMS}
    ):
        raise ValueError("Grid incomplete")
    for (s, u, arm), r in by.items():
        base = old[s, u, "stage"]
        if (r["seed"], r["text"], r["sp"]) != (base["seed"], base["text"], base["sp"]):
            raise ValueError("Unexpected source")
        if arm in reg.ACT or arm == "stage":
            original = old[s, u, arm]
            if r["sha256"] != original["sha256"] or r["file"] != original["file"]:
                raise ValueError("Baseline mismatch")
        else:
            name, kind = arm.split("_")
            control, match = ("stage", name) if kind == "raised" else (name, "stage")
            if (
                r["clock"] != by[s, u, control]["clock"]
                or abs(r["command"] - by[s, u, match]["command"]) > 1.0e-5
            ):
                raise ValueError("Wrong clock or register")
    audio = st.read(ACOUSTIC)
    if (
        audio["source"] != st.sha(FILE)
        or set(audio["signals"]) != {r["sha256"] for r in data}
        or audio["code"] != st.sha(st.HERE / "acoustic.py")
    ):
        raise ValueError("Missing acoustic observations")
    for r in anchor + data:
        reg.verify(r)
    return anchor + data


def tag(record=False):
    ju.insulate()
    if ju.tag() != st.read(st.DOCS / "judge-lock.json")["sha256"]:
        raise ValueError("Judge version")
    files = [
        FILE,
        ACOUSTIC,
        reg.REFS,
        reg.path("main"),
        st.DOCS / "crossing-lock.json",
        st.DOCS / "judge-lock.json",
    ]
    files.extend(
        st.HERE / (name + ".py")
        for name in (METHOD, "observations", "stats", "collect", "acoustic", "cross_results")
    )
    return st.lock(METHOD, files, record)


def run(group, h, inputs, *, verify=False):
    lock = st.read(st.DOCS / "judge-lock.json")["sha256"]
    existing = ob.certificate("main", group)["results"]
    items = ju.expected(inputs, group)
    judge = None
    dest = ju.receipt(STUDY, group)
    if verify and not dest.exists():
        raise FileNotFoundError(dest)
    hashes = {}
    new = 0
    for i, r in enumerate(items, 1):
        code = r["sha256"]
        path = ju.packet(group, lock, code)
        if not path.exists():
            if verify or code in existing:
                raise FileNotFoundError(path)
            if judge is None:
                judge = ju.judge(group)
            ju.insulate()
            raw = judge(reg.verify(r))
            ju.insulate()
            ju.write(path, raw, group)
            new += 1
        ju.embed(path, group)
        hashes[code] = st.sha(path)
        if code in existing and existing[code] != hashes[code]:
            raise ValueError("Reused judge result changed")
        if not i % 100 or i == len(items):
            print(group, i, len(items), "new", new, flush=True)
    st.save(dest, dict(version=lock, source=st.sha(FILE), extra=h, results=hashes))


def load():
    h = st.read(st.DOCS / "crosscheck-lock.json")["sha256"]
    inputs = rows()
    version = st.read(st.DOCS / "judge-lock.json")["sha256"]
    vectors = defaultdict(dict)
    predictions = {}
    for group in ju.GROUPS:
        d = st.read(ju.receipt(STUDY, group))
        if (d["source"], d["extra"], d["version"]) != (st.sha(FILE), h, version) or set(
            d["results"]
        ) != {r["sha256"] for r in ju.expected(inputs, group)}:
            raise ValueError("Mismatched set")
        for key, must in d["results"].items():
            p = ju.packet(group, version, key)
            if st.sha(p) != must:
                raise ValueError("Changed judgment")
            value = ju.embed(p, group)
            if group == "cer":
                predictions[key] = value
            else:
                vectors[key].update(value)
    return inputs, vectors, predictions


def write():
    inputs, v, p = load()
    data = ob.enrich(STUDY, inputs, v, p)
    orig = {r["sha256"]: r for r in st.read(st.CACHE / "measures/main.json")["data"]}
    for r in data:
        if r["arm"] in ("call", "urgent", "stage"):
            must = orig[r["sha256"]]
            if not all(
                r[k] == must[k] for k in ("edits", "n", "prediction", "seconds")
            ) or not all(
                np.isclose(r[k], must[k], atol=1e-10, rtol=0)
                for k in ("f50", *(m + "_prompt" for m in ob.MODELS))
            ):
                raise ValueError("Replayed observation differs")
    st.store(ob.DOC / "crossing-utterances.csv", ob.table(data))
    st.save(
        st.CACHE / "measures/crossing.json",
        dict(code=st.sha(st.HERE / "crosscheck.py"), data=data),
    )
    print(len(data), "rendered comparisons", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "write"))
    p.add_argument("--groups", choices=ju.GROUPS, nargs="+", default=ju.GROUPS)
    args = p.parse_args()
    inputs = rows()
    h = tag(args.task == "record")
    if args.task == "record":
        print(h)
    elif args.task == "write":
        write()
    else:
        for group in args.groups:
            run(group, h, inputs, verify=args.task == "verify")


if __name__ == "__main__":
    main()
