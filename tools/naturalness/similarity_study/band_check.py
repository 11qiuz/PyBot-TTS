"""SV9. Frozen offline verification, with per-judge links to the SV8 conditions."""

from __future__ import annotations
from contextlib import contextmanager
from itertools import product
import argparse
from unittest.mock import patch
from . import (
    study as st,
    registry as reg,
    observations as ob,
    judge as ju,
    crosscheck as ck,
    part_check as prior,
)

STUDY = "bands"
METHOD = "band_check"
FILE = st.DOCS / "bands.json"
ACOUSTIC = st.DOCS / "bands-acoustics.json"
CELLS = tuple("".join(x) for x in product("01", repeat=3))
KINDS = (*CELLS, "static", "variation", "reverse")
HOME = ("000", "111")
PARENT = (("00000", "00010"), ("11101", "11111"))


def rows():
    d = st.read(FILE)
    if d["version"] != st.read(st.DOCS / "bands-lock.json")["sha256"] or d["anchors"] != st.sha(
        reg.REFS
    ):
        raise ValueError("Unregistered data")
    parents = st.read(prior.FILE)["rows"]
    by = {(r["uid"], r["cell"]): r for r in parents if r["cell"] in sum(PARENT, ())}
    pending = {(uid, t, key) for uid, _ in by for t in (0, 1) for key in KINDS}
    data = d["rows"]
    if len(by) != 88 or len(data) != 484 or len({r["id"] for r in data}) != 484:
        raise ValueError("Unexpected panel size")
    for r in data:
        uid, t, k = r["uid"], r["carrier"], r["shape"]
        pending.remove((uid, t, k))
        b = by[uid, PARENT[t][t]]
        if any(
            r[col] != b[col]
            for col in (
                "sp",
                "text",
                "target",
                "frames",
                "command",
                "voiced",
                "uid",
                "corpus",
                "seed",
            )
        ):
            raise ValueError("Clock drift")
        if k == HOME[t] and r["sha256"] != b["sha256"]:
            raise ValueError("Baseline drift")
    a = st.read(ACOUSTIC)
    if (
        pending
        or a["source"] != st.sha(FILE)
        or a["code"] != st.sha(st.HERE / "acoustic.py")
        or set(a["signals"]) != {r["sha256"] for r in data}
    ):
        raise ValueError("Incomplete acoustic grid")
    refs = st.read(reg.REFS)
    for r in refs + data:
        reg.verify(r)
    return refs + data


def tag(record=False):
    ju.insulate()
    if prior.tag() != st.read(st.DOCS / "part_check-lock.json")["sha256"]:
        raise ValueError("Changed group")
    files = [
        FILE,
        ACOUSTIC,
        reg.REFS,
        prior.FILE,
        reg.path("main"),
        st.DOCS / "bands-lock.json",
        st.DOCS / "judge-lock.json",
        st.DOCS / "part_check-lock.json",
    ]
    files.extend(
        st.HERE / (k + ".py")
        for k in (
            METHOD,
            "band_results",
            "observations",
            "part_check",
            "stats",
            "collect",
            "acoustic",
            "crosscheck",
            "part_results",
        )
    )
    return st.lock(METHOD, files, record)


@contextmanager
def route():
    original = reg.path

    def path(panel):
        return FILE if panel == STUDY else original(panel)

    with patch.object(reg, "path", path):
        yield


def reference(group):
    p = ju.receipt(prior.STUDY, group)
    item = st.read(p)
    if (
        item["source"] != st.sha(prior.FILE)
        or item["version"] != st.read(st.DOCS / "judge-lock.json")["sha256"]
        or item["extra"] != st.read(st.DOCS / "part_check-lock.json")["sha256"]
    ):
        raise ValueError("SV8 scoring version")
    for code, h in item["results"].items():
        if st.sha(ju.packet(group, item["version"], code)) != h:
            raise ValueError("Changed SV8 packet")
    return st.sha(p)


def source_file(group):
    return st.DOCS / (STUDY + "-" + group + "-prior.json")


def load():
    h = st.read(st.DOCS / (METHOD + "-lock.json"))["sha256"]
    for g in ju.GROUPS:
        r = ju.receipt(STUDY, g)
        if (
            st.read(source_file(g)) != dict(source=reference(g), version=h, result=st.sha(r))
            or st.read(r)["extra"] != h
        ):
            raise ValueError("Provenance")
        first = st.read(ju.receipt(prior.STUDY, g))["results"]
        second = st.read(r)["results"]
        if any(first[k] != second[k] for k in first.keys() & second.keys()):
            raise ValueError("Repeated judgment mismatch")
    with route():
        return ob.load(STUDY)


def write():
    seq, v, pred = load()
    with route():
        data = ob.enrich(STUDY, seq, v, pred)
    p = st.CACHE / "measures/components.json"
    earlier = {(r["uid"], r["cell"]): r for r in st.read(p)["data"] if r["cell"] in prior.BASE}
    if len(earlier) != 44:
        raise ValueError("Unexpected SV8 data")
    for r in data:
        t = r["carrier"]
        if r["shape"] == HOME[t]:
            ref = earlier.pop((r["uid"], prior.BASE[t]))
            if any(
                r[k] != ref[k] for k in ("sha256", "n", "edits", "prediction", "seconds")
            ) or any(
                abs(ref[k] - r[k]) > 1e-10 for k in ("f50", *(m + "_ind" for m in ob.MODELS))
            ):
                raise ValueError("Repeated endpoints")
    if earlier:
        raise ValueError("Missing old cells")
    st.store(ob.DOC / "bands-utterances.csv", ob.table(data))
    st.save(
        st.CACHE / "measures/bands.json",
        dict(
            code=st.sha(st.HERE / (METHOD + ".py")),
            source=st.sha(FILE),
            prior=st.sha(p),
            data=data,
        ),
    )
    print("Rows", len(data), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "write"))
    parser.add_argument("--groups", choices=ju.GROUPS, nargs="+", default=ju.GROUPS)
    a = parser.parse_args()
    h = tag(a.task == "record")
    seq = rows()
    if a.task == "record":
        print(h, len(seq))
    elif a.task == "write":
        write()
    else:
        with patch.object(ck, "STUDY", STUDY), patch.object(ck, "FILE", FILE):
            for g in a.groups:
                before = reference(g)
                ck.run(g, h, seq, verify=a.task == "verify")
                if st.sha(ju.receipt(prior.STUDY, g)) != before:
                    raise ValueError("Mutable source")
                if a.task == "verify" and not source_file(g).exists():
                    raise FileNotFoundError(source_file(g))
                st.save(
                    source_file(g),
                    dict(source=before, version=h, result=st.sha(ju.receipt(STUDY, g))),
                )


if __name__ == "__main__":
    main()
