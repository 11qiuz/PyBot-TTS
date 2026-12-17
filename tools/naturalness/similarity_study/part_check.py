"""SV8 score adapter. The generator is not importable from this process."""

from __future__ import annotations
from contextlib import contextmanager
from unittest.mock import patch
import argparse
from itertools import product

from . import (
    study as st,
    observations as ob,
    registry as reg,
    judge as ju,
    crosscheck as ck,
    enroll_check as prior,
)

STUDY = "components"
METHOD = "part_check"
FILE = st.DOCS / "components.json"
ACOUSTIC = st.DOCS / "components-acoustics.json"
AXES = ("clock", "pitch", "power", "spectrum", "mix")
ARMS = tuple("".join(a) for a in product("01", repeat=5))
PITCH = ("generic_match", "dedicated_match")
BASE = ("00000", "11111")


def rows():
    d = st.read(FILE)
    if (
        d["version"] != st.read(st.DOCS / "components-lock.json")["sha256"]
        or d["anchors"] != st.sha(reg.REFS)
        or tuple(d["axes"]) != AXES
    ):
        raise ValueError("Changed manifest")
    references = st.read(reg.REFS)
    b = [
        r
        for r in st.read(reg.path("main"))["rows"]
        if r["target"] == "welt" and r["arm"] == "read"
    ]
    g = [
        r
        for r in st.read(prior.FILE)["rows"]
        if r["source_id"] == "native12" and r["method"] == "read"
    ]
    old = {
        (r["uid"], BASE[i]): r
        for i, group in enumerate((g, b))
        for r in group
        if r["corpus"] in reg.FOCUS
    }
    data = d["rows"]
    expected = {(uid, k) for uid, _ in old for k in (*ARMS, *PITCH)}
    if len(old) != 44 or len(data) != 748 or len(set(r["id"] for r in data)) != len(data):
        raise ValueError("Wrong design")
    for r in data:
        uid, k = r["uid"], r["cell"]
        expected.remove((uid, k))
        index = int(k[0]) if k in ARMS else PITCH.index(k)
        original = old[uid, BASE[index]]
        clock = d["clocks"][uid][index]
        if (r["clock"], r["voiced"]) != (index, clock["voiced"]) or any(
            r[t] != original[t] for t in ("text", "seed", "corpus", "sp", "target", "frames")
        ):
            raise ValueError("Mismatched base")
        if k in BASE and r["sha256"] != original["sha256"]:
            raise ValueError("Changed endpoint")
        if k in ARMS and (r["offset"] or r["guarded"]):
            raise ValueError("Unexpected pitch control")
    if expected:
        raise ValueError("Incomplete design")
    signals = st.read(ACOUSTIC)
    if (
        signals["source"] != st.sha(FILE)
        or set(signals["signals"]) != {r["sha256"] for r in data}
        or signals["code"] != st.sha(st.HERE / "acoustic.py")
    ):
        raise ValueError("Different acoustics")
    for r in data + references:
        reg.verify(r)
    return references + data


def tag(record=False):
    ju.insulate()
    if (
        ju.tag() != st.read(st.DOCS / "judge-lock.json")["sha256"]
        or prior.tag() != st.read(st.DOCS / "enroll_check-lock.json")["sha256"]
    ):
        raise ValueError("Scoring version")
    files = [
        FILE,
        ACOUSTIC,
        reg.REFS,
        reg.path("main"),
        prior.FILE,
        st.DOCS / "components-lock.json",
        st.DOCS / "judge-lock.json",
        st.DOCS / "enroll_check-lock.json",
        st.CACHE / "measures/main.json",
    ]
    files.extend(
        st.HERE / (k + ".py")
        for k in (
            METHOD,
            "part_results",
            "observations",
            "stats",
            "collect",
            "acoustic",
            "crosscheck",
            "enroll_check",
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
    # A completed SV7 group is sufficient to score the matching factors. The full
    # export still requires the complete frozen SV7 comparison and all receipts.
    p = ju.receipt(prior.NAME, group)
    entry = st.read(p)
    if (
        entry["source"] != st.sha(prior.FILE)
        or entry["extra"] != st.read(st.DOCS / "enroll_check-lock.json")["sha256"]
        or entry["version"] != st.read(st.DOCS / "judge-lock.json")["sha256"]
    ):
        raise ValueError("SV7 source mismatch")
    for key, digest in entry["results"].items():
        if st.sha(ju.packet(group, entry["version"], key)) != digest:
            raise ValueError("Changed parent observation")
    return st.sha(p)


def source_file(group):
    return st.DOCS / ("components-" + group + "-prior.json")


def load():
    h = st.read(st.DOCS / (METHOD + "-lock.json"))["sha256"]
    for k in ju.GROUPS:
        d = st.read(ju.receipt(STUDY, k))
        if d["extra"] != h:
            raise ValueError("Unexpected supplement")
        if st.read(source_file(k)) != dict(
            source=reference(k), version=h, result=st.sha(ju.receipt(STUDY, k))
        ):
            raise ValueError("Changed SV7 dependency")
        generic = st.read(ju.receipt(prior.NAME, k))["results"]
        for x in generic.keys() & d["results"].keys():
            if generic[x] != d["results"][x]:
                raise ValueError("SV7 judgment drift")
    with route():
        return ob.load(STUDY)


def write():
    items, v, pred = load()
    with route():
        data = ob.enrich(STUDY, items, v, pred)
    old = {}
    for j, name in enumerate(("enrollment", "main")):
        for r in st.read(st.CACHE / ("measures/" + name + ".json"))["data"]:
            if r["corpus"] not in reg.FOCUS:
                continue
            if (j == 0 and r["source_id"] == "native12" and r["method"] == "read") or (
                j == 1 and r["target"] == "welt" and r["arm"] == "read"
            ):
                old[r["uid"], BASE[j]] = r
    if len(old) != 44:
        raise ValueError("Missing replication")
    for r in data:
        if r["cell"] in BASE:
            base = old.pop((r["uid"], r["cell"]))
            if any(
                r[k] != base[k] for k in ("prediction", "sha256", "n", "edits", "seconds")
            ) or any(
                abs(r[k] - base[k]) > 1e-10 for k in ("f50", *(m + "_ind" for m in ob.MODELS))
            ):
                raise ValueError("Moving baseline")
    if old:
        raise ValueError("Missing baseline")
    st.store(ob.DOC / "components-utterances.csv", ob.table(data))
    st.save(
        st.CACHE / "measures/components.json",
        dict(
            code=st.sha(st.HERE / (METHOD + ".py")),
            source=st.sha(FILE),
            data=data,
            prior=st.sha(st.CACHE / "measures/enrollment.json"),
        ),
    )
    print("Verified and exported", len(data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "write"))
    parser.add_argument("--groups", nargs="+", choices=ju.GROUPS, default=ju.GROUPS)
    a = parser.parse_args()
    h = tag(a.task == "record")
    items = rows()
    if a.task == "record":
        print(h, len(items))
    elif a.task == "write":
        write()
    else:
        with patch.object(ck, "STUDY", STUDY), patch.object(ck, "FILE", FILE):
            for group in a.groups:
                parent = reference(group)
                ck.run(group, h, items, verify=a.task == "verify")
                if parent != st.sha(ju.receipt(prior.NAME, group)):
                    raise ValueError("Volatile dependency")
                if a.task == "verify" and not source_file(group).exists():
                    raise FileNotFoundError(source_file(group))
                st.save(
                    source_file(group),
                    dict(source=parent, version=h, result=st.sha(ju.receipt(STUDY, group))),
                )


if __name__ == "__main__":
    main()
