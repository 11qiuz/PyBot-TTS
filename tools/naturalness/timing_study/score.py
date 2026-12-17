"""Offline verification only. No imports from the text generator or the speech renderer."""

from __future__ import annotations

from collections import defaultdict
import argparse

from ..similarity_study import study as st, judge as ju, registry as reg, observations as ob
from . import base as b
from .base import check

MASTER = st.DOCS / "judge-lock.json"
PREVIOUS = st.DOCS / "bands.json"
BACKING = st.CACHE / "measures/bands.json"
RAW = b.CACHE / "observations.json"


def receipt(group):
    check(group in ju.GROUPS, "Unknown group")
    return b.DOC / (group + "-checks.json")


def versions(record=False, offline=True):
    if offline:
        ju.insulate()
        check(ju.tag() == st.read(MASTER)["sha256"], "Changed SV4 measurement")
    paths = [
        b.MANIFEST,
        b.SIGNAL,
        reg.REFS,
        b.DOC / "timing-lock.json",
        b.DOC / "listening-protocol.md",
        b.DOC / "listening-lock.json",
        b.DOC / "answer-key.json",
        b.DOC / "attempts/listening-lock.json",
        b.DOC / "attempts/listening.py.txt",
        b.HERE / "listening.py",
        MASTER,
        PREVIOUS,
        BACKING,
        st.DOCS / "band_check-lock.json",
        st.DOCS / "results/bands-summary.json",
        *(ju.receipt("bands", g) for g in ju.GROUPS),
        *(
            st.HERE / (k + ".py")
            for k in (
                "registry",
                "judge",
                "study",
                "observations",
                "part_results",
                "stats",
                "acoustic",
                "collect",
            )
        ),
        b.HERE / "score.py",
        b.HERE / "effects.py",
    ]
    return b.seal("score", paths, record)


def rows():
    source = st.read(b.MANIFEST)
    readings = source["rows"]
    old = st.read(PREVIOUS)
    check(st.sha(reg.REFS) == source["anchors"] == old["anchors"], "Anchor discrepancy")
    check(st.read(b.DOC / "timing-lock.json")["version"] == source["version"], "Generator lock")
    archive = {(a["uid"], a["carrier"], a["shape"]): a for a in old["rows"]}
    remaining = {(u, t, k) for u, t, _ in archive for k in b.KINDS}
    check(
        len(readings) == len(set(r["id"] for r in readings)) == len(remaining) == b.CELL_COUNT,
        "Grid",
    )
    for r in readings:
        u, t, k = r["uid"], r["carrier"], r["shape"]
        remaining.remove((u, t, k))
        previous = archive[u, t, b.END.get(k, "111")]
        check(
            all(
                r[p] == previous[p]
                for p in (
                    "sp",
                    "text",
                    "uid",
                    "target",
                    "corpus",
                    "frames",
                    "sr",
                    "command",
                    "voiced",
                    "seed",
                )
            ),
            r["id"],
        )
        if k in b.END:
            check(r["sha256"] == previous["sha256"], "Endpoint mismatch")
    ac = st.read(b.SIGNAL)
    check(
        not remaining
        and ac["source"] == st.sha(b.MANIFEST)
        and ac["code"] == st.sha(st.HERE / "acoustic.py")
        and set(ac["signals"]) == {r["sha256"] for r in readings},
        "Incomplete signals",
    )
    anchors = [
        r for r in st.read(reg.REFS) if r["sp"] == "welt" and r["arm"] in ("ind", "prompt")
    ]
    check(
        len(anchors) == 24 and sum(r["arm"] == "ind" for r in anchors) == 12,
        "Wrong reference set",
    )
    for r in anchors + readings:
        reg.verify(r)
    return anchors + readings


def packet(group, version, key, prior):
    old = ju.packet(group, version, key)
    if key in prior:
        check(st.sha(old) == prior[key], "Sealed observation changed")
        return old
    return b.CACHE / "judge" / old.relative_to(ju.BASE)


def previous(group, version):
    prior = st.read(ju.receipt("bands", group))
    check(
        prior["source"] == st.sha(PREVIOUS)
        and prior["version"] == version
        and prior["extra"] == st.read(st.DOCS / "band_check-lock.json")["sha256"],
        "Wrong SV9 group",
    )
    return prior["results"]


def run(group, version, inputs, verify):
    h = st.read(MASTER)["sha256"]
    prior = previous(group, h)
    seq = ju.expected(inputs, group)
    results = {}
    judge = None
    n = 0
    for j, r in enumerate(seq, 1):
        key = r["sha256"]
        p = packet(group, h, key, prior)
        if not p.exists():
            check(not verify and r["panel"] != "real", "Missing observation")
            if judge is None:
                judge = ju.judge(group)
            ju.insulate()
            y = judge(reg.verify(r))
            ju.insulate()
            ju.write(p, y, group)
            n += 1
        ju.embed(p, group)
        results[key] = st.sha(p)
        if j % 75 == 0 or j == len(seq):
            print(group, j, len(seq), "new", n, flush=True)
    out = dict(
        version=version,
        source=st.sha(b.MANIFEST),
        judge=h,
        prior=st.sha(ju.receipt("bands", group)),
        results=results,
    )
    if not verify:
        st.save(receipt(group), out)
    check(st.read(receipt(group)) == out, "Changed measurements")


def load(inputs, version):
    h = st.read(MASTER)["sha256"]
    v = defaultdict(dict)
    words = {}
    for group in ju.GROUPS:
        q = st.read(receipt(group))
        keys = {r["sha256"] for r in ju.expected(inputs, group)}
        check(
            q["version"] == version
            and q["source"] == st.sha(b.MANIFEST)
            and q["judge"] == h
            and q["prior"] == st.sha(ju.receipt("bands", group))
            and set(q["results"]) == keys,
            "Judge not sealed",
        )
        prior = previous(group, h)
        for k, digest in q["results"].items():
            p = packet(group, h, k, prior)
            check(st.sha(p) == digest, "Stale measurement")
            raw = ju.embed(p, group)
            if group == "cer":
                words[k] = raw
            else:
                v[k].update(raw)
    for d in v.values():
        check(
            {k: len(a) for k, a in d.items()} == dict(ecapa=192, campp=192, wavlm=256),
            "Embedding shape",
        )
    return v, words


def write(inputs, version):
    from tools.judge.judge_cli import _edit_distance
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text

    ju.insulate()
    v, words = load(inputs, version)
    sources = st.read(b.SIGNAL)["signals"]
    by = {
        (r["uid"], r["carrier"], r["shape"]): r
        for r in st.read(BACKING)["data"]
        if r["shape"] in b.END.values()
    }
    _, centers = ob.targets(inputs, v)
    outputs = []
    for r in inputs:
        if r["panel"] == "real":
            continue
        k = r["sha256"]
        expected = normalize_zh_cer_text(r["text"])
        edits = _edit_distance(expected, normalize_zh_cer_text(words[k]))
        sim = {
            m + "_" + a: float(v[k][m] @ centers["welt", a, m])
            for m in ju.MODELS
            for a in ("ind", "prompt")
        }
        x = dict(**r, prediction=words[k], edits=edits, n=len(expected), **sources[k], **sim)
        if r["shape"] in b.END:
            ref = by.pop((r["uid"], r["carrier"], b.END[r["shape"]]))
            check(
                all(x[p] == ref[p] for p in ("sha256", "prediction", "n", "edits", "frames"))
                and all(abs(x[p] - ref[p]) <= 1e-10 for p in ("seconds", "f50", *sim)),
                "Prior score mismatch",
            )
        outputs.append(x)
    check(not by and len(outputs) == b.CELL_COUNT, "Missing original reads")
    st.store(b.DATA / "utterances.csv", ob.table(outputs))
    st.save(
        RAW,
        dict(
            data=outputs,
            version=version,
            source=st.sha(b.MANIFEST),
            groups={k: st.sha(receipt(k)) for k in ju.GROUPS},
        ),
    )
    print("Rows", len(outputs), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "write"))
    parser.add_argument("--groups", nargs="+", choices=ju.GROUPS, default=ju.GROUPS)
    a = parser.parse_args()
    seq = rows()
    version = versions(a.task == "record")
    if a.task == "record":
        print("Version", version, len(seq))
    elif a.task == "write":
        write(seq, version)
    else:
        for group in a.groups:
            run(group, version, seq, a.task == "verify")


if __name__ == "__main__":
    main()
