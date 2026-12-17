"""SV10 supplement. Only the 44 calibrated outputs are new."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from unittest.mock import patch
from ..similarity_study import study as st, judge as ju, observations as ob, registry as reg
from . import base as b, score
from .base import check

FILE = b.DOC / "actual.json"
SOUND = b.DOC / "actual-acoustics.json"
RAW = b.CACHE / "actual-results.json"
TREATMENTS = ("rim_edge", "rim_inside")


def receipt(group):
    check(group in ju.GROUPS, "Group")
    return b.DOC / ("actual-" + group + "-checks.json")


def version(record=False, offline=True):
    parent = score.versions(offline=offline)
    check(st.read(score.RAW)["version"] == parent, "Prior SV10 scores")
    files = [
        b.MANIFEST,
        FILE,
        SOUND,
        b.DOC / "actual-lock.json",
        b.DOC / "actual-protocol.md",
        b.DOC / "score-lock.json",
        b.DOC / "audit.json",
        score.RAW,
        b.DATA / "waveform.csv",
        b.DATA / "summary.json",
        b.HERE / "physical_check.py",
        b.HERE / "physical.py",
        b.HERE / "score.py",
        b.HERE / "effects.py",
        reg.REFS,
    ]
    return b.seal("physical", files, record)


def inputs():
    data = st.read(FILE)
    check(
        st.read(b.DOC / "actual-lock.json")["version"] == data["version"]
        and st.sha(reg.REFS) == data["anchors"],
        "Missing registration",
    )
    subset = [r for r in st.read(reg.REFS) if r["sp"] == "welt" and r["arm"] in ("ind", "prompt")]
    old = {
        (r["uid"], r["carrier"], r["shape"]): r
        for r in st.read(b.MANIFEST)["rows"]
        if r["shape"] in TREATMENTS
    }
    needed = {(u, t) for u, t, _ in old}
    ac = st.read(SOUND)
    check(
        ac["source"] == st.sha(FILE) and len(subset) == 24 and len(needed) == 44, "Panel changed"
    )
    observed = {(r["uid"], r["carrier"]): r for r in ac["measured"]}
    for r in data["rows"]:
        u, t, k = r["uid"], r["carrier"], r["shape"]
        needed.remove((u, t))
        prev = old[u, t, k]
        info = data["metadata"][u + "_" + str(t)]
        check(
            all(
                r[f] == prev[f]
                for f in (
                    "sp",
                    "uid",
                    "text",
                    "corpus",
                    "seed",
                    "frames",
                    "sr",
                    "voiced",
                    "command",
                )
            ),
            "Timing",
        )
        check(
            info["reduced"] == k
            and info["coefficient"] == r["coefficient"]
            and info["sha256"] == r["sha256"] == observed[u, t]["sha256"],
            "Response",
        )
        check(abs(observed[u, t]["hellinger40"] - info["achieved"]) < 1e-12, "Response changed")
    check(
        not needed and set(ac["signals"]) == {r["sha256"] for r in data["rows"]}, "Repeated rows"
    )
    result = subset + data["rows"]
    for r in result:
        reg.verify(r)
    return result


@contextmanager
def destination():
    # Use the identical check implementation with an isolated panel and receipts.
    with patch.object(score, "receipt", receipt), patch.object(b, "MANIFEST", FILE):
        yield


def measure(seq, h):
    from tools.judge.judge_cli import _edit_distance
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text as normalize

    ju.insulate()
    with destination():
        v, p = score.load(seq, h)
    _, centers = ob.targets(seq, v)
    signals = st.read(SOUND)["signals"]
    out = []
    for r in seq:
        if r["panel"] == "real":
            continue
        ident = {}
        code = r["sha256"]
        for m in ju.MODELS:
            for field in ("ind", "prompt"):
                ident[m + "_" + field] = float(v[code][m] @ centers["welt", field, m])
        target = normalize(r["text"])
        out.append(
            dict(
                **r,
                prediction=p[code],
                edits=_edit_distance(target, normalize(p[code])),
                n=len(target),
                **ident,
                **signals[code],
            )
        )
    check(len(out) == 44 and sum(q["n"] for q in out) == 600, "Missing words")
    payload = dict(
        version=h,
        source=st.sha(FILE),
        data=out,
        groups={k: st.sha(receipt(k)) for k in ju.GROUPS},
    )
    st.save(RAW, payload)
    st.store(b.DATA / "physical-new.csv", ob.table(st.read(RAW)["data"]))
    print("New rows", len(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "write"))
    parser.add_argument("--groups", nargs="+", choices=ju.GROUPS, default=ju.GROUPS)
    args = parser.parse_args()
    seq = inputs()
    h = version(record=args.task == "record")
    if args.task == "record":
        print(h, len(seq))
    elif args.task == "write":
        measure(seq, h)
    else:
        with destination():
            for g in args.groups:
                score.run(g, h, seq, verify=args.task == "verify")


if __name__ == "__main__":
    main()
