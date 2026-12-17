"""SV6. Validate and score frozen real-only recordings in the isolated judge environment."""

from __future__ import annotations
import argparse
from collections import defaultdict

from . import registry as reg, study as st, judge as ju, observations as ob, holdout as hd

NAME = "wiki_check"


def tag(record=False):
    ju.insulate()
    if ju.tag() != st.read(st.DOCS / "judge-lock.json")["sha256"]:
        raise ValueError("Judge changed")
    files = [
        hd.FILE,
        st.DOCS / "holdout-lock.json",
        st.DOCS / "judge-lock.json",
        st.HERE / "wiki_check.py",
        st.HERE / "holdout.py",
        st.HERE / "observations.py",
        st.HERE / "stats.py",
        reg.path("main"),
        reg.REFS,
    ]
    return st.lock(NAME, files, record)


def source():
    h = hd.tag()
    d = st.read(hd.FILE)
    rows = d["rows"]
    if d["version"] != h or len(rows) != 24 or len({r["sha256"] for r in rows}) != 24:
        raise ValueError("Changed holdout set")
    if st.sha(hd.T / "texts-private.json") != d["transcript_sha256"]:
        raise ValueError("Labels changed")
    for r in rows:
        reg.verify(r)
    return rows


def path(g):
    if g not in ju.GROUPS:
        raise ValueError("Unknown judge")
    return st.DOCS / ("holdout-" + g + "-checks.json")


def check_text(r, actual, books):
    from tools.judge.judge_cli import _edit_distance
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text as normalize

    expected = books[r["sha256"]]
    if r["canonical"] != st.token(hd.words(expected)):
        raise ValueError("Changed title text")
    x, y = normalize(expected), normalize(actual)
    n = _edit_distance(x, y)
    return dict(length=len(x), edits=n, rate=n / len(x), id=r["id"], transcript=st.token(actual))


def run(g, h, rows, verify=False):
    if verify and not path(g).exists():
        raise FileNotFoundError(path(g))
    v = st.read(st.DOCS / "judge-lock.json")["sha256"]
    labels = st.read(hd.T / "texts-private.json") if g == "cer" else {}
    metrics = []
    outputs = {}
    model = None
    for i, r in enumerate(rows, 1):
        code = r["sha256"]
        dest = ju.packet(g, v, code)
        if not dest.is_file():
            if verify:
                raise FileNotFoundError(dest)
            if model is None:
                model = ju.judge(g)
            ju.insulate()
            q = model(reg.verify(r))
            ju.insulate()
            ju.write(dest, q, g)
        data = ju.embed(dest, g)
        if g == "cer":
            metrics.append(check_text(r, data, labels))
        outputs[code] = st.sha(dest)
        if i == 1 or i % 4 == 0:
            print(g, i, flush=True)
    st.save(
        path(g), dict(version=h, judge=v, source=st.sha(hd.FILE), results=outputs, checks=metrics)
    )
    if metrics:
        for sp in st.SP[1:]:
            q = [m for m, r in zip(metrics, rows, strict=True) if r["sp"] == sp]
            print(
                sp,
                sum(x["edits"] for x in q),
                sum(x["length"] for x in q),
                max(x["rate"] for x in q),
                flush=True,
            )


def load():
    rows = source()
    h = st.read(st.DOCS / "wiki_check-lock.json")["sha256"]
    v = st.read(st.DOCS / "judge-lock.json")["sha256"]
    extra = defaultdict(dict)
    for g in ju.GROUPS:
        cert = st.read(path(g))
        if (cert["version"], cert["judge"], cert["source"]) != (h, v, st.sha(hd.FILE)) or set(
            cert["results"]
        ) != {r["sha256"] for r in rows}:
            raise ValueError("Wrong real speech group")
        for code, must in cert["results"].items():
            p = ju.packet(g, v, code)
            if st.sha(p) != must:
                raise ValueError("Modified measurement")
            if g != "cer":
                extra[code].update(ju.embed(p, g))
    if any(set(e) != set(ob.MODELS) for e in extra.values()):
        raise ValueError("Incomplete features")
    return rows, extra


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify"))
    p.add_argument("--groups", choices=ju.GROUPS, nargs="+", default=ju.GROUPS)
    args = p.parse_args()
    data = source()
    h = tag(args.task == "record")
    if args.task == "record":
        print(h)
    else:
        for g in args.groups:
            run(g, h, data, args.task == "verify")
