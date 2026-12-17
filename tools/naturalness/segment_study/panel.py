"""Balanced deterministic text comparisons. Cache only numerical readings and digests."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import save, read, fingerprint
from . import study as st


def row(job):
    name, tag, sp, uid, test, check = job
    k = st.key(sp, uid)
    p = st.CACHE / name / (k + ".json")
    meta = dict(version=tag, sp=sp, uid=uid)
    if not check and not p.exists():
        save(p, {**meta, **test(sp, uid)})
    q = read(p)
    if any(q[a] != b for a, b in meta.items()):
        raise ValueError("Case drift " + k)
    clean()
    return q


def run(name, tag, cases, test, summary, workers, check):
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Invalid comparison")
    jobs = [(name, tag, sp, uid, test, check) for sp, uid in cases]
    rows = []
    for r in stream(row, jobs, workers):
        rows.append(r)
        print(r["sp"], r["uid"], flush=True)
    keys = [st.key(r["sp"], r["uid"]) for r in rows]
    if keys != [st.key(*t) for t in cases]:
        raise ValueError("Case order")
    p = st.DOCS / (name + ".json")
    if check and not p.is_file():
        raise FileNotFoundError(p)
    token = {k: fingerprint(st.CACHE / name / (k + ".json")) for k in keys}
    q = summary(rows)
    st.preserve(
        p,
        dict(
            version=tag,
            cases=token,
            pcm={k: r.get("pcm", {}) for k, r in zip(keys, rows, strict=True)},
            **q,
        ),
    )
    return q


def main(name, tag, cases, test, summary, show):
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        show(run(name, t, cases, test, summary, a.workers, a.task == "report"))
