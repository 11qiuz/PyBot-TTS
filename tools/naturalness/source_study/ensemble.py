"""Reproducible, reference-free voice-by-script panels."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read, save, fingerprint
from ..register_study import stats
from . import study as st, repertoire as rep, local


def key(sp, uid):
    if sp not in rep.SP or uid not in local.PROMPTS or (uid == "label" and sp == "welt"):
        raise ValueError("Not an open text comparison")
    return sp + "_" + uid


def case(job):
    fn, name, token, sp, uid, report = job
    k = key(sp, uid)
    p = st.CACHE / name / (k + ".json")
    identity = dict(sp=sp, uid=uid, part="text", version=token)
    if not report and not p.exists():
        save(p, {**identity, **fn(sp, uid)})
    q = read(p)
    if any(q[a] != b for a, b in identity.items()):
        raise ValueError("Changed controls")
    clean()
    return q


def run(name, token, compute, summary, tests, workers, report):
    jobs = [(compute, name, token, sp, uid, report) for sp, uid in tests]
    if len(tests) != len(set(tests)) or not tests:
        raise ValueError("Repeated or empty case list")
    rows = []
    for r in stream(case, jobs, workers):
        rows.append(r)
        print(r["sp"], r["uid"], flush=True)
    records = {}
    for sp in rep.SP:
        use = [r for r in rows if r["sp"] == sp]
        if use:
            records[sp] = summary(use)
    table = st.DOCS / (name + ".csv")
    st.write(table, stats.raw(rows))
    names = [key(*k) for k in tests]
    st.preserve(
        st.DOCS / (name + ".json"),
        dict(
            version=token,
            table=fingerprint(table),
            groups=records,
            pcm={k: r["pcm"] for k, r in zip(names, rows, strict=True)},
            cases={k: fingerprint(st.CACHE / name / (k + ".json")) for k in names},
        ),
    )
    return records


def main(name, tag, compare, summary, tests, show):
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        show(run(name, t, compare, summary, tests, a.workers, a.task == "report"))
