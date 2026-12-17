"""W81c. Bypass only the original terminal V/UV cut, upstream of both speech paths."""

from __future__ import annotations
import argparse
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.public import pcm_hash
from ..articulation_study import instructions
from ..segment_study import material as ma, low, meters, exchange, vowel
from . import study as st, trail, gate, restore

NAME = "upstream"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*restore.DEPS, NAME)
SELECT = (
    "detected_ms",
    "active_ms",
    "voiced_ms",
    "duration_ms",
    "correlation",
    "accurate",
    "rime_db",
    "end_db",
    "center_ms",
    "motion",
    "arc",
    "ie_path",
)


def tag(record=False):
    if restore.tag() != read(restore.INDEX)["version"]:
        raise ValueError("Changed restoration")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            restore.INDEX,
            gate.INDEX,
            ma.INDEX,
            low.INDEX,
            restore.ear.LIB,
            restore.invariance.INDEX,
            restore.validation.INDEX,
            vowel.INDEX,
        ),
    )


def terminal(z, k, meta):
    _, a, b = map(int, z.data["grid"][k])
    c = z.fields["pre"]
    ids = np.flatnonzero(c.voiced[a:b]) + a
    if not len(ids):
        return []
    m = int(ids[-1]) + 1
    out = []
    while m < b and m in meta["cut"]:
        out.append(m)
        m += 1
    return out


def path(sp, u):
    return st.CACHE / NAME / (st.key(sp, u) + ".npz")


def observe(person, s, u, z, meta, indices):
    from pybot_cyber_larynx import _release as rel

    soften = rel._soften

    def hook(c, *args):
        soften(c, *args)
        pos = [meta["cut"].index(f) for f in indices]
        if c.voiced[indices].any():
            raise ValueError("Cut did not fire")
        c.voiced[indices] = True
        c.f0_hz[indices] = np.array(meta["pitch"])[pos]
        c.bap[indices] = np.array(meta["air"])[pos]

    with patch.object(rel, "_soften", hook):
        x = ma.observe(person, s, u)
    for field in ("grid", "dt", "r52grid"):
        if not np.array_equal(x.data[field], z.data[field]):
            raise ValueError("Changed text clock")
    for attr in ("voiced", "f0_hz", "log_env", "bap"):
        if not np.array_equal(getattr(x.fields["blend"], attr), getattr(z.fields["blend"], attr)):
            raise ValueError("Changed upstream speech")
    if not np.array_equal(
        np.flatnonzero(x.fields["pre"].voiced != z.fields["pre"].voiced), indices
    ):
        raise ValueError("Unexpected intervention")
    return x


@lru_cache(maxsize=1)
def anchors():
    return read(restore.INDEX)["pcm"]


def play(x, stage, k, meta):
    t, _ = restore.route(x, k, dict(cut=[]), stage)
    y = exchange.render(t.src, int(stage == "moving"))
    d = meters.measure(t, y, k, meta["center"])
    d["ie_path"] = vowel.measure(y, t.spans[k])["ie_path"]
    return pcm_hash(y), {name: d[name] for name in SELECT}, t.spans[k]


def one(s, u, k, z, meta, changed, x):
    pcm = {}
    key = st.key(s, u)
    out = {}
    for stage in ("r52", "moving"):
        hb, base, a = play(z, stage, k, meta)
        if anchors()[key][stage + "_base"] != hb:
            raise ValueError("Original fingerprint")
        h, cur, b = play(x, stage, k, meta) if changed else (hb, base, a)
        if not changed and hb != h:
            raise ValueError("Changed bypass")
        pcm[stage] = h
        out[stage] = dict(
            base=base,
            new=cur,
            a=a.tolist(),
            b=b.tolist(),
            delta={name: cur[name] - base[name] for name in SELECT},
        )
    v = z.data["grid"]
    return dict(
        uid=u,
        sp=s,
        pcm=pcm,
        items=out,
        ms=5 * len(changed),
        file=fingerprint(path(s, u)) if changed else None,
        end=bool(k + 1 == len(v) or v[k + 1, 0] > v[k, 2] + 4),
        rime=z.words[k]["rime"],
        tail=z.words[k]["tail"],
    )


def batch(job):
    tasks, action = job
    person = None
    out = []
    with patch.object(ma, "CASES", gate.ROWS):
        for sp, u in tasks:
            meta = gate.fetch(sp, u)
            z, row = trail.data(sp, u)
            k = row["index"]
            changed = terminal(z, k, meta)
            x = z
            if changed:
                p = path(sp, u)
                if action != "run" and not p.is_file():
                    raise FileNotFoundError(p)
                if action == "live" or not p.is_file():
                    if person is None:
                        person = instructions.enroll(sp)
                    w = observe(person, sp, u, z, meta, changed)
                    st.write(p, ma.encode(w))
                x = ma.decode(p)
            out.append(one(sp, u, k, z, meta, changed, x))
            clean()
            if len(out) % 12 == 0:
                print(sp, u, flush=True)
    return out


def stats(rows):
    result = {}
    for k, r in trail.layout(rows):
        result.setdefault(k, []).append(r)
    groups = {}
    for k, g in result.items():
        touched = [r for r in g if r["ms"] > 0]
        stats = {}
        for stage in ("r52", "moving"):
            a = [r["items"][stage] for r in touched]
            stats[stage] = dict(
                changed=sum(x["a"] != x["b"] for x in a),
                mean=(
                    {key: float(np.mean([x["delta"][key] for x in a])) for key in SELECT}
                    if a
                    else {}
                ),
            )
        groups[k] = dict(n=len(g), touched=len(touched), stages=stats)
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "live", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        jobs = []
        for s in st.SP:
            tasks = [(sp, u) for sp, u in restore.CASES if s == sp]
            n = 2 if s == "welt" else 1
            jobs += [(tasks[j::n], a.task) for j in range(n)]
        allrows = [r for g in stream(batch, jobs, a.workers) for r in g]
        d = {st.key(r["sp"], r["uid"]): r for r in allrows}
        rows = [d[st.key(s, u)] for s, u in restore.CASES]
        q = stats(rows)
        st.preserve(INDEX, dict(version=h, cases=d, groups=q))
        for k in ("welt_end", "welt_mid", "welt_all", "huo_all"):
            print(k, q[k]["touched"], q[k]["stages"]["moving"])


if __name__ == "__main__":
    main()
