"""W70a. Compare timing estimated from voicing and the actual duration integral."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics import excitation
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.control import stream, clean
from ..register_study import lingual
from ..harmonic_study import examples as ex
from ..phrase_study import lines
from ..source_study import local
from . import study as st, clocks, trace, taps

NAME = "integral"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*trace.DEPS, "taps", NAME)


def tag(record=False):
    if trace.tag() != read(trace.INDEX)["version"]:
        raise ValueError("Trace changed")
    return st.lock(NAME, DEPS, record, (*trace.inputs(), trace.INDEX, local.SOURCE))


def post(a, sp, c, t):
    return lingual.project(t, c, a.stage.scale) if sp == "welt" else t


def record(sp, uid, voice):
    from pybot_cyber_larynx.mandarin._timing import map_spans

    a, c, s, g, tr, pr, dt, original = taps.observe(sp, uid, voice)
    v = c["pre"].voiced
    current = c["r52"].voiced
    masked = map_spans(g, v, current)
    inferred = map_spans(g, original, current)
    if not np.array_equal(inferred, pr) or not np.array_equal(
        post(a, sp, c["r52"], pr), a.stage.t
    ):
        raise ValueError("Historical timing changed")
    dry = post(a, sp, c["r52"], tr)
    bias = pr - tr
    bias_post = a.stage.t - dry
    raw = map_spans(g, c["blend"].voiced, current)
    brief = c["blend"].voiced & ~v
    probes = []
    for i, w in enumerate(a.words):
        start, rime, end = map(int, g[i])
        probes.append(
            dict(
                hanzi=w["hanzi"],
                pinyin=w["pinyin"],
                rime=w["rime"],
                onset=w["onset"],
                exact=tr[i].tolist(),
                after=dry[i].tolist(),
                bias=bias[i].tolist(),
                post_bias=bias_post[i].tolist(),
                after_release=(masked[i] - tr[i]).tolist(),
                before_release=(raw[i] - tr[i]).tolist(),
                lost=int(brief[rime:end].sum()),
                dt_ms=float(dt[rime:end].sum() * 5),
            )
        )
    selected = [i for i, w in enumerate(a.words) if w["rime"] in ("ian", "ie")]
    pcm = {}
    if selected:
        for name, ctrl in c.items():
            z = excitation.prepare(ctrl, s)
            y = ex.render(z)
            pcm[name] = pcm_hash(y)
            span = tr if name in ("reflow", "r52") else g
            for i in selected:
                probes[i].setdefault("views", {})[name] = trace.report(y, span[i])["score"]
        t = clocks.version(a)
        y = ex.render(t.src)
        pcm["moving"] = pcm_hash(y)
        if pcm["moving"] != trace.prior()["pcm"][st.key(sp, uid)]["moving"]:
            raise ValueError("Full reading changed")
        for i in selected:
            for name, span in (("moving", dry), ("inferred", t.spans)):
                probes[i]["views"][name] = trace.report(y, span[i])["score"]
    flips = {
        k: int(np.count_nonzero(z.voiced != original))
        for k, z in c.items()
        if k not in ("reflow", "r52")
    }
    clean()
    return dict(items=probes, pcm=pcm, flips=flips)


def file(sp, uid):
    return st.CACHE / NAME / (st.key(sp, uid) + ".json")


def batch(job):
    sp, h, mode = job
    fresh = mode == "live"
    voice = None
    artifacts = {}
    for s, uid in clocks.CASES:
        if s != sp:
            continue
        p = file(sp, uid)
        meta = dict(sp=sp, uid=uid, version=h)
        if fresh or (mode == "run" and not p.exists()):
            if voice is None and sp != "welt":
                voice = lines.enroll(sp)
            q = {**meta, **record(sp, uid, voice)}
            if not fresh and not p.exists():
                save(p, q)
            if read(p) != q:
                raise ValueError("Live data changed " + str(p))
        d = read(p)
        if any(d[k] != v for k, v in meta.items()):
            raise ValueError("Run drift")
        artifacts[st.key(sp, uid)] = fingerprint(p)
        print(sp, uid, flush=True)
    return artifacts


def stats(rows):
    z = [w for r in rows for w in r["items"]]

    def spread(key):
        err = abs(np.array([w[key] for w in z])) * 5
        return dict(
            mae=err.mean(axis=0).tolist(),
            middle_over10=int((err[:, 1] > 10).sum()),
            end_over10=int((err[:, 2] > 10).sum()),
            max_ms=err.max(axis=0).tolist(),
            affected=int((err.max(axis=1) > 10).sum()),
        )

    out = {k: spread(k) for k in ("bias", "post_bias", "before_release", "after_release")}
    out.update(n=len(z), flips={k: sum(t["flips"][k] for t in rows) for k in rows[0]["flips"]})
    by = {}
    for k in (*taps.TAPS, "moving", "inferred"):
        by[k] = {}
        for mode in trace.MODES:
            x, y = [
                np.array([w["views"][k][mode] for w in z if w["rime"] == f])
                for f in ("ian", "ie")
            ]
            by[k][mode] = dict(
                means=[float(x.mean()), float(y.mean())],
                difference=float(x.mean() - y.mean()),
                auc=trace.auc(x, y),
            )
    out["stages"] = by
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        cases = {
            k: v
            for result in stream(batch, [(sp, h, a.task) for sp in st.SP], a.workers)
            for k, v in result.items()
        }
        groups = {}
        pcm = {}
        for sp in st.SP:
            keep = []
            for s, u in clocks.CASES:
                if s != sp:
                    continue
                r = read(file(s, u))
                pcm[st.key(s, u)] = r["pcm"]
                if u != clocks.ORIG:
                    keep.append(r)
            groups[sp] = stats(keep)
            print(sp, groups[sp]["bias"], groups[sp]["flips"])
        st.preserve(INDEX, dict(version=h, cases=cases, pcm=pcm, groups=groups))


if __name__ == "__main__":
    main()
