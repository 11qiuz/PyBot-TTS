"""W70b. Propagate the actual reflow timeline to later prosody, keeping R5.2 untouched."""

from __future__ import annotations
import json
from functools import lru_cache
import numpy as np
from ..c0_dynamics.public import FIELDS, pcm_hash
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.control import validate
from ..register_study import corpus as old, lingual
from ..harmonic_study import mixture, examples as ex, performance
from ..source_study import speakers
from ..phrase_study import corpus as corp
from . import study as st, clocks, integral, panel, trace

NAME = "mapping"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*integral.DEPS, NAME)


@lru_cache(maxsize=1)
def prior():
    return read(integral.INDEX)


def inputs():
    return (*trace.inputs(), trace.INDEX, integral.INDEX)


def tag(record=False):
    if prior()["version"] != integral.tag():
        raise ValueError("Changed integrals")
    return st.lock(NAME, DEPS, record, inputs())


def measurements(sp, uid):
    p = integral.file(sp, uid)
    if fingerprint(p) != prior()["cases"][st.key(sp, uid)]:
        raise ValueError("Bad integral")
    return read(p)["items"]


def base(sp, uid):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    if uid == clocks.ORIG and sp == "welt":
        r = clocks.origin()
        w, t = lingual.load(r)
        return old.load(r), r["seed"], w, t
    p = corp.file(sp, uid)
    if fingerprint(p) != read(corp.INDEX)["cases"][sp][uid]["file"]:
        raise ValueError("Bad controls")
    with np.load(p, allow_pickle=False) as f:
        ctrl = validate(LarynxControl(n_samples=int(f["n"]), **{k: f[k] for k in FIELDS}))
        return ctrl, int(f["seed"]), json.loads(str(f["words"])), f["times"]


def prepare(sp, c, s, w, t):
    return mixture.setup(c, s, w, t) if sp == "welt" else speakers.setup((c, s, w, t))


def alignment(sp, uid):
    d = measurements(sp, uid)
    return tuple(np.asarray([q[k] for q in d], dtype=int) for k in ("exact", "after"))


def generate(sp, uid, correct=True):
    # Both readouts use the same physical coordinates. Only the controller
    # responsible for producing speech gets the inferred or exact boundaries.
    c, s, w, b = base(sp, uid)
    t, dry = alignment(sp, uid)
    a = prepare(sp, c, s, w, t if correct else b)
    item = clocks.version(a)
    if not correct:
        item = performance.time(item.src, dry)
    return a, item


def describe(y, t, k):
    c = t.src.control
    i, j, b = t.spans[k]
    ids = np.flatnonzero(c.voiced[j:b]) + j
    f = c.f0_hz[ids]
    pitch = (
        np.interp(np.linspace(0, 1, 5), np.linspace(0, 1, len(f)), f).tolist() if len(f) else []
    )
    return dict(onset=int(5 * (j - i)), rime=int(5 * (b - j)), voiced=5 * len(f), pitch=pitch)


def test(sp, uid):
    pcm, all_data = {}, {}
    for label in ("inferred", "exact"):
        a, t = generate(sp, uid, label == "exact")
        y = ex.render(t.src)
        pcm[label] = pcm_hash(y)
        if label == "inferred" and pcm[label] != trace.prior()["pcm"][st.key(sp, uid)]["moving"]:
            raise ValueError("Old plan not reproduced")
        entries = []
        for k, w in enumerate(a.words):
            q = describe(y, t, k)
            if w["rime"] in ("ian", "ie"):
                q.update(rime_id=w["rime"], **trace.report(y, t.spans[k]))
            if (sp, uid) in clocks.SKY and k == clocks.target(a):
                q.update(**clocks.aspiration(y, t, k))
            entries.append(q)
        all_data[label] = dict(items=entries, n=len(y))
    return dict(pcm=pcm, variants=all_data)


def quality(words):
    out = {}
    for k in trace.MODES:
        x, y = [
            np.array([w["score"][k] for w in words if w.get("rime_id") == x])
            for x in ("ian", "ie")
        ]
        out[k] = dict(auc=trace.auc(x, y), difference=float(x.mean() - y.mean()))
    return out


def collate(sets):
    out = {}
    for label in ("inferred", "exact"):
        words = [w for t in sets for w in t["variants"][label]["items"]]
        out[label] = dict(
            n=len(words),
            short=sum(w["rime"] < 100 for w in words),
            low=sum(w["voiced"] < 80 for w in words),
            metrics=quality(words),
        )
    delta = (
        np.array([t["variants"]["exact"]["n"] - t["variants"]["inferred"]["n"] for t in sets])
        / 24
    )
    out.update(
        changed=sum(t["pcm"]["inferred"] != t["pcm"]["exact"] for t in sets),
        duration=dict(max_ms=float(max(abs(delta))), mae_ms=float(abs(delta).mean())),
    )
    return out


def summary(rows):
    return dict(
        groups={
            s: collate([r for r in rows if r["sp"] == s and r["uid"] != clocks.ORIG])
            for s in st.SP
        }
    )


def show(q):
    for sp, v in q["groups"].items():
        print(sp, v["duration"], v["changed"], v["exact"]["metrics"])


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.CASES, test, summary, show)
