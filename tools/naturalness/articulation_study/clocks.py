"""W69a. Plan, R5.2 and speaking clocks, with the exact three readings of #67."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import corpus as old, lingual, stop_air
from ..harmonic_study import mixture, examples as ex, flow, performance, energy_clock
from ..phrase_study import corpus as corp
from . import study as st, panel

NAME = "clocks"
ORIG = "orig"
TAKES = ("plan", "diction", "broad")
INDEX = st.REPO / "docs/harmonic_study/oratory-audio.json"
CASES = (("welt", ORIG), *((s, u) for s in st.SP for u in corp.TEXTS))
SKY = tuple((s, u) for s, u in CASES if u in corp.SKY or u == ORIG)
MOVING = ("moving",)


def origin():
    r = next(v for v in old.rows("probe", "welt") if v["uid"] == "welt_probe_02")
    d = read(INDEX)[0]
    if (r["uid"], r["text"], r["seed"], d["file"]) != (
        d["uid"],
        d["text"],
        d["seed"],
        "67-Sky.wav",
    ):
        raise ValueError("Changed sky passage")
    return r


def inputs():
    r = origin()
    return [INDEX, old.INDEX, old.path(r), lingual.path(r), *corp.inputs()]


def tag(record=False):
    return st.lock(NAME, ("panel", NAME), record, inputs())


def read_plan(sp, uid):
    if uid == ORIG and sp == "welt":
        r = origin()
        w, b = lingual.load(r)
        a = mixture.setup(old.load(r, True), r["seed"], w, b)
    else:
        a = corp.setup(sp, uid)
        with np.load(corp.file(sp, uid), allow_pickle=False) as f:
            b = f["times"]
    return a, b


def target(a):
    ks = [
        i
        for i, w in enumerate(a.words)
        if w["hanzi"] in "天甜添贴颠" and w["pinyin"].startswith(("ti", "di"))
    ]
    if len(ks) != 1 or not ks[0]:
        raise ValueError("Missing or ambiguous target")
    return ks[0]


def version(a, label="moving"):
    if label == "moving":
        return performance.time(flow.voice(a, "moving"), a.stage.t)
    if label in TAKES:
        return energy_clock.read(a, label)
    raise ValueError(label)


@lru_cache(maxsize=1)
def bz():
    with np.load(train.BANK / "bz" / "units.npz", allow_pickle=False) as z:
        return z["tokens"]


def donor(idx):
    q = bz()[idx]
    return dict(
        index=idx,
        uid=f"{q['uid']:06d}",
        ord=int(q["syllable"]),
        hanzi=str(q["hanzi"]),
        onset=str(q["onset"]),
        rime=str(q["final"]),
        tone=int(q["tone"]),
        next=str(q["next_onset"]),
        ms=[5 * int(q["split"]), 5 * int(q["end"] - q["start"] - q["split"])],
    )


def stamps(w, b, t, i):
    v = t.src.control.voiced
    a, j, z = t.spans[i]
    return dict(
        lex=w["pinyin"],
        onset=w["onset"],
        rime=w["rime"],
        last=bool(w["punctuation"] or w["pause"]),
        head=w["head"],
        tail=w["tail"],
        planned=[w[k] for k in "amb"],
        r52=b[i].tolist(),
        say=t.spans[i].tolist(),
        voiced_ms=int(v[j:z].sum()) * 5,
        on_voiced_ms=int(v[a:j].sum()) * 5,
    )


def aspiration(y, t, k):
    data = {}
    for other, name in ((False, "air"), (True, "check")):
        q, d = stop_air.measure(stop_air.bands(y, other), t.spans[k - 1 : k + 1])
        data[name] = dict(
            delay=q["delay"],
            peak=q["peak"],
            active=q["air"],
            start=int(d["start"] - d["anchor"]),
            back=int(d["stop"] - d["split"]),
        )
    return data


def test(sp, uid):
    a, b = read_plan(sp, uid)
    expected = (
        {r["label"]: r["input_sha256"] for r in read(INDEX)[0]["takes"]}
        if uid == ORIG
        else {"moving": read(corp.INDEX)["cases"][sp][uid]["moving"]}
    )
    details, pcm = {}, {}
    focused = (sp, uid) in SKY
    k = target(a) if focused else None
    for label in MOVING + (TAKES if uid == ORIG else ()):
        t = version(a, label)
        y = ex.render(t.src)
        pcm[label] = pcm_hash(y)
        if label in expected and pcm[label] != expected[label]:
            raise ValueError("Changed audio " + label)
        if label == "moving":
            words = [stamps(w, b, t, i) for i, w in enumerate(a.words)]
        if focused:
            details[label] = dict(**stamps(a.words[k], b, t, k), **aspiration(y, t, k))
    sources = {p: donor(a.words[k][p]) for p in ("head", "tail")} if focused else {}
    return dict(pcm=pcm, words=words, k=k, sources=sources, details=details)


def stats(words):
    out = {}
    for band in ("planned", "r52", "say"):
        d = np.diff(np.array([w[band] for w in words]), axis=1) * 5
        out[band] = dict(
            onset=np.percentile(d[:, 0], [10, 50, 90]).tolist(),
            rime=np.percentile(d[:, 1], [10, 50, 90]).tolist(),
            below100=int((d[:, 1] < 100).sum()),
        )
    return dict(n=len(words), below80_voiced=sum(w["voiced_ms"] < 80 for w in words), **out)


def summary(rows):
    out = {}
    for sp in st.SP:
        words = [w for x in rows if x["sp"] == sp and x["uid"] != ORIG for w in x["words"]]
        out[sp] = dict(
            all=stats(words),
            internal=stats([w for w in words if not w["last"]]),
            ian=stats([w for w in words if w["rime"] == "ian"]),
            td=stats([w for w in words if w["onset"] in ("t", "d")]),
        )
    return dict(
        counts=out,
        tracked={
            st.key(r["sp"], r["uid"]): {k: r[k] for k in ("k", "sources", "details")}
            for r in rows
            if r["details"]
        },
    )


def show(q):
    for sp, d in q["counts"].items():
        print(sp, d["all"])


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
