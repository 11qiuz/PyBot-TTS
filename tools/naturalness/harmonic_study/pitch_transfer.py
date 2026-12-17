"""W52d. Apply the fixed response to open C0 controls of three speakers, without fitting them."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.control import HOP, clean, stream
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, save, fingerprint
from ..register_study import (
    alignment as al,
    corpus,
    open_controls,
    inspection,
    oracle,
    pulse_form,
    stats,
    channels,
)
from . import study as st, flow, calibration as cal, facets as fc, checks

NAME = "pitch_transfer"
SPEAKERS = ("welt", "ssb0073", "ssb0005")
ARMS = ("base", "hp", "bass", "high", "fix", "relative", "inverse")
MAINS = ("first", "relative_pitch", "whole", "color", "low", "high")
PAIRS = (("fix", "base"), ("relative", "fix"), ("fix", "hp"), ("bass", "base"), ("high", "base"))
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAINS)


def rows():
    r = [v for sp in SPEAKERS for v in corpus.rows("probe", sp)]
    if [sum(q["sp"] == s for q in r) for s in SPEAKERS] != [7, 8, 6] or any(
        q["part"] != "probe" for q in r
    ):
        raise ValueError("Open panel changed")
    return r


def tag(record=False):
    return st.lock(
        NAME,
        (
            "pitch_transfer",
            "calibration",
            "flow",
            "facets",
            "gesture",
            "mixture",
            "performance",
            "checks",
        ),
        record,
        (
            cal.FILE,
            flow.WEIGHTS,
            st.DOCS / "response_test.json",
            *[open_controls.path(r) for r in rows()],
        ),
    )


def adjusted(src, key):
    model = cal.load()
    if key == "inverse":
        key = "opposite"
    if key != "relative":
        return cal.same(src, key, model)
    # Preserve the high-frequency correction. Move only the compact bass part.
    f = src.control.f0_hz.clip(70.0, 285.0)
    low = cal.part(model, "bass")
    role = np.interp(fc.F[None, :] * 103.0 / f[:, None], fc.F, low)
    g = model["system"] - low + role
    from ..register_study import pressure
    from . import mixture as m

    raw = pressure.db(m.power(src))
    mask = channels.fade((raw - np.percentile(raw, 90.0) + 34.0) / 18.0) * src.control.voiced
    return fc.apply(src, g, mask)


def evaluate(r):
    src = prepare(open_controls.load(r), r["seed"])
    c = src.control
    n = len(c.voiced)
    mic = corpus.reference(r)
    t, f = al.select(c)
    # Generated controls are centred at HOP/2, the original analysis at zero.
    ref = al.matched(mic, t - HOP // 2, f)
    whole = inspection.broad(mic)["whole_low"]
    e, x = oracle.analysis(mic, n, True)
    mask = e > -32.0
    scores = {}
    pcm = {}
    for key in ARMS:
        q = adjusted(src, key)
        y = pulse_form.render(pulse_form.build(q, "base"))
        pcm[key] = [pcm_hash(y)]
        z = al.matched(y, t, f)
        obs = inspection.broad(y)["whole_low"]
        ex, sh = oracle.analysis(y, n)
        err = (sh - x)[mask]
        first = z["h1body"] - ref["h1body"]
        second = z["h12"] - ref["h12"]
        scores[key] = dict(
            first=float(np.mean(abs(first))),
            relative_pitch=float(np.mean(abs(second))),
            whole=float(abs(obs - whole)),
            color=checks.rmse(err),
            low=checks.rmse(err[:, :7]),
            high=checks.rmse(err[:, -8:]),
            first_bias=float(np.mean(first)),
            balance_bias=float(np.mean(second)),
            mid=float(np.mean(abs(z["p_mid"] - ref["p_mid"]))),
            level=checks.rmse((ex - e)[mask]),
            f0=float(np.median(f)),
            sites=len(t),
        )
    if r["sp"] == "welt":
        prior = read(st.DOCS / "response_test.json")["pcm"][r["uid"]]
        if any(pcm[k] != prior["c0" + k] for k in ("base", "hp", "bass", "high", "fix")):
            raise ValueError("Historical C0 changed")
    return dict(scores=scores, pcm=pcm)


def one(job):
    r, token, report = job
    if r not in rows():
        raise ValueError("Not open")
    path = st.CACHE / NAME / (r["uid"] + ".json")
    meta = dict(sp=r["sp"], uid=r["uid"], source=r["source"], part=r["part"], version=token)
    if not path.exists() and not report:
        save(path, {**meta, **evaluate(r)})
    result = read(path)
    if any(result[k] != v for k, v in meta.items()):
        raise ValueError("Changed response observation")
    clean()
    return result


def run(t, workers, report):
    data = []
    for z in stream(one, [(r, t, report) for r in rows()], workers):
        data.append(z)
        print(z["uid"], flush=True)
    per = {}
    for name in SPEAKERS:
        items = [r for r in data if r["sp"] == name]
        per[name] = stats.describe(items, PRIMARY)
        for k in ("base", "fix", "relative"):
            print(name, k, *[round(per[name]["means"][k][d], 4) for d in MAINS])
    file = st.DOCS / (NAME + ".csv")
    st.write(file, stats.raw(data))
    st.preserve(
        st.DOCS / (NAME + ".json"),
        dict(
            version=t,
            groups=per,
            table=fingerprint(file),
            pcm={r["uid"]: r["pcm"] for r in data},
            cases={r["uid"]: fingerprint(st.CACHE / NAME / (r["uid"] + ".json")) for r in data},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(t, a.workers, a.task == "report")
