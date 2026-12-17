"""W55b. Natural pauses, seeds and the moving-colour layer of the rain reading."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, SR
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..register_study import playlist, pressure
from ..harmonic_study import readings as rr, performance as pf, flow, examples as ex
from . import study as st, texts, intervals

NAME = "rain"
KEYS = ("plan", "moving", "trim")
INDEX = st.DOCS / (NAME + ".json")
CLIP = "75-Pauses"


def tag(record=False):
    return st.lock(
        NAME,
        ("rain", "texts", "intervals"),
        record,
        (texts.INDEX, *(texts.path(u) for u in texts.LINES)),
        False,
    )


def conditions(a):
    x = pf.time(flow.voice(a, "moving"), a.stage.t)
    return dict(plan=pf.time(a.plan, a.stage.t), moving=x, trim=intervals.trim(x))


def observe(item, y, w):
    c = item.src.control
    f = c.f0_hz[c.voiced]
    n = len(c.voiced)
    ob = rr.observe(y, w, item.spans, n)
    gaps = intervals.find(item.src, item.spans)
    db = pressure.actual(y, n)
    db -= np.percentile(db, 90)
    slow = [(w[i]["hanzi"], int((b - a) * 5)) for i, a, b in gaps]
    out = dict(
        sha256=pcm_hash(y),
        seconds=len(y) / SR,
        quiet_ms=int(5 * np.count_nonzero(db < -35)),
        gap=slow,
        empty_ms=sum(k for _, k in slow),
        f0=np.percentile(f, [5, 50, 95]).tolist(),
        rate=float(len(w) * 200.0 / np.sum(item.spans[:, 2] - item.spans[:, 0])),
        pitch=float(np.std(12 * np.log2(f / 103))),
        level=float(np.std(ob.words.vowel[:, 0])),
        reliable=float(np.mean(ob.reliable)),
        strength=float(np.mean(ob.confidence)),
    )
    return out, ob


def case(uid, check):
    a = texts.state(uid)
    origin = read(texts.INDEX)["cases"][uid]
    out = {}
    obs = {}
    waves = []
    for key, z in conditions(a).items():
        y = ex.render(z.src)
        out[key], obs[key] = observe(z, y, a.words)
        if key in origin and out[key]["sha256"] != origin[key]:
            raise ValueError("Changed anchor")
        if uid == "rain":
            waves.append(y)
    if uid == "rain":
        if not check:
            st.DEST.mkdir(parents=True, exist_ok=True)
        clip = playlist.publish(
            st.DEST, CLIP, KEYS, waves, sp="welt", uid=uid, text=origin["text"], only_check=check
        )
        st.preserve(st.DOCS / "rain-audio.json", [dict(**clip, seed=origin["seed"])])
    clean()
    return out, obs


def run(check, token):
    rows = {}
    readings = {}
    for uid in texts.LINES:
        rows[uid], readings[uid] = case(uid, check)
        if not np.allclose(rows[uid]["plan"]["f0"], rows[uid]["trim"]["f0"]):
            raise ValueError("Changed pitch at retained frames")
        print(uid, *(round(rows[uid][k]["seconds"], 3) for k in KEYS), flush=True)
    ref = readings["rain"]["moving"]
    comparisons = {}
    for uid in list(texts.LINES)[:6]:
        for k in KEYS:
            diff = rr.compare(ref, readings[uid][k])
            comparisons[uid + "_" + k] = diff
    if check and not INDEX.exists():
        raise FileNotFoundError("Missing report")
    st.preserve(INDEX, dict(version=token, cases=rows, compared_to_rain=comparisons))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report", t)
