"""W58a. Test the apparent tone reversal at 上 without relying on a pitch tracker."""

from __future__ import annotations
import argparse
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..register_study import pulse_form as pulse, ridges
from . import study as st, delivery, ear, repertoire as rep

NAME = "octave"
SP = "huo"
UID = "normal"
INDEX = st.DOCS / (NAME + ".json")


def tag(record=False):
    delivery.tag()
    return st.lock(
        NAME,
        (*delivery.MODULES, NAME),
        record,
        (*rep.inputs((UID,), (SP,)), st.DOCS / "delivery.json", ear.LIB),
        False,
    )


def harmonics(y, t, hz, ms):
    # Neighbouring spectral bands, centered relative to the control. Strong
    # odd orders at half pitch would support actual period doubling.
    width = int(SR * ms / 1000)
    f = np.fft.rfftfreq(8192, 1.0 / SR)
    x = y[t - width // 2 : t + width // 2].astype(float)
    v = np.abs(np.fft.rfft(x * np.hanning(width), 8192)) ** 2
    peak = f[(f > 100) & (f < 650)][np.argmax(v[(f > 100) & (f < 650)])]
    center = hz / 2.0 * np.arange(1, 17)
    p = np.array([v[abs(f - q) < 0.186 * hz].sum() for q in center])

    def ratio(a, b):
        return float(10.0 * np.log10((a + 1e-24) / (b + 1e-24)))

    return dict(first=ratio(p[0], p[1]), odd=ratio(p[::2].sum(), p[1::2].sum()), peak=float(peak))


def local_ac(y, t, hz):
    half = round(0.014 * SR)
    buf = y[t - half : t + half].astype(float)
    result = []
    for k in (1, 2):
        lag = SR / hz * k
        scores = []
        for m in range(round(lag) - 2, round(lag) + 3):
            a, b = buf[:-m], buf[m:]
            scores.append(float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1.0e-18)))
        result.append(max(scores))
    return result


def one(y, item, idx, engine, hz, w):
    obs = ear.detect(y, item, w, hz)
    report = []
    for pts in idx:
        data = {}
        for q in ("pitch", "alt", "command"):
            data[q] = ear.median_pitch(getattr(obs, q), pts)
        data["observations"] = []
        for i in pts:
            t = int(i * HOP + HOP // 2)
            f = float(obs.command[i])
            band = engine.t[abs(engine.t - t) < 0.012 * SR]
            intervals = (SR / np.diff(band)) if len(band) > 1 else np.array([])
            data["observations"].append(
                dict(
                    frame=int(i),
                    command=f,
                    praat=float(obs.pitch[i]),
                    ac=float(obs.alt[i]),
                    rms=float(obs.level[i]),
                    pulse_hz=intervals.tolist(),
                    lags=local_ac(y, t, f),
                    short=harmonics(y, t, f, 24),
                    long=harmonics(y, t, f, 40),
                )
            )
        report.append(data)
    return report


def variants(engine):
    for i, u in enumerate(ridges.replace_air(engine, "bands")):
        yield "air_" + str(i), u
    yield "no_air", replace(engine, air=np.zeros_like(engine.air))
    # Recompute the generated stream, never choosing a winning seed for listening.
    for i in range(1, 5):
        yield "seed_" + str(i), pulse.build(
            replace(engine.src, seed=engine.src.seed + 5003 * i), "bands"
        )


def run(token, check):
    a, r = rep.material(SP, UID)
    if a.words[2]["hanzi"] != "上":
        raise ValueError("Transcript mismatch")
    c = a.plan.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    anchors = ear.anchors(a.stage.t, a.words, c.voiced)
    _, mid, end = a.stage.t[2]
    selected = next(x for x in anchors if mid <= x[0][0] < end)
    old = read(st.DOCS / "delivery.json")["pcm"][SP + "_" + UID]
    records = {}
    for key, item in delivery.renderings(a, r, UID):
        if key not in ("moving", "power", "time", "full"):
            continue
        base = pulse.build(item.src, "bands")
        j = ear.at_original(item, len(c.voiced))
        samples = [j[v] for v in selected]
        details = {}
        for which, u in variants(base):
            y = pulse.render(u)
            pcm = pcm_hash(y)
            if which == "air_0" and [pcm] != old[key]:
                raise ValueError("Changed speech")
            details[which] = dict(pcm=pcm, thirds=one(y, item, samples, u, hz, a.words))
        records[key] = details
        print(key, [round(v["thirds"][0]["pitch"], 1) for v in details.values()], flush=True)
    if check and not INDEX.exists():
        raise FileNotFoundError("Missing diagnostics")
    st.preserve(INDEX, dict(version=token, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    t = tag(args.task == "record")
    print(t, flush=True)
    if args.task in ("run", "report"):
        run(t, args.task == "report")
