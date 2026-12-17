"""Single-stimulus counterfactuals for both 01 readings and the last two 16 readings."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import (
    corpus,
    register,
    calibrate,
    source,
    axis_fit,
    reader,
    direct,
    heard,
    continuity,
    pressure,
    pair_clock,
    playlist,
    readout,
)

INDEX = corpus.DOCS / "continuity-response.json"


def alternatives(r):
    p = calibrate.load("welt")
    model = axis_fit.load()
    orig = direct.baseline(reader.load(r, True))
    ab = [
        register.apply(source.prepare(direct.transform(orig, model, k), r["seed"]), p)
        for k in ("axis", "moving")
    ]
    return continuity.reader(*ab)


def response(sounds):
    prof = calibrate.load("welt")
    anchor = readout.track(sounds["axis"], prof.hz)
    return {k: readout.observe(y, prof.hz, anchor)[0] for k, y in sounds.items()}


def info(n):
    d = heard.heard(n)[0]
    return d, {x["label"]: x["input_sha256"] for x in d["takes"]}


def publish(d, keys, ys, name, check):
    return playlist.publish(
        corpus.DEST,
        name,
        keys,
        [ys[k] for k in keys],
        sp="welt",
        uid=d["uid"],
        text=d["text"],
        only_check=check,
    )


def question(check):
    data, known = info(1)
    e, c, w, b = heard.question()
    if "".join(t["hanzi"] for t in w[7:10]) != "不可能":
        raise ValueError("Unexpected question")
    cut = int(b[7, 0])
    p = calibrate.load("welt")
    items = []
    measurements = {}
    for k, label in ((24, "W1"), (25, "R5.2")):
        old = source.prepare(c, e.seed)
        if label == "W1":
            old = register.apply(old, p)
        arms = continuity.question(old, b, cut)
        waves = pair_clock.compare(arms, cut)
        if pcm_hash(waves["old"]) != known[label]:
            raise ValueError("Changed anchor")
        direct = {key: source.render(x).normalized for key, x in arms.items()}
        if any(pcm_hash(waves[t]) != pcm_hash(direct[t]) for t in ("old", "shade")):
            raise ValueError("Changed pulse schedule")
        item = publish(data, continuity.QUESTION, waves, f"{k}-Question", check)
        item["model"] = label
        items.append(item)
        out = {}
        for name, y in waves.items():
            q = arms[name].control
            u = {}
            for a, j in [(0, 3), (3, 7), (0, 7), (7, 10), (10, 11)]:
                lo, hi = b[a, 0], b[j - 1, 2]
                z = heard.summary(y, lo, hi, p.hz)
                z["command_hz"] = float(np.median(q.f0_hz[lo:hi][q.voiced[lo:hi]]))
                z["normal_rng_hz"] = heard.summary(direct[name], lo, hi, p.hz)["hz"]
                u["".join(t["hanzi"] for t in w[a:j])] = z
            out[name] = u
        measurements[label] = out
    return items, measurements


def narration(check):
    d, known = info(16)
    r = corpus.rows("probe", "welt")[2]
    arms = alternatives(r)
    wave = {k: source.render(u).normalized for k, u in arms.items()}
    if any(pcm_hash(wave[k]) != known[k] for k in ("axis", "moving")):
        raise ValueError("Different reading")
    out = publish(d, ("axis", "below", "upper", "both"), wave, "26-Reader", check)
    p = pressure.predict(arms["axis"])["comb"]
    z = response(wave)
    for k, u in arms.items():
        delta = pressure.db(pressure.predict(u)["comb"]) - pressure.db(p)
        z[k]["power_rms"] = readout.rms(delta)
    return out, z


def run(check=False):
    items, q = question(check)
    ex, r = narration(check)
    data = dict(items=items + [ex], question=q, reader=r)
    for item in data["items"]:
        print(item["file"], item["sha256"])
    if not check and not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Changed comparisons")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
