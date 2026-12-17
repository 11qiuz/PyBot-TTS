"""W3. Joint duration and spectral allocation without a waveform, label or alignment at inference."""

from __future__ import annotations
from dataclasses import dataclass, replace
import csv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from ..c0_dynamics.control import DB, level
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.excitation import HZ
from . import allocation, cadence, corpus, register, calibrate, states, source, channels

MODES = ("plain", "split", "stationary", "opposite")
STATES = ("low", "high")


@dataclass(frozen=True)
class Balance:
    bonus: float
    low: tuple
    high: tuple

    def __post_init__(self):
        if not -0.2 <= self.bonus <= 0.25:
            raise ValueError("Bad redistribution")
        for seq in (self.low, self.high):
            if (
                len(seq) != len(states.CENTERS)
                or not np.isfinite(seq).all()
                or np.max(abs(np.asarray(seq))) > 5
            ):
                raise ValueError("Bad spectrum")


def path(sp):
    if sp not in calibrate.SPEAKERS:
        raise ValueError("Unsupported voice")
    return corpus.DOCS / ("balance-" + sp + ".json")


def enroll(sp):
    # Consume enrollment summaries only. The same per-speaker time adjustment was learned
    # from those lines exclusively, before local controls were generated.
    with (corpus.DOCS / ("exposure_" + sp + ".csv")).open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["part"] == "enroll"]
    idx = [r["uid"] for r in corpus.rows("enroll", sp)]
    lookup = {(r["uid"], r["arm"]): r for r in rows}
    if len(lookup) != len(rows) or {r["uid"] for r in rows} != set(idx):
        raise ValueError("Invalid sample list")
    estimates = {}
    stats = {}
    for k in STATES:
        diff = []
        for u in idx:
            a, b = lookup[u, "ref"], lookup[u, "local"]
            if min(float(a[k + "_time"]), float(b[k + "_time"])) >= 0.025:
                diff.append([float(a[k + "_" + m]) - float(b[k + "_" + m]) for m in states.BANDS])
        if len(diff) < 4:
            raise ValueError("Not enough acoustic events")
        d = np.array(diff)
        med = np.median(d, axis=0)
        # Robust mean of line differences, mildly shrunk with small sample size.
        g = np.mean(np.clip(d, med - 4.0, med + 4.0), axis=0) * len(d) / (len(d) + 2.0)
        g = gaussian_filter1d(g, 0.55, mode="nearest")
        g *= channels.fade((states.CENTERS - 360.0) / (260.0 if k == "low" else 700.0))
        estimates[k] = np.clip(g, -3.8, 4.2).tolist()
        stats[k] = dict(lines=len(diff), median=med.tolist())
    bonus = read(corpus.DOCS / ("exposure_" + sp + ".json"))["bonus"]
    data = dict(sp=sp, utts=idx, stats=stats, bonus=bonus, **estimates)
    if not path(sp).exists():
        save(path(sp), data)
    if read(path(sp)) != data:
        raise ValueError("Changed fitted balance")
    return data


def load(sp):
    z = read(path(sp))
    if z["sp"] != sp or z["utts"] != [r["uid"] for r in corpus.rows("enroll", sp)]:
        raise ValueError("Speaker mismatch")
    return Balance(z["bonus"], tuple(z["low"]), tuple(z["high"]))


def mixture(c):
    e = level(c.log_env) / DB
    e -= np.percentile(e, 92.0)
    mass = np.exp(2 * c.log_env)

    def db(lo, hi):
        return 0.5 * np.log(np.sum(mass[:, (HZ >= lo) & (HZ < hi)], 1).clip(1e-18)) / DB

    # A broadband transition into frication. No binary classification of consonants.
    index = db(3500.0, 9200.0) - db(55.0, 2650.0)
    w = 0.80 * expit((index + 2.0) / 3.2) + 0.20 * (~c.voiced)
    return gaussian_filter1d(w, 1.25, mode="nearest"), channels.fade((e + 44.0) / 14.0)


def gains(src, p, mode):
    if mode not in MODES:
        raise ValueError("Bad spectral allocation")
    w, a = mixture(src.control)

    def curve(y):
        return np.interp(HZ, states.CENTERS, y) * (1.0 - channels.fade((HZ - 8450) / 2500.0))

    v, u = curve(p.low), curve(p.high)
    d = v[None, :] + w[:, None] * (u - v)[None, :]
    g = np.exp(DB * a[:, None] * d)
    if mode == "plain":
        return np.ones_like(g)
    if mode == "split":
        return g
    # Identical modeled energy in every frequency bin over the entire utterance.
    # The constant solution and inverted allocation are two separate controls.
    mass = src.magnitude_h**2 + src.magnitude_n**2
    alt = np.ones_like(g) if mode == "stationary" else np.exp(DB * a[:, None] * (u + v - d))
    num = np.sum(mass * g * g, axis=0)
    den = np.sum(mass * alt * alt, axis=0)
    adjusted = alt * np.sqrt(np.divide(num, den, out=np.ones_like(num), where=den > 0))
    if not np.allclose(np.sum(mass * adjusted**2, axis=0), num, rtol=1e-10, atol=1e-13):
        raise ValueError("Energy budget differs")
    return adjusted


def adjust(src, p, mode="split"):
    gain = gains(src, p, mode)
    return replace(src, magnitude_h=src.magnitude_h * gain, magnitude_n=src.magnitude_n * gain)


def control(c, sp):
    return allocation.warp(c, cadence.load(sp), load(sp).bonus)


def excitation(c, seed, sp, mode="split"):
    src = register.apply(source.prepare(c, seed), calibrate.load(sp))
    return adjust(src, load(sp), mode)


def infer(c, seed, sp, mode="split"):
    return source.render(excitation(control(c, sp), seed, sp, mode)).normalized


if __name__ == "__main__":
    for key in calibrate.SPEAKERS:
        enroll(key)
        b = load(key)
        print(key, b.bonus, np.round(b.low, 2), np.round(b.high, 2))
