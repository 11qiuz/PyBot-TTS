"""Three complementary controls for the end of a spoken clause.

The probability of losing periodic excitation is fitted on the text clock,
including cases where no target pitch was detected. Pitch regression uses
only pairs with reliable support. Level regression also covers consonants.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, ndtr, ndtri
from scipy.linalg import solve
from ..c0_dynamics.control import pack, clean, validate
from ..c0_dynamics.corpus import read, save, fingerprint
from . import (
    coherent,
    channels,
    pronunciation,
    realign,
    corpus,
    path_fit,
    extended,
    coupling_fit,
    matching,
)

METADATA = corpus.DOCS / "expression-welt.json"
FILE = corpus.DOCS / "expression-welt.npz"
NAMES = ("acoustic", "context", "full")


def clock(w, b, n):
    p = np.arange(n) + 0.5
    ptr = np.searchsorted(0.5 * (b[:-1, 2] + b[1:, 0]), p, side="right")
    prev, nxt = coherent.numbering(w)
    head = b[np.arange(len(w)) - prev, 0]
    tail = b[np.arange(len(w)) + nxt, 2]
    left = np.maximum(p - head[ptr], 0.0)
    right = np.maximum(tail[ptr] - p, 0.0)
    t = np.arange(len(w))
    before = prev[ptr]
    after = nxt[ptr]
    status = np.column_stack(
        (
            np.exp(-after / 1.2),
            np.exp(-before / 1.2),
            (after == 0) * 1.0,
            (after == 1) * 1.0,
            (before == 0) * 1.0,
            (t[ptr] + after == len(w) - 1) * 1.0,
        )
    )
    q = np.column_stack([np.exp(-u / d) for u in (left, right) for d in (6.0, 16.0, 40.0, 108.0)])
    return ptr, np.column_stack((q, status))


def design(c, w, b, mode="full"):
    if mode not in NAMES:
        raise ValueError("Bad expression model")
    n = len(c.voiced)
    t = np.arange(n) + 0.5
    ix, timing = clock(w, b, n)
    a, m, e = b[ix].T
    on = t < m
    phase = ((t - m) / np.maximum(1, e - m)).clip(0.0, 1.0)
    place = ((t - a) / np.maximum(1, e - a)).clip(0.0, 1.0)
    manner = np.array(
        [pronunciation.INITIAL_LOOKUP.get(u["onset"] or "_", len(pronunciation.MANNERS)) for u in w]
    )
    tone = np.eye(5)[np.array([min(5, max(1, u["tone"])) - 1 for u in w])[ix]]
    light = np.array(
        [
            [
                float(q["light"]),
                float(q["word_end"]),
                q["strength"],
                min(q["pause"] / 220.0, 1.0),
                float(q["boundary"] >= 2),
                float(q["punctuation"] in ("？", "?", "！", "!")),
            ]
            for q in w
        ]
    )[ix]
    form = np.column_stack(
        (
            on,
            phase,
            phase**2,
            place,
            0.6 * np.log(np.maximum(e - a, 2.0) / 32.0).clip(-2.0, 1.5),
            0.5 * np.log(np.maximum(e - m, 2.0) / 18.0).clip(-2.0, 1.5),
            light,
            tone,
            tone * (2 * phase[:, None] - 1.0),
            0.50 * pronunciation.onehot(len(pronunciation.MANNERS), manner[ix]),
        )
    )
    flag = c.voiced.astype(float)
    db = coherent.pressure_at(c)
    st = np.where(c.voiced, 12.0 * np.log2(c.f0_hz.clip(55.0) / 105.0), 0.0).clip(-8.0, 9.0)
    strength = (db.clip(-28.0, 4.0) + 6.0) / 8.0

    def sm(z, size):
        return gaussian_filter1d(z, size, axis=0, mode="nearest")

    pitch = sm(st, 9.0) / sm(flag, 9.0).clip(0.05)
    audio = np.column_stack(
        (
            flag,
            sm(flag, 3.0),
            sm(flag, 13.0),
            strength,
            sm(strength, 6.0),
            sm(strength, 23.0),
            st / 3.0,
            pitch / 3.0,
            np.gradient(sm(strength, 3.0)) * 5.0,
            np.gradient(sm(st, 2.0)),
            c.bap[:, 0],
            c.bap[:, 2],
        )
    )
    features = [np.ones((n, 1)), audio]
    if mode != "acoustic":
        features.extend((sm(form, 1.6), sm(timing, 1.6)))
    if mode == "full":
        end = timing[:, 5]
        pos = timing[:, 10]
        start = timing[:, 1]
        involv = np.column_stack([0.8 * audio * weight[:, None] for weight in (end, start, pos)])
        interaction = np.column_stack(
            [0.65 * form[:, :22] * weight[:, None] for weight in (end, start, pos)]
        )
        features.extend((sm(involv, 1.65), sm(interaction, 1.6)))
    z = np.column_stack(features)
    if not np.isfinite(z).all():
        raise ValueError("Invalid predictor")
    return z


@dataclass(frozen=True)
class Record:
    z: dict
    outcome: np.ndarray
    weight: np.ndarray


def example(r):
    if r not in matching.train_rows():
        raise ValueError("Enrollment only")
    c, w, b = coupling_fit.inputs(r)
    ref = extended.labels(r)
    path = path_fit.load(r)
    t = path.ref_at
    now = coherent.pressure_at(c)
    after = realign.sample(coherent.pressure_at(ref), t)
    gate = realign.sample(ref.voiced.astype(float), t)
    valid = (ref.f0_hz >= 59.0) & (ref.f0_hz < 182.0) & ref.voiced
    support = realign.sample(valid.astype(float), t)
    st = 12.0 * np.log2(ref.f0_hz.clip(55.0) / 105.0)
    f = realign.sample(valid * st, t) / support.clip(1.0e-8)
    current = 12.0 * np.log2(c.f0_hz.clip(55.0) / 105.0)
    outcomes = np.column_stack(
        ((after - now).clip(-21.0, 12.0), (f - current).clip(-9.0, 9.0), 1.0 - gate)
    )
    # Alignments with a voicing discrepancy are observations for the dropout model.
    # They must not be conditioned away by the coarse voicing match.
    available = channels.fade((now + 36.0) / 12.0) / (1.0 + (path.ref_sd / 10.0) ** 2) ** 0.25
    reliability = channels.fade((after + 32.0) / 13.0)
    weights = np.column_stack(
        (
            available * (0.45 + 0.55 * path.confidence),
            available * reliability * support * c.voiced * path.confidence,
            available * c.voiced,
        )
    )
    return Record({k: design(c, w, b, k) for k in NAMES}, outcomes, weights)


def fit(x, y, w, kind):
    """IRLS for two robust location predictors and one binomial GLM."""
    keep = w > 1.0e-7
    x, y, w = x[keep], y[keep], w[keep]
    penalty = 12.0 if kind < 2 else 5.0
    reg = penalty * np.eye(x.shape[1])
    reg[0, 0] = 1.0e-7
    beta = np.zeros(x.shape[1])
    for i in range(32):
        pred = x @ beta
        if kind == 2:
            prob = expit(pred)
            h = w * prob * (1.0 - prob)
            grad = w * (y - prob)
        else:
            s = 4.0 if kind == 0 else 2.6
            h = w / np.sqrt(1.0 + ((y - pred) / s) ** 2)
            grad = h * (y - pred)
        update = solve((x.T * h) @ x + reg, x.T @ grad - reg @ beta, assume_a="pos")
        beta += update
        if max(abs(update)) < 2.0e-6:
            break
    if not np.isfinite(beta).all() or max(abs(update)) > 3.0e-4:
        raise ValueError("Unstable fit")
    return beta


def train(items):
    y = np.concatenate([q.outcome for q in items])
    w = np.concatenate([q.weight for q in items])
    out = {}
    for name in NAMES:
        x = np.concatenate([q.z[name] for q in items])
        out[name] = np.column_stack([fit(x, y[:, i], w[:, i], i) for i in range(3)])
    return out


def prepare():
    lines = matching.train_rows()
    items = [example(r) for r in lines]
    short = len(matching.train_rows("short"))
    models = train(items)
    models["short"] = train(items[:short])["full"]
    if not FILE.exists():
        pack(FILE, **models)
    with np.load(FILE, allow_pickle=False) as f:
        if set(f.files) != set(models) or any(
            not np.allclose(f[k], v, rtol=1.0e-10, atol=1.0e-10) for k, v in models.items()
        ):
            raise ValueError("Model mismatch")
    info = dict(
        utts=[r["uid"] for r in lines],
        sha256=fingerprint(FILE),
        shape={k: list(v.shape) for k, v in models.items()},
    )
    if not METADATA.exists():
        save(METADATA, info)
    if read(METADATA) != info:
        raise ValueError("Metadata mismatch")
    clean()
    return info


@lru_cache(maxsize=1)
def load():
    note = read(METADATA)
    if note["sha256"] != fingerprint(FILE) or note["utts"] != [
        r["uid"] for r in matching.train_rows()
    ]:
        raise ValueError("Enrollment changed")
    with np.load(FILE, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


@dataclass(frozen=True)
class Command:
    db: np.ndarray
    pitch: np.ndarray
    absence: np.ndarray


def predict(c, w, b, which="full"):
    raw = design(c, w, b, "full" if which == "short" else which) @ load()[which]
    v = c.voiced
    live = channels.fade((coherent.pressure_at(c) + 36.0) / 13.0)
    db = gaussian_filter1d(live * raw[:, 0].clip(-16.0, 6.0), 1.9, mode="nearest")
    st = channels.within(raw[:, 1], v, 2.25)
    pitch = 4.0 * np.tanh(st / 4.0) * v
    missing = channels.within(expit(raw[:, 2]), v, 1.6)
    return Command(db, pitch, missing.clip(0.002, 0.998))


def gate(p, rho, seed):
    """A Gaussian copula increases temporal clustering at fixed marginal mean."""
    if not 0 <= rho < 1.0 or min(p) < 0.0 or max(p) > 1.0:
        raise ValueError("Bad probability")
    if rho == 0:
        return p
    sigma = 6.5
    rad = 28
    h = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    z = np.random.default_rng(seed + 332791).standard_normal(len(p) + 2 * rad)
    field = np.convolve(z, h / np.linalg.norm(h), mode="valid")
    return ndtr((ndtri(p) - rho * field) / np.sqrt(1.0 - rho**2))


def pitch(c, d, strength):
    u = c.copy()
    v = c.voiced
    u.f0_hz[v] = np.clip(c.f0_hz[v] * np.exp2(strength * d.pitch[v] / 12.0), 60.0, 215.0)
    return validate(u)


def apply(src, d, power=1.0, air=1.0, rho=0.0):
    out = coherent.change(src, power * d.db) if power else src
    if air:
        p = gate(d.absence, rho, src.seed)
        out = coherent.diffuse(out, np.minimum(1.0, air * p))
    return out


if __name__ == "__main__":
    print(prepare()["shape"])
