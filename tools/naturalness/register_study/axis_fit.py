"""Fit W5 using a reader control and its corresponding enrollment sentence."""

from __future__ import annotations
from functools import lru_cache
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, level, split, pack
from ..c0_dynamics.corpus import read, save, fingerprint
from . import corpus, mass, reader, direct, shadows, open_controls

MODEL = corpus.DOCS / "axis-welt.npz"
META = corpus.DOCS / "axis-welt.json"


def support(c):
    db = level(c.log_env) / DB
    return db - np.percentile(db, 90.0)


def profile(c):
    t = support(c)
    v = (t > -22.0) & c.voiced
    u = (t > -29.0) & (~c.voiced)
    q = np.percentile(t[u], 65.0) if u.any() else -20.0
    return np.r_[direct.pitch_stats(c), np.mean(c.bap[v], axis=0), q]


def moments(x, w):
    w = w / w.sum()
    m = w @ x
    return m, np.sqrt(w @ ((x - m) ** 2))


def learn(rows):
    if len(rows) != 12 or any(r["part"] != "enroll" or r["sp"] != "welt" for r in rows):
        raise ValueError("Enrollment-only calibrator")
    pairs = [(direct.baseline(reader.load(r, True)), open_controls.load(r)) for r in rows]
    measurements = np.asarray([[profile(c), profile(t)] for c, t in pairs])
    a, b = np.median(measurements, axis=0)
    p = dict(
        hz=b[0],
        scale=np.clip(b[1] / a[1], 0.55, 1.10),
        noise=0.75 * (b[2:8] - a[2:8]),
        air_gain=np.clip(0.65 * (b[8] - a[8]), -2.0, 2.5),
    )
    aligned = []
    diag = []
    for r, (c, t) in zip(rows, pairs, strict=True):
        probe = direct.transform(c, p, "axis", color=False)
        u = shadows.align(t, probe)
        mask = u.valid & (support(t) > -31) & (support(c)[u.index] > -31)
        pos = u.index[mask]
        repeats = np.bincount(pos, minlength=len(c.voiced))
        w = 1.0 / repeats[pos]
        aligned.append((c, pos, t.log_env[mask], w))
        diag.append(dict(uid=r["uid"], used=int(mask.sum()), **u.info))

    def pool(fn):
        return np.concatenate([fn(c, pos) for c, pos, t, w in aligned])

    src = pool(lambda c, i: split(c.log_env)[1][i])
    v = pool(lambda c, i: c.voiced[i])
    f = pool(lambda c, i: mass.predictors(c)[i])
    w = np.concatenate([g[3] for g in aligned])
    target = split(np.concatenate([g[2] for g in aligned]))[1]
    if min(v.sum(), (~v).sum()) < 80:
        raise ValueError("Insufficient matched data")
    for flag in (True, False):
        z = v == flag
        field = mass.fit(src[z], target[z], f[z], w[z])
        for k, x in field.items():
            p[f"{k}{int(flag)}"] = x
    for mode in direct.MODES[:-1]:
        back = pool(lambda c, i: direct.field(c, p, mode)[i])
        x = mass.sample(src, back)
        for flag in (True, False):
            z = v == flag
            m, d = moments(x[z], w[z])
            t, s = moments(target[z], w[z])
            bias = gaussian_filter1d(t - m, 2.9)
            bound = (15.0 if flag else 9.0) * DB
            diff = np.clip(bias, -bound, bound)
            r = gaussian_filter1d((s + 0.19) / (d + 0.19), 4.0)
            r = 1.0 + 0.8 * (np.clip(r, 0.62, 1.32) - 1.0)
            for k, value in (("center", m), ("bias", diff), ("ratio", r)):
                p[f"{mode}_{k}{int(flag)}"] = value
    out = {k: np.asarray(a, dtype="<f8") for k, a in p.items()}
    return out, dict(
        records=diag,
        enrollment=[r["source"] for r in rows],
        parameters={
            k: out[k].tolist() for k in ("hz", "scale", "air_gain", "noise", "mean0", "mean1")
        },
    )


@lru_cache(maxsize=1)
def load():
    data = read(META)
    if data["sha256"] != fingerprint(MODEL) or data["enrollment"] != [
        r["source"] for r in corpus.rows("enroll", "welt")
    ]:
        raise ValueError("Changed axis calibration")
    with np.load(MODEL, allow_pickle=False) as f:
        model = {k: f[k] for k in f.files}
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in model.values()):
        raise ValueError("Nonnumeric calibration")
    return model


def run():
    fields, meta = learn(corpus.rows("enroll", "welt"))
    if not MODEL.exists():
        pack(MODEL, **fields)
    meta.update(sha256=fingerprint(MODEL))
    if not META.exists():
        save(META, meta)
    if json.dumps(read(META), sort_keys=True) != json.dumps(meta, sort_keys=True):
        raise ValueError("Training changed")
    ref = load()
    if set(ref) != set(fields) or any(not np.array_equal(a, ref[k]) for k, a in fields.items()):
        raise ValueError("Changed field")
    print(meta["sha256"], sum(r["used"] for r in meta["records"]))
    print(fields["hz"], fields["scale"], fields["air_gain"], np.round(fields["mean1"], 1))


if __name__ == "__main__":
    run()
