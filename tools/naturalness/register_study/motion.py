"""Short-lag motion in commands versus freshly observed speech, at fixed elapsed times."""

from __future__ import annotations
import numpy as np
from scipy.signal import sosfiltfilt
from ..c0_dynamics.control import DB, level
from ..c0_dynamics.period_check import estimate
from ..c0_prediction.pitch_readout import alternate
from . import states, readout, meter

LAGS = (1, 4, 10, 20)


def describe(f, lv, v, env):
    # No join across a voiced/unvoiced boundary. Report NaN via None when there is no support.
    flag = np.asarray(v, bool)
    pitch = 12 * np.log2(np.maximum(55, f) / 100)
    out = {
        "voiced": float(v.mean()),
        "spread": float(np.std(pitch[flag])),
        "level": float(np.std(lv[flag])),
    }
    for lag in LAGS:
        stop = np.r_[0, np.cumsum(~flag)]
        pick = np.flatnonzero(stop[lag + 1 :] == stop[: -(lag + 1)])
        key = str(lag * 5)
        out["n" + key] = len(pick)
        u = pick + lag
        df = pitch[u] - pitch[pick]
        dl = lv[u] - lv[pick]
        ds = np.mean((env[u] - env[pick]) ** 2, axis=1) ** 0.5
        for name, x in (("f", df), ("e", dl), ("s", ds)):
            out[name + key] = float(np.median(abs(x))) if len(x) >= 3 else None
        out["link" + key] = float(np.mean(np.sign(df) * np.sign(dl))) if len(pick) >= 3 else None
    return out


def native(c):
    lv = level(c.log_env) / DB
    v = c.voiced & (c.f0_hz >= 62.0) & (c.f0_hz < 180.0) & (lv >= np.percentile(lv, 92) - 24)
    return describe(c.f0_hz, lv, v, c.log_env[:, 10:184] / DB - lv[:, None])


def wave(y):
    x = sosfiltfilt(readout.HP, y)
    p, t = states.spectrum(y)
    lv = meter.db(p.sum(1))
    env = meter.db(p[:, 1:9]) - lv[:, None]
    active = lv >= np.percentile(lv, 92) - 24
    f, _ = estimate(x, t, first_below=0.0, tolerance=0.005)
    u = alternate(x, t)
    ac = active & (u.pitch >= 62.0) & (u.pitch < 180.0)
    ok = ac & (f > 0) & (abs(12 * np.log2(np.maximum(1.0, f) / np.maximum(1.0, u.pitch))) < 1.25)
    if not ok.any():
        raise ValueError("No usable pitch frames")
    z = describe(f, lv, ok, env)
    other = describe(u.pitch, lv, ac, env)
    z.update({"ac_" + k: v for k, v in other.items()})
    for lag in LAGS:
        use = np.flatnonzero(active[:-lag] & active[lag:])
        z["all_e" + str(lag * 5)] = float(np.median(abs(lv[use + lag] - lv[use])))
    return z


def report(r):
    from . import corpus, body, open_controls, source, register, calibrate
    from ..c0_dynamics.render import speech

    if r["part"] == "eval" or r["sp"] not in calibrate.SPEAKERS:
        raise ValueError("Open sample expected")
    c = corpus.load(r)
    t = open_controls.load(r)
    u = body.control(c, r["sp"])
    src = source.prepare(u, r["seed"])
    out = dict(native_c0=native(t), native_base=native(c), native_recent=native(u))
    for k, y in (
        ("ref", corpus.reference(r)),
        ("c0", speech(t, r["seed"])),
        ("base", speech(c, r["seed"])),
        ("faster", source.render(src).normalized),
        (
            "recent",
            source.render(
                body.adjust(register.apply(src, calibrate.load(r["sp"])), body.load(r["sp"]))
            ).normalized,
        ),
    ):
        out[k] = wave(y)
    return dict(uid=r["uid"], part=r["part"], sp=r["sp"], scores=out)


if __name__ == "__main__":
    import argparse
    from ..c0_dynamics.control import stream
    from ..c0_dynamics.corpus import save, read
    from . import corpus

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    rows = [r for r in corpus.rows() if r["part"] != "eval" and r["sp"] == "welt"]
    records = list(stream(report, rows, args.workers))
    path = corpus.DOCS / "motion-open.json"
    if not path.exists():
        save(path, records)
    if read(path) != records:
        raise ValueError("Changed motion measurements")
    print(len(records))
