"""Audible periodicity alongside independent band-energy measurements."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import maximum_filter1d
from ..c0_dynamics.control import HOP
from ..c0_prediction.pitch_readout import alternate
from ..register_study import oracle
from ..harmonic_study import paired, readings as rr, checks


def curve(y, n, real=False):
    t = np.arange(0, n, 2) * HOP + (0 if real else HOP // 2)
    a = alternate(y, t.clip(0, len(y) - 1))
    lev, shape = oracle.analysis(y, n, real)
    return np.column_stack((a.strength.clip(0.0, 1.0), lev, shape))


def read(ref, actual):
    out = paired.spectrum(ref[:, 1:], actual[:, 1:])
    use = ref[:, 1] > -32.0
    pv = ref[:, 0]
    av = actual[:, 0]
    d = av - pv
    mask = use[:-2] & use[2:]
    # Measured strength threshold does not use any voiced flags.
    crossing = (pv >= 0.55) != (av >= 0.55)
    out.update(
        strength=checks.rmse(d[use]),
        strength_step=checks.rmse((d[2:] - d[:-2])[mask]),
        strength_bias=float(np.mean(d[use])),
        disagreement=float(np.mean(crossing[use])),
        added=float(np.mean(((av >= 0.55) & (pv < 0.55))[use])),
        missing=float(np.mean(((av < 0.55) & (pv >= 0.55))[use])),
    )
    return out


@dataclass(frozen=True)
class Target:
    observed: object
    primary: np.ndarray
    alt: np.ndarray


def target(mic, pair, origin):
    ref = pair.path.count
    v = curve(mic, ref, True)
    windows = rr.observe(mic, pair.words, pair.ref_span, ref, True)
    if origin == "c0":
        return Target(windows, v, v)
    return Target(
        windows,
        paired.sample(v, pair.path.primary[::2] * 0.5),
        paired.sample(v, pair.path.alt[::2] * 0.5),
    )


def score(ref, y, w, t, n, diff=None):
    actual = curve(y, n)
    main = read(ref.primary, actual)
    alt = read(ref.alt, actual)
    out = {
        **main,
        **rr.compare(ref.observed, rr.observe(y, w, t, n)),
        **{"alt_" + q: alt[q] for q in ("strength", "strength_step", "joint", "color", "speed")},
    }
    if diff is not None:
        # Use a fixed 20 ms neighbourhood of disagreement between the unmodified inputs.
        zone = maximum_filter1d(diff.astype(np.int8), size=9)[::2].astype(bool)
        use = ref.primary[:, 1] > -32
        err = actual - ref.primary
        for key, z in (("near", zone), ("far", ~zone)):
            p = z & use
            out[key + "_mass"] = float(p.sum() / use.sum())
            out[key + "_strength"] = float((err[p, 0] ** 2).sum() / use.sum())
            out[key + "_joint"] = float(
                ((err[p, 2:] + err[p, 1:2]) ** 2).mean(1).sum() / use.sum()
            )
        if not np.isclose(out["joint"] ** 2, out["near_joint"] + out["far_joint"]):
            raise ValueError("Nonadditive zones")
    return out
