"""Independent acoustic readout for consistency across syllables.

These are physical proxies. The natural speaker has changes too, so
distance from the original motion is scored as well as its magnitude.
"""

from __future__ import annotations
import numpy as np
from . import readout, meter, states, cadence, tailmeter, pacing


def descriptors(y, tr):
    p = meter.spectrum(y, tr.t)
    h = meter.harmonics(p, tr.f)[:, :3]
    core = meter.db(meter.power(p, 360.0, 2800.0))
    dark = meter.db(meter.power(p, 55.0, 400.0)) - meter.db(meter.power(p, 1200.0, 3800.0))
    x = np.column_stack([h - core[:, None], dark, 12.0 * np.log2(tr.f / 103.0)])
    x = np.clip(x, [-27.0, -27.0, -27.0, -10.0, -12.0], [21.0, 21.0, 21.0, 38.0, 12.0])
    return x


def movement(t, x):
    # Fixed lag, no syllable boundary estimate. Equal weight by utterance in the end.
    out = {}
    for step in (6, 24, 50):
        i = np.arange(len(t))
        k = np.searchsorted(t, t + step * 240 - 240)
        good = (k < len(t)) & (t[k.clip(max=len(t) - 1)] - t <= 240 * (step + 1))
        if not good.any():
            raise ValueError("Missing lag")
        a = x[k[good]] - x[i[good]]
        for m, v in (("h1", a[:, 0]), ("first3", a[:, :3]), ("dark", a[:, 3]), ("pitch", a[:, 4])):
            out[m + "_" + str(step)] = readout.rms(v)
    return out


def surface(y, hz):
    s = readout.observe(y, hz)
    tr = s[-1]
    x = descriptors(y, tr)
    w = movement(tr.t, x)
    m = states.summarize(y)
    w.update({k: m[k] for k in ("v_hf", "uv_hf", "high_hf", "v_share", "high_time", "uv_energy")})
    w.update(tailmeter.describe(tailmeter.observations(y)))
    q = np.argsort(tr.f)
    pts = []
    for i, ids in enumerate(np.array_split(q, 3)):
        pts.append(np.mean(x[ids], axis=0))
        for j, k in enumerate(("h1", "h2", "h3", "dark", "pitch")):
            w[f"{k}_q{i}"] = float(pts[-1][j])
    return s, w, np.array(pts), cadence.measures(y)


def compare(a, b):
    s, u, p, t = a
    y, w, q, r = b
    out = readout.compare(s, y)
    out.update({"ac_" + k: v for k, v in w.items()})
    out.update({"err_ac_" + k: abs(u[k] - v) for k, v in w.items()})
    out.update({"time_" + k: v for k, v in pacing.compare(t, r).items()})
    offset = q - p
    out["by_register"] = readout.rms(offset[:, :3])
    out["by_color"] = readout.rms(offset[:, 3])
    out["conditional"] = readout.rms(offset[:, :4] - offset[:, :4].mean(0))
    out["motion"] = readout.rms(
        [
            w[k] - u[k]
            for k in ("first3_6", "first3_24", "first3_50", "dark_6", "dark_24", "dark_50")
        ]
    )
    return out
