"""W8b. Text-conditioned phrase endings, calibrated on the twelve enrollment recordings.

The actuator consists of a scalar effort, spectral shading, and a rotation
between the two generated sources. A separate pitch law follows the same
clock. There is no recording lookup at speaking time.
"""

from __future__ import annotations
from dataclasses import dataclass, replace, asdict
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import validate, DB
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.excitation import HZ
from . import body, corpus, channels, source, lingual, pressure

MODES = ("w3", "fade", "tilt", "pitch", "soft", "joint", "twin", "early", "stiff")
PROFILE = corpus.DOCS / "release-welt.json"


@dataclass(frozen=True)
class Response:
    level: float
    leading: float
    low: float
    upper: float
    speed: float
    air: float

    def __post_init__(self):
        for x, y, z in zip(
            asdict(self).values(), [0, 0, 0, 0, 0, 0], [12, 6, 10, 6, 4, 0.95], strict=True
        ):
            if not y <= x <= z:
                raise ValueError("Unsupported pressure profile")


def calibration():
    # Open exploratory data were inspected, but only enrollment statistics are used.
    items = corpus.rows("enroll", "welt")
    ids = [r["uid"] for r in items]
    measured = [read(corpus.CACHE / "terminal" / (uid + ".json")) for uid in ids]
    if any(
        z["part"] != "enroll" or z["source"] != r["source"]
        for z, r in zip(measured, items, strict=True)
    ):
        raise ValueError("Not enrollment")
    obs = [z for z in read(corpus.DOCS / "accents-open.json") if z["uid"] in ids and z["end"]]
    last = {uid: max(z["index"] for z in obs if z["uid"] == uid) for uid in ids}
    tails = [z for z in obs if z["punctuation"] or z["index"] == last[z["uid"]]]

    def gap(k):
        v = [d["scores"]["recent"][k] - d["scores"]["ref"][k] for d in measured]
        return float(np.median(v))

    def shape(k):
        return float(
            np.mean(
                [
                    np.median(
                        [
                            z["w3"][k] - z[p][k]
                            for z in tails
                            if z[p][k] is not None and z["w3"][k] is not None
                        ]
                    )
                    for p in ("bands", "events")
                ]
            )
        )

    hints = dict(
        endpoint=gap("end_level"),
        last_rime=shape("level"),
        before=gap("before_level"),
        bass=gap("delta_bass"),
        tilt=gap("end_air"),
        pitch=shape("hz"),
        period=gap("end_repeat"),
    )
    # Use only low-order median differences. 0.82 is the design exposure near
    # the center of the last rime, not an estimate of absolute lung pressure.
    gains = Response(
        float(np.clip((hints["endpoint"] + hints["last_rime"]) * 0.5 / 0.82, 0, 12)),
        float(np.clip(hints["before"], 0, 6)),
        float(np.clip(0.93 * hints["bass"], 0, 10)),
        float(np.clip(-hints["tilt"], 0, 6)),
        float(np.clip(hints["pitch"] / 0.82, 0, 4)),
        float(np.clip(5.4 * hints["period"], 0, 0.95)),
    )
    return dict(
        uid=ids, enrollment=[r["source"] for r in items], estimates=hints, response=asdict(gains)
    )


def load():
    z = read(PROFILE)
    if z["enrollment"] != [r["source"] for r in corpus.rows("enroll", "welt")]:
        raise ValueError("Changed enrollment")
    return Response(**z["response"])


def envelope(words, spans, n, p, early=False):
    if (
        len(words) != len(spans)
        or not len(words)
        or not np.all(np.diff(np.asarray(spans).ravel()) >= 0)
    ):
        raise ValueError("Invalid phrase positions")
    gate = np.zeros(n)
    begin = 0
    for i, (w, (a, m, b)) in enumerate(zip(words, spans, strict=True)):
        last = i == len(words) - 1
        if not last and w["pause"] < 35:
            continue
        factor = 1.0 if last else 0.87 if w["punctuation"] else 0.32
        if w["punctuation"] in ("、", ","):
            factor *= 0.80
        if i == begin:
            factor *= 0.57
        lft = spans[begin, 0]
        x = np.arange(lft, b) + 0.5
        lead = min(0.4, p.leading / max(0.01, p.level))
        z = np.interp(x, [a - 60, a - 26, a - 0.01, m, b + 0.01], [0, lead, 0.50, 0.68, 1.29])
        if early:
            z = z[::-1].copy()
        gate[lft:b] = z * factor
        begin = i + 1
    return gaussian_filter1d(gate, 2.0, mode="nearest")


def movement(c, g, p):
    # Shift towards a slightly lower exit register, retaining lexical inflections.
    z = c.copy()
    v = z.voiced
    z.f0_hz[v] = np.maximum(62.0, c.f0_hz[v] * np.exp2(-g[v] * p.speed / 12.0))
    return validate(z)


def adjust(src, g, p, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "w3":
        return src
    if mode == "twin":
        target = adjust(src, g, p, "joint")
        want = pressure.predict(target)["comb"]
        have = pressure.predict(src)["comb"]
        gain = np.sqrt(np.divide(want, have, out=np.ones_like(have), where=have > 0))[:, None]
        if np.max(gain) > 6:
            raise ValueError("Unstable matched fade")
        alt = replace(src, magnitude_h=src.magnitude_h * gain, magnitude_n=src.magnitude_n * gain)
        if not np.allclose(pressure.predict(alt)["comb"], want, rtol=1e-7, atol=1e-15):
            raise ValueError("Power constraint")
        return alt
    c = src.control
    v = c.voiced
    h = src.magnitude_h.copy()
    n = src.magnitude_n.copy()
    if mode in ("soft", "joint", "early"):
        # Dissipate periodic energy into shaped turbulence as phonation ceases.
        # Pointwise energy is exactly preserved before the common gain.
        a = np.arctan2(n[v], h[v])
        mix = (p.air * channels.fade(g[v] / 1.09))[:, None]
        q = a + mix * (0.5 * np.pi - a)
        mag = np.hypot(h[v], n[v])
        h[v] = mag * np.cos(q)
        n[v] = mag * np.sin(q)
    if mode in ("pitch", "joint", "early", "stiff"):
        c = movement(c, g, p)
    onset = 0.51 + 0.49 * gaussian_filter1d(v.astype(float), 1.7)
    gain = -p.level * onset[:, None] * g[:, None]
    if mode in ("tilt", "joint", "early", "stiff"):
        color = -p.low * (1.0 - channels.fade((HZ - 165) / 200.0)) + p.upper * channels.fade(
            (HZ - 1750) / 1800.0
        ) * (1.0 - channels.fade((HZ - 6100) / 2300.0))
        gain = gain + g[:, None] * color[None, :] * onset[:, None]
    scale = np.exp(DB * gain)
    return replace(src, control=c, magnitude_h=h * scale, magnitude_n=n * scale)


def parts(c, words, spans, seed):
    p = load()
    u = body.control(c, "welt")
    s = body.excitation(u, seed, "welt")
    z = lingual.project(spans, c)
    return u, s, z, p


def infer(c, seed, words, spans, mode="joint"):
    u, s, z, p = parts(c, words, spans, seed)
    g = envelope(words, z, len(u.voiced), p, mode == "early")
    return source.render(adjust(s, g, p, mode)).normalized


if __name__ == "__main__":
    data = calibration()
    if not PROFILE.exists():
        save(PROFILE, data)
    if read(PROFILE) != data:
        raise ValueError("Changed pressure profile")
    print(load())
