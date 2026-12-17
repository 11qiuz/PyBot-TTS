"""W54. Exchange support, carrier, spectral radius and power on a fixed clock.

Only accepts generated source parameters. Does not sample speech or phase.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from itertools import product
from math import comb
import numpy as np
from ..harmonic_study import mixture as m, paired, carve
from ..register_study import pulse_form

FIELDS = ("f0_hz", "rd", "jitter_frac", "shimmer_frac")
FACTORS = ("switch", "carrier", "radius", "power")
ARMS = tuple("".join(z) for z in product("01", repeat=len(FACTORS)))
AUX = ("lose", "gain", "shared", "quiet", "other", "disagree", "agree")


def split(x):
    if set(x) != set(ARMS):
        raise ValueError("Incomplete exchange")
    out = {}
    for i, label in enumerate(FACTORS):
        terms = {k: x[k[:i] + "1" + k[i + 1 :]] - v for k, v in x.items() if k[i] == "0"}
        out[label] = sum(v / (4 * comb(3, k.count("1"))) for k, v in terms.items())
        out["alone_" + label] = terms["0000"]
        out["last_" + label] = terms["1111"[:i] + "0" + "1111"[i + 1 :]]
    out["total"] = x["1111"] - x["0000"]
    if not np.allclose(out["total"], sum(out[k] for k in FACTORS), atol=1e-10):
        raise ValueError("Exchange effects do not add up")
    return out


def radius(src):
    a = np.hypot(src.magnitude_h, src.magnitude_n)
    mag = np.linalg.norm(a, axis=1)
    # A silent row has no defined shape. Assign an uninformative flat shape
    # if a separate positive power is requested for that row.
    r = np.divide(
        a, mag[:, None], out=np.ones_like(a) / np.sqrt(a.shape[1]), where=mag[:, None] > 0
    )
    return r, mag == 0


def pick(pos, v):
    p = np.clip(pos, 0, len(v) - 1)
    idx = p.astype(int)
    q = np.minimum(idx + 1, len(v) - 1)
    # One donor sample interval only. Never search for matching recipient voicing.
    t = np.where(v[idx] == v[q], p, np.rint(p))
    return t, v[np.rint(t).astype(int)]


def rescale(src, want):
    denom = m.power(src)
    if not np.isfinite(denom).all() or np.any((denom <= 0) & (want > 0)) or np.any(want < 0):
        raise ValueError("Insufficient power for requested source")
    g = np.sqrt(np.divide(want, denom, out=np.zeros_like(want), where=denom > 0))
    ans = replace(
        src, magnitude_h=src.magnitude_h * g[:, None], magnitude_n=src.magnitude_n * g[:, None]
    )
    if not np.allclose(m.power(ans), want, rtol=1e-8, atol=1e-16):
        raise ValueError("Power mismatch")
    return ans


@dataclass(frozen=True)
class Exchange:
    base: object
    v: np.ndarray
    radius: np.ndarray
    base_radius: np.ndarray
    theta: np.ndarray
    source: dict
    env: np.ndarray
    energy: np.ndarray
    reference: np.ndarray
    origin: str
    empty: int

    @property
    def diff(self):
        return self.v != self.base.control.voiced

    def masks(self, key):
        v = self.base.control.voiced
        d = self.diff
        z = np.zeros_like(v)
        if key in ARMS:
            a, b, c, e = map(int, key)
            return (
                (d & bool(a)) | ((self.v & v) & bool(b)),
                np.full_like(v, c),
                np.full_like(v, e),
            )
        if key in ("lose", "gain"):
            return d & (v if key == "lose" else self.v), z, z
        if key in ("shared", "quiet", "other"):
            sel = dict(shared=v & self.v, quiet=~v & ~self.v, other=d)[key]
            return z, sel, z
        if key in ("disagree", "agree"):
            sel = d if key == "disagree" else ~d
            return sel & (self.v | v), sel, sel
        raise ValueError("Unknown exchange")

    def version(self, key):
        car, colour, energy = self.masks(key)
        if not np.any(car | colour | energy):
            return self.base
        c = self.base.control.copy()
        c.voiced = np.where(car, self.v, c.voiced)
        for k in FIELDS:
            a = np.where(car, self.source[k], getattr(c, k))
            setattr(c, k, a)
        c.log_env = np.where(colour[:, None], self.env, c.log_env)
        if np.any(c.f0_hz[c.voiced] <= 55):
            raise ValueError("Voicing above threshold required")
        r = np.where(colour[:, None], self.radius, self.base_radius)
        a = np.where(car[:, None], self.theta, m.ratio(self.base))
        h, n = r * np.cos(a), r * np.sin(a)
        h[~c.voiced] = 0.0
        n[~c.voiced] = r[~c.voiced]
        base = replace(self.base, control=c, magnitude_h=h, magnitude_n=n)
        ans = rescale(base, np.where(energy, self.energy, self.reference))
        if not np.array_equal(
            ans.control.voiced, np.where(car, self.v, self.base.control.voiced)
        ):
            raise ValueError("Voicing contamination")
        return ans

    def render(self, key):
        return pulse_form.render(
            pulse_form.build(self.version(key), "bands" if self.origin == "plan" else "base")
        )


def project(base, donor, position, origin):
    p = np.asarray(position, dtype=float)
    v = donor.control.voiced
    if (
        origin not in ("c0", "plan")
        or p.shape != base.control.voiced.shape
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > len(v) - 1
        or np.any(np.diff(p) < 0)
    ):
        raise ValueError("Invalid projection")
    where, gate = pick(p, v)
    fields = {}
    for key in FIELDS:
        a = np.asarray(getattr(donor.control, key), float)
        if key == "f0_hz":
            b = np.exp(paired.sample(np.log(a.clip(55)), where))
            b[~gate] = 0.0
        else:
            b = paired.sample(a, where)
        fields[key] = b
    theta = paired.sample(m.ratio(donor), where)
    native, empty = radius(base)
    target, none = radius(donor)
    # Relative power (not amplitude) is linearly interpolated, including at silence.
    x = m.power(base)
    y = m.power(donor)
    out = paired.sample(y, p) * np.percentile(x, 90) / np.percentile(y, 90)
    env = paired.sample(donor.control.log_env, p)
    return Exchange(
        base,
        gate,
        paired.sample(target, p),
        native,
        theta,
        fields,
        env,
        out,
        x,
        origin,
        int(empty.sum() + none.sum()),
    )


def paired_clock(pair, origin, alt=False):
    a = pair.reference
    b = pair.transfer["plan"].base
    p = pair.path.alt if alt else pair.path.primary
    if origin == "plan":
        return project(b, a, p, origin)
    return project(a, b, carve.inverse(p, len(a.control.voiced)), origin)
