"""W53b. Separate countermeasures for sampling, low-frequency polishing and high-pass loss."""

from __future__ import annotations
from dataclasses import dataclass, replace
from types import SimpleNamespace
from itertools import product
import numpy as np
from ..c0_dynamics.control import DB
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, legato, pressure
from ..harmonic_study import mixture as m
from . import peaks

N = 10
FACTORS = ("read", "polish", "highpass")
ARMS = tuple("".join(s) for s in product("01", repeat=3))
AUX = ("mean", "backward", "inverted", "pair", "bass")


def plateaus(f, db):
    """Same log gain at both bins straddling a line. Consecutive lines may differ."""
    if (
        db.ndim != 2
        or len(f) != len(db)
        or f.ndim != 1
        or not len(f)
        or np.min(f) <= 2.0 * peaks.STEP
        or db.shape[1] < 1
        or not np.isfinite(db).all()
    ):
        raise ValueError("Missing support at a line")
    count = db.shape[1]
    if np.max(f) * (count + 1) >= HZ[-1]:
        raise ValueError("Crowded grid")
    step = f[:, None] / peaks.STEP
    k = np.arange(len(HZ))[None, :]
    order = np.minimum((k / step).astype(int), count + 1)
    data = np.pad(db, ((0, 0), (1, 2)))
    row = np.arange(len(f))[:, None]
    left = np.floor(order * step) + 1
    right = np.floor((order + 1) * step)
    alpha = channels.fade((k - left) / (right - left))
    return data[row, order] + alpha * (data[row, order + 1] - data[row, order])


def apply(src, index, db, want=None):
    if (
        np.max(abs(db)) > 10.00001
        or not np.all(src.control.voiced[index])
        or np.any(np.diff(index) <= 0)
    ):
        raise ValueError("Invalid line correction")
    if not np.any(db):
        return src
    f = src.control.f0_hz[index]
    field = plateaus(f, db)
    h = src.magnitude_h.copy()
    h[index] *= np.exp(DB * field)
    q = f[:, None] / peaks.STEP * np.arange(1, db.shape[1] + 1)
    a = peaks.linear_sample(h[index], q)
    b = peaks.linear_sample(src.magnitude_h[index], q)
    if not np.allclose(a, b * np.exp(DB * db), rtol=1e-10, atol=1e-18):
        raise ValueError("Line gain lost")
    if want is None:
        want = m.power(src)
    z = legato.power(replace(src, magnitude_h=h), want)
    if not np.allclose(m.power(z), want, rtol=1e-8, atol=1e-15) or not np.array_equal(
        src.magnitude_n[~src.control.voiced], z.magnitude_n[~src.control.voiced]
    ):
        raise ValueError("Changed radiation budget")
    return z


@dataclass(frozen=True)
class Corrections:
    index: np.ndarray
    voiced: np.ndarray
    hz: np.ndarray
    blocks: np.ndarray
    want: np.ndarray

    def request(self, mode):
        raw = self.blocks.sum(0)
        if mode in ARMS:
            r = self.blocks[np.asarray(list(mode)) == "1"].sum(0)
        elif mode == "inverted":
            r = -raw
        elif mode == "mean":
            r = np.broadcast_to(raw.mean(0), raw.shape)
        elif mode == "pair":
            r = raw.copy()
            r[:, 2:] = 0.0
        elif mode == "backward":
            from ..harmonic_study.structure import wrong_time

            c = SimpleNamespace(voiced=self.voiced)
            v = np.zeros((len(self.voiced), N))
            v[self.index] = raw
            r = wrong_time(c, v)[self.index]
        elif mode == "bass":
            r = self.blocks[2]
            r = r.copy()
            r[:, 1:] = 0.0
        else:
            raise ValueError("Unknown compensation")
        return np.clip(r, -9.0, 9.0)


def plan(base, src):
    c = src.control
    f = base.f0_hz
    v = base.voiced & c.voiced & (f > 55) & (c.f0_hz > 55) & (f < 800) & (c.f0_hz < 800)
    idx = np.flatnonzero(v)
    p = peaks.recover(base.log_env[idx], f[idx], N)
    hz = c.f0_hz[idx, None] * np.arange(1, N + 1)
    pos = hz / peaks.STEP

    def line(ctrl):
        return np.log(peaks.linear_sample(np.exp(ctrl.log_env[idx]), pos)) / DB

    reading = (p.exact - p.linear_read).clip(-4.5, 4.5)
    polished = (line(base) - line(c)).clip(-4.5, 4.5)
    loss = channels.loss(src, hz).clip(0.0, 6.5)
    return Corrections(
        idx, v, hz, np.stack((reading, polished, loss)), pressure.predict(src)["comb"]
    )
