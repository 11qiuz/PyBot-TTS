"""Five-clip registration. Cells."""

from __future__ import annotations


from common import SR

from common import HOP

from common import np

from scipy import fft

from scipy import ndimage as ndi

from dataclasses import dataclass

DF = 60.0

GRID = np.arange(0, SR // 2 + 1, DF)

LN = np.log(10) / 10

N = 2048

def pitch(x, floor=66, ceiling=595):
    import parselmouth as pm
    t = np.arange(0, len(x), HOP) / SR
    snd = pm.Sound(x, SR)
    a = snd.to_pitch_ac(time_step=HOP / SR, pitch_floor=float(floor), pitch_ceiling=float(ceiling), voicing_threshold=0.38, octave_cost=0.024, octave_jump_cost=0.29, voiced_unvoiced_cost=0.13, silence_threshold=0.025)
    ts = a.xs()
    return a.selected_array['frequency'][np.clip(np.rint((t - ts[0]) / (HOP / SR)).astype(int), 0, len(ts) - 1)] * ((t >= ts[0] - 0.006) & (t <= ts[-1] + 0.006))

def filled(f, default=170.0):
    k = np.flatnonzero(f > 0)
    return np.interp(np.arange(len(f)), k, f[k]) if len(k) else np.full(len(f), default)

def rowinterp(x, index):
    z = np.clip(index, 0, x.shape[1] - 1)
    j = np.minimum(z.astype(int), x.shape[1] - 2)
    i = np.arange(len(x))[:, None]
    return x[i, j] + (z - j) * (x[i, j + 1] - x[i, j])

def take(x, at):
    a = np.clip(at, 0, len(x) - 1)
    b = a.astype(int)
    return x[b] + (x[(b + 1).clip(max=len(x) - 1)] - x[b]) * (a - b).reshape((-1,) + (1,) * (x.ndim - 1))

def logpower(x):
    return np.log(np.maximum(x, 1e-18)) / LN

@dataclass
class Stream:
    f0: np.ndarray
    db: np.ndarray
    noise: np.ndarray

    def __post_init__(self):
        if self.db.shape != self.noise.shape or self.db.shape != (len(self.f0), len(GRID)):
            raise ValueError('control shape')
        if any((not np.isrealobj(v) or not np.all(np.isfinite(v)) for v in (self.f0, self.db, self.noise))):
            raise ValueError('controls must be finite and real')

    def __len__(self):
        return len(self.f0)

    def __getitem__(self, k):
        return Stream(self.f0[k], self.db[k], self.noise[k])

def power_windows(x, centers, w0):
    sigma = np.minimum(SR * 0.78 / w0, N / 7.0)[:, None]
    d = np.arange(-N // 2, N // 2)
    win = np.exp(-0.5 * (d / sigma) ** 2)
    X = np.pad(x, N // 2)[centers[:, None] + (d + N // 2)]
    X = (X - (win * X).sum(1, keepdims=True) / win.sum(1, keepdims=True)) * win
    p = np.abs(fft.rfft(X, axis=1)) ** 2 * (2 / N / np.sum(win * win, axis=1, keepdims=True))
    p[:, [0, -1]] *= 0.5
    return p

def bands(p, step, voicing):
    df = SR / N
    w = step[:, None]
    order = np.arange(1, int(np.ceil(SR / 2 / step.min())) + 2)
    edges = (order - 0.5) * w / df + 0.5
    edges[:, 0] = 0.0

    def pool(x):
        cs = np.pad(x.cumsum(1), ((0, 0), (1, 0)))
        return np.diff(rowinterp(cs, edges), axis=1)
    power = pool(p)
    phase_free = np.cos(2 * np.pi * df * np.arange(p.shape[1]) / w)
    periodic = pool(p * phase_free) / np.exp(-0.25 / 0.78 ** 2)
    avg = lambda a: ndi.gaussian_filter1d(a, 1.25, axis=1, mode='nearest')
    frac = np.clip(1 - avg(periodic) / (avg(power) + 1e-16), 0.0004, 0.9995)
    frac[~voicing] = 1
    where = np.minimum(GRID / w - 1, np.floor(SR / 2 / w - 0.15) - 1)
    dens = logpower(power / w)
    return (rowinterp(dens, where), rowinterp(frac, where))

def analyse(x, f0=None, floor=66, ceiling=595):
    if f0 is None:
        f0 = pitch(x, floor, ceiling)
    f0 = np.asarray(f0, dtype=float)
    voiced = f0 > 0
    width = np.where(voiced, f0, 205.0)
    powers = []
    ratios = []
    for a in range(0, len(f0), 480):
        ix = np.arange(a, min(a + 480, len(f0)))
        p = power_windows(x, np.minimum(ix * HOP, len(x) - 1), width[ix])
        db, noise = bands(p, width[ix], voiced[ix])
        powers.append(db)
        ratios.append(noise)
    ratio = np.concatenate(ratios)
    ratio = ndi.gaussian_filter1d(ratio, 0.7, axis=0, mode='nearest')
    ratio[~voiced] = 1
    return Stream(f0, np.concatenate(powers), ratio)

def min_angle(db):
    c = fft.irfft(0.5 * LN * db, axis=1)
    n = c.shape[1] // 2
    c[:, 1:n] *= 2
    c[:, n + 1:] = 0
    return fft.rfft(c, axis=1).imag

def pulse_clock(f0, seed, scatter=0.0):
    r = np.random.default_rng(seed)
    fs = np.interp(np.arange(len(f0) * HOP) / HOP, np.arange(len(f0)), filled(f0))
    ph = np.cumsum(fs / SR) + r.random()
    t = np.interp(np.arange(1, ph[-1]), ph, np.arange(len(fs)))
    T = SR / fs[t.astype(int)]
    if scatter:
        t += r.standard_normal(len(t)) * scatter * T
    return (t, T)

def overlap(at, x, n):
    z = np.zeros(n + x.shape[1])
    idx = np.arange(x.shape[1])[None, :] + at[:, None]
    np.add.at(z, idx, x)
    return z[x.shape[1] // 2:x.shape[1] // 2 + n]
