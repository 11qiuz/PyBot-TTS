"""Five-clip registration. Behavior."""

from __future__ import annotations


from lab import *

from canonical import PAIR

from atlas import Atlas

from atlas import attack

from cells import take

from cells import filled

from scipy.special import expit

from dataclasses import dataclass

def store(mode):
    return CACHE / ('cadence1-' + mode)

SLOTS = (np.arange(9) + 0.5) / 9.0

@dataclass
class Articulation:
    mean: np.ndarray
    coef: np.ndarray
    bias: np.ndarray
    gain: np.ndarray
    width: float
    hz: float

    def evaluate(self, x, neutral):
        base = neutral.copy()
        base[:, 2:11] *= self.width
        want = base + ((x - self.mean) @ self.coef + self.bias)
        for a, b, k in [(2, 11, 0), (11, 20, 1)]:
            pivot = self.gain[k, 0]
            want[:, a:b] = self.gain[k, 1] + self.gain[k, 2] * (want[:, a:b] - pivot)
        return want

def scalar_clock(hz, l, span, center):
    start = span[:, 1]
    size = span[:, 2] - start
    at = start[:, None] + size[:, None] * SLOTS
    pitch = 12 * np.log2(filled(hz, center) / center)
    f = take(pitch, at.ravel()).reshape(at.shape)
    power = take(l - np.percentile(l, 90.0), at.ravel()).reshape(at.shape)
    return np.column_stack([np.log(np.maximum(1.0, np.diff(span, axis=1))), f, power])

def encode(observation, on, fi, tone, head, tail):
    n = len(tone)
    tk = np.eye(6)[np.clip(tone, 0, 5)]
    pc = np.roll(tk, 1, axis=0)
    pc[head] = 0
    nc = np.roll(tk, -1, axis=0)
    nc[tail] = 0
    oc = np.eye(7)[[attack(o) for o in on]]
    vowel = np.eye(6)[['aoeiuv'.find(f[:1]) for f in fi]]
    nasal = np.array([f.endswith('n') or f.endswith('ng') for f in fi])
    short = np.array([len(f) < 2 for f in fi])
    next_class = np.roll(oc, -1, axis=0)
    next_class[tail] = 0.0
    stress = np.column_stack([np.min(observation[:, 11:], axis=1), np.max(observation[:, 11:], axis=1)])
    return np.column_stack([np.clip(observation[:, 0] - 2.7, -1.0, 1.0), observation[:, 1] - 3.3, observation[:, 2:11].clip(-10.0, 10.0) / 5.0, observation[:, 11:].clip(-21.0, 5.0) / 9.0, tk, pc, nc, 1.15 * head, 1.25 * tail, tk * tail[:, None], oc, next_class, vowel, nasal, short, stress / 9.0])

def collect(a):
    raw = []
    tgt = []
    begin = 0
    for k, r in enumerate(a.rows):
        dest = PAIR / a.sp / (r['uid'] + '.npz')
        with np.load(dest, allow_pickle=False) as z:
            assert str(z['parent']) == r['control_sha']
            u = z['spans']
            c = z['control']
        raw.append(scalar_clock(c['hz'].astype(float), c['level'].astype(float), u, 246.0))
        b = a.tracks[k]
        tgt.append(scalar_clock(b['hz'].astype(float), b['level'].astype(float), np.array(r['spans']), a.hz))
    g, y = map(np.concatenate, (raw, tgt))
    design = encode(g, a.on, a.fi, a.tone, a.pre, a.post)
    return (design, g, y)

def fit(a, x, neutral, y, w):
    width = a.width
    base = neutral.copy()
    base[:, 2:11] *= width
    yy = y - base
    yy[:, :2] = yy[:, :2].clip(-0.87, 0.92)
    yy[:, 2:11] = yy[:, 2:11].clip(-8.0, 8.0)
    yy[:, 11:] = yy[:, 11:].clip(-12.0, 12.0)
    w = w / w.sum()
    mu = w @ x
    e = x - mu
    bias = w @ yy
    ok = a.on != ''
    bias[0] = w[ok] @ yy[ok, 0] / max(w[ok].sum(), 0.01)
    reg = 0.016 + 9.0 / len(x)
    beta = np.linalg.solve(e.T * w @ e + reg * np.eye(e.shape[1]), e.T * w @ (yy - bias))
    beta *= np.r_[0.75, 0.85, np.full(9, 0.72), np.full(9, 0.51)]
    expected = base + (e @ beta + bias)
    gains = []
    for i, j in [(2, 11), (11, 20)]:

        def summary(z):
            block = z[:, i:j].clip(-11.0, 11.0) if i == 2 else z[:, i:j].clip(-19.0, 6.0)
            center = w @ block.mean(1)
            sd = np.sqrt(w @ np.mean((block - center) ** 2, axis=1))
            return (center, sd)
        anchor, initial = summary(expected)
        mean, actual = summary(y)
        scale = (actual / max(0.4, initial)) ** (0.81 if i == 2 else 0.46)
        gains.append([anchor, mean, min(1.56, max(0.75, scale))])
    return Articulation(mu, beta, bias, np.array(gains), width, a.hz)

def train(job):
    sp, mode = job
    a = Atlas(sp, mode)
    if len(a.rows) < 4:
        return
    x, g, y = collect(a)
    voiced = expit((a.vfrac - 0.62) / 0.1)
    quality = expit((a.strength + 33.0) / 3.0)
    w = voiced * quality / (1.0 + a.risk)
    w *= expit((a.length[:, 1] - 9.0) / 2.0)
    test = a.src % 8 == 0
    trial = fit(a, x, g, y, w * ~test)
    base = g.copy()
    base[:, 2:11] *= a.width

    def accuracy(pred):
        ww = w * test
        ww /= ww.sum()
        return [float(np.sqrt(ww @ np.mean((pred[:, i:j] - y[:, i:j]) ** 2, axis=1))) for i, j in [(0, 1), (1, 2), (2, 11), (11, 20)]]
    real = trial.evaluate(x, g)
    base[:, :2] += np.log(a.tempo ** 0.63)
    before = accuracy(base)
    after = accuracy(real)
    model = fit(a, x, g, y, w)
    dst = store(mode)
    dst.mkdir(exist_ok=True, parents=True)
    f = dst / (sp + '.npz')
    np.savez(f, **vars(model))
    dump(dst / (sp + '.json'), dict(source=a.digest, sha=digest(f), before=before, after=after, gain=model.gain, timing=np.exp(model.bias[:2]), test=int(test.sum())))
    print(sp, 'timing', np.exp(model.bias[:2]).round(2), 'dynamics', model.gain[:, 2].round(2), 'RMSE', np.round(before, 2), np.round(after, 2), flush=True)
    clean()
