"""W47b. A finite-state conditional trajectory of syllable gestures.

The acoustic states are estimated with confidence-weighted diagonal Gaussian
observations. Text evidence uses a shared-covariance linear discriminant.
"""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.linalg import solve
from . import study as st

K = 6
WEIGHTS = st.DOCS / "registers.npz"
MODES = ("regress", "expect", "mode", "independent", "rotated", "draw", "decoupled")


def normalize(x):
    return x / np.sum(x, axis=-1, keepdims=True).clip(1.0e-30)


def likelihood(score):
    if not np.isfinite(score).all() or score.ndim != 2:
        raise ValueError("Unbounded state evidence")
    return np.exp(np.maximum(-70.0, score - score.max(1, keepdims=True)))


def posterior(score, start, prior, trans):
    """Scaled forward-backward with exact restarts on known phrase boundaries."""
    if not start[0] or len(score) != len(start):
        raise ValueError("Missing clause boundary")
    q = likelihood(score)
    n, k = score.shape
    f = np.zeros_like(q)
    b = np.ones_like(q)
    scale = np.empty(n)
    for i, x in enumerate(q):
        row = x * (prior if start[i] else f[i - 1] @ trans)
        scale[i] = row.sum()
        f[i] = row / scale[i]
    for i in range(n - 2, -1, -1):
        if not start[i + 1]:
            b[i] = trans @ (b[i + 1] * q[i + 1]) / scale[i + 1]
    prob = normalize(f * b)
    pairs = (f[:-1] * (~start[1:])[:, None]).T @ (b[1:] * q[1:] / scale[1:, None]) * trans
    if not np.allclose(
        pairs.sum(0), prob[~start].sum(0), rtol=1.0e-8, atol=1.0e-8
    ) or not np.allclose(prob.sum(1), 1.0):
        raise ValueError("Bad posterior mass")
    log_z = float(np.sum(np.log(scale) + score.max(1)))
    return prob, pairs, f, log_z


def viterbi(score, start, prior, trans):
    n, k = score.shape
    prev = np.zeros((n, k), int)
    out = np.zeros(n, int)
    step = np.log(trans)
    for i, z in enumerate(score):
        if start[i]:
            value = np.log(prior) + z
        else:
            candidates = value[:, None] + step
            prev[i] = np.argmax(candidates, axis=0)
            value = candidates.max(0) + z
        if i == n - 1 or start[i + 1]:
            out[i] = int(np.argmax(value))
    for i in range(n - 2, -1, -1):
        if not start[i + 1]:
            out[i] = prev[i + 1, out[i + 1]]
    return out


def sample(f, start, trans, seed):
    rng = np.random.default_rng(seed)
    labels = np.zeros(len(f), int)
    for i in range(len(f) - 1, -1, -1):
        p = f[i] if i == len(f) - 1 or start[i + 1] else normalize(f[i] * trans[:, labels[i + 1]])
        labels[i] = rng.choice(len(p), p=p)
    return labels


def rotate(x, start):
    out = x.copy()
    idx = np.r_[np.flatnonzero(start), len(start)]
    for lo, hi in zip(idx[:-1], idx[1:], strict=True):
        out[lo:hi] = np.roll(x[lo:hi], (hi - lo) // 2, axis=0)
    return out


def emission(y, w, mean, var):
    delta = y[:, None, :] - mean[None, :, :]
    cost = np.log(2.0 * np.pi * var) + delta**2 / var
    return -0.5 * (cost * w[:, None, :]).sum(2)


def discover(y, w, start, k=K, passes=25):
    """Use soft evidence. Each state carries one 14-D prototype, not an utterance."""
    if not (y.shape == w.shape and len(y) == len(start) and 1 < k < len(y)):
        raise ValueError("Malformed observation")
    order = np.argsort(
        (y[:, 2:5] * w[:, 2:5]).mean(1)
        + 0.8 * y[:, 5:8].mean(1)
        - y[:, 8:11].mean(1)
        + 0.3 * y[:, 1]
    )
    cold = np.zeros((len(y), k))
    for j, idx in enumerate(np.array_split(order, k)):
        cold[idx, j] = 1.0
    gamma = normalize(cold + 0.016)
    prior = np.ones(k) / k
    trans = normalize(np.ones((k, k)) + 0.25 * np.eye(k))
    trace = []
    for _ in range(passes):
        count = gamma.T @ w
        mean = gamma.T @ (w * y) / (count + 1.4)
        second = (gamma.T @ (w * y * y) + 3.0) / (count + 3.0)
        var = (second - mean * mean).clip(0.18, 4.0)
        evidence = emission(y, w, mean, var)
        gamma, t, _, log_z = posterior(evidence, start, prior, trans)
        trace.append(log_z)
        prior = normalize(0.75 + gamma[start].sum(0))
        trans = normalize(1.5 + t)
    return gamma, dict(state=mean, var=var, start=prior, transition=trans), trace


def ridge(x, y, w, penalty):
    if y.shape != w.shape:
        raise ValueError("Missing target weights")
    coefs = []
    for dest, v in zip(y.T, w.T, strict=True):
        gram = x.T @ (x * v[:, None])
        gram.flat[:: len(gram) + 1] += penalty
        coefs.append(solve(gram, x.T @ (dest * v), assume_a="pos"))
    return np.stack(coefs, axis=1)


def fit(items):
    xx = np.concatenate([q.features() for q, y, w in items])
    phone = np.concatenate([q.phone for q, y, w in items])
    native = np.concatenate([q.native for q, y, w in items])
    y = np.concatenate([y for q, y, w in items])
    conf = np.concatenate([w for q, y, w in items])
    start = np.concatenate([q.start for q, y, w in items])
    # Remove predictable vowel/consonant composition before learning state structure.
    nuisance = ridge(phone, y, conf, 8.0)
    centered = y - phone @ nuisance
    gamma, data, trace = discover(centered, conf, start)
    count = gamma.sum(0)
    centers = (gamma.T @ xx + 2.0 * xx.mean(0)) / (count[:, None] + 2.0)
    spread = xx.T @ xx - (centers * count[:, None]).T @ centers
    spread.flat[:: len(spread) + 1] += 19.0
    # Use true scatter, including regularization at the overall mean.
    spread += 2.0 * len(centers) * np.outer(xx.mean(0), xx.mean(0)) - 2.0 * centers.T @ centers
    slope = solve(spread, centers.T, assume_a="pos") * len(xx)
    bias = -0.5 * np.sum(centers * slope.T, axis=1)
    regress = ridge(xx, y - native, conf, 12.0)
    data.update(
        slope=slope, bias=bias, frequency=normalize(count), nuisance=nuisance, regress=regress
    )
    return data, dict(trace=trace, count=count.tolist())


@lru_cache(maxsize=1)
def load():
    with np.load(WEIGHTS, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if not all(np.isfinite(v).all() for v in out.values()) or out["state"].shape != (K, 14):
        raise ValueError("Bad state model")
    return out


def infer(q, mode="mode", model=None, seed=202617):
    if mode not in MODES:
        raise ValueError(mode)
    d = load() if model is None else model
    features = q.features()
    score = 0.72 * (features @ d["slope"] + d["bias"])
    transitions = d["transition"]
    start = d["start"]
    prob, _, f, _ = posterior(score, q.start, start, transitions)
    conditional = features @ d["regress"]
    expected = prob @ d["state"]
    if mode == "regress":
        return conditional
    if mode == "expect":
        return q.phone @ d["nuisance"] + expected - q.native
    if mode == "independent":
        state = np.argmax(score + np.log(d["frequency"]), axis=1)
    elif mode in ("draw", "decoupled"):
        state = sample(f, q.start, transitions, seed)
    else:
        state = viterbi(score, q.start, start, transitions)
    innovation = d["state"][state] - expected
    if mode == "rotated":
        innovation = rotate(innovation, q.start)
    if mode == "decoupled":
        # Same draw and same multiset of voice and level cues, at the wrong time.
        innovation[:, 5:11] = rotate(innovation[:, 5:11], q.start)
    return conditional + 0.82 * innovation
