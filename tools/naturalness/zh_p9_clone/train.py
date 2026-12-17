"""Compile the two explicit statistical models for Mandarin Clone.

Only the numeric TRAIN bank and the checked-in phrase lexicon are needed.
The builder reads no development clips, speaker profiles or evaluation models.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix

from ..zh_p9_trajectory_index import VOICE, Voice
from .features import START, dictionary_observations, history, next_state
from .predictors import Predictors, N_ON, N_VO
from .tables import MODEL, fingerprint


def train_groups(t):
    """Use complete TRAIN runs only, with a fresh context after punctuation."""
    gap = (np.diff(t["uid"]) != 0) | (np.diff(t["syllable"]) != 1)
    cut = np.r_[0, np.flatnonzero(gap | (t["punct"][:-1] != "")) + 1, len(t)]
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a < 2:
            continue
        if not (t["initial"][a] or (a and t["punct"][a - 1])):
            continue
        if not (t["last"][b - 1] or t["punct"][b - 1]):
            continue
        yield t[a:b]


def labels(q):
    y = np.minimum(3, q["break"].astype(int))
    return np.where(y == 3, 4, y + (y == 2) * (q["pause"] >= 35)).tolist()


def data(q):
    return "".join(q["hanzi"].tolist()), q["onset"].tolist(), q["tone"].tolist()


def fit_breaks(t, penalty=3.3):
    a = []
    b = []
    keys = {}
    Y = []
    ind = [0]
    for group in train_groups(t):
        w = START
        y = labels(group)
        for feats, label in zip(dictionary_observations(*data(group)), y):
            for field, key, weight in [*feats, *history(*w)]:
                uid = field + "=" + str(key)
                j = keys.setdefault(uid, len(keys))
                a.append(j)
                b.append(weight)
            Y.append(label)
            ind.append(len(a))
            w = next_state(w, label)
    print("parser", len(keys), len(Y), len(a), flush=True)
    M = csr_matrix((b, a, ind), shape=(len(Y), len(keys)), dtype=float)
    del a, b, ind
    names = np.array(list(keys))
    del keys
    kept = np.bincount(M.indices, minlength=M.shape[1]) >= 2
    M = M[:, kept]
    names = names[kept]

    T = np.eye(5)[Y]
    scale = 1.0 / np.sqrt(0.13 * np.asarray(M.multiply(M).sum(0)).ravel() + penalty)
    reg = penalty * scale**2
    X = M.multiply(scale).tocsr()
    del M
    # Compare to class zero. Penalized maximum likelihood.
    V = np.zeros((X.shape[1], 4))

    def score(z):
        w = z.reshape(-1, 4)
        logit = X @ w
        prob = np.exp(logit.clip(-300.0, 300.0))
        Z = prob.sum(1, keepdims=True) + 1.0
        val = np.log(Z).sum() - np.sum(logit * T[:, 1:]) + 0.5 * (reg[:, None] * w**2).sum()
        grad = (X.T @ (prob / Z - T[:, 1:])) + reg[:, None] * w
        return val, grad.ravel()

    res = minimize(
        score, V.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=1400, ftol=3.0e-7, maxcor=15)
    )
    print("parser", X.shape, res.message, res.nit, res.fun, flush=True)
    val = scale[:, None] * res.x.reshape(-1, 4)

    if not res.success:
        raise RuntimeError(f"Boundary model failed to converge: {res.message}")
    return dict(cues=names, grammar=val), dict(boundaries=len(Y), terms=len(names), iterations=int(res.nit))


def voiced_curve(frames, ids, n=16):
    # Returns a trajectory and endpoints sampled near the rime's active voice.
    start = ids["start"] + ids["split"]
    end = ids["end"]
    elapsed = np.linspace(0.0, 1.0, 32)[None, :]
    pos = start[:, None] + np.round((end - start - 1)[:, None] * elapsed).astype(int)
    v = frames[pos.ravel()].reshape(pos.shape)
    db = v["level"].astype(float)
    f = v["pitch"].astype(float)
    voiced = (f > 60) & (db > -42.0)
    count = voiced.sum(1)
    first = np.argmax(voiced, axis=1)
    last = 31 - np.argmax(voiced[:, ::-1], axis=1)
    width = last - first
    rows = np.arange(len(ids))[:, None]
    jt = np.arange(32)[None, :]
    older = np.maximum.accumulate(np.where(voiced, jt, -128), axis=1)
    newer = np.minimum.accumulate(np.where(voiced, jt, 256)[:, ::-1], axis=1)[:, ::-1]
    nearest = np.where(jt - older < newer - jt, older, newer).clip(0, 31)
    hz = f[rows, nearest]
    # Reference only to original speaking register, not the next sentence.
    note = 12.0 * np.log2(np.maximum(hz, 65.0) / ids["register"][:, None])
    s = gf(note.clip(-12.0, 10.0), 1.2, axis=1)
    segment = first[:, None] + np.rint(np.linspace(0.02, 0.98, n) * width[:, None]).astype(int)
    contour = s[rows, segment]
    smooth = gf(db.clip(-45.0, -9.0), 1.66, axis=1)
    effort = smooth[rows, segment]
    return contour, effort.max(1), count


def features(frames, t):
    left = t["start"]
    split = t["start"] + t["split"]
    finish = t["end"]

    def segment(a, b, n):
        return a[:, None] + np.floor(
            np.maximum(0, b - a)[:, None] * (np.arange(n) + 0.5)[None, :] / n
        ).astype(int)

    k = np.column_stack([segment(left, split, N_ON), segment(split, finish, N_VO)])
    k = np.maximum(left[:, None], np.minimum(finish[:, None] - 1, k))
    z = frames[k]
    db = z["level"].astype(float)
    v = z["pitch"] > 60.0
    E = gf(db.clip(-58.0, -7.0), 0.76, axis=1) - t["db"][:, None]
    return E.clip(-30.0, 10.0), v.astype(float)


def acoustic_targets(frames, t):
    # TRAIN values are independent of the query sentence or reference.
    f, peak, count = voiced_curve(frames, t)
    energy = 0.52 * t["db"] + 0.48 * peak
    variation = 0.62 * np.ptp(f, 1) + np.abs(np.diff(f, axis=1)).max(1)
    bad = 0.13 * np.maximum(0.0, 14.0 - count) + 0.2 * np.maximum(0.0, variation - 8.0)
    bad += 0.23 * np.maximum(0.0, -25.0 - peak) + t["penalty"] + 0.68 * np.maximum(0.0, 0.54 - t["voiced"])
    dur = t["end"] - t["start"] - t["split"]
    level, voiced = features(frames, t)
    y = np.column_stack([f, t["db"], np.log(dur), np.log1p(t["split"].astype(float)), level, voiced])
    return y, energy, bad


def fit_acoustics(voice):
    t = voice.tokens
    chunks = [acoustic_targets(voice.frames, t[i : i + 4096]) for i in range(0, len(t), 4096)]
    y, energy, bad = [np.concatenate(parts) for parts in zip(*chunks)]
    del chunks
    train = Predictors.learned(t)
    w = np.maximum(0.4, np.exp(-np.minimum(bad * 0.75, 4.5)))
    n = len(t)
    keys = {}
    rows = []
    cols = []
    values = []
    begin = 0
    for i, (name, value, weight) in enumerate(train.terms()):
        idx, inv, count = np.unique(value, return_inverse=True, return_counts=True)
        low = 20 if "character" in name else 12 if name == "id" else 2
        take = count >= low
        lookup = np.cumsum(take) - 1
        keep = take[inv]
        keys["var%03d" % i] = idx[take]
        rows.append(np.flatnonzero(keep))
        cols.append(begin + lookup[inv[keep]])
        values.append(np.full(np.count_nonzero(keep), weight))
        begin += np.count_nonzero(take)
    print("matrix", n, begin, y.shape, flush=True)
    mat = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, begin)
    ).tocsr()
    del rows, cols, values
    X = mat.multiply(w[:, None])
    cov = (mat.T @ X).toarray()
    cov.flat[:: begin + 1] += 74.0
    rhs = X.T @ y
    print("solve", flush=True)
    W = solve(cov, rhs, assume_a="pos", overwrite_a=True)
    print("pred", flush=True)
    pred = mat @ W

    return dict(
        **keys,
        ridge=W.astype("f"),
        pitch=y[:, :16].astype("f"),
        penalty=bad.astype("f"),
        energy=energy.astype("f"),
        residual=(y - pred).astype("f"),
    ), dict(categories=int(begin), observations=n)


def build(voice, output=MODEL):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest = dict(source=fingerprint(voice))
    print("Fitting boundary labels", flush=True)
    grammar, manifest["grammar"] = fit_breaks(voice.tokens)
    print("Fitting duration, pitch, level and voicing", flush=True)
    model, manifest["acoustics"] = fit_acoustics(voice)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Serialize first. Use exclusive creation, also on non-NTFS volumes.
    from io import BytesIO

    with BytesIO() as payload:
        np.savez(payload, manifest=json.dumps(manifest, sort_keys=True), **grammar, **model)
        with output.open("xb") as dest:
            dest.write(payload.getbuffer())
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--voice", type=Path, default=VOICE)
    cli.add_argument("--output", type=Path, default=MODEL)
    args = cli.parse_args()
    build(Voice(args.voice), args.output)
