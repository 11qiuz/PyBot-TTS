"""Leave-one-speaker-out calibration of band moments. Closed-form ridge, no frame retrieval."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np

from .control import pack, select
from .corpus import CACHE, SPEAKERS, digest, fingerprint
from .encoding import VERSION, read, truncate
from .lattice import approximate
from .expected import calculate
from .moments import Moments

INPUTS = ("moment_fit", "expected", "excitation", "lattice")
HASH = digest(VERSION + "".join(fingerprint(Path(__file__).with_name(k + ".py")) for k in INPUTS))
DIMS = (513, 64, 40, "h64", "h40")
METHODS = ("analytic", "offset", "instant", "dynamic")


def data(r, dim):
    c, m = read(r)
    if isinstance(dim, str):
        c = approximate(c, int(dim[1:]))
    elif dim != 513:
        c = truncate(c, dim)
    x = calculate(c)
    y1 = (m.db - x.analytic.db).clip(-15.0, 15.0)
    y2 = m.rho - x.analytic.rho
    y = np.concatenate([x.static, x.motion, y1[:, :, None], y2[:, :, None]], axis=2)
    sums = []
    for v in (False, True):
        w = x.active * (c.voiced == v)
        w = np.sqrt(w / max(1.0, w.sum()))
        a = np.ascontiguousarray((y * w[:, None, None]).transpose(1, 0, 2))
        sums.append(a.transpose(0, 2, 1) @ a)
    return np.stack(sums), x.static.shape[2]


@lru_cache(maxsize=5)
def fit(dim=513):
    if dim not in DIMS:
        raise ValueError("Invalid coefficient count")
    path = CACHE / ("expectation-" + HASH[:14] + f"-{dim}.npz")
    if not path.exists():
        bank = []
        cases = select(["fit"])
        for speaker in SPEAKERS:
            terms = []
            for r in cases:
                if r["sp"] == speaker:
                    xy, columns = data(r, dim)
                    terms.append(xy)
            bank.append(np.mean(terms, axis=0))
            print(speaker, len(terms), flush=True)
        pack(path, gram=np.stack(bank), columns=columns, version=HASH, dim=dim)
    with np.load(path, allow_pickle=False) as z:
        if str(z["version"]) != HASH or str(z["dim"]) != str(dim):
            raise ValueError("Stale calibration")
        return z["gram"], int(z["columns"])


def solve(gram, d, reg=0.012):
    """Scale the ridge by each feature's centered variance. The first column is 1."""
    q = gram[..., :d, :d]
    if d == 1:
        return gram[..., :1, -2:] / q.clip(1.0e-12)
    diag = np.diagonal(q, axis1=-2, axis2=-1)
    variance = (diag - q[..., 0, :] ** 2 / q[..., 0, 0, None].clip(1.0e-14)).clip(1.0e-4)
    variance[..., 0] = 0.0
    eye = np.eye(d)
    coef = np.linalg.solve(q + reg * variance[..., None, :] * eye, gram[..., :d, -2:])
    if not np.isfinite(coef).all():
        raise ValueError("Fit failed")
    return coef


@lru_cache(maxsize=108)
def model(speaker, method="dynamic", keep=513):
    if speaker not in (*SPEAKERS, "transfer") or method not in METHODS[1:]:
        raise ValueError("Unknown corpus or prediction rule")
    stats, columns = fit(keep)
    gram = stats[[i for i, s in enumerate(SPEAKERS) if s != speaker]].mean(0)
    dim = {"offset": 1, "instant": columns, "dynamic": gram.shape[-1] - 2}[method]
    return solve(gram, dim)


def predict(x, speaker, method="dynamic", keep=513):
    if method == "analytic":
        return x.analytic
    coeff = model(speaker, method, keep)
    design = np.concatenate([x.static, x.motion], axis=2)[:, :, : coeff.shape[-2]]
    y = np.zeros((*design.shape[:2], 2))
    for j in (0, 1):
        ix = x.voiced == bool(j)
        y[ix] = np.einsum("tbk,bkl->tbl", design[ix], coeff[j])
    return Moments(
        x.analytic.db + np.clip(y[:, :, 0], -10.0, 10.0),
        np.where(x.voiced[:, None], (x.analytic.rho + y[:, :, 1]).clip(-0.95, 0.995), 0.0),
    )


if __name__ == "__main__":
    for keep in DIMS:
        print(HASH, keep, fit(keep)[0].shape)
        for key in (*SPEAKERS, "transfer"):
            print(key, model(key, keep=keep).shape)
