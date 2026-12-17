"""W19a. Estimate the reliability of matched enrollment observations on the text clock."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, pack, stream, clean
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.excitation import HZ
from . import corpus, extended, matching as m, budget_test, shadows
from .freeze import lock

NAME = "path_fit"
INDEX = corpus.DOCS / (NAME + ".json")


def path(r):
    if r not in m.train_rows():
        raise ValueError("Only training material")
    return m.ROOT / (r["uid"] + ".npz")


def verify(record=False):
    extras = [extended.INDEX, extended.MANIFEST]
    for r in extended.rows():
        extras.extend((corpus.path(r), extended.path(r, "plan")))
        if r["part"] == "more":
            extras.append(extended.path(r, "analysis"))
    return lock(
        NAME,
        {"a": budget_test.verify(), "extra": extended.verify()},
        ("extended", "matching", "path_fit"),
        record=record,
        observed=m.ROOT.exists() or INDEX.exists(),
        extras=tuple(extras),
    )


def known(c, seed):
    # A deliberate defect on an otherwise exactly known time correspondence.
    n = len(c.voiced)
    rng = np.random.default_rng(seed + 9348)

    def smooth(sigma):
        u = gaussian_filter1d(rng.standard_normal(n), sigma, mode="reflect")
        return (u - u.mean()) / np.std(u).clip(1e-9)

    duration = np.exp(0.36 * smooth(33).clip(-2.0, 2.0))
    edges = np.r_[0.0, np.cumsum(duration)]
    k = np.arange(round(edges[-1]))
    j = np.interp(k + 0.5, edges, np.arange(n + 1)) - 0.5
    at = np.rint(j).astype(int).clip(0, n - 1)
    b = c.copy()
    b.voiced = c.voiced[np.rint(j + 1.85 * smooth(4.1)[at]).astype(int).clip(0, n - 1)]
    f = np.log1p(HZ / 800.0)
    shift = DB * (
        2.5 * smooth(13)[:, None]
        + 4.0 * np.sin(5.2 * f)[None, :]
        + 2.2 * smooth(6)[:, None] * np.cos(2.0 * f)[None, :]
    )
    b.log_env = (c.log_env + shift)[at]
    # Simulate one indistinct interval by removing local spectral contrast.
    center = int(rng.uniform(0.30, 0.70) * len(at))
    a, e = max(0, center - 18), min(len(at), center + 18)
    b.log_env[a:e] = np.mean(b.log_env[a:e], axis=0)
    out = m.align(b, c)
    i, jj = shadows.path(shadows.costs(b, c, "bands"))
    old = np.bincount(jj, weights=i) / np.bincount(jj)
    target = 0.5 * (edges[1:] + edges[:-1]) - 0.5
    error = 5.0 * abs(out.ref_at - target)
    high, low = np.array_split(np.argsort(-out.confidence), 2)
    return dict(
        old=float(np.mean(5.0 * abs(old - target))),
        mean=float(np.mean(error)),
        confident=float(np.mean(error[high])),
        uncertain=float(np.mean(error[low])),
        swallowed=float(np.mean(error[(target >= a) & (target < e)])),
        worst=float(np.max(error)),
    )


def load(r, tag=None):
    with np.load(path(r), allow_pickle=False) as z:
        if str(z["uid"]) != r["uid"] or (tag is not None and str(z["tag"]) != tag):
            raise ValueError("Changed map")
        a = m.Alignment(**{k: z[k] for k in m.Alignment.__dataclass_fields__})
    if min(np.diff(a.ref_at)) < 0 or min(np.diff(a.text_at)) < 0:
        raise ValueError("Reversed mapping")
    return a


def one(job):
    r, tag, report = job
    q = path(r).with_suffix(".json")
    if not q.exists() and not report:
        x, y = m.source(r)
        if not path(r).exists():
            a = m.align(y, x)
            pack(path(r), uid=r["uid"], tag=tag, **a.arrays())
        a = load(r, tag)
        save(
            q,
            dict(
                version=tag,
                uid=r["uid"],
                part=r["part"],
                sha256=fingerprint(path(r)),
                info=m.report(a, y, x),
                known=known(x, r["seed"]),
            ),
        )
    z = read(q)
    if z["version"] != tag or z["sha256"] != fingerprint(path(r)) or z["uid"] != r["uid"]:
        raise ValueError("Stale map")
    load(r, tag)
    clean()
    return z


def run(tag, workers, report):
    records = list(stream(one, [(r, tag, report) for r in m.train_rows()], workers))
    obj = dict(version=tag, items=records)
    for part in ("enroll", "more"):
        rows = [z for z in records if z["part"] == part]
        obj[part] = {}
        for label in ("info", "known"):
            d = {k: np.mean([z[label][k] for z in rows], axis=0).tolist() for k in rows[0][label]}
            obj[part][label] = d
            print(part, label, d, flush=True)
    if not report and not INDEX.exists():
        save(INDEX, obj)
    if read(INDEX) != obj:
        raise ValueError("Fit changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
