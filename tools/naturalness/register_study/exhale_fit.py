"""W34b. Predict the distribution of amplitude and color at phrase releases."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import save, read
from . import corpus, matching, loop_data, stats, exhalation as ex, quiet_test
from .freeze import lock

NAME = "exhale_fit"
REPORT = corpus.DOCS / "exhale-variance.json"
METHODS = ("static", "mean", "carry", "fit", "reverse", "level", "shape")
KEYS = ("color", "level", "joint", "early", "late", "trusted", "fading", "slope")
PRIMARY = tuple(("fit", b, k) for b in METHODS if b != "fit" for k in KEYS)


def verify(record=False):
    return lock(
        NAME,
        {"a": quiet_test.verify()},
        ("exhalation", "exhale_fit"),
        record=record,
        observed=ex.FILE.exists() or REPORT.exists(),
    )


def samples(rows):
    idx, x, y = [], [], []
    tag = read(loop_data.INDEX)["version"]
    for i, r in enumerate(rows):
        ref = loop_data.load(r, tag)[0]["mic"]
        obs = ex.observe(corpus.reference(r), len(ref.curve), True)
        if not np.allclose(ref.curve[:, 8] * 10, obs.level, atol=2e-7):
            raise ValueError("Level reference changed")
        for u, v in ex.extracted(obs):
            idx.append(i)
            x.append(u)
            y.append(v)
    if len(idx) != read(quiet_test.FILE)["quiet_test"]["mic"]["complete"]:
        raise ValueError("Different events")
    return np.array(idx), np.stack(x), np.stack(y)


def scores(y, p):
    t = slice(8, 30)
    weight = np.clip((y[:, t, 0] + 42.0) / 9.0, 0.0, 1.0)

    def rms(v):
        return float(np.sqrt(np.mean(v**2)))

    def power(z):
        return (
            z[:, :, :1]
            + z[:, :, 1:]
            - (10 * np.log10((10 ** (z[:, :, 1:] * 0.1)).sum(2, keepdims=True)))
        )

    z = p - y
    shape = z[:, t, 1:]
    d = power(p) - power(y)
    return dict(
        color=rms(shape),
        level=rms(z[:, t, 0]),
        joint=rms(d[:, t]),
        early=rms(d[:, 8:16]),
        late=rms(d[:, 16:30]),
        trusted=float(np.sqrt(np.sum((d[:, t] ** 2).mean(2) * weight) / weight.sum().clip(1e-12))),
        fading=rms((z[:, 22:30, 0].mean(1) - z[:, 8:16, 0].mean(1))),
        slope=rms(z[:, 12:30, 0] - z[:, 8:26, 0]),
    )


def resample(idx, x, y):
    rng = np.random.default_rng(31515)
    noise = rng.normal(size=(len(x), ex.BASIS))
    fixed = {k: np.zeros_like(y) for k in METHODS}
    varied = {k: np.zeros_like(y) for k in ("draw", "apart", "twice")}
    for fold in range(6):
        use = idx % 6 != fold
        model = ex.fit(x[use], y[use])
        for k, v in fixed.items():
            v[~use] = np.stack([model.predict(a, k) for a in x[~use]])
        delta = np.einsum("ij,jtp->itp", noise[~use], model.axes)
        for k, v in varied.items():
            d = delta.copy()
            if k == "apart":
                d[:, :, 0] = np.roll(delta[:, :, 0], len(delta) // 2, axis=0)
            if k == "twice":
                d *= 2.0
            v[~use] = fixed["fit"][~use] + d
    return fixed, varied


def variation(y):
    e = y[:, 8:30, 0].mean(1)
    f = y[:, 8:30, 1:].mean(1)
    std = float(e.std())
    spread = float(np.sqrt(np.mean(f.var(0))))
    s = np.cov(np.column_stack((e, f)).T)
    return dict(level=std, color=spread, link=float(np.linalg.norm(s[0, 1:])))


def run(tag, check):
    rows = matching.train_rows()
    ix, x, y = samples(rows)
    fixed, varied = resample(ix, x, y)
    report = dict(
        version=tag,
        events=len(y),
        variation={k: variation(v) for k, v in dict(target=y, **fixed, **varied).items()},
    )
    profile = dict(version=tag, profile=ex.fit(x, y).as_dict())
    for file, doc in [(ex.FILE, profile), (REPORT, report)]:
        if not check and not file.exists():
            save(file, doc)
        if read(file) != doc:
            raise ValueError("Altered estimation")
    ex.load()
    table = []
    for j, r in enumerate(rows):
        take = ix == j
        if take.any():
            panel = {k: scores(y[take], v[take]) for k, v in fixed.items()}
            table.append(dict(uid=r["uid"], sp=r["sp"], part=r["part"], scores=panel))
    d = stats.describe(table, PRIMARY)
    stats.export(NAME, table, dict(version=tag, **d))
    for k, v in d["means"].items():
        print(k, *[round(a, 4) for a in v.values()])
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
