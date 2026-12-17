"""Train the lag matrix filter and check its local prediction on excluded sentences."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import pack, stream, clean
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.public import pcm_hash
from . import corpus, kinetics as kin, matching, extended, budget_test, cross_rate


def measures(r):
    if r not in matching.train_rows():
        raise ValueError("Use enrollment only")
    c = corpus.load(r)
    _, _, src = cross_rate.prepare(c, r["seed"], *extended.plan(r))
    wave = budget_test.render(src, "bands")
    if pcm_hash(wave) != read(cross_rate.PREV)["pcm"][r["uid"]]["linked"]:
        raise ValueError("Training waveform changed")
    z = kin.training(src, wave, corpus.reference(r))
    clean()
    return z


def gradients(a, b):
    rng = np.random.default_rng(2105)
    stats = {}
    for mode in kin.MODES:
        f, _, init = kin.table(a, b, mode)
        x = init + 0.014 * rng.normal(size=init.shape)
        z = rng.normal(size=init.shape)
        z /= np.linalg.norm(z)
        delta = 4.0e-6 * z
        got = f(x)[1] @ z
        expected = (f(x + delta)[0] - f(x - delta)[0]) / 8.0e-6
        if not np.isclose(got, expected, rtol=1.0e-6, atol=1.0e-6):
            raise ValueError("Wrong analytic gradient")
        stats[mode] = float(abs(got - expected))
    return stats


def create(workers):
    rr = matching.train_rows()
    A, B = map(np.stack, zip(*stream(measures, rr, workers)))
    a, b = A.mean(0), B.mean(0)
    grad = gradients(a, b)
    fits = {}
    audit = {}
    for mode in kin.MODES:
        fits[mode], audit[mode] = kin.estimate(a, b, mode)
    ids = np.arange(len(rr)) % 6
    trials = []
    for j in range(6):
        use = ids != j
        a, b = A[use].mean(0), B[use].mean(0)
        x, y = A[~use].mean(0), B[~use].mean(0)
        table = {"unchanged": kin.compare(y, x[:, : kin.D, : kin.D])}
        for mode in kin.MODES:
            f, _ = kin.estimate(a, b, mode)
            table[mode] = kin.compare(y, kin.forecast(x, f))
        trials.append(table)
    if not kin.PROFILE.exists():
        pack(kin.PROFILE, **fits)
    with np.load(kin.PROFILE, allow_pickle=False) as z:
        if set(z.files) != set(fits) or any(
            not np.allclose(z[k], v, atol=1.0e-9, rtol=1.0e-8) for k, v in fits.items()
        ):
            raise ValueError("Different filters")
    info = dict(
        ids=[r["uid"] for r in rr],
        gradient=grad,
        fit=audit,
        folds=trials,
        sha256=fingerprint(kin.PROFILE),
    )
    if not kin.INDEX.exists():
        save(kin.INDEX, info)
    if read(kin.INDEX) != info:
        raise ValueError("Different kinetic results")
    kin.load()
    for k in trials[0]:
        print(
            k,
            np.round(
                np.mean(
                    [
                        [v[k][p] for p in ("spread", "rate", "space", "travel", "total")]
                        for v in trials
                    ],
                    0,
                ),
                4,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    create(p.parse_args().workers)
