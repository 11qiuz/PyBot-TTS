"""W74d. Localize the acoustic changes inside the conditional mapping."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import performance as pf, examples as ex
from . import study as st, panel, material as ma, meters, account, stages

NAME = "sequence"
DEPS = (*account.DEPS, NAME, "stages")
INDEX = st.DOCS / (NAME + ".json")
STEPS = (
    "plain",
    "motion",
    "prosody",
    "register",
    "body",
    "settle",
    "level",
    "release",
    "articulate",
    "adjusted",
    "flow",
)
LAYOUT = {
    "cards": ("t_0",),
    "end": ("t_1", "t_5", "t_7"),
    "mid": ("t_2", "t_3", "t_4", "t_6"),
    "alone": ("solo",),
    "phrase": ("pause",),
    "prompt": ("word",),
    "sentence": ("line",),
}
CASES = tuple(("welt", f"{u}_{j}") for g in LAYOUT.values() for u in g for j in range(4))


def tag(record=False):
    if account.tag() != read(account.INDEX)["version"]:
        raise ValueError("W74c drift")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            ma.INDEX,
            account.INDEX,
            account.ear.LIB,
            account.invariance.INDEX,
            account.validation.INDEX,
        ),
    )


def test(sp, u):
    z = ma.load(sp, u)
    d = z.data
    ref = ma.info()[st.key(sp, u)]
    k = ref["index"]
    pcm, readings = {}, {}
    for name, src in stages.stages(z):
        t = pf.time(src, d["spans"])
        y = ex.render(src)
        pcm[name] = pcm_hash(y)
        readings[name] = meters.measure(t, y, k, float(d["center"]))
    if tuple(pcm) != STEPS or pcm["flow"] != ref["pcm"]:
        raise ValueError("Endpoint")
    if u.startswith("t_"):
        prior = read(account.INDEX)["pcm"][st.key(sp, u)]
        if pcm["plain"] != prior["100001"]:
            raise ValueError("Retimed endpoint")
    return dict(pcm=pcm, readings=readings)


def summary(rows):
    out = {}
    for name, us in LAYOUT.items():
        d = {r["uid"]: r["readings"] for r in rows}
        ids = [f"{u}_{j}" for u in us for j in range(4)]
        values = np.asarray(
            [[[d[i][s][k] for k in account.METRICS] for s in STEPS] for i in ids]
        ).reshape(len(us), 4, len(STEPS), -1)
        score = values.mean(axis=1)
        for k in account.DELTA:
            j = account.METRICS.index(k)
            score[:, :, j] = (
                values[:, 0, :, j] + values[:, 2, :, j] - values[:, 1, :, j] - values[:, 3, :, j]
            ) * 0.5
        change = np.diff(score, axis=1)
        out[name] = {
            k: dict(
                mean=score[:, :, j].mean(0).tolist(),
                delta=change[:, :, j].mean(0).tolist(),
                negative=(change[:, :, j] < -1e-8).sum(0).tolist(),
            )
            for j, k in enumerate(account.METRICS)
        }
    return dict(steps=STEPS, groups=out)


def show(q):
    for name in ("end", "mid"):
        for k in ("rime_db", "correlation", "ratio", "motion", "arc"):
            z = q["groups"][name][k]
            i = int(np.argmin(z["delta"]))
            print(name, k, STEPS[i + 1], round(z["delta"][i], 3), z["negative"][i])


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
