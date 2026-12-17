"""W32c. Compare different natural registers before and after common pitch synthesis."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ..c0_dynamics import corpus as train
from ..c0_dynamics.control import stream, clean, HOP
from ..c0_dynamics.corpus import read
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from ..zh_p9_trajectory import decode
from ..zh_p9_trajectory_index import unpack
from . import (
    matched_men as mm,
    pair_chain,
    source_pairs as sp,
    source_test,
    source_review,
    corpus,
    spoken_test,
    stats,
)
from .freeze import lock

NAME = "matched_test"
ROOT = corpus.CACHE / NAME
KEYS = source_test.KEYS
COMPS = (
    ("low", "mid"),
    ("low105", "mid105"),
    ("low150", "mid150"),
    ("mid", "bz"),
    ("low", "bz"),
    ("low105", "bz105"),
    ("mid105", "bz105"),
    ("low105", "low150"),
    ("mid105", "mid150"),
    ("bz105", "bz150"),
)
PRIMARY = tuple((a, b, k) for a, b in COMPS for k in ("rate", "timing", "sweep", "rel"))


def verify(record=False):
    return lock(
        NAME,
        {"a": pair_chain.verify()},
        ("source_review", "matched_men", "matched_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(mm.INDEX, source_review.INDEX, train.LIST, train.BCAST / "manifest_broadcast.json"),
    )


def measure(r, tag):
    n = (r["n"] + HOP - 1) // HOP
    bank = mm.bank()
    start = r["start"]
    if start < 0 or start + n > len(bank.frames):
        raise ValueError("Unregistered frames")
    for item in r["items"]:
        t = bank.tokens[item["right"]]
        if (
            mm.key(bank.tokens, item["right"]) != r["uid"]
            or t["start"] - start != item["span"][1][0]
            or t["end"] > start + n
        ):
            raise ValueError("Wrong coordinates")
    raw = unpack(bank.frames[start : start + n])
    c = decode(raw.astype(float))
    c.n_samples = r["n"]
    y = train.reference(r)
    obs = {"mic": source_test.observe(y, n, r["items"], True)}
    hashes = {}
    for code, hz in [("store", None), ("store105", 105.0), ("store150", 150.0)]:
        q = c.copy()
        if hz:
            q.f0_hz[q.voiced] = hz
        z = speech(q, r["seed"])
        hashes[code] = pcm_hash(z)
        obs[code] = source_test.observe(z, n, r["items"])
    out = {}
    for i, item in enumerate(r["items"]):
        out[str(item["right"])] = {k: [float(x.values[m][i]) for m in KEYS] for k, x in obs.items()}
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp=r["sp"],
        source=r["source"],
        version=tag,
        hashes=hashes,
        measurements=out,
    )


def blocks(sources):
    """All pairs sharing even one source utterance stay together in the bootstrap."""
    x = np.asarray(sources)
    unique, keys = np.unique(x.ravel(), return_inverse=True)
    a = csr_matrix(
        (np.ones(x.size), (np.arange(x.size) // x.shape[1], keys)), shape=(len(x), len(unique))
    )
    return connected_components(a @ a.T, directed=False)[1]


def distribution(values, group, primary):
    n = 1 + int(np.max(group))
    size = np.bincount(group)
    rng = np.random.default_rng(86912)
    w = rng.multinomial(n, np.full(n, 1 / n), size=stats.REPEATS)
    norm = w @ size
    out = {}
    y = np.vstack([values[a][k] - values[b][k] for a, b, k in primary]).T
    sums = np.stack([np.bincount(group, weights=q) for q in y.T], axis=1)
    z = (w @ sums) / norm[:, None]
    tail = 0.025 / len(primary)
    lower, upper = np.quantile(z, [tail, 1 - tail], axis=0)
    for j, (a, b, k) in enumerate(primary):
        d = y[:, j]
        out.setdefault(a + "-" + b, {})[k] = dict(
            mean=float(d.mean()),
            lo=float(lower[j]),
            hi=float(upper[j]),
            median=float(np.median(d)),
            negative=int((d < 0).sum()),
            zero=int((d == 0).sum()),
            coverage=1.0 - 2 * tail,
        )
    return out


def compare(tag, d, items):
    bz = read(pair_chain.FILE)
    if tuple(bz["columns"]) != KEYS:
        raise ValueError("Wrong observation columns")
    caller = {str(e["right"]): q["uid"] for q in sp.rows() for e in q["items"]}
    male = {k: (r["uid"], a) for r in items for k, a in r["measurements"].items()}
    sources = []
    rows = []
    for p in d["pairs"]:
        code = str(p["bz"])
        data = {"bz": {k: q[code] for k, q in bz["events"].items()}}
        ids = [caller[code]]
        for m in ("low", "mid"):
            uid, x = male[str(p[m])]
            ids.append(uid)
            data[m] = x
        sources.append(ids)
        scores = {
            m + suffix: dict(zip(KEYS, x[k], strict=True))
            for m, x in data.items()
            for suffix, k in (
                ("", "mic"),
                ("Packed", "store"),
                ("105", "store105"),
                ("150", "store150"),
            )
        }
        rows.append(dict(uid=code, sp=p["sp"], part=p["onset"], scores=scores))
    arms = rows[0]["scores"]
    vals = {k: {m: np.array([row["scores"][k][m] for row in rows]) for m in KEYS} for k in arms}
    groups = blocks(sources)
    contrasts = distribution(vals, groups, PRIMARY)

    def means(ix):
        return {k: {m: float(a[ix].mean()) for m, a in x.items()} for k, x in vals.items()}

    per = {}
    for s in sorted(d["speakers"]):
        per[s] = means(np.array([r["sp"] == s for r in rows]))
    summary = means(slice(None))
    stats.export(
        NAME,
        rows,
        dict(
            count=len(rows),
            blocks=len(np.bincount(groups)),
            largest=int(np.max(np.bincount(groups))),
            version=tag,
            primary=PRIMARY,
            means=summary,
            by_speaker=per,
            contrasts=contrasts,
            pcm={r["uid"]: r["hashes"] for r in items},
        ),
    )
    for k, v in summary.items():
        print(k, *[round(v[m], 3) for m in KEYS[:5]])


def run(tag, workers, report):
    d = read(mm.INDEX)
    items = []
    for z in stream(
        spoken_test.one, [(r, tag, report, ROOT, measure) for r in d["items"]], workers
    ):
        items.append(z)
        if len(items) % 20 == 0:
            print(len(items), len(d["items"]), flush=True)
    compare(tag, d, items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
