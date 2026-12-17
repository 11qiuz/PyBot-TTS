"""W32c. Match unbroken obstruent transitions by onset, then register in each male voice."""

from __future__ import annotations
from functools import lru_cache
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read, save, digest, fingerprint, normalized
from ..zh_p9_trajectory_index import Voice
from ..zh_p9_clone.predictors import uninterrupted
from . import source_pairs as sp, corpus

INDEX = corpus.DOCS / "matched-men.json"


@lru_cache(maxsize=1)
def bank():
    return Voice(train.BANK / "male")


def key(t, j):
    return "SSB" + str(int(t["uid"][j])).zfill(8)


def notes(v, ids):
    t = v.tokens
    result = []
    for i in ids:
        p = t[i - 1]
        q = t[i]
        f = v.frames["pitch"][p["start"] + p["split"] : q["end"]].astype(float)
        result.append(float(np.median(f[f > 60])) if np.count_nonzero(f > 60) >= 6 else np.nan)
    return np.array(result)


def space():
    v = bank()
    t = v.tokens
    old = {r["uid"] for r in train.inventory()}
    ok = set(train.registry()) - old
    uids = {int(k[3:]) for k in v.train_ids if k in ok}
    eligible = np.r_[False, uninterrupted(t)] & np.isin(t["uid"], list(uids))
    sib = np.isin(t["onset"], "z c s zh ch sh j q x".split())
    ids = np.flatnonzero(eligible & sib)
    hz = notes(v, ids)
    bz = [p["right"] for row in sp.rows() if row["key"] in ok for p in row["items"]]
    return ids, hz, np.array(bz)


def assignment(a, b):
    """Balanced matching without replacement. Unmatched rows are retained in the ledger."""
    if not len(a) or not len(b):
        return {}

    def dist(p, q):
        def cat(name):
            return (p[name][:, None] != q[name][None, :]).astype(float)

        def diff(n):
            return n(p).astype(float)[:, None] - n(q).astype(float)[None, :]

        def width(t):
            return t["end"] - t["start"] - t["split"]

        def left(t):
            return t["split"]

        return (
            1.48 * cat("final")
            + 1.18 * cat("prev_final")
            + 0.39 * cat("tone")
            + 0.35 * cat("prev_tone")
            + 0.28 * cat("last")
            + 0.42 * np.minimum(abs(diff(width)) / 10.0, 2.0)
            + 0.70 * np.minimum(abs(diff(left)) / 6.0, 2.0)
        )

    x = dist(a, b)
    i, j = linear_sum_assignment(x)
    return {int(u): int(v) for u, v in zip(i, j, strict=True)}


def pairs(ids, f, bz):
    t = bank().tokens
    b = sp.voice().tokens
    low = ids[(f >= 78.0) & (f < 125.0)]
    mid = ids[(f >= 137.0) & (f < 166.0)]
    out = []
    for onset in sorted(set(b["onset"][bz])):
        left = bz[b["onset"][bz] == onset]
        candidates = low[t["onset"][low] == onset]
        il = assignment(b[left], t[candidates])
        high = mid[t["onset"][mid] == onset]
        for s in sorted(set(t["uid"][candidates] // 10000)):
            first = [
                (left[i], candidates[j])
                for i, j in il.items()
                if int(t["uid"][candidates[j]]) // 10000 == s
            ]
            if not first:
                continue
            avail = high[t["uid"][high] // 10000 == s]
            alt = np.array([j for i, j in first])
            im = assignment(t[alt], t[avail])
            for i, j in im.items():
                x, y = first[i]
                z = avail[j]
                if t["onset"][y] != t["onset"][z] or key(t, y)[:7] != key(t, z)[:7]:
                    raise ValueError("Unbalanced onset or speaker")
                out.append(
                    dict(bz=int(x), low=int(y), mid=int(z), sp=key(t, y)[:7], onset=str(onset))
                )
    out.sort(key=lambda r: r["bz"])
    if any(len({r[k] for r in out}) != len(out) for k in ("bz", "low", "mid")):
        raise ValueError("Repeated source")
    return out


def selected(items, hz):
    t = bank().tokens
    d = read(train.BCAST / "manifest_broadcast.json")
    labels = {r["id"]: r for r in d["utterances"]}
    registry = train.registry()
    utterances = {}
    for triple in items:
        for name in ("low", "mid"):
            j = triple[name]
            uid = key(t, j)
            s, p, a, b, txt = registry[uid]
            if uid not in utterances:
                utterances[uid] = dict(
                    uid=uid,
                    part="train",
                    sp=s,
                    source=fingerprint(p),
                    seed=3365 + int(uid[3:]),
                    n=b - a,
                    content=digest(normalized(txt)),
                    items=[],
                )
            raw = labels[uid]["syllables"]

            def span(i):
                u = raw[int(t["syllable"][i])]
                if (
                    str(t["onset"][i]) != u["onset"]
                    or t["end"][i] - t["start"][i] != u["syl_end"] - u["syl_start"]
                    or t["split"][i] != u["f_split"]
                ):
                    raise ValueError("Unexpected annotation")
                return [u["syl_start"], u["syl_start"] + u["f_split"], u["syl_end"]]

            span2 = [span(j - 1), span(j)]
            if span2[0][-1] != span2[1][0]:
                raise ValueError("Noncontiguous pair")
            at = int(t["start"][j]) - span2[1][0]
            if "start" in utterances[uid] and at != utterances[uid]["start"]:
                raise ValueError("Changed timebase")
            utterances[uid]["start"] = at
            utterances[uid]["items"].append(
                dict(span=span2, right=j, onset=triple["onset"], hz=hz[j])
            )
    return [utterances[k] for k in sorted(utterances)]


def build():
    ids, hz, bz = space()
    ledger = pairs(ids, hz, bz)
    if len(ledger) < 200:
        raise ValueError("Low overlap with the selected anchors")
    note = dict(zip(ids, hz.tolist(), strict=True))
    rows = selected(ledger, note)
    t = bank().tokens

    def agree(k):
        return float(np.mean([t[k][p["low"]] == t[k][p["mid"]] for p in ledger]))

    return dict(
        candidates=len(ids),
        usable=int(np.isfinite(hz).sum()),
        below={str(k): int((hz < k).sum()) for k in (100, 105, 110, 115, 120, 125, 130, 135)},
        anchors=len(bz),
        matched=len(ledger),
        sources=len(rows),
        skipped=sorted(set(bz.tolist()) - {q["bz"] for q in ledger}),
        speakers=dict(Counter(q["sp"] for q in ledger)),
        phones=dict(Counter(q["onset"] for q in ledger)),
        agree={k: agree(k) for k in ("onset", "final", "prev_final", "tone", "prev_tone")},
        register={m: float(np.mean([note[p[m]] for p in ledger])) for m in ("low", "mid")},
        pairs=ledger,
        items=rows,
    )


if __name__ == "__main__":
    d = build()
    if not INDEX.exists():
        save(INDEX, d)
    if read(INDEX) != d:
        raise ValueError("Changed pairs")
    print({k: v for k, v in d.items() if k not in ("items", "pairs", "skipped")})
