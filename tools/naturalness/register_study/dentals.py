"""Continuous /t/ and /d/ from five existing P9 male TRAIN banks, and the actual BZ donor."""

from __future__ import annotations
from collections import Counter
import argparse
import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read, save, fingerprint, digest, normalized
from ..zh_p9_clone.predictors import uninterrupted
from . import matched_men as mm, source_pairs as sp, corpus, extended

INDEX = corpus.DOCS / "dentals.json"


def selected():
    bank = mm.bank()
    t = bank.tokens
    registry = train.registry()
    old = {r["uid"] for r in train.inventory()}
    permitted = set(registry) - old
    allowed = [int(k[3:]) for k in bank.train_ids if k in permitted]
    mask = (
        np.r_[False, uninterrupted(t)]
        & np.isin(t["uid"], allowed)
        & np.isin(t["onset"], ["t", "d"])
    )
    lookup = {r["id"]: r for r in read(train.BCAST / "manifest_broadcast.json")["utterances"]}
    groups = {}
    for j in np.flatnonzero(mask).tolist():
        uid = mm.key(t, j)
        s, path, a, b, text = registry[uid]
        if uid not in groups:
            groups[uid] = dict(
                uid=uid,
                sp=s,
                source=fingerprint(path),
                n=b - a,
                content=digest(normalized(text)),
                items=[],
            )

        def span(ix):
            d = lookup[uid]["syllables"][int(t["syllable"][ix])]
            if (str(t["onset"][ix]), int(t["split"][ix]), int(t["end"][ix] - t["start"][ix])) != (
                d["onset"],
                d["f_split"],
                d["syl_end"] - d["syl_start"],
            ):
                raise ValueError("Unmatched annotation")
            return [d["syl_start"], d["syl_start"] + d["f_split"], d["syl_end"]]

        spans = [span(j - 1), span(j)]
        if spans[0][-1] != spans[1][0]:
            raise ValueError("No continuous transition")
        groups[uid]["items"].append(
            dict(
                index=j,
                onset=str(t["onset"][j]),
                rime=str(t["final"][j]),
                tone=int(t["tone"][j]),
                spans=spans,
            )
        )
    return [groups[k] for k in sorted(groups)]


def donor():
    r = corpus.rows("probe", "welt")[2]
    w, b = extended.plan(r)
    x = w[17]
    y = w[16]
    v = sp.voice()
    if (y["tail"] + 1, x["head"], x["pinyin"], x["rime"]) != (29642, 29642, "tian1", "ian"):
        raise ValueError("Different source")
    code = f'{v.tokens["uid"][29642]:06d}'
    uid = {z["uid"] for z in train.inventory()}
    if code not in train.registry() or code in uid:
        raise ValueError("Disallowed source")
    a, h = sp.table()[code]

    def span(k):
        t = v.tokens[k]
        lft = int(t["start"]) - a
        if int(t["uid"]) != int(code):
            raise ValueError("No adjacent source")
        return [lft, lft + int(t["split"]), int(t["end"]) - a]

    spans = [span(29641), span(29642)]
    if spans[0][-1] != spans[1][0]:
        raise ValueError("Discontinuous donor")
    return dict(
        uid="bz_" + code,
        key=code,
        source=fingerprint(sp.path(code)),
        seed=r["seed"],
        start=a,
        end=h,
        spans=spans,
    )


def build():
    data = selected()
    raw = [x for d in data for x in d["items"]]
    if len(set(d["source"] for d in data)) != len(data):
        raise ValueError("Repeated audio")
    other = {r["source"] for r in corpus.rows() + extended.rows() + train.inventory()}
    if other & {d["source"] for d in data}:
        raise ValueError("Split overlap")
    return dict(
        files=len(data),
        n=len(raw),
        counts=dict(Counter(x["onset"] for x in raw)),
        ian=dict(Counter(x["onset"] for x in raw if x["rime"] == "ian")),
        donor=donor(),
        items=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    d = build()
    if not a.check and not INDEX.exists():
        save(INDEX, d)
    if d != read(INDEX):
        raise ValueError("Changed ledger")
    print({k: v for k, v in d.items() if k != "items"})
