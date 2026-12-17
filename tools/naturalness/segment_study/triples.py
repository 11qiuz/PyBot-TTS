"""W76a. Independent matched ie / i / ian triplets from the approved TRAIN index."""

from __future__ import annotations
from collections import Counter, defaultdict
import argparse
import json
import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read, fingerprint, digest, normalized
from ..articulation_study import cards, rimes
from . import study as st, material as ma

NAME = "triples"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*ma.DEPS, NAME)
RIMES = ("ie", "i", "ian")
PARTS = ("fit", "other", "dental", "male")


def tag(record=False):
    if ma.tag() != read(ma.INDEX)["version"] or rimes.tag() != read(rimes.INDEX)["version"]:
        raise ValueError("Changed data source")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            ma.INDEX,
            rimes.INDEX,
            cards.INDEX,
            rimes.CLOCK,
            train.LIST,
            train.BCAST / "manifest_broadcast.json",
            *(train.BANK / k / "units.npz" for k in ("male", "bz")),
        ),
    )


def exclusions():
    blocked, seen = rimes.exclusion()
    blocked = set(blocked)
    seen = set(seen)
    for group in read(rimes.INDEX)["pairs"].values():
        for pair in group:
            for r in pair:
                blocked.add(r["uid"])
                seen.add(r["content"])
    # Read selection IDs only. Even held-out audio is not needed here.
    tokens, _ = rimes.source("bz")
    selected = set()
    for path, meta in ((cards.file, read(cards.INDEX)["cases"]), (ma.file, ma.info())):
        for key, r in meta.items():
            sp, uid = key.split("_", 1)
            p = path(sp, uid)
            if fingerprint(p) != r["file"]:
                raise ValueError("Changed selection")
            seen.add(digest(normalized(r["text"])))
            with np.load(p, allow_pickle=False) as f:
                for w in json.loads(str(f["words"])):
                    selected.update((w["head"], w["tail"]))
    for i in selected:
        blocked.add(f"{tokens[i]['uid']:06d}")
    for key, (*_, text) in train.registry().items():
        if key in blocked:
            seen.add(digest(normalized(text)))
    return blocked, seen


def pool(bank, blocked, seen):
    t, ids = rimes.source(bank)
    male = bank == "male"
    records = train.registry()
    permitted = {
        u: digest(normalized(records[u][-1])) for u in ids if u in records and u not in blocked
    }
    positions = {} if male else rimes.origins(ids)
    meta = (
        {
            r["id"]: r["syllables"]
            for r in read(train.BCAST / "manifest_broadcast.json")["utterances"]
        }
        if male
        else {}
    )
    candidates = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(np.isin(t["final"], RIMES)).tolist():
        r = t[i]
        u = f"SSB{r['uid']:08d}" if male else f"{r['uid']:06d}"
        if u not in permitted or permitted[u] in seen or int(r["tone"]) not in (1, 2, 3, 4):
            continue
        total = int(r["end"] - r["start"])
        onset = int(r["split"])
        span = total - onset
        if not 12 <= span <= 82 or not 0 <= onset < total:
            continue
        if male:
            note = meta[u][int(r["syllable"])]
            if (note["onset"], note["f_split"], note["syl_end"] - note["syl_start"]) != (
                r["onset"],
                onset,
                total,
            ):
                raise ValueError("Grid changed")
            left = int(note["syl_start"])
        else:
            off, right = positions[u]
            left = int(r["start"]) - off
            if int(r["end"]) > right:
                raise ValueError("Sentence overflow")
        if left < 0:
            raise ValueError("Negative timing")
        sp = records[u][0]
        key = (sp, str(r["onset"]), int(r["tone"]), bool(r["last"] or r["pause"] > 0))
        name = str(r["final"])
        candidates[key][name].append(
            dict(
                uid=u,
                sp=sp,
                content=permitted[u],
                index=i,
                dt=span,
                rime=name,
                onset=key[1],
                tone=key[2],
                released=key[3],
                nxt=str(r["next_onset"]),
                brk=int(r["break"]),
                span=[left, left + onset, left + total],
                syll=int(r["syllable"]),
            )
        )
    return candidates


def edges(pool):
    def cost(x, y):
        return abs(x["dt"] - y["dt"]) + 3 * (x["nxt"] != y["nxt"]) + int(x["brk"] != y["brk"])

    for key, g in sorted(pool.items()):
        if any(k not in g for k in RIMES):
            continue
        for x in g["ie"]:

            def near(name):
                return sorted(
                    [
                        y
                        for y in g[name]
                        if x["content"] != y["content"]
                        and abs(x["dt"] - y["dt"]) <= max(7, 0.25 * min(y["dt"], x["dt"]))
                    ],
                    key=lambda y: (cost(x, y), y["index"]),
                )[:7]

            left, right = near("i"), near("ian")
            for y in left:
                for z in right:
                    if y["content"] == z["content"]:
                        continue
                    price = cost(x, y) + cost(x, z) + 0.5 * cost(y, z)
                    yield (
                        0 if key[1] in ("d", "t") else 1,
                        price,
                        x["index"],
                        y["index"],
                        z["index"],
                    ), (x, y, z)


def select():
    blocked, seen = exclusions()
    groups = {k: [] for k in PARTS}
    for bank in ("male", "bz"):
        for _, rows in sorted(edges(pool(bank, blocked, seen)), key=lambda p: p[0]):
            if any(r["content"] in seen for r in rows):
                continue
            g = rows[0]
            if bank == "male":
                key = "male"
            elif g["onset"] in ("t", "d"):
                key = "dental"
            else:
                key = "other" if int(digest("w76/" + g["content"])[:5], 16) % 4 == 0 else "fit"
            if len(groups[key]) >= 650:
                continue
            seen.update(r["content"] for r in rows)
            groups[key].append(list(rows))
    return groups


def summary(groups):
    rows = [r for g in groups.values() for triple in g for r in triple]
    for r in rows:
        rimes.annotate(r)
    for k in ("uid", "content", "source"):
        if len(set(r[k] for r in rows)) != len(rows):
            raise ValueError("Duplicate " + k)
    out = {}
    for k, g in groups.items():
        out[k] = dict(
            n=len(g),
            onset=dict(Counter(p[0]["onset"] for p in g)),
            equality=sum(len({x["dt"] for x in p}) == 1 for p in g),
            mean_ms=(
                (np.mean([[x["dt"] for x in p] for p in g], axis=0) * 5.0).tolist() if g else []
            ),
            speakers=dict(Counter(p[0]["sp"] for p in g)),
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        g = select()
        counts = summary(g)
        st.preserve(INDEX, dict(version=h, groups=g, counts=counts))
        print(counts)


if __name__ == "__main__":
    main()
