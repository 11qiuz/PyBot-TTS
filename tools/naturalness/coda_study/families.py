"""W80b. Match TRAIN text pairs by rime family to test coda transfer."""

from __future__ import annotations
from collections import Counter, defaultdict
import argparse
import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read, digest, normalized
from ..articulation_study import rimes
from ..segment_study import gates, low, triples, duets
from . import study as st, trail

NAME = "families"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*trail.DEPS, NAME)
PAIRS = {"an": "a", "en": "e", "in": "i", "ian": "ie"}
FAMILY = {r: n for n, o in PAIRS.items() for r in (n, o)}


def tag(record=False):
    if gates.tag() != read(gates.INDEX)["version"]:
        raise ValueError("Control bank changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            low.INDEX,
            gates.INDEX,
            triples.INDEX,
            duets.INDEX,
            rimes.INDEX,
            train.LIST,
            train.BCAST / "manifest_broadcast.json",
            *(train.BANK / k / "units.npz" for k in ("male", "bz")),
        ),
    )


def exclude():
    blocked, seen = gates.excluded()
    for g in read(gates.INDEX)["groups"].values():
        for pair in g:
            for row in pair:
                blocked.add(row["uid"])
                seen.add(row["content"])
    return blocked, seen


def pool(bank, blocked, seen):
    male = bank == "male"
    items, ids = rimes.source(bank)
    records = train.registry()
    valid = {
        k: digest(normalized(records[k][-1])) for k in ids if k in records and k not in blocked
    }
    positions = {} if male else rimes.origins(ids)
    meta = (
        {
            q["id"]: q["syllables"]
            for q in read(train.BCAST / "manifest_broadcast.json")["utterances"]
        }
        if male
        else {}
    )
    groups = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(np.isin(items["final"], tuple(FAMILY))).tolist():
        r = items[i]
        u = f"SSB{r['uid']:08d}" if male else f"{r['uid']:06d}"
        if u not in valid or valid[u] in seen or int(r["tone"]) not in (1, 2, 3, 4):
            continue
        dur = int(r["end"] - r["start"])
        n = int(r["split"])
        if not (0 <= n < dur and 15 <= dur - n <= 80):
            continue
        if male:
            note = meta[u][int(r["syllable"])]
            if (note["onset"], note["f_split"], note["syl_end"] - note["syl_start"]) != (
                r["onset"],
                n,
                dur,
            ):
                raise ValueError("Initial mismatch")
            a = int(note["syl_start"])
        else:
            off, end = positions[u]
            a = int(r["start"]) - off
            if a < 0 or int(r["end"]) > end:
                raise ValueError("Word range")
        sp = records[u][0]
        onset, final = str(r["onset"]), str(r["final"])
        key = (sp, FAMILY[final], int(r["tone"]), bool(r["last"] or r["pause"] > 0), onset)
        groups[key][final].append(
            dict(
                uid=u,
                sp=sp,
                content=valid[u],
                index=i,
                onset=onset,
                rime=final,
                prev=str(r["prev_final"]),
                tone=key[2],
                start=bool(r["initial"] or r["prev_pause"] > 0),
                next=str(r["next_onset"]),
                end=bool(r["last"] or r["pause"] > 0),
                span=[a, a + n, a + dur],
                frames=n,
                body=dur - n,
            )
        )
    return groups


def candidates(bank, blocked, seen):
    for key, items in pool(bank, blocked, seen).items():
        family = key[1]
        for a in items[family]:
            for b in items.get(PAIRS[family], ()):
                delta = abs(a["body"] - b["body"])
                if (
                    delta > max(5, min(a["body"], b["body"]) * 0.2)
                    or a["content"] == b["content"]
                ):
                    continue
                loss = delta + 4 * (a["next"] != b["next"]) + (a["start"] != b["start"])
                score = (
                    family != "ian",
                    loss,
                    abs(a["frames"] - b["frames"]),
                    a["index"],
                    b["index"],
                )
                yield score, a, b


def create():
    blocked, seen = exclude()
    out = defaultdict(list)
    for bank in ("male", "bz"):
        for _, a, b in sorted(candidates(bank, blocked, seen), key=lambda x: x[0]):
            if seen.intersection((a["content"], b["content"])):
                continue
            if a["rime"] == "ian":
                name = "target_" + bank
            elif bank == "male":
                name = "male"
            else:
                name = "test" if int(digest("tail/" + a["uid"])[:6], 16) % 4 == 0 else "fit"
            k = name + "_" + a["rime"]
            if (
                len(out[k])
                >= {"fit": 280, "test": 95, "target_bz": 165, "target_male": 140, "male": 105}[
                    name
                ]
            ):
                continue
            for r in (a, b):
                rimes.annotate(r)
                seen.add(r["content"])
            out[k].append([a, b])
    rows = [r for g in out.values() for pair in g for r in pair]
    for n in ("content", "uid", "source"):
        if len({r[n] for r in rows}) != len(rows):
            raise ValueError("Repeated TRAIN source")
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.is_file():
            raise FileNotFoundError(INDEX)
        out = create()
        counts = {
            k: dict(
                n=len(g),
                speakers=dict(Counter(x["sp"] for x, y in g)),
                end=sum(x["end"] for x, y in g),
                exact=sum(x["body"] == y["body"] for x, y in g),
                following=sum(x["next"] == y["next"] for x, y in g),
                difference=5 * float(np.mean([x["body"] - y["body"] for x, y in g])),
            )
            for k, g in out.items()
        }
        st.preserve(INDEX, dict(version=h, groups=out, counts=counts))
        print({k: d["n"] for k, d in counts.items()})


if __name__ == "__main__":
    main()
