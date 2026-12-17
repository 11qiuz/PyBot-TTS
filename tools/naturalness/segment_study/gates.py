"""W78a. Mandarin unaspirated stop against lateral and labial, within rime and tone."""

from __future__ import annotations
from collections import Counter, defaultdict
import argparse
import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read, digest, normalized
from ..articulation_study import rimes
from . import study as st, low, triples, duets

NAME = "gates"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*low.DEPS, NAME)
OTHERS = ("l", "b")
FRONT = ("i", "ie", "ian")


def tag(record=False):
    if low.tag() != read(low.INDEX)["version"]:
        raise ValueError("Control bank changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            low.INDEX,
            triples.INDEX,
            duets.INDEX,
            rimes.INDEX,
            train.LIST,
            train.BCAST / "manifest_broadcast.json",
            *(train.BANK / k / "units.npz" for k in ("male", "bz")),
        ),
    )


def excluded():
    blocked, seen = triples.exclusions()
    types = rimes.clocks.bz()
    for u, row in low.ROWS.items():
        seen.add(digest(normalized(row["text"])))
        for sp in st.SP:
            z = low.load(sp, u)
            for w in z.words:
                for k in ("head", "tail"):
                    blocked.add(f"{types[w[k]]['uid']:06d}")
    blocked.update(low.inventory())
    for key, (*_, text) in train.registry().items():
        if key in blocked:
            seen.add(digest(normalized(text)))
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
    for i in np.flatnonzero(np.isin(items["onset"], ("d", *OTHERS))).tolist():
        r = items[i]
        u = f"SSB{r['uid']:08d}" if male else f"{r['uid']:06d}"
        if u not in valid or valid[u] in seen or int(r["tone"]) not in (1, 2, 3, 4):
            continue
        dur = int(r["end"] - r["start"])
        n = int(r["split"])
        if not (3 <= n <= 29 and 10 <= dur - n <= 76):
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
        key = (sp, final, int(r["tone"]), bool(r["initial"] or r["prev_pause"] > 0))
        groups[key][onset].append(
            dict(
                uid=u,
                sp=sp,
                content=valid[u],
                index=i,
                onset=onset,
                rime=final,
                prev=str(r["prev_final"]),
                tone=key[2],
                start=key[3],
                next=str(r["next_onset"]),
                end=bool(r["last"] or r["pause"] > 0),
                span=[a, a + n, a + dur],
                frames=n,
                body=dur - n,
            )
        )
    return groups


def candidates(groups):
    for key, t in groups.items():
        if "d" not in t:
            continue
        for letter in OTHERS:
            for b in t.get(letter, ()):
                for a in t["d"]:
                    if a["content"] == b["content"]:
                        continue
                    distance = abs(a["frames"] - b["frames"])
                    if distance > 7:
                        continue
                    loss = (
                        distance * 3
                        + abs(a["body"] - b["body"])
                        + 5 * (a["prev"] != b["prev"])
                        + 3 * (a["end"] != b["end"])
                    )
                    yield (key[1] not in FRONT, loss, a["index"], b["index"]), a, b


def create():
    blocked, seen = excluded()
    out = defaultdict(list)
    for bank in ("male", "bz"):
        it = candidates(pool(bank, blocked, seen))
        for _, a, b in sorted(it, key=lambda x: x[0]):
            if {a["content"], b["content"]} & seen:
                continue
            if bank == "male":
                name = "male"
            elif a["rime"] in FRONT:
                name = "front"
            else:
                name = "test" if int(digest("gate/" + a["uid"])[:6], 16) % 4 == 0 else "fit"
            key = name + "_" + b["onset"]
            if len(out[key]) >= dict(fit=260, test=110, front=150, male=165)[name]:
                continue
            for r in (a, b):
                rimes.annotate(r)
                seen.add(r["content"])
            out[key].append([a, b])
    rows = [r for v in out.values() for pair in v for r in pair]
    for name in ("uid", "content", "source"):
        if len(set(r[name] for r in rows)) != len(rows):
            raise ValueError("Repeated source")
    return dict(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        groups = create()
        counts = {
            k: dict(
                n=len(g),
                sp=dict(Counter(x["sp"] for x, y in g)),
                rime=dict(Counter(x["rime"] for x, y in g)),
                equal=sum(x["frames"] == y["frames"] for x, y in g),
                inside=sum(not x["start"] for x, y in g),
                ms=5 * np.mean([[x["frames"], y["frames"]] for x, y in g], 0),
            )
            for k, g in groups.items()
        }
        for d in counts.values():
            d["ms"] = d["ms"].tolist()
        st.preserve(INDEX, dict(version=h, groups=groups, counts=counts))
        print({k: d["n"] for k, d in counts.items()})


if __name__ == "__main__":
    main()
