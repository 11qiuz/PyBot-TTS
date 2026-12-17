"""W69b. Matched ian/ie contexts. Never open recordings outside the old TRAIN registry."""

from __future__ import annotations
from collections import Counter, defaultdict
import argparse
from functools import lru_cache
import wave
import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.corpus import read, digest, fingerprint, normalized
from ..cyber_r52.corpus import SETS, lines
from ..phrase_study import corpus as texts
from . import study as st, clocks

NAME = "rimes"
INDEX = st.DOCS / (NAME + ".json")
CLOCK = st.DOCS / "clocks.json"
GROUPS = ("fit", "bz", "dental", "male")


def tag(record=False):
    return st.lock(NAME, (NAME, "clocks", "panel"), record, (CLOCK, train.LIST, *clocks.inputs()))


@lru_cache(maxsize=1)
def exclusion():
    if read(CLOCK)["version"] != clocks.tag():
        raise ValueError("Clock lock")
    rows = [r for name in SETS for r in lines(name)]
    forbidden = {r["uid"] for r in rows + train.inventory()}
    seen = {digest(normalized(r["text"])) for r in rows}
    seen.update(r["content"] for r in train.inventory())
    seen.update(digest(normalized(t)) for t in texts.TEXTS.values())
    seen.update((clocks.origin()["content"], digest("")))
    # Reject entire utterances supplying any syllable in any of the 145 phrases.
    t = clocks.bz()
    for k, h in read(CLOCK)["cases"].items():
        p = st.CACHE / "clocks" / (k + ".json")
        if fingerprint(p) != h:
            raise ValueError("Clock receipt")
        for w in read(p)["words"]:
            for z in ("head", "tail"):
                forbidden.add(f"{t['uid'][w[z]]:06d}")
    for u, (s, _, _, _, text) in train.registry().items():
        if u in forbidden:
            seen.add(digest(normalized(text)))
    return forbidden, seen


def source(bank):
    path = train.BANK / bank / "units.npz"
    if fingerprint(path) != train.PINS[bank]:
        raise ValueError("TRAIN metadata changed")
    with np.load(path, allow_pickle=False) as z:
        return z["tokens"], z["train_ids"].tolist()


def origins(ids):
    # Read only IDs and grid offsets. No spectral or glottal data.
    n = []
    for j in range(0, len(ids), 48):
        with np.load(train.BANK / "analysis" / f"bz_{j//48:04d}.npz", allow_pickle=False) as z:
            if str(z["version"]) != "p9-motion-1" or not np.array_equal(
                z["ids"], ids[j : j + 48]
            ):
                raise ValueError("Analysis order changed")
            dt = np.diff(z["offsets"])
            if z["offsets"][0] != 0 or len(dt) != len(z["ids"]) or np.any(dt <= 0):
                raise ValueError("Invalid utterance lengths")
            n.extend(dt.tolist())
    v = np.r_[0, np.cumsum(n)].tolist()
    return dict(zip(ids, zip(v[:-1], v[1:], strict=True), strict=True))


def pool(bank):
    t, ids = source(bank)
    banned, seen = exclusion()
    records = train.registry()
    male = bank == "male"
    positions = {} if male else origins(ids)
    meta = (
        {
            r["id"]: r["syllables"]
            for r in read(train.BCAST / "manifest_broadcast.json")["utterances"]
        }
        if male
        else {}
    )
    keep = {
        u
        for u in ids
        if u in records and u not in banned and digest(normalized(records[u][-1])) not in seen
    }
    has_td = np.isin(t["onset"], ("t", "d")) & np.isin(t["final"], ("ian", "ie"))
    marked = set(t["uid"][has_td].tolist())
    candidates = defaultdict(list)
    for i in np.flatnonzero(np.isin(t["final"], ("ian", "ie"))).tolist():
        q = t[i]
        uid = f"SSB{q['uid']:08d}" if male else f"{q['uid']:06d}"
        if uid not in keep or int(q["tone"]) not in (1, 2, 3, 4):
            continue
        if male:
            group = "male"
        elif int(q["uid"]) in marked:
            if not has_td[i]:
                continue
            group = "dental"
        else:
            group = "bz" if int(digest("w69b/" + uid)[:5], 16) % 4 == 0 else "fit"
        size = int(q["end"] - q["start"])
        cut = int(q["split"])
        skip = size - cut
        if not 12 <= skip <= 82 or not 0 <= cut < size:
            continue
        if male:
            d = meta[uid][int(q["syllable"])]
            if (d["onset"], d["f_split"], d["syl_end"] - d["syl_start"]) != (
                str(q["onset"]),
                cut,
                size,
            ):
                raise ValueError("Grid alignment changed")
            left = int(d["syl_start"])
        else:
            off, end = positions[uid]
            left = int(q["start"]) - off
            if q["end"] > end:
                raise ValueError("Out of bounds " + uid)
        if left < 0:
            raise ValueError("Invalid frame")
        sp, _, _, _, text = records[uid]
        key = (group, sp, str(q["onset"]), int(q["tone"]), bool(q["last"] or q["pause"] > 0))
        row = dict(
            uid=uid,
            sp=sp,
            content=digest(normalized(text)),
            index=i,
            span=[left, left + cut, left + size],
            onset=key[2],
            tone=key[3],
            released=key[4],
            rime=str(q["final"]),
            nxt=str(q["next_onset"]),
            syll=int(q["syllable"]),
            brk=int(q["break"]),
            dt=skip,
        )
        candidates[key].append(row)
    return candidates


def edges(g):
    for key in sorted(g):
        z = g[key]
        for x in (a for a in z if a["rime"] == "ie"):
            for y in z:
                if y["rime"] != "ian" or y["content"] == x["content"]:
                    continue
                delta = abs(y["dt"] - x["dt"])
                if delta > max(6, min(y["dt"], x["dt"]) * 0.22):
                    continue
                loss = delta + 3 * (x["nxt"] != y["nxt"]) + int(x["brk"] != y["brk"])
                yield (loss, y["index"], x["index"]), key[0], y, x


def select():
    seen = set()
    pairs = {k: [] for k in GROUPS}
    for bank in ("male", "bz"):
        for _, group, y, x in sorted(edges(pool(bank)), key=lambda r: r[0]):
            if len(pairs[group]) >= 800 or seen.intersection((x["content"], y["content"])):
                continue
            seen.update((x["content"], y["content"]))
            pairs[group].append([y, x])
    return pairs


def annotate(r):
    sp, path, start, stop, text = train.registry()[r["uid"]]
    if (
        path.resolve() != path
        or not path.is_relative_to(train.REPO)
        or sp != r["sp"]
        or digest(normalized(text)) != r["content"]
    ):
        raise ValueError("Bad source")
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        n = (w.getnframes() if stop is None else stop) - start
        if rate not in (24000, 48000) or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("Audio format")
    r.update(n=(n * 24000 + rate - 1) // rate, source=fingerprint(path))
    if (r["span"][-1] - 1) * 120 > r["n"]:
        raise ValueError("No such ending " + r["uid"])


def summary(pairs):
    out = {}
    for group, g in pairs.items():
        if not g:
            raise ValueError("No cases for " + group)
        out[group] = dict(
            n=len(g),
            speaker=dict(Counter(y["sp"] for y, x in g)),
            onset=dict(Counter(y["onset"] for y, x in g)),
            paused=sum(y["released"] for y, x in g),
            same_next=sum(y["nxt"] == x["nxt"] for y, x in g),
            same_length=sum(y["dt"] == x["dt"] for y, x in g),
            gap_ms=5 * float(np.mean([y["dt"] - x["dt"] for y, x in g])),
            abs_ms=5 * float(np.mean([abs(y["dt"] - x["dt"]) for y, x in g])),
        )
    return out


def create():
    pairs = select()
    rows = [x for g in pairs.values() for p in g for x in p]
    for x in rows:
        annotate(x)
    for k in ("uid", "source", "content"):
        if len(set(x[k] for x in rows)) != len(rows):
            raise ValueError("Repeated " + k)
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        g = create()
        d = dict(version=h, pins=train.PINS, counts=summary(g), pairs=g)
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        st.preserve(INDEX, d)
        print(d["counts"])


if __name__ == "__main__":
    main()
