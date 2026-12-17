"""W32a. Trace phonetic handoffs back to their training coordinates."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics.corpus import BZ, save, read, fingerprint
from ..zh_p9_clone.predictors import uninterrupted
from ..zh_p9_trajectory_index import Voice, VOICE
from . import interband as ib, matching, extended, corpus

INDEX = corpus.DOCS / "source-pairs.json"


@lru_cache(maxsize=1)
def voice():
    return Voice()


def path(code):
    if not len(code) == 6 or not code.isdigit():
        raise ValueError("Invalid training key")
    return BZ / (code + ".wav")


def table():
    v = voice()
    roots = VOICE.parent / "analysis"
    origin = []
    for j in range(0, len(v.train_ids), 48):
        p = roots / f"bz_{j//48:04d}.npz"
        with np.load(p, allow_pickle=False) as z:
            if str(z["version"]) != "p9-motion-1" or not np.array_equal(
                z["ids"], v.train_ids[j : j + 48]
            ):
                raise ValueError("Analysis order changed")
            offsets = z["offsets"]
            if (
                offsets[0] != 0
                or len(offsets) != len(z["ids"]) + 1
                or np.any(np.diff(offsets) <= 0)
            ):
                raise ValueError("Inconsistent offsets")
            origin.extend(np.diff(offsets).tolist())
    if sum(origin) != len(v.frames):
        raise ValueError("Training grid changed")
    pos = np.r_[0, np.cumsum(origin)]
    return {k: (int(a), int(b)) for k, a, b in zip(v.train_ids, pos[:-1], pos[1:], strict=True)}


def build():
    v = voice()
    t = v.tokens
    left = uninterrupted(t)
    data = table()
    utterances = {}
    other = []
    for r in matching.train_rows():
        w, _ = extended.plan(r)
        for i in ib.syllables(w):
            a = w[i - 1]["tail"]
            b = w[i]["head"]
            arg = [r["uid"], int(i)]
            if str(t["onset"][b]) != w[i]["onset"]:
                raise ValueError("Unexpected fallback")
            if a + 1 != b or not left[a]:
                other.append(arg)
                continue
            code = f"{t['uid'][b]:06d}"
            lo, hi = data[code]
            if code not in utterances:
                p = path(code)
                if p.resolve() != p:
                    raise ValueError("Unexpected recording location")
                utterances[code] = dict(
                    uid="bz_" + code,
                    key=code,
                    source=fingerprint(p),
                    sp="bz",
                    part="train",
                    seed=3145 + int(code),
                    start=lo,
                    end=hi,
                    items={},
                )

            def section(j):
                start = int(t["start"][j]) - lo
                end = int(t["end"][j]) - lo
                if not 0 <= start < end <= hi - lo:
                    raise ValueError("Outside source")
                return [start, start + int(t["split"][j]), end]

            event = utterances[code]["items"].setdefault(
                str(b),
                dict(left=a, right=b, onset=w[i]["onset"], span=[section(a), section(b)], uses=[]),
            )
            event["uses"].append(arg)
    rows = []
    for code in sorted(utterances):
        r = utterances[code]
        r["items"] = list(r["items"].values())
        rows.append(r)
    return dict(
        train_split=v.meta["split_sha256"],
        indexed=len(v.tokens),
        train=len(v.train_ids),
        count=len(rows),
        pairs=sum(len(r["items"]) for r in rows),
        uses=sum(len(e["uses"]) for r in rows for e in r["items"]),
        other=other,
        items=rows,
    )


def rows():
    return read(INDEX)["items"]


if __name__ == "__main__":
    data = build()
    if not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Changed locations")
    print(*(data[k] for k in ("train", "count", "pairs", "uses")), len(data["other"]))
