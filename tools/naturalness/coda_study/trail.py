"""W80a. Track binary support and its end through both released text paths."""

from __future__ import annotations
from collections import defaultdict

import numpy as np
from ..c0_dynamics.corpus import read
from ..segment_study import material as ma, low
from . import study as st, panel

NAME = "trail"
INDEX = st.DOCS / (NAME + ".json")
DEPS = ("panel", NAME)
CASES = tuple((s, u) for s in st.SP for u in (*ma.CASES, *low.ROWS))
CLOCKS = dict(r52="r52grid", moving="spans")


def tag(record=False):
    if ma.tag() != read(ma.INDEX)["version"]:
        raise ValueError("Text path drift")
    return st.lock(NAME, DEPS, record, (ma.INDEX, low.INDEX))


def data(sp, u):
    if u in low.ROWS:
        return low.load(sp, u), low.ROWS[u]
    return ma.load(sp, u), ma.CASES[u]


def flags(v):
    ix = np.flatnonzero(v)
    first = int(ix[0]) if len(ix) else 0
    end = int(ix[-1]) + 1 if len(ix) else 0
    return dict(
        rime=len(v) * 5,
        front=first * 5,
        back=(len(v) - end) * 5,
        holes=(end - first - len(ix)) * 5,
        n=len(ix) * 5,
        frac=len(ix) / len(v),
    )


def band(c, x, y):
    d = flags(c.voiced[x:y])
    ix = np.flatnonzero(c.voiced[x:y]) + x
    if len(ix):
        r = ix[-max(1, len(ix) // 4) :]
        d.update(bap=float(np.mean(c.bap[r, 0])), hz=float(np.median(c.f0_hz[r])))
    return d


def test(sp, u):
    z, row = data(sp, u)
    k = row["index"]
    a, x, y = map(int, z.data["grid"][k])
    w = z.words[k]
    post = k + 1 == len(z.words) or z.data["grid"][k + 1, 0] > y + 4
    result = {}
    for s in ma.STEPS:
        _, b, e = z.data[CLOCKS.get(s, "grid")][k]
        result[s] = band(z.fields[s], b, e)
    raw, pre = [z.fields[s].voiced[x:y] for s in ("blend", "pre")]
    if np.any(pre & ~raw):
        raise ValueError("Added voicing")
    lost = np.flatnonzero(raw & ~pre)
    return dict(
        letter=w["hanzi"],
        rime=w["rime"],
        end=bool(post),
        tail=w["tail"],
        stages=result,
        cut=len(lost) * 5,
        start_cut=result["pre"]["front"] - result["blend"]["front"],
        end_cut=result["pre"]["back"] - result["blend"]["back"],
        kept=int(np.sum(pre)) * 5,
    )


def layout(rows):
    for r in rows:
        if r["uid"].startswith("t_0_"):
            group = "cards"
        elif r["uid"].startswith("t_"):
            group = "end" if r["end"] else "mid"
        elif r["uid"].startswith("low_"):
            group = "low"
        else:
            group = "other"
        yield r["sp"] + "_" + group, r
        yield r["sp"] + "_all", r
        if r["rime"] in ("ian", "ie", "i"):
            yield r["sp"] + "_" + r["rime"] + ("_end" if r["end"] else "_mid"), r


def summary(rows):
    groups = defaultdict(list)
    for name, r in layout(rows):
        groups[name].append(r)
    out = {}
    for key, g in groups.items():
        stats = {}
        for s in ma.STEPS:
            cols = [r["stages"][s] for r in g]
            stats[s] = {k: float(np.mean([d[k] for d in cols])) for k in flags([True])}
        duration = np.array([r["cut"] for r in g])
        back = np.array([r["end_cut"] for r in g])
        out[key] = dict(
            total=len(g),
            tails=len({r["tail"] for r in g}),
            cut=int(np.sum(duration > 0)),
            ms=float(duration.mean()),
            back_ms=float(back.mean()),
            part=float(back.sum() / max(1, duration.sum())),
            end_count=int(np.sum(back > 0)),
            stages=stats,
        )
    return dict(groups=out)


def show(q):
    for s in st.SP:
        for label in ["cards", "end", "mid", "all"]:
            k = s + "_" + label
            d = q["groups"][k]
            print(
                k,
                d["cut"],
                d["total"],
                round(d["ms"], 2),
                round(d["part"], 2),
                [round(d["stages"][t]["back"]) for t in ma.STEPS],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
