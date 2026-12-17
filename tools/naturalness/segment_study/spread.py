"""W76e. Where does the medial contrast disappear in ordinary text synthesis?"""

from __future__ import annotations
import numpy as np
from ..c0_dynamics import excitation as xc
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import study as st, panel, material as ma, low, support, sustain, exchange, vowel

NAME = "spread"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*support.DEPS, *low.DEPS, NAME)
CARRIERS = {
    "cards": [0],
    "other": [1, 2, 3, 4, 5, 6, 7],
    "mid": [2, 3, 4, 6],
    "end": [1, 5, 7],
    "solo": [8],
}
PHONES = ("ian", "ie", "i")
FIELDS = (
    "ie_path",
    "ie_motion",
    "ie_middle",
    "ie_late",
    "ie_pole",
    "ie_open",
    "ie_increase",
    "peak",
    "time",
    "middle",
    "prepeak",
    "voice_ms",
    "nucleus",
    "lead",
    "vowel_early",
)


def code(j, i):
    if i >= 4:
        return f"low_{j}_{i-4}"
    return f"t_{j}_{i}" if j != 8 else "solo_" + str(i)


CASES = tuple((s, code(j, i)) for s in st.SP for j in range(9) for i in range(6))


def tag(record=False):
    if low.tag() != read(low.INDEX)["version"] or support.tag() != read(support.INDEX)["version"]:
        raise ValueError("Prior changed")
    return st.lock(NAME, DEPS, record, (low.INDEX, ma.INDEX, support.INDEX, vowel.INDEX))


def take(sp, u):
    src = low if u in low.ROWS else ma
    return src.load(sp, u), (low.samples() if src is low else ma.info())[st.key(sp, u)]


def inspect(y, c, span):
    a, b = map(int, span[1:])
    ids = np.flatnonzero(c.voiced[a:b]) + a
    w = vowel.measure(y, span)
    db = np.asarray(w["aperture"])
    x = np.asarray(vowel.meter.TIMES)
    # Soft timing of the opening cue relative to the energy centroid.
    e = y[a * HOP : b * HOP].astype(float) ** 2
    center = np.average((np.arange(len(e)) + 0.5) / len(e), weights=e)
    crest = np.average(x, weights=np.exp((db - db.max()) / 3))
    w.update(
        time=float(crest),
        peak=float(max(db)),
        middle=float(db[2:5].mean()),
        prepeak=float(max(db[:4])),
        voice_ms=len(ids) * 5,
        nucleus=float(center),
        lead=float((center - crest) * (b - a) * 5),
        vowel_early=float(db[2:4].mean() - db[4:6].mean()),
    )
    return w


def test(sp, u):
    z, r = take(sp, u)
    k = r["index"]
    pcm, rows = {}, {}

    def put(name, src, span, engine=0):
        y = ex.render(src) if engine else xc.generate(src).normalized
        pcm[name] = pcm_hash(y)
        rows[name] = inspect(y, src.control, span)

    for name in ("native", "aligned", "blend", "pre", "r52"):
        span = z.data["r52grid" if name == "r52" else "grid"][k]
        put(name, xc.prepare(z.fields[name], r["seed"]), span)
    x = exchange.pair(z, sp, 1)
    put("plain", x.old, x.span[k], 1)
    put("moving", x.new, x.span[k], 1)
    if sp == "welt":
        t = sustain.protect(z.current.item, support.cost(z), [k])
        put("support", t.src, t.spans[k], 1)
    if r["r52"] != pcm["r52"] or r["pcm"] != pcm["moving"]:
        raise ValueError("Endpoint drift")
    return dict(
        pcm=pcm,
        rows=rows,
        skip=bool(r.get("overlap") or r["expected"] != r["actual"] or r["tone"] != 1),
        any_overlap=r.get("all_units", 0),
        units=[r["head"], r["tail"]],
    )


def report(d, sp, keys):
    groups = {}
    for i, letter in enumerate(("t", "d")):
        rows = [[d[code(j, q)] for q in (2 * i, 2 * i + 1, 4 + i)] for j in keys]
        rows = [p for p in rows if not any(a["skip"] for a in p)]
        if not rows:
            continue
        metrics = {}
        for arm in rows[0][0]["rows"]:
            x = np.array([[[a["rows"][arm][k] for k in FIELDS] for a in p] for p in rows])
            y = x[:, 1] - x[:, 2]
            metrics[arm] = dict(
                delta=dict(zip(FIELDS, y.mean(0).tolist())),
                wins=dict(zip(FIELDS, (y > 0).sum(0).tolist())),
                mean={r: dict(zip(FIELDS, z.tolist())) for r, z in zip(PHONES, x.mean(0))},
            )
        groups[letter] = dict(
            n=len(rows),
            unique=[len({tuple(p[j]["units"]) for p in rows}) for j in range(3)],
            no_overlap=sum(not any(r["any_overlap"] for r in p) for p in rows),
            arms=metrics,
        )
    return groups


def summary(rows):
    groups = {}
    for sp in st.SP:
        d = {r["uid"]: r for r in rows if r["sp"] == sp}
        groups[sp] = {label: report(d, sp, keys) for label, keys in CARRIERS.items()}
    return dict(groups=groups, excluded=[st.key(r["sp"], r["uid"]) for r in rows if r["skip"]])


def show(q):
    print("excluded", q["excluded"])
    for sp in st.SP:
        for letter, r in q["groups"][sp]["other"].items():
            print(
                sp,
                letter,
                r["n"],
                r["unique"],
                [round(z["delta"]["ie_path"], 2) for z in r["arms"].values()],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
