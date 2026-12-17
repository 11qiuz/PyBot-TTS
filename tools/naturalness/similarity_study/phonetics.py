"""Post-hoc transcription sensitivity. No grapheme judgments feed synthesis."""

from __future__ import annotations
import argparse
from collections import defaultdict
import unicodedata as ud
from functools import lru_cache
from . import observations as ob, study as st, collect, registry as reg, stats

LEX = st.REPO / "legacy/exp_v10_g2p_and_align/lexicons/pinyin.txt"
KEYS = ("literal", "single", "possible", "without_tone")


def bare(sound):
    # Remove only Mandarin tone diacritics. Preserve the diaeresis and circumflex.
    return ud.normalize(
        "NFC",
        "".join(c for c in ud.normalize("NFD", sound) if c not in "\u0304\u0301\u030c\u0300"),
    )


@lru_cache(maxsize=1)
def lexicon():
    v = defaultdict(set)
    for row in LEX.read_text(encoding="utf-8").splitlines():
        if not row.startswith("U+"):
            continue
        code, rest = row.split(":", 1)
        ch = chr(int(code[2:], 16))
        v[ch].update(
            ud.normalize("NFC", s.strip()) for s in rest.split("#", 1)[0].split(",") if s.strip()
        )
    if not v["低"] & v["滴"] or v["天"] & v["田"] or not v["天"] or not v["田"]:
        raise ValueError("Unexpected dictionary")
    return dict(v)


@lru_cache(maxsize=4096)
def alternatives(c):
    v = lexicon().get(c, set())
    return v, {bare(x) for x in v}


def cost(a, b):
    if a == b:
        return 0, 0, 0, 0
    x, p = alternatives(a)
    y, q = alternatives(b)
    return 1, int(not (len(x) == len(y) == 1 and x == y)), int(not x & y), int(not p & q)


def align(a, b):
    """Four independently minimized distances plus min/max substitutions over literal ties."""
    prev = [(j, j, j, j, 0, 0) for j in range(len(b) + 1)]
    for i, c in enumerate(a, 1):
        row = [(i, i, i, i, 0, 0)]
        for j, d in enumerate(b, 1):
            sub = cost(c, d)
            x, y, z = prev[j], row[-1], prev[j - 1]
            vals = tuple(min(1 + min(x[k], y[k]), z[k] + sub[k]) for k in range(4))
            ties = [
                (t[4] + s, t[5] + s)
                for t, step, s in ((x, 1, 0), (y, 1, 0), (z, sub[0], sub[0]))
                if t[0] + step == vals[0]
            ]
            row.append((*vals, min(q[0] for q in ties), max(q[1] for q in ties)))
        prev = row
    result = prev[-1]
    if (
        not result[0] >= result[1] >= result[2] >= result[3] >= 0
        or not 0 <= result[4] <= result[5] <= result[0]
    ):
        raise ValueError("Invalid alignment bounds")
    return result


def enrich(r, normalize):
    x, y = (normalize(r[k]) for k in ("text", "prediction"))
    values = align(x, y)
    if values[0] != r["edits"] or len(x) != r["n"]:
        raise ValueError("CER mismatch")
    return dict(
        **r,
        **dict(zip(KEYS, values[:4], strict=True)),
        subs_min=values[4],
        subs_max=values[5],
        delta_n=len(y) - len(x),
        missing=sum(not alternatives(c)[0] for c in x),
    )


def bounds(g):
    sums = {
        k: sum(q[k] for q in g)
        for k in (*KEYS, "subs_min", "subs_max", "delta_n", "missing", "n")
    }
    lo, hi = (sums["literal"] - sums["subs_" + k] for k in ("max", "min"))
    for key, sign in (("ins", 1), ("del", -1)):
        for side, count in (("min", lo), ("max", hi)):
            n = count + sign * sums["delta_n"]
            if n < 0 or n % 2:
                raise ValueError("Invalid insertion/deletion counts")
            sums[key + "_" + side] = n // 2
    sums.update(
        count=len(g),
        literal_exact=sum(q["literal"] == 0 for q in g),
        flexible_exact=sum(q["without_tone"] == 0 for q in g),
    )
    return sums


def compute(panel, rows):
    groups = {}
    changes = {}

    def compare(key, before, after):
        x, y = collect.series(before, after)

        def use(group, code):
            return [dict(r, edits=r[code]) for r in group]

        changes[key] = {code: stats.change(use(x, code), use(y, code)) for code in KEYS}

    def add(pref, r):
        for arm, seq in r.items():
            groups[pref + "." + arm] = bounds(seq)
        for x, y in (
            ("r52", "read"),
            ("moving", "read"),
            ("r52", "moving"),
            ("read", "stage"),
            ("f5", "read"),
            ("f5", "r52"),
        ):
            if x in r and y in r:
                compare(pref + "." + y + "-" + x, r[x], r[y])

    if panel == "main":
        for sp in st.SP:
            add(sp + ".full", {arm: collect.selected(rows, sp, arm) for arm in reg.BASE})
            add(
                sp + ".dev10",
                {
                    arm: collect.selected(rows, sp, arm, ["dev10"])
                    for arm in (*reg.BASE, *(("f5",) if sp == "welt" else ()))
                },
            )
        for target in ("one", "native12"):
            add(
                target + ".dev10",
                dict(
                    f5=collect.selected(rows, "welt", "f5"),
                    **{a: collect.selected(rows, target, a) for a in reg.BASE},
                ),
            )
    elif panel == "bank":
        seq = collect.selected(rows, "welt", "f5")
        ids = set.intersection(
            *(
                set(r["uid"] for r in collect.selected(rows, t, a))
                for t, a in (
                    ("welt", "f5"),
                    ("welt", "r52"),
                    ("welt", "read"),
                    ("one", "r52"),
                    ("one", "read"),
                )
            )
        )
        for label, group in (
            ("all", seq),
            ("train", [r for r in seq if r["train_id"]]),
            ("outside", [r for r in seq if not r["train_id"]]),
        ):
            valid = ids & {r["uid"] for r in group}
            for t in ("welt", "one"):
                names = {
                    a: [
                        r
                        for r in collect.selected(rows, t if a != "f5" else "welt", a)
                        if r["uid"] in valid
                    ]
                    for a in ("r52", "read", "f5")
                }
                add(t + "." + label, names)
    else:
        raise ValueError(panel)
    return dict(groups=groups, changes=changes)


def run(panel):
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text as normalize

    receipt = st.CACHE / "measures" / (panel + ".json")
    data = st.read(receipt)["data"]
    rows = [enrich(r, normalize) for r in data]
    results = compute(panel, rows)
    base = st.read(ob.DOC / (panel + "-summary.json"))
    for k, g in results["groups"].items():
        u = base["groups"][
            (
                k
                if not k.startswith(("one.", "native12.")) or not k.endswith(".f5")
                else "welt." + k.split(".", 1)[1]
            )
        ]
        if (g["literal"], g["n"], g["count"]) != (u["cer"]["edits"], u["cer"]["n"], u["count"]):
            raise ValueError("Unpaired")
    results.update(
        method=st.sha(st.HERE / "phonetics.py"), lexicon=st.sha(LEX), inputs=st.sha(receipt)
    )
    st.save(ob.DOC / (panel + "-phonetics.json"), results)
    cols = (
        "id",
        "sp",
        "target",
        "corpus",
        "uid",
        "arm",
        "n",
        *KEYS,
        "subs_min",
        "subs_max",
        "delta_n",
        "missing",
    )
    st.store(
        ob.DOC / (panel + "-phonetics.csv"), ob.table([{k: r[k] for k in cols} for r in rows])
    )
    print(panel, len(rows), len(results["groups"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("main", "bank"))
    run(p.parse_args().panel)
