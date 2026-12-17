"""Independent CSV, design, resampling, numeric-model and audio checks for this snapshot."""

from __future__ import annotations
import csv
from collections import defaultdict
import numpy as np
from ..c0_dynamics import public
from ..c0_dynamics.control import clean, select
from ..c0_dynamics.corpus import read, SPEAKERS
from . import (
    audit_audio,
    bridge,
    controls,
    corpus,
    depth_study,
    extension,
    interaction,
    order_study,
    spread,
    support_text,
    transfer,
)
from .corpus import DOCS
from . import charts

STUDIES = dict(
    depth=depth_study,
    controls=controls,
    transfer=transfer,
    bridge=bridge,
    support_text=support_text,
    spread=spread,
    order=order_study,
)
# panel → input register, block, arms, primary family size
PANELS = {
    "prediction": ("depth", "depth", 8, 15),
    "depth": ("depth", "depth", 13, 15),
    "covariance": ("controls", "controls", 4, 20),
    "controls": ("controls", "controls", 23, 20),
    "allocation": ("controls", "controls", 11, 20),
    "validation": ("transfer", "restore", 6, 0),
    "transfer": ("transfer", "text", 7, 12),
    "bridge": ("bridge", "bridge", 13, 18),
    "support_text": ("support_text", "text", 12, 12),
    "spread": ("spread", "spread", 13, 20),
    "order": ("order", "follow", 14, 14),
    "order_text": ("order", "text", 9, 10),
    "order_effects": ("order", "follow", 10, 0),
    "order_text_effects": ("order", "text", 4, 0),
}


FAMILIES = {
    "depth": depth_study.DIRECT + depth_study.MAIN,
    "controls": controls.DIRECT + controls.MAIN + controls.CREDIT,
    "transfer": transfer.MAIN,
    "bridge": bridge.MAIN,
    "support_text": support_text.MAIN,
    "spread": spread.MAIN,
}


def expected(name):
    lock, block, _, n = PANELS[name]
    if not n:
        return []
    if lock == "order":
        family = order_study.TEXT if block == "text" else order_study.C0
    else:
        family = FAMILIES[lock]
    return [["text" if block == "text" else "train", *item] for item in family]


def design(block):
    if block == "text":
        rows = public.examples()
        voices = sorted({r.sp for r in rows})
        prompts = sorted({(r.corpus, r.uid) for r in rows})
        if len(voices) != 5 or len(prompts) != 22 or sum(k == "dev10" for k, _ in prompts) != 10:
            raise ValueError("Incomplete development panel")
        order = [(g, s, u) for s in voices for g, u in prompts]
        rng = np.random.default_rng(411957)
        weights = (
            np.column_stack([rng.multinomial(n, [1.0 / n] * n, 10000) for n in (10, 12)]) / 22.0
        )
        return order, voices, weights
    if block in corpus.BLOCKS:
        rows = corpus.rows(block)
    elif block in extension.BLOCKS:
        rows = extension.rows(block)
    elif block == "restore":
        rows = select(["restore"])
    else:
        raise ValueError("Unregistered test block")
    order = [(block, s, r["uid"]) for s in SPEAKERS for r in rows if r["sp"] == s]
    rng = np.random.default_rng(16122026)
    weights = (
        np.column_stack([rng.multinomial(12, [1.0 / 12] * 12, 10000) for _ in SPEAKERS]) / 72.0
    )
    return order, SPEAKERS, weights


def equal(actual, expected, name):
    if not np.isfinite([expected, actual]).all() or abs(actual - expected) > 1.0e-9:
        raise ValueError(f"Invalid summary {name}: {actual} vs {expected}")


def check_panel(name, tag):
    _, block, count, primary_count = PANELS[name]
    table = read(DOCS / (name + ".json"))
    order, speakers, weights = design(block)
    arms = tuple(table["scores"])
    if (
        table["version"] != tag
        or len(arms) != count
        or table["count"] != len(order)
        or len(table["primary"]) != primary_count
        or table["primary"] != expected(name)
    ):
        raise ValueError("Unregistered score table " + name)
    primary = {tuple(p[1:]) for p in table["primary"]}
    fields = list(table["scores"][arms[0]])
    columns = ["corpus", "speaker", "uid", "arm", "sites"]
    index = {}
    sizes = defaultdict(set)
    with (DOCS / (name + ".csv")).open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != columns + fields:
            raise ValueError("Changed CSV schema " + name)
        for row in reader:
            key = tuple(row[:4])
            if len(row) != 5 + len(fields) or key in index:
                raise ValueError("Duplicate or incomplete record")
            sizes[key[:3]].add(int(row[4]))
            index[key] = [float(v) for v in row[5:]]
    if (
        set(index) != {(*r, a) for r in order for a in arms}
        or any(len(s) != 1 or min(s) <= 0 for s in sizes.values())
        or sum(min(s) for s in sizes.values()) != table["sites"]
    ):
        raise ValueError("Incomplete subject/arm inventory " + name)
    data = {a: np.array([index[(*r, a)] for r in order]) for a in arms}
    is_text = block == "text"
    found = set()

    def check(values, summary, left, right=None):
        if not np.isfinite(values).all() or list(summary) != fields:
            raise ValueError("Invalid table columns")
        by_sp = values.reshape(len(speakers), -1, len(fields))
        avg = by_sp.mean(1)
        for j, k in enumerate(fields):
            rec = summary[k]
            measure = f"{name}/{left}/{right}/{k}"
            equal(float(values[:, j].mean()), rec["mean"], measure)
            equal(int((values[:, j] < 0.0).sum()), rec["negative"], measure)
            for i, s in enumerate(speakers):
                equal(float(avg[i, j]), rec["by_speaker"][s], measure)
            if is_text:
                clones = by_sp[np.array(speakers) != "studio", :, j]
                rec = rec["clones"]
                equal(float(clones.mean()), rec["mean"], measure)
                equal(int((clones < 0.0).sum()), rec["negative"], measure)
                equal(int((clones.mean(0) < 0.0).sum()), rec["negative_texts"], measure)
            if (left, right, k) in primary:
                found.add((left, right, k))
                tail = 0.025 / primary_count
                scores = clones.mean(0) if is_text else values[:, j]
                draws = weights @ scores
                lo, hi = np.quantile(draws, [tail, 1.0 - tail])
                equal(float(lo), rec["lo"], measure)
                equal(float(hi), rec["hi"], measure)
                equal(1.0 - 2 * tail, rec["coverage"], measure)

    for a in arms:
        check(data[a], table["scores"][a], a)
    for key, summary in table["contrasts"].items():
        a, b = key.split("-")
        check(data[a] - data[b], summary, a, b)
    return len(index), found


def check_order():
    """Cross-check the decomposition and repeated P4T rows directly from the CSVs."""

    def records(name):
        with (DOCS / (name + ".csv")).open(encoding="utf8", newline="") as f:
            for record in csv.DictReader(f):
                key = tuple(record.pop(k) for k in ("corpus", "speaker", "uid", "arm"))
                record.pop("sites")
                yield key, {k: float(v) for k, v in record.items()}

    for panel, pairs, letters in [
        ("order", ("ap", "po", "ao"), "apo"),
        ("order_text", ("ap",), "ap"),
    ]:
        frame = dict(records(panel))
        parts = dict(records(panel + "_effects"))
        for base in {r[:3] for r in frame}:
            names = sorted(frame[*base, "aa"])

            def vector(table, label):
                rec = table[*base, label]
                if sorted(rec) != names:
                    raise ValueError("Order columns changed")
                return np.array([rec[k] for k in names])

            if np.any(vector(parts, "zero")):
                raise ValueError("Changed zero baseline")
            for b in letters:
                for k in ("q_target", "q_std"):
                    for a in letters:
                        equal(frame[*base, a + b][k], frame[*base, b + b][k], k)
            for a, b in pairs:
                start, x, y, end = [vector(frame, k) for k in (a + a, b + a, a + b, b + b)]
                t, v, i = [
                    vector(parts, a + b + "_" + k) for k in ("time", "values", "interaction")
                ]
                residual = [t + v - (end - start), t - v - (x - y), i - (end + start - x - y)]
                if np.max(np.abs(residual)) > 1.0e-9:
                    raise ValueError("Order effect does not match factorial table")
        if panel == "order_text":
            matched = 0
            for (*base, label), prev in records("support_text"):
                variant = {"preserve": "aa", "direct": "pp"}.get(label, label)
                if variant not in ("base", "anchor", "joint", "aa", "pp"):
                    continue
                current = frame[*base, variant]
                for k in (
                    "minimum_missing",
                    "minimum_octave",
                    "neighbors",
                    "command",
                    "neighbors_root",
                ):
                    if abs(prev[k] - current[k]) > 1.0e-10:
                        raise ValueError("Repeated P4T row changed")
                matched += 1
            if matched != 550 or read(DOCS / "order_text.json")["details"]["matched"] != matched:
                raise ValueError("Incomplete P4T overlap")


def validate():
    corpus.verify()
    extension.verify()
    union = (
        corpus.previous()
        + corpus.records()
        + [r for k in extension.BLOCKS for r in extension.rows(k)]
    )
    if len(union) != 1146 or any(
        len({r[k] for r in union}) != 1146 for k in ("uid", "content", "source")
    ):
        raise ValueError("Train collision")
    tags = {k: module.verify() for k, module in STUDIES.items()}
    if {p.stem for p in DOCS.glob("*.csv")} != set(PANELS):
        raise ValueError("Unexpected CSV inventory")
    found = defaultdict(set)
    contrasts = 0
    total = 0
    for name, (lock, block, _, _) in PANELS.items():
        count, items = check_panel(name, tags[lock])
        total += count
        found[lock, block].update(items)
        contrasts += len(items)
    for name, (lock, block, _, _) in PANELS.items():
        listed = read(DOCS / (name + ".json"))["primary"]
        if not {tuple(m[1:]) for m in listed}.issubset(found[lock, block]):
            raise ValueError("Missing primary estimate " + name)
    if contrasts != 15 + 20 + 12 + 18 + 12 + 20 + 14 + 10:
        raise ValueError("Wrong primary contrast count")
    if interaction.report() != read(DOCS / "interaction.json"):
        raise ValueError("Missing interaction check")
    check_order()
    charts.validate()
    audio = audit_audio.validate(tags["transfer"])
    clean()
    print(
        len(tags),
        "locks,",
        len(union),
        "TRAIN,",
        total,
        "rows,",
        contrasts,
        "primary intervals,",
        len(audio) - 2,
        "WAVs",
    )
    return audio


if __name__ == "__main__":
    validate()
