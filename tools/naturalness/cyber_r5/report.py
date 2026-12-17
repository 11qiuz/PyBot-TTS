"""Compare R5.1, R5 and R4 on paired Mandarin prompts. No synthesis or inference."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import numpy as np

from tools.naturalness.cyber_r3.common import REPO, SPEAKERS, read, DEFAULT_OUT as R3
from tools.naturalness.cyber_r3.collect import load_entry
from tools.naturalness.cyber_r3.evidence import checked
from tools.naturalness.cyber_r4.corpus import OUT as R4
from tools.naturalness.cyber_r4.report import (
    MotionDistance,
    PROBES,
    QUALITY,
    combined,
    read_native,
    paired_mos,
    write,
)
from .corpus import PROOF, SETS, FRESH, script
from .release_data import READERS, VOICES, VARIANTS, NEURAL, grid

DEST = REPO / "docs" / "gates" / "cyber_r5"
DETAILED = ("dev10", FRESH)
POOLS = {"previous": SETS[:-1], "new_text": (FRESH,), "all": SETS}
PAIRS = (
    ("Connected", "Natural"),
    ("Casual", "Soft"),
    ("Natural", "Clear"),
    ("Soft", "Dialogue"),
    ("Crisp", "Dialogue"),
    ("Lively", "Dialogue"),
    ("Low", "LowRegister"),
)
EARLIER = (("Connected", "Clear"), ("Casual", "Dialogue"))
METRICS = ("cer", *QUALITY, "UTMOSv2", "ind_ecapa", "ind_campp")


def sentence_type(row):
    """Descriptive, mutually exclusive cuts. No classifier is used by synthesis."""
    text = row["text"]
    if re.search(r"\d|[零一二三四五六七八九十百千万亿]{2,}", text):
        return "numbers"
    if "？" in text or "?" in text or text.rstrip("。！…").endswith(("吗", "么", "呢")):
        return "questions"
    return "long" if row["n"] >= 15 else "short"


def breakdown(rows):
    parts = {}
    for row in rows:
        parts.setdefault(sentence_type(row), []).append(row)
    return {name: combined(items) for name, items in parts.items()}


def measure(folder, group, rows, arm, name, full):
    checks = (read_native if arm in READERS else checked)(folder, group, rows)
    records = []
    for r, c in zip(rows, checks, strict=True):
        if (c.get("text"), c.get("sha256")) != (r["text"], r["sha256"]):
            raise ValueError(f"Stale ASR score {group}/{r['uid']}")
        result = dict(c, corpus=name, variant=arm, seconds=r["frames"] / 24000)
        if arm == NEURAL or (full and name in DETAILED):
            mos = paired_mos(folder, r)
            probes = load_entry(folder, "physics", r)
            result["UTMOSv2"] = mos["UTMOSv2"]
            result.update({k: probes[k] for k in PROBES})
        else:
            mos = load_entry(folder, "quality", r)
        result.update({k: mos[k] for k in QUALITY})
        records.append(result)
    return records


def paired(a, b, *, repeats=5000):
    """Resample paired texts within each corpus and speakers across corpora.

    The native reader has a single voice. Independent verification has three
    speakers. Missing independent references are never assigned zero similarity.
    """
    if not a or list(a) != list(b):
        raise ValueError("Mismatched corpora")

    def keys(rows):
        return [(r["sp"], r["uid"], r["text"], r["n"]) for r in rows]

    voices = list(dict.fromkeys(r["sp"] for r in next(iter(a.values()))))
    for name in a:
        if not a[name] or keys(a[name]) != keys(b[name]):
            raise ValueError(f"Mismatched speech samples for {name}")
        items = keys(a[name])
        prompts = [item[1:] for item in items if item[0] == voices[0]]
        if (
            len({p[0] for p in prompts}) != len(prompts)
            or any(p[-1] <= 0 for p in prompts)
            or items != [(sp, *p) for sp in voices for p in prompts]
        ):
            raise ValueError(f"Expected a complete speaker-major grid for {name}")
    diff = np.asarray([x["edits"] - y["edits"] for k in a for x, y in zip(a[k], b[k], strict=True)])
    totals = dict(
        delta_edits=int(diff.sum()),
        fewer_errors=int((diff < 0).sum()),
        more_errors=int((diff > 0).sum()),
        tied=int((diff == 0).sum()),
    )
    for metric in METRICS:
        field = "edits" if metric == "cer" else metric

        def available(rows):
            return [r for r in rows if r.get(field) is not None]

        complete = True
        for name in a:
            x, y = available(a[name]), available(b[name])
            if keys(x) != keys(y):
                raise ValueError(f"Unpaired {metric} data in {name}")
            if not x:
                complete = False
                continue
            expected = [r for r in a[name] if not metric.startswith("ind_") or r["sp"] != "sparkle"]
            if keys(x) != keys(expected):
                raise ValueError(f"Incomplete {metric} data in {name}")
        if not complete:
            continue
        speakers = list(dict.fromkeys(r["sp"] for r in available(next(iter(a.values())))))
        count = len(speakers)
        rng = np.random.default_rng(20261214)
        sp = rng.integers(0, count, (repeats, count, 1))
        boot = np.zeros((2, repeats), float)
        estimates = np.zeros(2, float)
        for name in a:
            x, y = available(a[name]), available(b[name])
            n = len(x) // count
            if (
                keys(x) != keys(y)
                or not n
                or [r["sp"] for r in x] != [s for s in speakers for _ in range(n)]
            ):
                raise ValueError(f"Missing or inconsistent pairs for {metric}/{name}")
            delta = np.array([r[field] - s[field] for r, s in zip(x, y, strict=True)], float).reshape(
                count, n
            )
            denom = np.array([r["n"] if metric == "cer" else 1 for r in x], float).reshape(count, n)
            if metric == "cer":
                delta *= 100.0
            texts = rng.integers(0, n, (repeats, 1, n))
            for j, values in enumerate((delta, denom)):
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid {metric}")
                boot[j] += values[sp, texts].sum(axis=(1, 2))
                estimates[j] += values.sum()
        totals[metric] = dict(
            delta=float(estimates[0] / estimates[1]),
            ci95=np.percentile(boot[0] / boot[1], [2.5, 97.5]).tolist(),
            speakers=speakers,
        )
    return totals


def report(out=PROOF, previous=R4, prior=R3, full=True):
    script((*SETS, "scenes"), prior)
    distance = MotionDistance(prior)
    data = {v: {} for v in (*VARIANTS, NEURAL)}
    groups = {}
    all_rows = []
    backends = set()
    sources = set()
    for name in (*SETS, "scenes"):
        arms = (*VARIANTS, NEURAL) if name == "dev10" else VARIANTS
        for arm in arms:
            folder, g, rows = grid(out, previous, prior, name, arm)
            backends.add(tuple(read(folder / "checks" / (g + ".json"))["backend"]))
            items = measure(folder, g, rows, arm, name, full)
            stats = combined(items)
            if arm not in READERS:
                sources.update(r["source"] for r in items)
                stats["W2V_L2_d1_FAD"] = distance.score(folder, rows)
            data[arm][name] = items
            groups[g] = stats
            all_rows.extend(items)
            print(g, len(items), round(stats["cer"], 3), flush=True)
    if len(backends) != 1 or len(sources) != 1:
        raise ValueError("ASR backend or speaker verification references changed")
    pooled = {}
    by_sp = {}
    pairs = {}
    categories = {}
    for view, names in {**POOLS, **{k: (k,) for k in (*SETS, "scenes")}}.items():
        join = {arm: [r for name in names for r in data[arm][name]] for arm in VARIANTS}
        if view in POOLS:
            pooled[view] = {arm: combined(items) for arm, items in join.items()}
            categories[view] = {arm: breakdown(items) for arm, items in join.items()}
        by_sp[view] = {
            sp: {v: combined([r for r in join[v] if r["sp"] == sp]) for v in VOICES} for sp in SPEAKERS
        }
        pairs[view] = {
            x: paired({n: data[x][n] for n in names}, {n: data[y][n] for n in names}) for x, y in PAIRS
        }
        for x, y in EARLIER:
            pairs[view][f"{x}_vs_{y}"] = paired(
                {n: data[x][n] for n in names}, {n: data[y][n] for n in names}
            )
    reference = data[NEURAL]["dev10"]
    if not full:
        reference = [dict(r, UTMOSv2=None) for r in reference]
    for voice in VOICES:
        pairs["dev10"][f"{voice}_vs_F5"] = paired({"dev10": data[voice]["dev10"]}, {"dev10": reference})
    for sp in SPEAKERS:
        by_sp["dev10"][sp][NEURAL] = combined([r for r in data[NEURAL]["dev10"] if r["sp"] == sp])
    result = dict(
        complete=full,
        files=len(all_rows),
        backend=list(next(iter(backends))),
        source=next(iter(sources)),
        groups=groups,
        pooled=pooled,
        pair=pairs,
        by_speaker=by_sp,
        by_sentence_type=categories,
        baselines=dict(PAIRS),
    )
    return result, all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROOF)
    parser.add_argument("--previous", type=Path, default=R4)
    parser.add_argument("--prior", type=Path, default=R3)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    dest = args.dest or (args.out / "preliminary" if args.quick else DEST)
    write(dest, *report(args.out, args.previous, args.prior, full=not args.quick))
