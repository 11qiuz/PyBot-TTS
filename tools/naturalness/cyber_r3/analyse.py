"""Apply the pre-defined R3 screens and retain per-item / per-stratum results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .collect import CROPS, LAYERS, load_entry
from .common import DEFAULT_OUT, GROUPS, PAIRED, SPEAKERS, TRAPS, load_manifest, read, save
from .distribution import MODES, SPLITS, indices

F5, V4, V3, V2, REAL = "F5_Direct", "CyberV4", "CyberV3", "CyberV2", "Real_Eval"
MOS = ("UTMOSv2", "DistillMOS", "DNSMOS")


def screen(values, splits, direction, complete=True):
    """Sensitivity is the largest positive shift, divided by the v2-to-F5 shift."""
    q = {k: direction * v for k, v in values.items()}
    gap = q[F5] - q[V4]
    control_gap = q[F5] - q[V2]
    reference_gap = abs(q[REAL] - q[F5])
    floor = 1.0e-8 * max(max(map(abs, q.values())), 1.0)
    ratio = gap / reference_gap if reference_gap > floor else None
    traps = {k: (q[k] - q[V2]) / control_gap if control_gap > floor else None for k in TRAPS}
    sensitivity = max(0.0, *traps.values()) if control_gap > floor else None
    max_abs_shift = max(abs(v) for v in traps.values()) if control_gap > floor else None
    effects = {
        s: direction * (splits[F5][s] - splits[V4][s])
        for s in SPLITS
        if s in splits[F5] and s in splits[V4]
    }
    speakers = sum(effects.get(sp, 0.0) > 0 for sp in SPEAKERS)
    halves = sum(effects.get(s, 0.0) > 0 for s in ("odd", "even"))
    reliable = speakers >= 3 and halves == 2
    ordered = gap > floor and q[REAL] > q[V4] + floor

    def passed(r, t):
        return bool(
            complete
            and ordered
            and ratio is not None
            and ratio >= r
            and sensitivity is not None
            and sensitivity <= t
        )

    if not complete:
        status = "INCOMPLETE"
    elif not ordered or sensitivity is None or ratio is None:
        status = "ORDER_OR_DENOMINATOR"
    elif sensitivity > 0.2:
        status = "FILTER_SENSITIVE"
    elif ratio < 1.2:
        status = "LOW_SEPARATION"
    elif not reliable:
        status = "UNSTABLE_SPLITS"
    elif passed(2.0, 0.15):
        status = "STRONG"
    else:
        status = "CANDIDATE"
    return dict(
        direction=direction,
        gap_f5_v4=gap,
        gap_f5_v2=control_gap,
        gap_v4_v3=q[V4] - q[V3],
        gap_re_f5=reference_gap,
        gap_ratio=ratio,
        filter_fractions=traps,
        max_filter_fraction=sensitivity,
        max_absolute_fraction=max_abs_shift,
        f5_v4_by_split=effects,
        speaker_wins=speakers,
        half_wins=halves,
        passes_original=passed(1.0, 0.25),
        passes_strict=passed(1.2, 0.20),
        stable_splits=reliable,
        status=status,
        overshoot_v4=q[V4] > q[REAL],
        overshoot_f5=q[F5] > q[REAL],
    )


def crossed_delta(data, mf, a, b, repeats=5000):
    """Descriptive crossed bootstrap. All versions share the same 4 x 10 grid."""
    values = {}
    for name in (a, b):
        values[name] = {(row["sp"], row["uid"]): val for row, val in zip(mf[name], data[name])}
    ids = list(dict.fromkeys(row["uid"] for row in mf[a]))
    diff = np.array([[values[a][sp, uid] - values[b][sp, uid] for uid in ids] for sp in SPEAKERS])
    if not np.isfinite(diff).all():
        return None
    rng = np.random.default_rng(20261214)
    sp = rng.integers(len(SPEAKERS), size=(repeats, len(SPEAKERS), 1))
    tx = rng.integers(len(ids), size=(repeats, 1, len(ids)))
    draws = diff[sp, tx].mean(axis=(1, 2))
    sd = diff.std(ddof=1)
    return dict(
        delta=float(diff.mean()),
        ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
        dz=float(diff.mean() / sd) if sd > 1e-10 else None,
        n=int(diff.size),
        positive=int((diff > 0).sum()),
        negative=int((diff < 0).sum()),
    )


def point_results(data, mf, key):
    a = {g: np.array(data[g], dtype=float) for g in GROUPS}
    counts = {g: int(np.isfinite(x).sum()) for g, x in a.items()}
    complete = all(counts[g] == len(mf[g]) for g in GROUPS)
    splits = {}
    values = {}
    for group in GROUPS:
        vals = a[group]
        sub = {}
        for split in SPLITS if group in PAIRED else SPEAKERS:
            x = vals[indices(mf[group], split)]
            if np.isfinite(x).any():
                sub[split] = float(np.nanmean(x))
        if not any(s in sub for s in SPEAKERS):
            return dict(counts=counts, status="INCOMPLETE", values={})
        splits[group] = sub
        values[group] = float(np.mean([sub[s] for s in SPEAKERS if s in sub]))
    sign = 1 if key in MOS or values[REAL] >= values[V2] else -1
    res = screen(values, splits, sign, complete)
    return dict(values=values, by_split=splits, counts=counts, **res)


def points_by_stage(out, mf, stage):
    rows = {g: [load_entry(out, stage, r) for r in mf[g]] for g in GROUPS}
    if stage == "mos":
        for g in GROUPS:
            if any(
                len(r["crops"]) != CROPS or abs(np.mean(r["crops"]) - r["UTMOSv2"]) > 1e-6 for r in rows[g]
            ):
                raise ValueError(f"UTMOS score mismatch for {g}")
        if any([r["seed"] for r in rows[g]] != [r["seed"] for r in rows[V2]] for g in PAIRED):
            raise ValueError("Unpaired UTMOS seeds")
    names = MOS if stage == "mos" else sorted({k for group in rows.values() for r in group for k in r})
    for name in names:
        yield name, {g: [r.get(name, float("nan")) for r in rows[g]] for g in GROUPS}


def paired_summary(series, mf):
    pairs = [(F5, V4), (V4, V3), (V4, V2), ("u_src_NatV4", V4), *((t, V2) for t in TRAPS)]
    return {f"{a}_minus_{b}": crossed_delta(series, mf, a, b) for a, b in pairs}


def feature_results(out, mf):
    inputs = {g: [r["sha256"] for r in mf[g]] for g in GROUPS}
    for layer in LAYERS:
        for mode in MODES[:3] if layer == "Whisper_Enc" else MODES:
            root = f"{layer}_{mode}"
            raw = read(out / "features" / (root + ".json"))
            if inputs != raw["inputs"]:
                raise ValueError(f"Wrong frame features for {root}")
            for stat in ("FAD", "MMD", "MD_MEAN"):
                values = {g: r[stat] for g, r in raw["values"].items()}
                splits = {g: {s: r[stat] for s, r in ss.items()} for g, ss in raw["splits"].items()}
                item = dict(values=values, by_split=splits, family="encoder", **screen(values, splits, -1))
                if stat == "MD_MEAN":
                    item["paired"] = paired_summary(raw["md_utterances"], mf)
                yield f"{root}_{stat}", item


def analyse(out, skip_mos=False):
    mf = load_manifest(out)
    results = dict(feature_results(out, mf))
    for stage in ["physics"] if skip_mos else ["physics", "mos"]:
        for name, series in points_by_stage(out, mf, stage):
            item = point_results(series, mf, name)
            item.update(family=stage, paired=paired_summary(series, mf))
            results[name] = item
    metadata = dict(
        protocol="r3-dev-v1",
        groups=list(GROUPS),
        counts={g: len(mf[g]) for g in mf},
        summary=results,
        complete=not skip_mos,
    )
    if not skip_mos:
        metadata["utmos_variation"] = {}
        for g in GROUPS:
            c = np.array([load_entry(out, "mos", r)["crops"] for r in mf[g]])
            metadata["utmos_variation"][g] = dict(
                mean_within_sd=float(np.std(c, axis=1, ddof=1).mean()),
                means_by_crop=c.mean(axis=0).tolist(),
            )
    stem = "diagnostic_screen" if skip_mos else "candidate_metrics_audit"
    save(out / (stem + ".json"), metadata)
    with (out / (stem + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "metric",
            "family",
            "status",
            "direction",
            "speaker_wins",
            "half_wins",
            "gap_ratio",
            "max_filter_fraction",
            "max_absolute_fraction",
            "passes_original",
            "passes_strict",
            "stable_splits",
            "overshoot_f5",
            *GROUPS,
        ]
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for name, res in results.items():
            writer.writerow(dict(metric=name, **res, **res["values"]))
    from collections import Counter

    print(f"Checked {len(results)} measures", Counter(r["status"] for r in results.values()))
    for name, r in results.items():
        if r["status"] in ("CANDIDATE", "STRONG") or name in MOS:
            print(name, r["status"], "ratio", r.get("gap_ratio"), "filter", r.get("max_filter_fraction"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-mos", action="store_true")
    a = parser.parse_args()
    analyse(a.out.resolve(), a.skip_mos)
