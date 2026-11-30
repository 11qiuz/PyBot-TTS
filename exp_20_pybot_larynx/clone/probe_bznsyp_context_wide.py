"""Ask how much information the new text alone can supply about a real rime core.

The 我/wo3 pilot found that the shape of a rime's middle differs between a rime
that stops at a strong prosodic boundary and one that keeps reading. This probe
asks whether that holds for several readings, and how much of it the *new text*
alone can encode. Everything a predictor sees is derived from the sentence
string and the gold `.interval` syllable grid; nothing that needs the audio is
allowed as an input.

Step 1 sweeps every BZNSYP labelling pair and counts, per (onset, final, tone)
reading, the independent sentences that can supply each context class (a
sentence holding both contexts is dropped, as in the pilot). Readings are sorted
by their smaller class count and only readings clearing the stated gates are
used.

Step 2 cross-validates each kept reading on its own by whole sentence, five
folds fixed by a hash before any audio is touched, ten held sentences per class
per fold. Only the rime-core crop is analysed, and each WAV is read once.

Conditions per reading, all scored as RMSE (dB) on the 30-point rime-core shape:

  ignore       one centroid for the reading (no context)
  bin          boundary / continuing centroids from gold #3 and #4 versus #1 and #2
  punctuation  boundary / continuing centroids from the plain sentence text only
  position     centroids split by sentence-initial / middle / sentence-final
  full         bin crossed with the position contrast
  shuffle      bin centroids after shuffling the training context labels
               (control; must land near ignore, not near bin)

Run from the repository root:
  D:\\Anaconda\\python.exe -m exp_20_pybot_larynx.clone.probe_bznsyp_context_wide
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_v15_bznsyp_tts.index_bznsyp_v15 import (
    _parse_interval_file,
    _parse_prosody_text,
    _read_text_graceful,
    read_bznsyp_wav_24k,
)

DATA = EXP_DIR.parent / "legacy" / "exp_v15_bznsyp_tts" / "bznsyp_data" / "BZNSYP"
OUTPUT = EXP_DIR / "samples" / "bznsyp_context_wide" / "summary.json"
PROSODY = DATA / "ProsodyLabeling" / "000001-010000.txt"

GROUPS = ("continuing", "boundary")
POSITIONS = ("onset", "middle", "coda")
BOUNDARY_BREAKS = (3, 4)   # break 4 ends the sentence, 3 is the comma-strength break
FOLDS = 5
SEED = "bznsyp-context-wide-v1"

# Gates on the independent-sentence counts of one reading.
GATE_MIN_CLASS = 20        # each context class
GATE_MIN_FOLD = 10         # each class in every fold, so each fold holds its own test set
GATE_MIN_TOTAL = 40        # independent sentences
CAP_PER_CLASS = 40         # clips measured per class per fold (keeps the run to minutes)
N_KEEP = 10                # readings reported fully, sorted by support

# Plain-text marking of a prosodic phrase end. The v15 `_PUNCT_KEEP` frozenset is
# stored mojibaked, so the characters are tested here directly.
PUNCT = "，。！？；：、,.!?;:…"

MODELS = ("ignore", "bin", "punctuation", "position", "full", "shuffle")


@dataclass
class Syllable:
    """One syllable of one labelled sentence and the context factors it carries."""

    uid: str
    index: int
    total: int
    onset: str
    final: str
    tone: int
    break_: int
    start: float
    end: float
    group: str = ""          # boundary factor from the gold label
    punct_group: str = ""    # boundary factor from the plain text
    position: str = ""       # onset | middle | coda
    fold: int = -1
    shape: np.ndarray | None = None

    @property
    def reading(self) -> str:
        return f"{self.onset}_{self.final}_{self.tone}"


@dataclass
class Reading:
    name: str
    onset: str
    final: str
    tone: int
    rows: list[Syllable] = field(default_factory=list)
    conflicting_sentences: int = 0    # hold the reading in both classes -> excluded
    deduped_sentences: int = 0        # hold the reading twice in one class -> kept once

    def classes(self) -> dict[str, int]:
        """Sentences per class; one sentence holding the reading twice votes once."""
        out = {g: defaultdict(set) for g in GROUPS}
        for row in self.rows:
            out[row.group][row.uid].add(row.index)
        return {g: len(out[g]) for g in GROUPS}

    def fold_counts(self) -> dict[str, dict[int, int]]:
        out = {g: defaultdict(set) for g in GROUPS}
        for row in self.rows:
            out[row.group][row.fold].add(row.uid)
        return {g: {f: len(u) for f, u in sorted(out[g].items())} for g in GROUPS}

    def counts(self) -> dict:
        classes = self.classes()
        per_fold = self.fold_counts()
        thin = {g: min(per_fold[g].values()) if len(per_fold[g]) == FOLDS else 0 for g in GROUPS}
        return dict(per_class=classes, per_class_total=classes, per_fold=per_fold,
                    per_fold_min=thin, total=len(self.rows))

    def gate(self) -> dict[str, bool]:
        counts = self.counts()
        return dict(
            min_class=min(counts["per_class"].values()) >= GATE_MIN_CLASS,
            total=counts["total"] >= GATE_MIN_TOTAL,
            per_fold=min(counts["per_fold_min"].values()) >= GATE_MIN_FOLD,
        )


def fold_of(uid: str) -> int:
    """Whole-sentence fold, fixed by hash before any audio is looked at."""
    return int(hashlib.sha256((SEED + "/" + uid).encode()).hexdigest(), 16) % FOLDS


def plain_boundary(text: str, index: int) -> str:
    """Whether the {index}-th Hanzi is followed by punctuation or the sentence end."""
    hanzi = [m.start() for m in re.finditer(r"[\u4e00-\u9fff]", text)]
    if index >= len(hanzi):
        raise ValueError(f"Text {text!r} has no syllable {index}")
    after = text[hanzi[index] + 1:].lstrip()
    return "boundary" if not after or after[0] in PUNCT else "continuing"


def make_row(uid, index, total, onset, final, tone, break_, start, end, text) -> Syllable:
    if index == 0:
        position = "onset"
    elif index == total - 1:
        position = "coda"
    else:
        position = "middle"
    return Syllable(uid=uid, index=index, total=total, onset=onset, final=final, tone=tone,
                    break_=break_, start=start, end=end,
                    group="boundary" if break_ in BOUNDARY_BREAKS else "continuing",
                    punct_group=plain_boundary(text, index), position=position,
                    fold=fold_of(uid))


def load_sentences(limit: int | None, log=print):
    """Yield (uid, chars, phones, endings, syllables, clean text) for aligned sentences."""
    lines = _read_text_graceful(PROSODY).splitlines()
    stats = Counter()
    for i in range(0, len(lines) - 1, 2):
        m = re.match(r"^(\d{6})\s+(.+)$", lines[i].strip())
        if not m:
            stats["skip_line"] += 1
            continue
        uid, ptext = m[1], m[2]
        stats["sentences"] += 1
        if limit is not None and int(uid) > limit:
            stats["skipped_by_limit"] += 1
            continue
        phones = lines[i + 1].lower().split()
        clean, chars = _parse_prosody_text(ptext)
        if not chars or len(chars) != len(phones):
            stats["skip_len_or_pinyin"] += 1
            continue
        path = DATA / "PhoneLabeling" / (uid + ".interval")
        if not path.is_file():
            stats["skip_missing_interval"] += 1
            continue
        syllables = _parse_interval_file(path)
        endings = [p for p in re.findall(r'^"([^"]+\d)"\s*$', _read_text_graceful(path), re.M)
                   if p != "sp1"]
        if syllables is None or len(syllables) != len(chars) or len(endings) != len(chars):
            stats["skip_misaligned"] += 1
            continue
        if not (DATA / "Wave" / (uid + ".wav")).is_file():
            stats["skip_missing_wav"] += 1
            continue
        stats["aligned"] += 1
        yield uid, chars, phones, endings, syllables, clean
    stats["limit_uid"] = limit
    return stats


def sweep(limit: int | None = None, log=print) -> tuple[dict[str, Reading], dict]:
    """Count every (onset, final, tone) reading on the labelling pair + syllable grid."""
    started = time.time()
    by_reading: dict[str, Reading] = {}
    stats = Counter()
    for uid, chars, phones, endings, syllables, clean in load_sentences(limit, log=log):
        owned: dict[str, list[Syllable]] = defaultdict(list)
        for j, phone in enumerate(phones):
            if phone[-1] not in "12345":
                stats["skip_odd_pinyin"] += 1
                continue
            ending = endings[j]
            if not ending[-1].isdigit():
                stats["skip_odd_ending"] += 1
                continue
            onset = phone[:-1].lower()
            final = ending[:-1].lower()
            syl = syllables[j]
            row = make_row(uid, j, len(chars), onset, final, int(phone[-1]),
                           int(chars[j]["break"]), syl["start_s"], syl["end_s"], clean)
            owned[row.reading].append(row)
        if not owned:
            continue
        for name, group_rows in owned.items():
            reading = by_reading.setdefault(name, Reading(
                name=name, onset=group_rows[0].onset, final=group_rows[0].final,
                tone=group_rows[0].tone))
            if len({r.group for r in group_rows}) != 1:
                reading.conflicting_sentences += 1
                continue
            if len(group_rows) > 1:
                reading.deduped_sentences += 1
            reading.rows.append(group_rows[0])
        if stats["aligned"] % 2000 == 0:
            log(f"  swept {stats['aligned']} sentences, {time.time() - started:.1f}s")
    stats["sweep_seconds"] = round(time.time() - started, 1)
    stats["readings"] = len(by_reading)
    log(json.dumps(stats, ensure_ascii=False))
    return by_reading, stats


def analyse_rime(wav, a, b):
    """Median rime-core shape of one syllable crop; the only audio-dependent step."""
    start = max(0, int((a - .1) * SR // HOP) * HOP)   # whole-hop start keeps the clock
    stop = min(len(wav), int((b + .1) * SR))
    env, voiced = coverage.analyse(wav[start:stop])
    times = (start + np.arange(len(voiced)) * HOP) / SR
    middle = (times >= a + .35 * (b - a)) & (times <= a + .65 * (b - a))
    selected = middle & voiced
    if selected.sum() < 3 or selected.sum() < .5 * middle.sum():
        return None
    return np.median(coverage.frame_shape(env[selected]), axis=0)


def measure_rows(rows: list[Syllable], log=print) -> tuple[list[Syllable], int]:
    """Analyse the kept rows, one WAV read per sentence, and the rime crop only."""
    by_uid: dict[str, list[Syllable]] = defaultdict(list)
    for row in rows:
        by_uid[row.uid].append(row)
    kept, rejected = [], 0
    for done, (uid, group) in enumerate(by_uid.items(), 1):
        wav = read_bznsyp_wav_24k(DATA / "Wave" / (uid + ".wav"))
        for row in group:
            shape = analyse_rime(wav, row.start, row.end)
            if shape is None:
                rejected += 1
                continue
            row.shape = shape
            kept.append(row)
        if done % 40 == 0:
            log(f"    {done}/{len(by_uid)} sentences, {len(kept)} clips, {rejected} rejected")
    log(f"  measured {len(kept)} clips, rejected {rejected} for voicing")
    return kept, rejected


# --------------------------------------------------------------------------- models
def centroid(rows, conditions) -> np.ndarray | None:
    picked = [r.shape for r in rows if all(getattr(r, k) == v for k, v in conditions)]
    if not picked:
        return None
    return np.mean(picked, axis=0)


def predict(train, row, model: str, shuffled: dict[str, list[str]]):
    if model == "ignore":
        return centroid(train, [])
    if model == "bin":
        return centroid(train, [("group", row.group)])
    if model == "punctuation":
        return centroid(train, [("punct_group", row.punct_group)])
    if model == "position":
        return centroid(train, [("position", row.position)])
    if model == "full":
        # Boundary crossed with the sentence-position contrast.
        return centroid(train, [("group", row.group), ("position", row.position)])
    if model == "shuffle":
        # Same fold shape, labels permuted inside the training set only.
        labels = shuffled[row.group]
        picked = [r.shape for r, g in zip(train, labels) if g == row.group]
        return np.mean(picked, axis=0) if picked else None
    raise ValueError(model)


def crossvalidate(rows: list[Syllable], rng) -> tuple[list[dict], dict[str, dict]]:
    """Five-fold whole-sentence cross-validation inside one reading."""
    scored = []
    for fold in range(FOLDS):
        train = [r for r in rows if r.fold != fold]
        test = [r for r in rows if r.fold == fold]
        if not train or not test:
            raise ValueError(f"Empty train or test in fold {fold}")
        assert not ({r.uid for r in train} & {r.uid for r in test})
        labels = [r.group for r in train]
        rng.shuffle(labels)
        shuffled = {g: list(labels) for g in GROUPS}
        for row in test:
            db = {}
            for model in MODELS:
                value = predict(train, row, model, shuffled)
                db[model] = (None if value is None
                             else float(np.sqrt(np.mean((row.shape - value) ** 2))))
            scored.append(dict(uid=row.uid, index=row.index, fold=fold, group=row.group,
                               punct_group=row.punct_group, position=row.position,
                               break_=row.break_, db=db))
    per_model = {}
    for model in MODELS:
        values = [s["db"][model] for s in scored if s["db"][model] is not None]
        if not values:
            raise ValueError(f"{model} never produced a centroid")
        per_model[model] = dict(n=len(values), mean_db=float(np.mean(values)),
                                median_db=float(np.median(values)),
                                missing=len(scored) - len(values))
    return scored, per_model


def paired_test(scored: list[dict], model_a: str, model_b: str, draws: int = 4000) -> dict:
    """Mean per-clip dB difference with a sentence-level bootstrap interval."""
    delta = np.array([s["db"][model_a] - s["db"][model_b] for s in scored
                      if s["db"][model_a] is not None and s["db"][model_b] is not None])
    rng = np.random.default_rng(20260101)
    boot = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(draws)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return dict(mean_delta_db=float(delta.mean()), ci95=[float(low), float(high)],
                significant=bool(high < 0 or low > 0), wins=float(np.mean(delta < 0)),
                n=len(delta))


def fold_breakdown(scored: list[dict]) -> dict:
    out = {}
    for fold in range(FOLDS):
        rows = [s for s in scored if s["fold"] == fold]
        means = {m: float(np.mean([s["db"][m] for s in rows])) for m in MODELS}
        out[str(fold)] = dict(
            n=len(rows), mean_db=means,
            bin_better_than_ignore=means["bin"] < means["ignore"],
            bin_better_than_shuffle=means["bin"] < means["shuffle"],
            bin_better_than_full=means["bin"] < means["full"],
        )
    return out


def summarise_reading(reading: Reading, scored: list[dict], per_model: dict, rejected: int) -> dict:
    groups = Counter(s["group"] for s in scored)
    mean = {m: per_model[m]["mean_db"] for m in MODELS}
    median = {m: per_model[m]["median_db"] for m in MODELS}
    folds = fold_breakdown(scored)
    tests = {(a, b): paired_test(scored, a, b)
             for a, b in (("bin", "ignore"), ("bin", "shuffle"), ("full", "bin"),
                          ("punctuation", "ignore"), ("position", "ignore"))}
    benefit = bool(mean["bin"] < mean["ignore"] and mean["bin"] < mean["shuffle"])
    real = bool(benefit and tests[("bin", "ignore")]["significant"]
                and tests[("bin", "shuffle")]["significant"])
    delta = {f"{k}_minus_ignore": mean[k] - mean["ignore"] for k in MODELS if k != "ignore"}
    delta.update({f"{k}_minus_shuffle": mean[k] - mean["shuffle"] for k in MODELS
                  if k not in ("ignore", "shuffle")})
    return dict(
        reading=reading.name, onset=reading.onset, final=reading.final, tone=reading.tone,
        sentences=len(scored), clips=len(scored), rejected_unvoiced=rejected,
        deduped_sentences=reading.deduped_sentences,
        conflicting_sentences_excluded=reading.conflicting_sentences,
        n_continuing=groups["continuing"], n_boundary=groups["boundary"],
        n_punct_continuing=sum(s["punct_group"] == "continuing" for s in scored),
        n_punct_boundary=sum(s["punct_group"] == "boundary" for s in scored),
        positions=dict(sorted(Counter(s["position"] for s in scored).items())),
        breaks=dict(sorted(Counter(s["break_"] for s in scored).items())),
        rmse_db=mean, mean_db=mean, median_db=median,
        n_scored_per_model={m: per_model[m]["n"] for m in MODELS},
        missing_per_model={m: per_model[m]["missing"] for m in MODELS},
        delta_db=delta, paired_tests={f"{a}_vs_{b}": v for (a, b), v in tests.items()},
        benefits=benefit, benefits_after_bootstrap=real,
        folds=folds,
        folds_bin_better_than_ignore=sum(v["bin_better_than_ignore"] for v in folds.values()),
        folds_bin_better_than_shuffle=sum(v["bin_better_than_shuffle"] for v in folds.values()),
        fold_errors={m: [v["mean_db"][m] for v in folds.values()] for m in MODELS},
        text_punct_agrees_with_gold=sum(s["punct_group"] == s["group"] for s in scored),
        n_scored=len(scored),
    )


def pool(per_reading: dict[str, dict], model: str, key: str = "rmse_db") -> dict:
    names = list(per_reading)
    values = np.array([per_reading[n][key][model] for n in names], dtype=float)
    weights = np.array([per_reading[n]["n_scored"] for n in names], dtype=float)
    return dict(weighted=float(np.average(values, weights=weights)),
                equal=float(np.mean(values)),
                per_reading=dict(zip(names, values.tolist())),
                n_readings=len(names), total_sentences=int(weights.sum()))


def choose(readings: dict[str, Reading], log=print):
    gated, blocked = [], []
    for reading in readings.values():
        counts = reading.counts()
        record = dict(reading=reading.name, onset=reading.onset, final=reading.final,
                      tone=reading.tone, per_class=counts["per_class"],
                      per_fold_min=counts["per_fold_min"], per_fold=counts["per_fold"],
                      total=counts["total"],
                      deduped_sentences=reading.deduped_sentences,
                      conflicting_sentences_excluded=reading.conflicting_sentences,
                      checks=reading.gate())
        (gated if all(record["checks"].values()) else blocked).append(record)
    gated.sort(key=lambda r: (min(r["per_class"].values()), r["total"]), reverse=True)
    for rank, record in enumerate(gated):
        record["kept"] = rank < N_KEEP
        if not record["kept"]:
            record["reason"] = f"rank {rank + 1} beyond N_KEEP={N_KEEP}"
    blocked.sort(key=lambda r: (min(r["per_class"].values()), r["total"]), reverse=True)
    log(f"  readings clearing the gates: {len(gated)} of {len(readings)}")
    return gated[:N_KEEP], gated[N_KEEP:], blocked


def run(limit: int | None = None, n_keep: int | None = None, cap: int = CAP_PER_CLASS,
        log=print) -> dict:
    global N_KEEP
    if n_keep:
        N_KEEP = n_keep
    log("step 1: sweeping the labelling pairs")
    readings, sweep_stats = sweep(limit=limit, log=log)
    kept, over, blocked = choose(readings, log=log)
    if not kept:
        raise ValueError("No reading clears the sample gates")
    log(f"  kept: {[r['reading'] for r in kept]}")

    log("step 2: measuring kept readings (holdings drawn before any audio is read)")
    per_reading, details, scored_all = {}, {}, {}
    for index, record in enumerate(kept):
        reading = readings[record["reading"]]
        rng = np.random.default_rng(20261128 + index)
        holdings = {}
        for g in GROUPS:
            rows = sorted((r for r in reading.rows if r.group == g),
                          key=lambda r: (r.uid, r.index))
            rng.shuffle(rows)
            holdings[g] = rows
        chosen, rejected = [], 0
        for fold in range(FOLDS):
            wanted = []
            for g in GROUPS:
                in_fold = [r for r in holdings[g] if r.fold == fold]
                if cap:
                    in_fold = in_fold[:cap]
                wanted.extend(in_fold)
            measured, bad = measure_rows(wanted, log=log)
            rejected += bad
            chosen.extend(measured)
        # One vote per (sentence, syllable); a sentence never spans two folds.
        assert len({(r.uid, r.index) for r in chosen}) == len(chosen)
        for row in chosen:
            assert row.fold == fold_of(row.uid)
        class_present = {g: [sum(r.fold == f for r in chosen if r.group == g)
                             for f in range(FOLDS)] for g in GROUPS}
        assert all(v > 0 for counts in class_present.values() for v in counts), \
            "A fold lost a whole class"
        assert cap is None or all(v <= cap for counts in class_present.values() for v in counts)
        scored, per_model = crossvalidate(chosen, np.random.default_rng(7717 + index))
        per_reading[reading.name] = summarise_reading(reading, scored, per_model, rejected)
        details[reading.name] = dict(
            per_class={g: sum(r.group == g for r in chosen) for g in GROUPS},
            folds={str(f): sum(r.fold == f for r in chosen) for f in range(FOLDS)},
            folds_per_class={g: dict(zip(map(str, range(FOLDS)), class_present[g]))
                             for g in GROUPS},
            breaks=dict(sorted(Counter(r.break_ for r in chosen).items())),
            counts=reading.counts()["per_class"],)
        scored_all[reading.name] = scored
        summary = per_reading[reading.name]
        log(f"  {reading.name}: n={summary['n_scored']} "
            f"({summary['n_continuing']}/{summary['n_boundary']}) "
            + " ".join(f"{m}={summary['rmse_db'][m]:.3f}" for m in MODELS)
            + f" benefits={summary['benefits']}")

    for name, scored in scored_all.items():
        fold_seen = defaultdict(set)
        for s in scored:
            fold_seen[s["uid"]].add(s["fold"])
        assert all(len(v) == 1 for v in fold_seen.values()), f"{name}: sentence split across folds"

    pooled = {m: pool(per_reading, m) for m in MODELS}
    benefits = {n: per_reading[n]["benefits"] for n in per_reading}
    solid = {n: per_reading[n]["benefits_after_bootstrap"] for n in per_reading}
    return dict(
        protocol=dict(
            corpus="BZNSYP (one speaker), gold .interval syllable grid",
            prosody_file=str(PROSODY.relative_to(EXP_DIR.parent)).replace("\\", "/"),
            limit_uid=limit, gate_min_class=GATE_MIN_CLASS, gate_min_fold=GATE_MIN_FOLD,
            gate_min_total=GATE_MIN_TOTAL, folds=FOLDS, n_keep=N_KEEP,
            cap_per_class_per_fold=cap, seed=SEED,
            holdings="each class sampled at random before measuring, up to the cap",
            target="median 30-point rime-core shape (250-4500 Hz, log spaced, mean removed, dB)",
            rime_core="[35%, 65%] of the gold rime, >=3 voiced frames, >= half voiced",
            boundary_factor="gold break in {3,4} = boundary, {1,2} = continuing",
            position_factor="sentence-initial / middle / sentence-final syllable",
            models=list(MODELS),
        ),
        sweep=sweep_stats,
        candidates=dict(
            kept=[{k: v for k, v in r.items() if k != "kept"} for r in kept],
            above_gates_beyond_keep=over, blocked=blocked,
            n_gated=len(kept) + len(over), n_blocked=len(blocked)),
        per_reading=per_reading,
        clip_details=details,
        pooled={m: {k: v for k, v in pooled[m].items() if k != "per_reading"} for m in MODELS},
        pooled_per_reading={m: pooled[m]["per_reading"] for m in MODELS},
        benefits=benefits,
        n_benefit=sum(benefits.values()),
        n_not_benefit=len(benefits) - sum(benefits.values()),
        not_benefiting=[n for n, v in benefits.items() if not v],
        benefits_after_bootstrap=solid,
        n_benefit_after_bootstrap=sum(solid.values()),
        not_benefiting_after_bootstrap=[n for n, v in solid.items() if not v],
        scored=scored_all,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Text-only context factors on BZNSYP rime cores.")
    parser.add_argument("--limit-uid", type=int, default=None,
                        help="Only sweep uids <= this number (speed knob; note it in the JSON).")
    parser.add_argument("--n-keep", type=int, default=None,
                        help="How many top-support readings to report (default 10).")
    parser.add_argument("--cap", type=int, default=CAP_PER_CLASS,
                        help="Clips per class per fold (0 = no cap).")
    args = parser.parse_args(argv)
    result = run(limit=args.limit_uid, n_keep=args.n_keep, cap=args.cap or None)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False,
                                 default=float), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "scored"},
                     ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
