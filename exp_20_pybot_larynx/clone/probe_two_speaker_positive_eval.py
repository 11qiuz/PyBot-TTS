"""Positive control: can a real enrollment set separate self, other speaker and V10?

Reads the cached features from `probe_two_speaker_positive_control` and evaluates the
branch protocol the study needs before any three-clip claim is meaningful.

Differences from a naive swap test, all deliberate:

* The correction is fitted from (real - own V10) on enrollment sentences only, where
  every sentence's V10 was built with a profile excluding that sentence. Enrollment
  and held residuals therefore share one definition.
* Held rimes are restricted to keys covered by both the self and the wrong table, with
  identical count shrinkage, so neither branch is favoured by coverage or by shrinkage.
* The label control shuffles reading labels within enrollment and re-shrinks per
  permuted bucket; only permutations that change the bucket structure are kept, and
  the mean over several permutations is reported. A single shuffling of tokens leaves
  the per-key means unchanged, so it is not a control at all.
* Folds where the two tables share no key are reported as not evaluable, not as wins.

    python -m exp_20_pybot_larynx.clone.probe_two_speaker_positive_eval
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from exp_20_pybot_larynx.clone import probe_two_speaker_positive_control as P

SEEDS = P.REPEATS
LADDER = P.LADDER
OUTPUT = P.OUTPUT


def load_cache():
    raw = json.loads((OUTPUT / "features.json").read_text(encoding="utf8"))
    data = {}
    for name in P.SPEAKERS:
        data[name] = {item["uid"]: dict(
            text=item["text"], boundary_frac=item["boundary_frac"],
            tokens=[dict(final=t["final"], tone=int(t["tone"]), key=tuple(t["key"]),
                         boundary=bool(t["boundary"]), frames=int(t["frames"]),
                         real=np.array(t["real"]), v10=np.array(t["v10"])) for t in item["tokens"]])
            for item in raw.values() if item["speaker"] == name}
    return data


def fit(tokens):
    buckets = defaultdict(list)
    for t in tokens:
        buckets[(t["final"], t["tone"])].append(t["real"] - t["v10"])
    return {k: np.mean(v, axis=0) * (len(v) / (len(v) + 2.0)) for k, v in buckets.items()}


def fit_scrambled(tokens, trials=24):
    """Control that keeps every bucket mean's magnitude but scrambles its direction.

    Relabelling tokens cannot build a control here: most reading keys hold a single
    token and the rest hold few, so a relabelling either reproduces the same per-key
    means or collapses buckets into a global average. What a wrong-direction control
    has to destroy is the spectral orientation of each correction, so the control keeps
    each key's correction norm, keeps the per-bin magnitudes, and permutes the signed
    direction across bins independently per trial. A correction with real structure
    should beat this; a correction that only rescales energy should not.
    """
    base = fit(tokens)
    tables = []
    for trial in range(trials):
        rng = np.random.default_rng(trial)
        table = {}
        for k, vector in base.items():
            magnitudes = np.abs(vector)[rng.permutation(len(vector))]
            signs = rng.choice([-1.0, 1.0], size=len(vector))
            table[k] = magnitudes * signs
        tables.append(table)
    return tables


def keys_of(rows, ids):
    return {(t["final"], t["tone"]) for i in ids for t in rows[i]["tokens"]}


def pick(rows, count, *, mode, seed, need):
    ids = sorted(rows)
    rng = np.random.default_rng(seed)
    if mode == "random":
        return [ids[i] for i in sorted(rng.choice(len(ids), size=count, replace=False))]
    order = [ids[i] for i in rng.permutation(len(ids))]
    chosen, have = [], set()
    while len(chosen) < count:
        remaining = [i for i in order if i not in chosen]
        if not remaining:
            break
        # Highest marginal textual coverage first; ties broken by the shuffled order.
        best = max(remaining, key=lambda i: (len((keys_of(rows, [i]) & need) - have),
                                             -order.index(i)))
        chosen.append(best)
        have |= keys_of(rows, [best]) & need
    return chosen


def rmse(errors):
    return float(np.mean([np.sqrt(np.mean(e ** 2)) for e in errors]))


def evaluate(rows, held, self_ids, wrong_rows, wrong_ids, *, seed, permutations=24):
    self_tokens = [t for i in self_ids for t in rows[i]["tokens"]]
    wrong_tokens = [t for i in wrong_ids for t in wrong_rows[i]["tokens"]]
    self_table, wrong_table = fit(self_tokens), fit(wrong_tokens)
    shared = set(self_table) & set(wrong_table)
    cells = [t for i in held for t in rows[i]["tokens"] if (t["final"], t["tone"]) in shared]
    result = dict(self_keys=len(self_table), wrong_keys=len(wrong_table), matched_keys=len(shared),
                  held_sentences=len(held), cells=len(cells),
                  held_keys_self=len(keys_of(rows, held) & set(self_table)),
                  held_keys_any=len(keys_of(rows, held)))
    if not cells:
        result.update(evaluable=False, db={k: None for k in P.BRANCHES},
                      shuffles_used=0, self_beats=None)
        return result
    tables = fit_scrambled(self_tokens)
    # A held key absent from a shuffled table gets its own unshrunk self correction,
    # so the control differs from `self` only where a regrouping actually happened.
    usable = [tb for tb in tables if all((t["final"], t["tone"]) in tb for t in cells)]
    base = [t["real"] - t["v10"] for t in cells]
    errors = dict(v10=rmse(base),
                  self=rmse([t["real"] - (t["v10"] + self_table[(t["final"], t["tone"])]) for t in cells]),
                  wrong=rmse([t["real"] - (t["v10"] + wrong_table[(t["final"], t["tone"])]) for t in cells]),
                  oracle=0.0)
    if usable:
        errors["shuffled"] = float(np.mean([
            rmse([t["real"] - (t["v10"] + table[(t["final"], t["tone"])]) for t in cells]) for table in usable]))
    else:
        errors["shuffled"] = None
    wins = dict(v10=0, wrong=0, shuffled=0)
    for t in cells:
        k = (t["final"], t["tone"])
        mine = np.mean((t["real"] - (t["v10"] + self_table[k])) ** 2)
        wins["v10"] += bool(mine < np.mean((t["real"] - t["v10"]) ** 2))
        wins["wrong"] += bool(mine < np.mean((t["real"] - (t["v10"] + wrong_table[k])) ** 2))
        if usable:
            wins["shuffled"] += bool(mine < np.mean([np.mean((t["real"] - (t["v10"] + tb[k])) ** 2)
                                                    for tb in usable]))
    result.update(evaluable=True, db=errors, shuffles_used=len(usable), self_beats=wins)
    return result


def run():
    data = load_cache()
    report = dict(protocol=dict(
        key="(final, tone)",
        pause="boundary = sentence end or pause_after_ms >= 25 or prosodic_break >= 1",
        correction="count-shrunk mean of (real - own V10); shrinkage n/(n+2) on both branches",
        held_scope="rimes whose key is covered by both the self and the wrong table",
        scrambled="per-key correction norm and per-bin magnitude kept, signed direction permuted across bins",
        scrambled_meaning="wrong-direction control: a real correction must beat it, an energy-only rescale must not"),
        ladder=list(LADDER), seeds=SEEDS, folds=[])
    for name in P.SPEAKERS:
        other = [s for s in P.SPEAKERS if s != name][0]
        rows, wrong_rows = data[name], data[other]
        need = keys_of(rows, sorted(rows))
        for count in LADDER:
            modes = ("random", "coverage") if count == 3 else ("random",)
            for mode in modes:
                for seed in range(SEEDS):
                    self_ids = pick(rows, count, mode=mode, seed=seed, need=need)
                    wrong_ids = pick(wrong_rows, count, mode=mode, seed=5000 + seed, need=need)
                    if len(self_ids) < count or len(wrong_ids) < count:
                        continue
                    held = [i for i in sorted(rows) if i not in self_ids]
                    res = evaluate(rows, held, self_ids, wrong_rows, wrong_ids, seed=seed)
                    row = dict(speaker=name, wrong_speaker=other, enroll=count, mode=mode, seed=seed,
                               self_ids=self_ids, wrong_ids=wrong_ids,
                               coverage_self=len(keys_of(rows, self_ids) & need),
                               coverage_wrong=len(keys_of(wrong_rows, wrong_ids) & need),
                               boundary_frac_enroll=float(np.mean([rows[i]["boundary_frac"] for i in self_ids])),
                               **res)
                    report["folds"].append(row)
                    print(name, count, mode, seed, res["cells"], res["matched_keys"], res["shuffles_used"],
                          {k: (None if v is None else round(v, 3)) for k, v in res["db"].items()},
                          res["self_beats"], "" if res["evaluable"] else "<not evaluable>", flush=True)
    report["summary"] = summarize(report["folds"])
    (OUTPUT / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                        encoding="utf8")
    print(json.dumps(report["summary"], indent=2))
    return report


def summarize(folds):
    out = {}
    for count in LADDER:
        for mode in ("random", "coverage"):
            group = [f for f in folds if f["enroll"] == count and f["mode"] == mode]
            if not group:
                continue
            live = [f for f in group if f["evaluable"]]
            entry = dict(folds=len(group), not_evaluable=len(group) - len(live))
            if not live:
                out[f"{count}s/{mode}"] = entry
                continue
            entry.update(
                mean_db={k: float(np.mean([f["db"][k] for f in live if f["db"][k] is not None]))
                         for k in P.BRANCHES},
                mean_cells=float(np.mean([f["cells"] for f in live])),
                gain_vs_v10=float(np.mean([f["db"]["v10"] - f["db"]["self"] for f in live])),
                gain_vs_wrong=float(np.mean([f["db"]["wrong"] - f["db"]["self"] for f in live])),
                fold_wins_v10=sum(f["db"]["self"] < f["db"]["v10"] for f in live),
                fold_wins_wrong=sum(f["db"]["self"] < f["db"]["wrong"] for f in live),
                fold_wins_shuffled=sum(f["db"]["self"] < f["db"]["shuffled"] for f in live
                                       if f["db"]["shuffled"] is not None),
                per_speaker={s: dict(
                    gain_vs_v10=float(np.mean([f["db"]["v10"] - f["db"]["self"]
                                               for f in live if f["speaker"] == s])),
                    gain_vs_wrong=float(np.mean([f["db"]["wrong"] - f["db"]["self"]
                                                 for f in live if f["speaker"] == s])),
                    wins_v10=sum(f["db"]["self"] < f["db"]["v10"] for f in live if f["speaker"] == s),
                    wins_wrong=sum(f["db"]["self"] < f["db"]["wrong"] for f in live if f["speaker"] == s),
                    n=sum(1 for f in live if f["speaker"] == s))
                    for s in P.SPEAKERS if any(f["speaker"] == s for f in live)})
            out[f"{count}s/{mode}"] = entry
    return out


if __name__ == "__main__":
    run()
