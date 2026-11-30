"""Is the positive control's self advantage larger than sampling noise?

The ladder shows self beating V10 by about 0.1 dB at the largest enrollment and by
about 0.04 dB at three sentences. Before that gap is read as "enrollment size is the
bottleneck", the same folds must be asked how much scatter a correction with no real
structure produces. The test refits the correction from enrollment residuals whose
reading keys are permuted between sentences, keeping every token and every key count,
then scores the held rimes with that meaningless table. If the real correction sits
inside the permutation spread, the positive control has not established that a
per-reader correction transfers at all.

    python -m exp_20_pybot_larynx.clone.probe_positive_control_null
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from exp_20_pybot_larynx.clone import probe_two_speaker_positive_control as P
from exp_20_pybot_larynx.clone import probe_two_speaker_positive_eval as E

TRIALS = 200


def fit_permuted(self_tokens, held_tokens, seed):
    """Refit after giving each reading key another sentence's residuals.

    The key set and every key's sample count are kept, so the table's shape is
    unchanged; only which residual lands in which bucket is random. That is what a
    correction with no reading-specific content would look like.
    """
    keys = [(t["final"], t["tone"]) for t in self_tokens]
    residuals = [t["real"] - t["v10"] for t in self_tokens]
    counts = defaultdict(int)
    for k in keys:
        counts[k] += 1
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(residuals))
    table, cursor = {}, 0
    for k in sorted(counts, key=str):
        n = counts[k]
        block = [residuals[i] for i in order[cursor:cursor + n]]
        cursor += n
        table[k] = np.mean(block, axis=0) * (n / (n + 2.0))
    return table


def run():
    data = E.load_cache()
    out = {}
    for speaker in P.SPEAKERS:
        rows = data[speaker]
        need = E.keys_of(rows, sorted(rows))
        for rung in P.LADDER:
            real_gain, null_gain, skipped = [], [], 0
            for seed in range(P.REPEATS):
                self_ids = E.pick(rows, rung, mode="random", seed=seed, need=need)
                held = [i for i in sorted(rows) if i not in self_ids]
                self_tokens = [t for i in self_ids for t in rows[i]["tokens"]]
                held_tokens = [t for i in held for t in rows[i]["tokens"]]
                table = E.fit(self_tokens)
                empty = E.fit(held_tokens)  # only used for its key set
                shared = set(table) & set(empty)
                cells = [t for t in held_tokens if (t["final"], t["tone"]) in shared]
                if not cells:
                    skipped += 1
                    continue
                base = E.rmse([t["real"] - t["v10"] for t in cells])
                mine = E.rmse([t["real"] - (t["v10"] + table[(t["final"], t["tone"])]) for t in cells])
                real_gain.append(base - mine)
                draws = []
                for trial in range(TRIALS):
                    perm = fit_permuted(self_tokens, held_tokens, seed * 1000 + trial)
                    if not all((t["final"], t["tone"]) in perm for t in cells):
                        continue
                    draws.append(base - E.rmse([
                        t["real"] - (t["v10"] + perm[(t["final"], t["tone"])]) for t in cells]))
                if draws:
                    null_gain.append(float(np.mean(draws)))
            if real_gain and null_gain:
                key = f"{speaker}/{rung}s"
                out[key] = dict(
                    real_gain_mean=float(np.mean(real_gain)),
                    real_gain_median=float(np.median(real_gain)),
                    real_gain_min=float(np.min(real_gain)),
                    null_gain_mean=float(np.mean(null_gain)),
                    exceed=float(np.mean([r > n for r, n in zip(real_gain, null_gain)])),
                    folds=len(real_gain), skipped=skipped)
                print(key, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[key].items()},
                      flush=True)
            else:
                print(key if False else f"{speaker}/{rung}s skipped={skipped} no usable held cells",
                      flush=True)
    (P.OUTPUT / "null_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")
    return out


if __name__ == "__main__":
    run()
