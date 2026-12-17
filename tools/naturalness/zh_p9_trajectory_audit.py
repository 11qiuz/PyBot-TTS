"""Reproduce the Mandarin transition coverage audit in p9_history.md.

Only the index's DEV text is used here. No DEV waveform is opened.
The first column describes an actual path. All the other columns are
upper bounds on the availability of a *local* recorded transition.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .zh_p9_trajectory import _neighbors, controls
from .zh_p9_trajectory_cadence import Cadence
from .zh_p9_trajectory_index import Voice, VOICE
from .zh_p9_trajectory_voice import _DEFAULT


def _keys(a, b):
    onset, final = a["onset"], a["final"]
    following = b["onset"], b["final"]
    return (
        (a["tone"], onset, final, b["tone"], *following),
        (onset, final, *following),
        (final, *following),
        (final, b["onset"]),
    )


def inventory(tokens):
    neighbors = _neighbors(tokens[:-1], tokens[1:]) & (tokens["pause"][:-1] < 35)
    counts = [Counter() for _ in range(4)]
    for i in np.flatnonzero(neighbors):
        for counter, key in zip(counts, _keys(tokens[i], tokens[i + 1])):
            counter[key] += 1
    return counts


def evidence(tokens, inventory_counts, utterances):
    data = Counter()
    for utt in utterances:
        data["texts"] += 1
        for i, (a, b) in enumerate(zip(utt.units, utt.units[1:])):
            if a["pause_after_ms"] >= 35:
                continue
            data["boundaries"] += 1
            left, right = tokens[utt.path[i : i + 2]]
            contiguous = _neighbors(left, right) and left["pause"] < 35
            data["actually_contiguous"] += int(contiguous)
            counts = [c[key] for c, key in zip(inventory_counts, _keys(a, b))]
            data["both_with_tones"] += int(counts[0] > 0)
            data["both_without_tones"] += int(counts[1] > 0)
            data["rime_onset_rime"] += int(counts[2] > 0)
            data["rime_onset_rime_at_least_four"] += int(counts[2] >= 4)
            data["rime_onset"] += int(counts[3] > 0)
    return dict(data)


def dev_texts():
    from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached

    ids = get_splits()[1]
    texts = load_v15_index_cached()["train_utt_metas"]
    return [(uid, texts[uid]["text"]) for uid in ids]


def report(voice):
    from .zh_p9_trajectory_bank import eligible
    from .zh_p9_trajectory_eval import corpus

    expected, _ = eligible()
    if voice.train_ids.tolist() != expected:
        raise ValueError("Expected the full isolated TRAIN inventory")
    counts = inventory(voice.tokens)
    result = dict(
        train_hash=voice.meta["split_sha256"],
        utterances=len(voice.train_ids),
        tokens=len(voice.tokens),
        transitions=counts[0].total(),
        pause_ms=35,
    )
    sets = {"dev60": dev_texts(), "dev26": corpus("conversation") + corpus("dev10")}
    for label, rows in sets.items():
        planned = (controls(voice, s, _DEFAULT, cadence=Cadence(1.0, 1.0)) for _, s in rows)
        result[label] = evidence(voice.tokens, counts, planned)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    body = json.dumps(report(Voice(args.voice)), indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as out:
            out.write(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
