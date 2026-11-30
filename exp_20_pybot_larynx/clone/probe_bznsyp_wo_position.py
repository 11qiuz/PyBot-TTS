"""Cross-validate a real-rime centroid conditioned on a gold BZNSYP prosodic boundary.

One speaker, the character 我, transcript wo3, interval label uo3. Each query
utterance occurs once. Rank IDs by a fixed hash before measuring audio, assign
each boundary group round-robin to five folds, then take the first nine usable
utterances in each group of each fold. Reliability needs three voiced frames
and at least half of the annotated rime middle voiced. Compare overall,
position-conditioned and intentionally swapped training centroids. Require
both pooled groups to improve and at least four held folds to improve overall.
"""
from collections import Counter, defaultdict
import hashlib
import json
import re

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_v15_bznsyp_tts.index_bznsyp_v15 import (
    _parse_interval_file, _parse_prosody_text, _read_text_graceful, read_bznsyp_wav_24k,
)

DATA = EXP_DIR.parent / "legacy" / "exp_v15_bznsyp_tts" / "bznsyp_data" / "BZNSYP"
OUTPUT = EXP_DIR / "samples" / "bznsyp_wo_position" / "pilot.json"
GROUPS = ("continuing", "boundary")


def candidates():
    lines = _read_text_graceful(DATA / "ProsodyLabeling" / "000001-010000.txt").splitlines()
    by_uid = defaultdict(list)
    for i, line in enumerate(lines[:-1]):
        m = re.match(r"^(\d{6})\s+(.+)$", line)
        if not m or "我" not in m[2]:
            continue
        uid = m[1]
        clean, chars = _parse_prosody_text(m[2])
        phones = lines[i+1].lower().split()
        if len(chars) != len(phones):
            continue
        # The transcript and TextGrid must agree on both character position
        # and rime; the grid uses onsetless uo3 for transcript wo3.
        path = DATA / "PhoneLabeling" / (uid + ".interval")
        syllables = _parse_interval_file(path)
        endings = [p for p in re.findall(r'^"([^"]+\d)"\s*$', _read_text_graceful(path), re.M)
                   if p != "sp1"]
        if not syllables or len(syllables) != len(chars) or len(endings) != len(chars):
            continue
        for j, c in enumerate(chars):
            if c["ch"] == "我" and phones[j] == "wo3" and endings[j] == "uo3":
                label = GROUPS[int(c["break"] >= 3)]
                by_uid[uid].append(dict(uid=uid, index=j, text=clean, group=label, boundary=c["break"],
                                        start=syllables[j]["split_s"], end=syllables[j]["end_s"]))
    groups = defaultdict(list)
    conflicts = 0
    for rows in by_uid.values():
        if len({r["group"] for r in rows}) != 1:
            conflicts += 1
            continue
        row = rows[0]
        groups[row["group"]].append(row)
    for rows in groups.values():
        rows.sort(key=lambda r: hashlib.sha256(("wo3-position-v1/" + r["uid"]).encode()).digest())
    return groups, conflicts


def measure(row):
    wav = read_bznsyp_wav_24k(DATA / "Wave" / (row["uid"] + ".wav"))
    # Snapping the context crop to whole hops preserves the recording's clock.
    a, b = row["start"], row["end"]
    start = max(0, int((a - .1) * SR // HOP) * HOP)
    stop = min(len(wav), int((b + .1) * SR))
    env, voiced = coverage.analyse(wav[start:stop])
    times = (start + np.arange(len(voiced)) * HOP) / SR
    middle = (times >= a + .35 * (b-a)) & (times <= a + .65 * (b-a))
    selected = middle & voiced
    if selected.sum() < 3 or selected.sum() < .5 * middle.sum():
        return None
    return {**row, "shape": np.median(coverage.frame_shape(env[selected]), axis=0),
            "voiced": int(selected.sum()), "middle": int(middle.sum())}


def text_group(text, index):
    hanzi = [m.start() for m in re.finditer(r"[\u4e00-\u9fff]", text)]
    pos = hanzi[index]
    if text[pos] != "我":
        raise ValueError("Syllable index does not point to 我")
    after = text[pos + 1:].lstrip()
    return "boundary" if not after or after[0] in "，。！？；：,…!?;:." else "continuing"


def crossvalidate(rows):
    predictions = []
    for fold in range(5):
        train = [r for r in rows if r["fold"] != fold]
        centers = {g: np.mean([r["shape"] for r in train if r["group"] == g], axis=0) for g in GROUPS}
        shared = np.mean(list(centers.values()), axis=0)
        for r in rows:
            if r["fold"] != fold:
                continue
            opposite = GROUPS[1 - GROUPS.index(r["group"])]
            inferred = text_group(r["text"], r["index"])
            conditions = {"shared": shared, "position": centers[r["group"]], "swapped": centers[opposite],
                          "punctuation": centers[inferred]}
            errors = {k: float(np.sqrt(np.mean((r["shape"] - v) ** 2))) for k, v in conditions.items()}
            predictions.append({**r, "text_group": inferred, "shape": r["shape"].tolist(), "db": errors})
    return predictions


def summary(rows):
    means = {m: float(np.mean([r["db"][m] for r in rows])) for m in ("shared", "position", "swapped", "punctuation")}
    return dict(n=len(rows), mean_db=means, shared_minus_position=means["shared"] - means["position"],
                wins_against_shared=sum(r["db"]["position"] < r["db"]["shared"] for r in rows),
                punctuation_correct=sum(r["text_group"] == r["group"] for r in rows))


def run():
    groups, conflicts = candidates()
    if set(groups) != set(GROUPS):
        raise ValueError("Missing boundary class")
    chosen, rejected, unpaired = [], [], []
    for fold in range(5):
        usable = {}
        for group in GROUPS:
            usable[group] = []
            for row in groups[group][fold::5]:
                measured = measure(row)
                if measured is None:
                    rejected.append(dict(uid=row["uid"], group=group, fold=fold))
                    continue
                usable[group].append({**measured, "fold": fold})
                if len(usable[group]) == 9:
                    break
        count = min(map(len, usable.values()))
        if not count:
            raise ValueError(f"Empty fold: {fold}")
        for group in GROUPS:
            chosen.extend(usable[group][:count])
            unpaired.extend(r["uid"] for r in usable[group][count:])
    assert len(set(r["uid"] for r in chosen)) == len(chosen)
    scored = crossvalidate(chosen)
    by_group = {g: summary([r for r in scored if r["group"] == g]) for g in GROUPS}
    by_fold = {str(f): summary([r for r in scored if r["fold"] == f]) for f in range(5)}
    good_folds = sum(s["shared_minus_position"] > 0 for s in by_fold.values())
    result = dict(candidate_uids={g: len(rows) for g, rows in groups.items()}, conflicting_uids=conflicts,
                  excluded_acoustic=rejected, excluded_for_balance=unpaired, break_counts=dict(Counter(r["boundary"] for r in scored)),
                  overall=summary(scored), by_group=by_group, by_fold=by_fold, folds_improved=good_folds,
                  passed=all(s["shared_minus_position"] > 0 for s in by_group.values()) and good_folds >= 4, rows=scored)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    run()
