"""Swap three-clip Mandarin rime corrections against matched wrong-speaker vowels.

Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_three_clip_speaker_swap.
Only enrollment data are aligned while fitting. Held-out waves are first opened for scoring
after every version in the recording-source fold has been rendered from text.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from exp_20_pybot_larynx.clone import probe_zh_final_coverage as p
from exp_20_pybot_larynx.clone.probe_sparkle_control_swap import TRAIN
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import recordings_by_speaker


WRONG = ("SSB0502", "SSB1593")
OUTPUT = p.EXP_DIR / "samples" / "sparkle_three_clip_matched_speakers"


def spoken_tokens(clip, profile, kb, base, phase):
    ctrl, spans, _, wav = p.plan(clip, profile, kb, base, phase)
    natural, native = p.analyse(clip.wav), p.analyse(wav)
    pairs = p.matched_frames(natural, native, ctrl, spans)
    anchors = p.learn_tokens(clip, natural, native, pairs)
    for (span, _, indices), (_, source, values) in zip(pairs, anchors, strict=True):
        yield (span.final, int(span.tone)), (source, len(indices), values)


def matched_tables(groups):
    """Identical rime, lexical tone, counts, source weights and shrinkage for the three tables."""
    balanced = [[], [], []]
    for key in sorted(set.intersection(*(set(g) for g in groups))):
        pools = [g[key] for g in groups]
        pivot = min(pools, key=len)
        chosen = []
        for pool in pools:
            cost = np.abs(np.log([v[1] for v in pivot])[:, None] - np.log([v[1] for v in pool]))
            rows, cols = linear_sum_assignment(cost)
            assert list(rows) == list(range(len(pivot)))
            chosen.append([pool[col] for col in cols])
        for triplet in zip(*chosen, strict=True):
            for tokens, (_, _, values) in zip(balanced, triplet, strict=True):
                tokens.append((key[0], triplet[0][0], values))
    tables = [p.make_table(tokens) for tokens in balanced]
    support = {f: n for f, (_, n) in tables[0].items()}
    assert all({f: n for f, (_, n) in t.items()} == support for t in tables)
    return dict(zip(("target", *WRONG), tables)), len(balanced[0]), support


def synthesize_text(clip, profile, kb, base, phase, tables):
    text_only = p.Clip(clip.uid, clip.source, clip.text, np.empty(0))
    ctrl, spans, settings, v10 = p.plan(text_only, profile, kb, base, phase)
    waves = {"v10": v10}
    for label, table in tables.items():
        edited = p.residual_control(ctrl, spans, table)
        p.check_controls(ctrl, edited)
        waves[label] = p.synthesize_larynx_v2(edited, **settings)
        assert len(waves[label]) == len(v10)
    return ctrl, spans, waves


def evaluate(clip, forecast, support):
    ctrl, spans, waves = forecast
    natural, native = p.analyse(clip.wav), p.analyse(waves["v10"])
    matches = p.matched_frames(natural, native, ctrl, spans)
    levels = p.listen_levels({"real": clip.wav, **waves})
    mel = p.mel_shape(levels["real"])
    row = dict(id=clip.uid, source=clip.source, covered=sum(s.final in support for s, _, _ in matches),
               rimes=len(matches), mel={}, vowel={})
    for label in waves:
        emitted = native if label == "v10" else p.analyse(levels[label])
        scores = p.score(levels[label], emitted, natural, mel, matches)
        vowels = [f["db"] for f in scores["finals"] if f["final"] in support]
        row["mel"][label] = scores["mel_db"]
        row["vowel"][label] = float(np.mean(vowels)) if vowels else None
    return row


def summarize(rows, metric):
    valid = [r for r in rows if r[metric]["target"] is not None]
    sources = sorted({r["source"] for r in valid})
    means = {s: {k: float(np.mean([r[metric][k] for r in valid if r["source"] == s]))
                 for k in ("v10", "target", *WRONG)} for s in sources}
    return dict(scored=len(valid), source_means=means,
                equal_source={k: float(np.mean([v[k] for v in means.values()])) for k in means[sources[0]]},
                target_vs={k: dict(source_wins=sum(v["target"] < v[k] for v in means.values()),
                                   clip_wins=sum(r[metric]["target"] < r[metric][k] for r in valid),
                                   clip_ties=sum(r[metric]["target"] == r[metric][k] for r in valid))
                           for k in ("v10", *WRONG)})


def run(output: Path = OUTPUT):
    clips = p.load_clips(p.DEMO / "sparkle_manifest.json")
    by_id = {c.uid: c for c in clips}
    records = recordings_by_speaker()
    wrong = [[p.Clip(r.uid, 100 + i, r.text, _active_slice(_read_wav(r.path), r.start, r.stop))
              for i, r in enumerate(records["zh", person])] for person in WRONG]
    kb = p.AcousticKnowledgeStage7.load(p.STAGE7_KNOWLEDGE_PATH)
    base = p.load_base_speaker_profile()
    phase = p.load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    report = dict(matching="same rime and lexical tone; count limited by least frequent donor, paired by duration",
                  wrong_pool_sizes={k: len(v) for k, v in zip(WRONG, wrong)}, folds=[], rows=[])
    cache = {}
    output.mkdir(parents=True, exist_ok=True)
    for held in sorted({c.source for c in clips}):
        train_ids = tuple(uid if by_id[uid].source != held else "s1_a" for uid in TRAIN)
        enroll = [by_id[k] for k in train_ids]
        assert len({c.source for c in enroll} | {held}) == 4
        tests = [c for c in clips if c.source == held]
        assert not {c.text for c in tests} & {c.text for c in enroll}
        if train_ids not in cache:
            profile = p.extract_clone_profile([_rms_norm(c.wav) for c in enroll], name="Sparkle", profile_id="test_0")
            groups = []
            for group in (enroll, *wrong):
                tokens = defaultdict(list)
                for c in group:
                    for key, observation in spoken_tokens(c, profile, kb, base, phase):
                        tokens[key].append(observation)
                groups.append(tokens)
            cache[train_ids] = profile, matched_tables(groups)
        profile, (tables, count, support) = cache[train_ids]
        generated = [synthesize_text(c, profile, kb, base, phase, tables) for c in tests]
        report["rows"].extend(evaluate(c, g, support) for c, g in zip(tests, generated, strict=True))
        report["folds"].append(dict(held=held, enroll=train_ids, matched=count, support=support))
        print("source", held, "enrollment", train_ids, "matched", count, flush=True)
    report["summary"] = {k: summarize(report["rows"], k) for k in ("mel", "vowel")}
    assert len(report["rows"]) == 30
    (output / "scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    print(json.dumps({k: v["target_vs"] for k, v in report["summary"].items()}))


if __name__ == "__main__":
    run()

