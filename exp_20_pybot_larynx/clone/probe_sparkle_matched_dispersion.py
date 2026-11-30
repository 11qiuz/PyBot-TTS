"""Compare repeated Mandarin syllables in the 30 saved three-shot V10 waveforms.

Use each reading type once when summarizing RMS spectral changes across texts.
The C0 diagnostic replays each real recording's local parameters and uses its
own unchanged frame clock. All V10/reference pairs use one frozen V10 DTW path.
"""
from collections import defaultdict
from itertools import combinations
import json

import numpy as np

from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_20_pybot_larynx.clone.probe_sparkle_rime_motion import OUTPUT
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2


def tokens(clip, profile, assets):
    ctrl, spans, settings, native = coverage.plan(clip, profile, *assets)
    wav = coverage._read_wav(OUTPUT / f"{clip.uid}_v10.wav")
    assert len(wav) == len(native) and np.corrcoef(wav, native)[0, 1] > .9999
    e, f, v, b = analyze_true_harmonic_env(coverage._rms_norm(clip.wav, -20), bap_scale=1.)
    natural = (e, v & (f > 40))
    c0_ctrl = LarynxControl(f, v, e, b, n_samples=len(clip.wav))
    c0 = synthesize_larynx_v2(c0_ctrl, **{**settings, "subharm_strength": 0., "uv_level_boost_db": 0.})
    emitted = coverage.analyse(wav)
    shapes = {k: coverage.frame_shape(env) for k, env in
              (("real", e), ("c0", coverage.analyse(c0)[0]), ("v10", emitted[0]))}
    result = []
    for span, r, t in coverage.matched_frames(natural, emitted, ctrl, spans):
        phase = (t - span.split_fr + .5) / (span.end_fr - span.split_fr)
        use = (phase >= .35) & (phase <= .65)
        r, t = r[use], t[use]
        if len(t) < 3 or len(np.unique(r)) < 3:
            continue
        result.append(dict(uid=clip.uid, text=clip.text, source=clip.source, char=span.hanzi, index=span.index,
                           key=(span.onset, span.final, int(span.tone)), synth_frames=len(t),
                           reference_frames=len(np.unique(r)),
                           shape={k: np.median(x[t if k == "v10" else r], axis=0)
                                  for k, x in shapes.items()}))
    return result


def rms(vector):
    return float(np.sqrt(np.mean(vector ** 2)))


def contrasts(a, b):
    diffs = {k: b["shape"][k] - a["shape"][k] for k in a["shape"]}
    vx, vy, c0 = diffs["v10"], diffs["real"], diffs["c0"]
    scores = {k: rms(v) for k, v in diffs.items()}
    scores.update(error_native=rms(vy - vx), error_double=rms(vy - 2 * vx), error_c0=rms(vy - c0),
                  cosine_c0=float(np.dot(c0, vy) / max(np.linalg.norm(c0) * np.linalg.norm(vy), 1e-12)),
                  cosine=float(np.dot(vx, vy) / max(np.linalg.norm(vx) * np.linalg.norm(vy), 1e-12)))
    return dict(key=a["key"], uid=[a["uid"], b["uid"]], source=[a["source"], b["source"]],
                char=[a["char"], b["char"]], index=[a["index"], b["index"]], metrics=scores)


def summarize(pairs):
    by_key = defaultdict(list)
    for pair in pairs:
        by_key[tuple(pair["key"])].append(pair)
    if not pairs:
        return {"pair_count": 0, "reading_types": 0}
    keys = list(pairs[0]["metrics"])
    grouped = [{k: float(np.mean([p["metrics"][k] for p in ps])) for k in keys} for ps in by_key.values()]
    averaged = {k: float(np.mean([r[k] for r in grouped])) for k in keys}
    return dict(pair_count=len(pairs), reading_types=len(grouped), equal_type_mean=averaged,
                v10_real_ratio=averaged["v10"] / averaged["real"], c0_real_ratio=averaged["c0"] / averaged["real"],
                v10_less_than_real_types=sum(r["v10"] < r["real"] for r in grouped),
                double_beats_native_types=sum(r["error_double"] < r["error_native"] for r in grouped))


def position_support(tokens):
    """Count target syllables with a matched phrase-position contrast in another source."""
    by_reading = defaultdict(lambda: defaultdict(set))
    for token in tokens:
        text, index = token["text"], token["index"]
        letters = [i for i, c in enumerate(text) if "\u4e00" <= c <= "\u9fff"]
        assert text[letters[index]] == token["char"]
        at_end = index == len(letters) - 1 or letters[index + 1] > letters[index] + 1
        by_reading[tuple(token["key"])][token["source"]].add(at_end)
    matched, readings = [], set()
    with_any = 0
    for token in tokens:
        key = tuple(token["key"])
        alternatives = [ends for src, ends in by_reading[key].items() if src != token["source"]]
        with_any += bool(alternatives)
        if any(len(ends) == 2 for ends in alternatives):
            matched.append((token["uid"], token["index"]))
            readings.add(key)
    return dict(eligible=len(tokens), other_source_same_reading=with_any, position_contrasts=matched,
                matched_reading_types=sorted(readings))


def run():
    clips = {c.uid: c for c in coverage.load_clips(coverage.DEMO / "sparkle_manifest.json")}
    folds = json.loads((OUTPUT / "scores.json").read_text(encoding="utf8"))["folds"]
    assets = (coverage.AcousticKnowledgeStage7.load(coverage.STAGE7_KNOWLEDGE_PATH),
              coverage.load_base_speaker_profile(), coverage.load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    all_tokens = []
    for fold in folds:
        enroll = [clips[k] for k in fold["enrolled"]]
        assert all(c.source != fold["held"] for c in enroll)
        profile = coverage.extract_clone_profile([coverage._rms_norm(c.wav) for c in enroll],
                                                 name="花火", profile_id="test_0")
        for c in clips.values():
            if c.source == fold["held"]:
                all_tokens.extend(tokens(c, profile, assets))
    ordered = sorted(all_tokens, key=lambda k: (k["source"], k["uid"], k["index"]))
    pairs = [contrasts(a, b) for a, b in combinations(ordered, 2) if a["key"] == b["key"] and a["text"] != b["text"]]
    sets = dict(all=pairs, within_source=[p for p in pairs if p["source"][0] == p["source"][1]],
                across_sources=[p for p in pairs if p["source"][0] != p["source"][1]])
    for key, items in list(sets.items()):
        sets[f"{key}_same_character"] = [p for p in items if p["char"][0] == p["char"][1]]
    summaries = {k: summarize(items) for k, items in sets.items()}
    example = sets["within_source"][0] if sets["within_source"] else None
    result = dict(eligible_syllables=len(all_tokens), summaries=summaries, pairs=pairs,
                  position_support=position_support(ordered),
                  example=example, texts={c.uid: c.text for c in clips.values()},
                  tokens=[{**t, "shape": {k: v.tolist() for k, v in t["shape"].items()}} for t in ordered])
    (OUTPUT / "matched_dispersion.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                                   encoding="utf8")
    return result


if __name__ == "__main__":
    print(json.dumps(run()["summaries"], indent=2))
