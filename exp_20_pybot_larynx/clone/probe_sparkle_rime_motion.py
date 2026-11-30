"""Do three speaker-specific rime spectra need to be applied in the learned order?

Run python -m exp_20_pybot_larynx.clone.probe_sparkle_rime_motion from the repository root.
All variants use the same source-weighted, three-anchor enrollment table (one
observation per source and final, six-dB cap, n/(n+2) shrinkage). Compare the
learned order against flattening the table to its anchor mean and reversing it.
The primary comparison is source-equal mean shape error on covered rimes.
Evidence for timing requires a lower mean than both controls and improvement
on at least five of six recording sources against each control. Whole-line
Mel error and all-rime shape error report effects outside the supported subset.
"""
import json

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import path_positions
from exp_20_pybot_larynx.clone.probe_sparkle_control_swap import TRAIN
from exp_20_pybot_larynx.clone.probe_sparkle_excitation_factors import fixed_mel
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.engine import encode_wav_bytes

OUTPUT = EXP_DIR / "samples" / "sparkle_rime_motion_3shot"
MODES = ("v10", "static", "reverse", "dynamic")


def training_tables(enroll, profile, assets):
    tokens = []
    for clip in enroll:
        ctrl, spans, _, wav = coverage.plan(clip, profile, *assets)
        natural, emitted = coverage.analyse(clip.wav), coverage.analyse(wav)
        pairs = coverage.matched_frames(natural, emitted, ctrl, spans)
        tokens.extend(coverage.learn_tokens(clip, natural, emitted, pairs))
    dynamic = coverage.make_table(tokens)
    static = {key: (np.repeat(anchors.mean(axis=0, keepdims=True), 3, axis=0), count)
              for key, (anchors, count) in dynamic.items()}
    reverse = {key: (anchors[::-1], count) for key, (anchors, count) in dynamic.items()}
    return {"static": static, "reverse": reverse, "dynamic": dynamic}


def generate(uid, text, profile, assets, tables):
    ctrl, spans, settings, native = coverage.plan(coverage.Clip(uid, 0, text, np.empty(0)), profile, *assets)
    waves = {"v10": native}
    for mode, table in tables.items():
        edited = coverage.residual_control(ctrl, spans, table)
        coverage.check_controls(ctrl, edited)
        waves[mode] = synthesize_larynx_v2(edited, **settings)
        if len(waves[mode]) != len(native) or not np.isfinite(waves[mode]).all():
            raise ValueError(f"Invalid output for {uid}/{mode}")
    return ctrl, spans, waves


def evaluate(clip, ctrl, spans, waves, supported):
    natural, emitted = coverage.analyse(clip.wav), coverage.analyse(waves["v10"])
    pairs = coverage.matched_frames(natural, emitted, ctrl, spans)
    ir, it = coverage.dtw_align_real_to_tts(*natural, *emitted)
    mapping = path_positions(it, ir, len(emitted[0]))
    ref_mel, power = fixed_mel(clip.wav)
    ref_env = coverage.frame_shape(natural[0])
    scores = {}
    for mode, wav in waves.items():
        mel, _ = fixed_mel(wav)
        # fixed_mel is stamped at its window start; the 25 ms window's
        # centre falls 2.5 control frames later. Exclude truncated endpoints.
        ticks = np.arange(len(mel))
        positions = np.interp(ticks + 2.5, np.arange(len(mapping)), mapping) - 2.5
        keep = (positions >= 0) & (positions < len(ref_mel) - 1)
        target = np.rint(positions[keep]).astype(int)
        active = power[target] >= power.max() * .001
        delta = mel[ticks[keep][active]] - ref_mel[target[active]]
        env = coverage.frame_shape(emitted[0] if mode == "v10" else coverage.analyse(wav)[0])
        vowel = [dict(char=sp.hanzi, final=sp.final, covered=sp.final in supported,
                      db=float(np.mean(np.sqrt(np.mean((env[t] - ref_env[r]) ** 2, axis=1)))))
                 for sp, r, t in pairs]
        scores[mode] = dict(mel=float(np.mean(np.sqrt(np.mean(delta ** 2, axis=1)))), vowels=vowel)
    return scores


def summarize(records):
    output = {}
    for metric in ("mel", "all_rimes", "covered_rimes"):
        rows = []
        for record in records:
            row = {}
            for m, values in record["scores"].items():
                if metric == "mel":
                    row[m] = values["mel"]
                    continue
                vals = [v["db"] for v in values["vowels"] if metric == "all_rimes" or v["covered"]]
                if vals:
                    row[m] = float(np.mean(vals))
            if row:
                rows.append((record["source"], row))
        sources = sorted({src for src, _ in rows})
        means = {s: {m: float(np.mean([r[m] for src, r in rows if src == s])) for m in MODES}
                 for s in sources}

        def paired(data, a, b):
            d = np.array([r[a] - r[b] for r in data])
            return dict(win=int(np.sum(d < -1e-8)), tie=int(np.sum(np.abs(d) <= 1e-8)), loss=int(np.sum(d > 1e-8)))

        contrasts = {}
        for a, b in (("static", "v10"), ("dynamic", "v10"), ("dynamic", "static"), ("dynamic", "reverse")):
            contrasts[f"{a}_vs_{b}"] = dict(sentences=paired([r for _, r in rows], a, b),
                                             sources=paired(means.values(), a, b))
        output[metric] = dict(equally_weighted_sources={m: float(np.mean([r[m] for r in means.values()]))
                                                       for m in MODES}, by_source=means, contrasts=contrasts)
    return output


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    clips = coverage.load_clips(coverage.DEMO / "sparkle_manifest.json")
    by_uid = {c.uid: c for c in clips}
    assets = (coverage.AcousticKnowledgeStage7.load(coverage.STAGE7_KNOWLEDGE_PATH),
              coverage.load_base_speaker_profile(), coverage.load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    rows, folds = [], []
    for source in sorted({c.source for c in clips}):
        test = [c for c in clips if c.source == source]
        ids = [uid if by_uid[uid].source != source else "s1_a" for uid in TRAIN]
        enroll = [by_uid[uid] for uid in ids]
        enroll_sources = {c.source for c in enroll}
        assert source not in enroll_sources and len(enroll_sources) == 3
        assert not ({c.text for c in test} & {c.text for c in enroll})
        profile = coverage.extract_clone_profile([coverage._rms_norm(c.wav) for c in enroll],
                                                 name="花火", profile_id="test_0")
        tables = training_tables(enroll, profile, assets)
        folds.append(dict(held=source, enrolled=ids, seconds=sum(len(c.wav) for c in enroll) / SR,
                          supported=sorted(tables["dynamic"])))
        # All renders finish before the held-out recordings are analyzed.
        predictions = {c.uid: generate(c.uid, c.text, profile, assets, tables) for c in test}
        for c in test:
            ctrl, spans, waves = predictions[c.uid]
            gain = min(.52 / np.max(np.abs(waves["v10"])), .94 / max(np.max(np.abs(w)) for w in waves.values()))
            levels = {k: gain * w for k, w in waves.items()}
            scores = evaluate(c, ctrl, spans, levels, tables["dynamic"])
            rows.append(dict(uid=c.uid, source=source, text=c.text, scores=scores))
            for mode, w in levels.items():
                (OUTPUT / f"{c.uid}_{mode}.wav").write_bytes(encode_wav_bytes(w, SR))
        print("held", source, "tested", len(test), flush=True)
    result = dict(folds=folds, scores=summarize(rows), rows=rows)
    (OUTPUT / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
                                        encoding="utf8")
    return result


if __name__ == "__main__":
    for name, scores in run()["scores"].items():
        print(name, scores["equally_weighted_sources"], scores["contrasts"])
