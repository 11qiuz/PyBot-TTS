"""Test donor coverage and vowel-colour transfer with complete recordings held out.

Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_zh_final_coverage.
The original Sparkle demo manifest and its 24 kHz reference WAVs are the inputs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    AcousticKnowledgeStage7, DEFAULT_UV_LEVEL_BOOST_DB_S7, STAGE7_KNOWLEDGE_PATH,
)
from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.unit_selection import (
    apply_unit_selection_to_control, build_zh_unit_bank, dtw_align_real_to_tts,
    plan_zh_spans_and_control, zh_spans_to_query_spans,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _read_wav, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v5_eval.metrics import _dtw_mean_l2, _extract_mfcc_and_logmel, check_wav_sanity
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15
from pybot_webui.engine import encode_wav_bytes
from pybot_webui.presets import VoiceParams

DEMO = EXP_DIR / "samples_stage13_multilingual" / "sparkle_demo"
PAIRS = ((1, 4), (2, 3), (6, 10))
EXTRA = (
    ("s3_c", 3, 5.07, 6.48, "尤其是，"),
    ("s10_f", 10, 15.58, 16.02, "要听吗？"),
)
FREQ = np.fft.rfftfreq(N_FFT, 1 / SR)
BAND = (FREQ >= 250) & (FREQ <= 4500)
N_COEF = 32
DB = 20 / np.log(10)
MODES = ("v10", "unit4", "unit5", "delta4", "delta5", "shared5")
NEW_TEXT = "你看，墙上的画歪了，往左挪一点就好。"


@dataclass
class Clip:
    uid: str
    source: int
    text: str
    wav: np.ndarray

    def bank_item(self):
        return self.uid, self.wav, self.text


def load_clips(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8"))["utterances"]
    clips, sources = [], {}
    for uid, source, start, end, txt in EXTRA:
        rows.append(dict(id=uid, wav_path=f"ref_wav/VO_ZH_Archive_Sparkle_{source}.wav",
                         start_s=start, end_s=end, text=txt))
    occupied = defaultdict(list)
    for r in rows:
        path = (manifest.parent / r["wav_path"]).resolve()
        if path not in sources:
            sources[path] = _read_wav(path)
        source = int(path.stem.rsplit("_", 1)[1])
        start, end = (round(r[k] * SR) for k in ("start_s", "end_s"))
        if not 0 <= start < end <= len(sources[path]):
            raise ValueError(f"Invalid time range for {r['id']}")
        if any(max(start, lo) < min(end, hi) for lo, hi in occupied[source]):
            raise ValueError(f"Overlapping source audio for {r['id']}")
        occupied[source].append((start, end))
        clips.append(Clip(r["id"], source, r["text"], sources[path][start:end]))
    if len({clip.uid for clip in clips}) != len(clips) or len(sources) != len(occupied):
        raise ValueError("Each clip ID and each source recording must have one identity")
    return clips


def analyse(wav):
    env, f0, voiced, _ = analyze_true_harmonic_env(_rms_norm(wav, -20))
    return env, voiced & (f0 > 40)


def frame_shape(env):
    # Equal weight per log-spaced frequency sample in the vowel formant band.
    hz = np.geomspace(250, 4500, 30) / (SR / N_FFT)
    low = hz.astype(int)
    v = env[:, low] + (hz - low) * (env[:, low + 1] - env[:, low])
    return (v - v.mean(axis=1, keepdims=True)) * DB


def plan(clip, profile, kb, base_profile, phase):
    seed = zlib.crc32(clip.text.encode()) % 1_000_000
    diag = {}
    ctrl, ph, spans = plan_zh_spans_and_control(
        clip.text, kb7=kb, clone_profile=profile, base_profile=base_profile,
        base_coh_phasor=phase, params=VoiceParams(seed=seed, imitation_strength=.90),
        utt_id=clip.uid, ceiling="release", clone_diag_out=diag,
    )
    settings = dict(glottal_mode="dynamic_coherent", coherent_phasor=ph, seed=seed,
                    uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                    subharm_strength=float(diag.get("recommended_subharm_strength", 0)))
    wav = synthesize_larynx_v2(ctrl, **settings)
    return ctrl, spans, settings, wav


def matched_frames(natural, emitted, ctrl, spans):
    """One observation per carrier frame. Repetitions in the DTW path get no extra votes."""
    real, rv = natural
    synth, sv = emitted
    ir, it = dtw_align_real_to_tts(real, rv, synth, sv)
    valid = rv[ir] & sv[it] & (it < len(ctrl.voiced))
    ir, it = ir[valid], it[valid]
    paired = []
    for sp in spans:
        a, b = sp.split_fr, sp.end_fr
        take = (it >= a) & (it < b)
        ri, ti = ir[take], it[take]
        frames, first = np.unique(ti, return_index=True)
        if len(frames) < max(5, .40 * (b - a)) or len(np.unique(ri)) < 5:
            continue
        # A single median target time prevents long reference vowels from dominating.
        ends = np.r_[first[1:], len(ri)]
        refs = np.array([int(np.median(ri[x:y])) for x, y in zip(first, ends)])
        active = ctrl.voiced[frames]
        if active.sum() >= 5:
            paired.append((sp, refs[active], frames[active]))
    return paired


def learn_tokens(clip, natural, emitted, matches):
    real, _ = natural
    synth, _ = emitted
    tokens = []
    for sp, r, t in matches:
        difference = real[r] - synth[t]
        difference -= difference[:, BAND].mean(axis=1, keepdims=True)
        coef = log_env_to_cep(difference, n_cep=N_COEF)
        phase = (t - sp.split_fr + .5) / (sp.end_fr - sp.split_fr)
        # Separate the glide, middle and release without copying a held-out trajectory.
        anchors = []
        for center in (.17, .50, .83):
            nearest = np.argsort(np.abs(phase - center))[:max(3, (len(t) + 2) // 3)]
            anchors.append(np.median(coef[nearest], axis=0))
        tokens.append((sp.final, clip.source, np.array(anchors)))
    return tokens


def make_table(tokens, *, shared_shape=False):
    by_source = defaultdict(lambda: defaultdict(list))
    for final, source, anchors in tokens:
        by_source[final][source].append(anchors)
    # Equal weight per original recording, even if a word was repeated in it.
    by_final = {f: np.median([np.median(v, axis=0) for v in sources.values()], axis=0)
                for f, sources in by_source.items()}
    shared = np.median(list(by_final.values()), axis=0) if shared_shape and by_final else None
    table = {}
    for final, anchors in by_final.items():
        sources = by_source[final]
        if shared is not None:
            anchors = shared
        correction = cep_to_log_env(anchors, n_bins=len(FREQ))
        correction -= correction[:, BAND].mean(axis=1, keepdims=True)
        strength = len(sources) / (len(sources) + 2)
        table[final] = (strength * np.clip(correction, -6 / DB, 6 / DB), len(sources))
    return table


def restore_power(original, moved):
    offset = .5 * np.log(np.sum(np.exp(2 * original), axis=1) /
                         np.sum(np.exp(2 * moved), axis=1))
    return moved + offset[:, None]


def residual_control(ctrl, spans, table):
    out = ctrl.copy()
    taper = np.interp(FREQ, [0, 125, 300, 4500, 6600], [0, 0, 1, 1, 0])
    for sp in spans:
        a, b = sp.split_fr, sp.end_fr
        if sp.final not in table or b <= a:
            continue
        t = np.arange(a, b)[ctrl.voiced[a:b]]
        if not len(t):
            continue
        anchors = table[sp.final][0]
        u = np.interp((t - a + .5) / (b - a), [.17, .50, .83], [0, 1, 2])
        lo = np.minimum(u.astype(int), 1)
        change = anchors[lo] + (u - lo)[:, None] * (anchors[lo + 1] - anchors[lo])
        edge = np.minimum(1., np.minimum(t - a + 1, b - t) / 3)
        out.log_env[t] = restore_power(ctrl.log_env[t], ctrl.log_env[t] + change * taper * edge[:, None])
    return out


def unit_control(ctrl, spans, bank):
    q = zh_spans_to_query_spans(spans, ctrl.f0_hz)
    selected, _ = apply_unit_selection_to_control(ctrl, q, bank, bap_blend=0)
    out = ctrl.copy()
    for sp in spans:
        a, b = sp.split_fr, sp.end_fr
        if not bank.candidates(f"zh:fi:{sp.final}"):
            continue
        t = np.arange(a, b)[ctrl.voiced[a:b]]
        if len(t):
            out.log_env[t] = restore_power(ctrl.log_env[t], selected.log_env[t])
    return out


def check_controls(base, ctrl):
    for k in vars(base):
        if k != "log_env" and not np.array_equal(getattr(base, k), getattr(ctrl, k)):
            raise AssertionError(f"Changed carrier control: {k}")
    if not np.allclose(np.sum(np.exp(2 * base.log_env), axis=1),
                       np.sum(np.exp(2 * ctrl.log_env), axis=1), rtol=1e-10, atol=1e-13):
        raise AssertionError("Frame energy changed")


def listen_levels(waves):
    unit = {}
    for name, w in waves.items():
        active = w[np.abs(w) > .01 * np.max(np.abs(w))]
        unit[name] = w / np.sqrt(np.mean(active ** 2))
    gain = min(.1, .9 / max(np.max(np.abs(w)) for w in unit.values()))
    return {k: w * gain for k, w in unit.items()}


def mel_shape(wav):
    _, mel = _extract_mfcc_and_logmel(wav, sr=SR, n_mels=40, n_ceps=13)
    return mel - mel.mean(axis=1, keepdims=True)


def score(wav, measured, natural, ref_mel, matches):
    mel = _dtw_mean_l2(mel_shape(wav), ref_mel) / np.sqrt(40)
    real, _ = natural
    env, _ = measured
    real, env = frame_shape(real), frame_shape(env)
    per_final = []
    for sp, r, t in matches:
        error = np.sqrt(np.mean((env[t] - real[r]) ** 2, axis=1))
        per_final.append(dict(hanzi=sp.hanzi, final=sp.final, frames=len(r),
                              db=round(float(np.mean(error)), 5)))
    return {"mel_db": round(float(mel), 5), "finals": per_final}


def summary(rows):
    tracks = sorted({r["source"] for r in rows})
    result = {}
    for mode in rows[0]["scores"]:
        grouped_mel, grouped_vowel = [], []
        for track in tracks:
            scores = [r["scores"][mode] for r in rows if r["source"] == track]
            grouped_mel.append(np.mean([s["mel_db"] for s in scores]))
            vowels = [np.mean([f["db"] for f in s["finals"]]) for s in scores if s["finals"]]
            if vowels:
                grouped_vowel.append(np.mean(vowels))
        result[mode] = dict(source_mean_mel_db=float(np.mean(grouped_mel)),
                            source_mean_vowel_db=float(np.mean(grouped_vowel)),
                            lower_mel_than_v10=sum(r["scores"][mode]["mel_db"] < r["scores"]["v10"]["mel_db"]
                                                   for r in rows))
    return result


def unseen_character_scores(report, transcripts):
    rows = {r["id"]: r for r in report["rows"]}
    track_means, characters, finals = [], set(), set()
    improved = count = 0
    for fold in report["folds"]:
        seen = set("".join(transcripts[k] for k in fold["base_ids"] + fold["extra_ids"]))
        distances = []
        for uid in fold["test_ids"]:
            scores = rows[uid]["scores"]
            for before, after in zip(scores["v10"]["finals"], scores["delta5"]["finals"], strict=True):
                char, final = before["hanzi"], before["final"]
                if char in seen or final not in fold["final_support"]:
                    continue
                distances.append((before["db"], after["db"]))
                characters.add(char)
                finals.add(final)
                improved += int(after["db"] < before["db"])
        if distances:
            count += len(distances)
            track_means.append(np.mean(distances, axis=0))
    means = np.mean(track_means, axis=0).tolist() if track_means else [None, None]
    return dict(tokens=count, distinct_characters=len(characters), distinct_finals=len(finals),
                improved=improved, v10_db=means[0], delta5_db=means[1])


def run(manifest, out, pairs=PAIRS):
    clips = load_clips(manifest)
    out.mkdir(parents=True, exist_ok=True)
    kb = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    base_profile = load_base_speaker_profile()
    phase = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    natural = {c.uid: analyse(c.wav) for c in clips}
    report = {"sample_rate": SR, "split": "whole source recording", "folds": [], "rows": []}
    for x, y in pairs:
        core = [c for c in clips if c.source not in (x, y)]
        profile = extract_clone_profile([_rms_norm(c.wav, -20) for c in core],
                                        name="花火", profile_id=f"sparkle_except_{x}_{y}")
        plans, emitted, matches, tokens = {}, {}, {}, {}
        for c in clips:
            plans[c.uid] = plan(c, profile, kb, base_profile, phase)
            ctrl, spans, _, v10 = plans[c.uid]
            emitted[c.uid] = analyse(v10)
            matches[c.uid] = matched_frames(natural[c.uid], emitted[c.uid], ctrl, spans)
            tokens[c.uid] = learn_tokens(c, natural[c.uid], emitted[c.uid], matches[c.uid])

        def build_bank(lines):
            return build_zh_unit_bank("sparkle", [c.bank_item() for c in lines],
                                      kb7=kb, clone_profile=profile)

        def table_for(lines, *, shared_shape=False):
            return make_table([token for c in lines for token in tokens[c.uid]], shared_shape=shared_shape)

        bank4, tab4 = build_bank(core), table_for(core)
        for held, donor in ((x, y), (y, x)):
            extra = [c for c in clips if c.source == donor]
            test = [c for c in clips if c.source == held]
            train = core + extra
            if held in {c.source for c in train} or donor in {c.source for c in core}:
                raise AssertionError("Recording leaked across the fold")
            bank5, tab5 = build_bank(train), table_for(train)
            shared = table_for(train, shared_shape=True)
            report["folds"].append(dict(held=held, added=donor, base_ids=[c.uid for c in core],
                                        extra_ids=[c.uid for c in extra], test_ids=[c.uid for c in test],
                                        extra_seconds=round(sum(len(c.wav) for c in extra) / SR, 3),
                                        ua_units=[len(b.candidates("zh:fi:ua")) for b in (bank4, bank5)],
                                        ua_residual_sources=[tab.get("ua", (None, 0))[1] for tab in (tab4, tab5)],
                                        final_support={f: [tab4.get(f, (None, 0))[1], n]
                                                       for f, (_, n) in tab5.items()}))
            for c in test:
                ctrl, spans, settings, v10 = plans[c.uid]
                candidates = dict(unit4=unit_control(ctrl, spans, bank4), unit5=unit_control(ctrl, spans, bank5),
                                  delta4=residual_control(ctrl, spans, tab4), delta5=residual_control(ctrl, spans, tab5),
                                  shared5=residual_control(ctrl, spans, shared))
                waves = {"real": c.wav, "v10": v10}
                for mode, candidate in candidates.items():
                    check_controls(ctrl, candidate)
                    waves[mode] = synthesize_larynx_v2(candidate, **settings)
                if len({len(waves[k]) for k in MODES}) != 1:
                    raise AssertionError("Synthesis duration changed")
                waves = listen_levels(waves)
                row = dict(id=c.uid, source=held, text=c.text, scores={})
                ref_mel = mel_shape(waves["real"])
                for mode, wav in waves.items():
                    sanity = check_wav_sanity(wav, SR, expected_sr=SR)
                    if not sanity["ok"]:
                        raise ValueError((c.uid, mode, sanity["issues"]))
                    (out / f"{c.uid}_{mode}.wav").write_bytes(encode_wav_bytes(wav, SR))
                    if mode != "real":
                        measured = emitted[c.uid] if mode == "v10" else analyse(wav)
                        row["scores"][mode] = score(wav, measured, natural[c.uid], ref_mel, matches[c.uid])
                report["rows"].append(row)
            if held == 1:
                new = Clip("new", 0, NEW_TEXT, np.empty(0))
                ctrl, spans, settings, v10 = plan(new, profile, kb, base_profile, phase)
                candidate = residual_control(ctrl, spans, tab5)
                check_controls(ctrl, candidate)
                new_wavs = listen_levels(dict(v10=v10, delta5=synthesize_larynx_v2(candidate, **settings)))
                for mode, wav in new_wavs.items():
                    if not check_wav_sanity(wav, SR, expected_sr=SR)["ok"]:
                        raise ValueError(f"Invalid open-text example: {mode}")
                    (out / f"new_{mode}.wav").write_bytes(encode_wav_bytes(wav, SR))
                report["open_text"] = dict(text=new.text, anchor="s1_a", held=held)
            print(f"Held out recording {held}; added {donor}; scored {len(test)} lines", flush=True)
    report["summary"] = summary(report["rows"])
    report["unseen_characters"] = unseen_character_scores(report, {c.uid: c.text for c in clips})
    (out / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def listening_page(report, out, dest):
    rows = {r["id"]: r for r in report["rows"]}
    # Fixed examples chosen by transcript, before measuring the results.
    cases = (("自我介绍", "s1_a", "delta5", "v10"), ("问候", "s2_c", "v10", "delta5"),
             ("身份", "s6_c", "delta5", "v10"), ("舞台", "s4_f", "v10", "delta5"),
             ("同一句补样前后 · 自我介绍", "s1_a", "delta4", "delta5"),
             ("同一句补样前后 · 舞台", "s4_f", "delta5", "delta4"),
             ("按韵母修正与共用修正 · 问候", "s2_c", "shared5", "delta5"))
    labels = {"delta4": "四段录音提供的韵母修正", "delta5": "五段录音提供的逐韵母修正",
              "shared5": "五段录音提供的共用修正", "v10": "V10 基线"}
    cards = []
    for title, uid, a, b in cases:
        if uid in rows:
            cards.append(trial_markup(Trial(title, uid, a, b), rows[uid], out, wav_uri(out, uid, "real"),
                                      len(cards) + 1, identity_only=True, lang="zh-CN", labels=labels))
    if "open_text" in report:
        row = report["open_text"]
        cards.append(trial_markup(Trial("自拟新句 · 画", "new", "v10", "delta5"), row, out,
                                  wav_uri(out, row["anchor"], "real"), len(cards) + 1,
                                  identity_only=True, labels=labels, lang="zh-CN",
                                  reference_label="听花火说另一句（音色参考）"))
    page = render_page(cards[:4], cards[4:], title="花火 · 换句子听音色",
                       intro="先听原声，再听 A、B，选声音更像花火的一段。音高和节奏在 A、B 之间相同。听不出区别可以选「差不多」。",
                       core_label="原声与两种合成", more_label="再听补样、共用修正和自拟新句")
    names = dict(v10="V10", unit4="整段替换 · 4 段供样", unit5="整段替换 · 5 段供样",
                 delta4="逐韵母修正 · 4 段供样", delta5="逐韵母修正 · 5 段供样", shared5="共用修正 · 5 段供样")
    stats = summary(report["rows"])
    unseen = report["unseen_characters"]
    transfer = (f"另有 {unseen['tokens']} 处韵母在供样中出现过，但对应汉字从未出现在该折的供样文本中。"
                f"逐韵母修正在其中 {unseen['improved']} 处降低了谱形误差。")
    table = "".join(f"<tr><td>{names[m]}</td><td>{s['source_mean_mel_db']:.3f}</td>"
                    f"<td>{s['source_mean_vowel_db']:.3f}</td></tr>" for m, s in stats.items())
    note = f"""<details class="more"><summary>查看实验结果与取样方式</summary>
<p>共 {len(report["folds"])} 条原始录音，切出 {len(rows)} 个片段。每次整条录音留作测试，
其余录音中四条建立基础音色，第五条只用于扩展韵母样本。各组使用相同的音高轨迹、发声参数、帧能量与时长。</p>
<table><thead><tr><th scope="col">方法</th><th scope="col">整句 Mel 误差 / dB</th>
<th scope="col">韵母谱形误差 / dB</th></tr></thead><tbody>{table}</tbody></table>
<p>两个数字越低越接近原声。每句先独立计分，再按原始录音等权平均。韵母误差衡量固定对齐位置上
250–4500 Hz 内的频谱形状。{transfer}自拟新句仅供试听。</p></details>"""
    page = page.replace("</main>", note + "</main>").replace(
        "</style>", "table{border-collapse:collapse;margin:.75rem 0;font-variant-numeric:tabular-nums}"
        "th,td{padding:.3rem .65rem;border-bottom:1px solid var(--line);text-align:right}"
        "th:first-child,td:first-child{text-align:left}</style>")
    dest.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEMO / "sparkle_manifest.json")
    p.add_argument("--out", type=Path, default=EXP_DIR / "samples" / "sparkle_fixed_carrier")
    p.add_argument("--page", type=Path)
    args = p.parse_args()
    result = run(args.manifest, args.out)
    if args.page:
        listening_page(result, args.out, args.page)
