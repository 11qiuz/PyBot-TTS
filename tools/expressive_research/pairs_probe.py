"""E17 diagnostic probe: equal-RMS confusable delivery pairs, intra-clause transition smoothness,
and choked-cry continuity audit.

All pairs are RMS-matched to the neutral anchor of the same actor and text so that
loudness alone cannot create illusory separation.
"""
from __future__ import annotations

import argparse
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.expressive.acting import Actor, Options
from .focus_bench import E15B_OPTIONS
from .identity import cast
from .measure import db, frames, period_track, rms, write_report, write_wave
from .tone_check import combine, landmarks, risk
from . import OUT


PAIR_TEXTS = (
    "你把那扇门关上。",
    "你在那边等我。",
    "这件事不能告诉他。",
    "你听我说完。",
)

# Pairs explicitly flagged in progress.md Section 4 & 6
DELIVERY_GROUPS = {
    "loud_vs_angry": ("大声", "愤怒", "喊叫"),
    "quiet_modes": ("轻声", "小声", "气声", "耳语"),
    "directive_acts": ("中性，提醒", "中性，命令", "中性，示警"),
}

TRANSITION_LINES = (
    ("suppress_to_angry", "[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！"),
    ("tense_to_relief", "[紧张]好像有人在门口，[逐渐转为松口气]原来是你回来了。"),
    ("restrain_to_aggrieved", "[强忍哭声]我没事……[逐渐转为委屈]我只是有点累了。"),
    ("angry_to_gentle", "[生气]你听我说，[逐渐转为温柔]事情已经过去了。"),
)

CHOKED_LINES = (
    "[强忍哭声]我真的没事，不用担心我。",
    "[强忍哭声]我一直在等你回来。",
    "[哽咽]对不起，我不是故意的。",
)


def _rms_match(y, target_rms):
    cur = float(np.sqrt(np.mean(y * y)))
    if cur < 1e-7:
        return y.copy()
    z = y * (target_rms / cur)
    peak = float(np.max(np.abs(z)))
    if peak > 0.97:
        z = z * (0.97 / peak)
    return z


def _utterance_features(y, perf):
    """Extract equal-RMS voice quality, spectral tilt, periodicity, and prosody summary."""
    hz, corr, _ = period_track(y, lo=69., hi=480.)
    st = 12. * np.log2(hz / 200.)
    fr = frames(y, 720)
    spec = np.abs(rfft(fr * np.hanning(720), n=1024, axis=1)) ** 2
    freq = np.linspace(0., 12000., spec.shape[1])
    amp = gaussian_filter1d(db(rms(frames(y, 480), 1)), 1.)

    core_idx = []
    rime_ms = []
    syl_lv = []
    syl_f0 = []
    traces = []
    lex = []
    for s in perf.spans:
        lex.append((s.hanzi, s.onset, s.final, s.tone))
        idx = np.clip(landmarks(s.split_fr, s.end_fr), 0, len(corr) - 1)
        core_idx.append(idx)
        rime_ms.append((s.end_fr - s.split_fr) * 5.)
        syl_lv.append(float(np.mean(amp[idx])))
        f0 = st[idx].copy()
        f0[corr[idx] < 0.6] = np.nan
        traces.append(f0)
        v = f0[np.isfinite(f0)]
        syl_f0.append(float(np.median(v)) if len(v) >= 5 else np.nan)

    all_i = np.concatenate(core_idx)
    low = np.mean(spec[all_i][:, (freq >= 100) & (freq <= 800)], axis=1) + 1e-13
    mid = np.mean(spec[all_i][:, (freq >= 1800) & (freq <= 4200)], axis=1) + 1e-13
    hi = np.mean(spec[all_i][:, (freq >= 4500) & (freq <= 8500)], axis=1) + 1e-13
    mid_low = float(np.median(10. * np.log10(mid / low)))
    hi_low = float(np.median(10. * np.log10(hi / low)))
    per_med = float(np.median(corr[all_i]))
    voiced_frac = float(np.mean(corr[all_i] >= 0.6))
    valid_f0 = np.array([x for x in syl_f0 if np.isfinite(x)])
    f0_med = float(np.median(valid_f0)) if len(valid_f0) else np.nan
    f0_iqr = float(np.percentile(valid_f0, 85) - np.percentile(valid_f0, 15)) if len(valid_f0) >= 3 else np.nan
    # Syllable-to-syllable dynamic range (figure-ground contrast)
    lv_std = float(np.std(syl_lv))
    dur_ms = float(np.mean(rime_ms))
    # Frame-to-frame roughness proxy: median absolute 2nd difference of smoothed dB in core
    d2_amp = float(np.median(np.abs(np.diff(amp[all_i], n=2)))) if len(all_i) > 4 else 0.
    return {
        "mid_low_db": mid_low,
        "hi_low_db": hi_low,
        "periodicity": per_med,
        "voiced_frac": voiced_frac,
        "f0_med_st": f0_med,
        "f0_span_st": f0_iqr,
        "syl_lv_std_db": lv_std,
        "mean_rime_ms": dur_ms,
        "amp_rough_db": d2_amp,
    }, tuple(lex), np.asarray(traces)


class _Proxy:
    def __init__(self, lex, traces):
        self.lexical = lex
        self.pitch = traces


def audit_transitions(actor: Actor, opts: Options):
    """Measure cross-syllable control smoothness and trajectory monotonicity in gradual transitions."""
    rows = []
    for tid, text in TRANSITION_LINES:
        y, p = actor.render(text, options=opts)
        d = p.deliveries[0]
        m = d.motion
        # Measure max frame-to-frame jump at contiguous syllable boundaries (no pause)
        press_jumps, leak_jumps, level_jumps = [], [], []
        for s0, s1 in zip(m.spans[:-1], m.spans[1:]):
            if s0.end_fr == s1.start_fr and s1.start_fr < len(m.press):
                j = s1.start_fr
                press_jumps.append(float(abs(m.press[j] - m.press[j - 1])))
                leak_jumps.append(float(abs(m.leak[j] - m.leak[j - 1])))
                level_jumps.append(float(abs(m.level_db[j] - m.level_db[j - 1])))
        # Check waveform click/discontinuity proxy: max 5 ms energy jump inside voiced runs
        amp = db(rms(frames(y, 480), 1))
        rows.append({
            "id": tid,
            "max_press_seam": max(press_jumps) if press_jumps else 0.,
            "mean_press_seam": float(np.mean(press_jumps)) if press_jumps else 0.,
            "max_leak_seam": max(leak_jumps) if leak_jumps else 0.,
            "mean_leak_seam": float(np.mean(leak_jumps)) if leak_jumps else 0.,
            "max_level_seam": max(level_jumps) if level_jumps else 0.,
            "max_wave_step_db": float(np.max(np.abs(np.diff(amp)))) if len(amp) > 1 else 0.,
        })
    return rows


def audit_choked(actor: Actor, opts: Options):
    """Inspect glottal catch continuity on choked/restrained crying lines."""
    rows = []
    for i, text in enumerate(CHOKED_LINES):
        y, p = actor.render(text, options=opts)
        ctrl = p.ctrl
        m = p.deliveries[0].motion
        # Frame-to-frame log_env RMS jump inside active frames around catch regions
        env_rms = 20. / np.log(10.) * np.mean(ctrl.log_env[:, :128], axis=1)
        catch_idx = np.flatnonzero((m.catch > 0.35) & m.active)
        max_env_jump = 0.
        if len(catch_idx) > 1:
            diffs = [float(abs(env_rms[k] - env_rms[k - 1]))
                     for k in catch_idx if k > 0 and m.active[k] and m.active[k - 1]]
            max_env_jump = max(diffs) if diffs else 0.
        rows.append({
            "line": i,
            "text": text,
            "catch_frames": int(len(catch_idx)),
            "unvoiced_catch_frames": int(np.sum((m.catch > 0.35) & (~ctrl.voiced))),
            "max_catch_env_step_db": max_env_jump,
        })
    return rows


def run(actors, opts: Options, label: str, write_audio: bool = False):
    groups_out = {}
    tones = []
    for gname, tags in DELIVERY_GROUPS.items():
        per_tag = {t: [] for t in tags}
        for v, actor in enumerate(actors):
            for text in PAIR_TEXTS:
                y_ref, p_ref = actor.render(f"[中性]{text}", options=opts)
                ref_rms = float(np.sqrt(np.mean(y_ref * y_ref)))
                f_ref, lex_ref, tr_ref = _utterance_features(y_ref, p_ref)
                for tag in tags:
                    y, p = actor.render(f"[{tag}]{text}", options=opts)
                    y_eq = _rms_match(y, ref_rms)
                    f_t, lex_t, tr_t = _utterance_features(y_eq, p)
                    delta = {k: (f_t[k] - f_ref[k] if np.isfinite(f_t[k]) and np.isfinite(f_ref[k]) else np.nan)
                             for k in f_t}
                    delta["abs_periodicity"] = f_t["periodicity"]
                    delta["abs_voiced_frac"] = f_t["voiced_frac"]
                    per_tag[tag].append(delta)
                    if "耳语" not in tag:
                        tones.extend(risk(_Proxy(lex_ref, tr_ref), _Proxy(lex_t, tr_t)))
        summary = {}
        for tag, rows in per_tag.items():
            rec = {}
            for k in rows[0]:
                vals = [r[k] for r in rows if np.isfinite(r[k])]
                rec[k] = float(np.median(vals)) if vals else None
            summary[tag] = rec
        groups_out[gname] = summary

    trans = audit_transitions(actors[0], opts)
    choked = audit_choked(actors[0], opts)
    report = {
        "options": vars(opts),
        "groups": groups_out,
        "transitions": trans,
        "choked": choked,
        "tone": combine(tones),
    }
    write_report(label + ".json", report)

    def fmt(v, spec):
        return "  nan" if v is None else format(v, spec)

    for gname, summary in groups_out.items():
        print(f"\n=== {gname} (equal-RMS deltas vs neutral) ===")
        for tag, s in summary.items():
            print(f"  {tag:10s}: midLow={fmt(s['mid_low_db'],'+5.2f')} hiLow={fmt(s['hi_low_db'],'+5.2f')} "
                  f"per={fmt(s['abs_periodicity'],'.3f')}({fmt(s['periodicity'],'+.3f')}) vFrac={fmt(s['abs_voiced_frac'],'.2f')} "
                  f"f0={fmt(s['f0_med_st'],'+5.2f')} span={fmt(s['f0_span_st'],'+5.2f')} lvStd={fmt(s['syl_lv_std_db'],'+5.2f')} "
                  f"dur={fmt(s['mean_rime_ms'],'+5.1f')}ms")
    print("\n=== transitions ===")
    for r in trans:
        print(f"  {r['id']:22s}: press_seam={r['max_press_seam']:.3f} leak_seam={r['max_leak_seam']:.3f} "
              f"lv_seam={r['max_level_seam']:.2f}dB wave_step={r['max_wave_step_db']:.2f}dB")
    print("\n=== choked cry ===")
    for r in choked:
        print(f"  line {r['line']}: catch_fr={r['catch_frames']} uv_fr={r['unvoiced_catch_frames']} "
              f"max_env_step={r['max_catch_env_step_db']:.2f}dB")
    print("\nTone:", report["tone"])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="E17_pairs")
    ap.add_argument("--audio", action="store_true")
    args = ap.parse_args()
    run(cast(), E15B_OPTIONS, args.label, write_audio=args.audio)
