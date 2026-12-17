"""Fixed-center, equal-RMS acoustic delivery probe for speaking purposes + unseen focus generalization.

Locks actor, text, affect, seed, lexical focus center, AND utterance RMS so that
only glottal, timing, pitch-contour and phrase-ending actions vary across the 8 purposes.
"""
from __future__ import annotations

import argparse
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.expressive.acting import Actor, Options
from .focus_bench import E15B_OPTIONS, FocusCase, evaluate_plan
from .identity import cast
from .measure import db, frames, period_track, rms, write_report, write_wave
from .tone_check import combine, landmarks, risk
from . import OUT


ACTS = ("提醒", "挽留", "命令", "试探", "呼唤", "安抚", "示警", "强撑")

# Fixed explicit-focus sentences: every purpose gets the EXACT same lexical center!
FIXED_LINES = (
    ("wait_loc", "你在**那边**等我。", 2),
    ("door_close", "你把那扇门**关**上。", 5),
    ("forbid_neg", "这件事**不能**告诉他。", 3),
    ("stay_neg", "你先**别**走。", 2),
    ("come_verb", "你跟我一起**过**来。", 5),
    ("listen_verb", "你**听**我说完。", 1),
)

# Brand-new unseen generalization cases (never used during E16a/E16b development)
UNSEEN_CASES: tuple[FocusCase, ...] = (
    # Q&A with pronoun swap & unseen vocabulary
    FocusCase("U1_qa_where", "unseen_qa", "你在楼下等我。", prompt="我在哪儿等你？",
              accept=(2, 3), avoid=(0, 1, 4, 5)),
    FocusCase("U2_qa_who", "unseen_qa", "你在楼下等我。", prompt="我在楼下等谁？",
              accept=(5,), avoid=(0, 1, 2, 3, 4)),
    FocusCase("U3_qa_when_tag", "unseen_qa", "[温柔]我晚上给你打电话。", prompt="你什么时候给我打电话？",
              accept=(1, 2), avoid=(0, 3, 4, 5, 6, 7), expect_styles=("gentle",)),
    FocusCase("U4_qa_what", "unseen_qa", "我买了一杯咖啡。", prompt="你买了什么？",
              accept=(5, 6), avoid=(0, 1, 2, 3, 4)),
    FocusCase("U5_qa_polar", "unseen_qa", "我不想去参加。", prompt="你想去参加吗？",
              accept=(1, 2), avoid=(0, 3, 4, 5)),
    # Action centres on unseen sentences
    FocusCase("U6_order_unseen", "unseen_action", "[命令]把手机收起来。",
              accept=(3,), avoid=(0, 4, 5), expect_action="order"),
    FocusCase("U7_remind_unseen", "unseen_action", "[提醒]把雨伞带上。",
              accept=(2, 3), avoid=(0, 4), expect_action="remind"),
    FocusCase("U8_probe_unseen", "unseen_action", "[试探]你愿不愿意跟我聊聊？",
              accept=(1, 6, 7), avoid=(0, 2), expect_action="probe"),
    FocusCase("U9_call_unseen", "unseen_action", "[呼唤]你往这边看！",
              accept=(2, 3, 4), avoid=(0, 1), expect_action="call"),
    FocusCase("U10_warn_unseen", "unseen_action", "[示警]地上很滑！",
              accept=(0, 1, 3), avoid=(2,), expect_action="warn"),
    FocusCase("U11_soothe_unseen", "unseen_action", "[安抚]先喝口水，别着急。", clause=0,
              accept=(1, 3), avoid=(2,), expect_action="soothe"),
    FocusCase("U12_deny_unseen", "unseen_action", "[强撑]我一点都不累。",
              accept=(1, 4, 5), avoid=(0, 2, 3), expect_action="deny"),
    # Negation/contrast & self-correction on unseen sentences
    FocusCase("U13_contrast1", "unseen_discourse", "我不是讨厌你，我是担心你。", clause=0,
              accept=(3, 4), avoid=(0, 5)),
    FocusCase("U14_contrast2", "unseen_discourse", "我不是讨厌你，我是担心你。", clause=1,
              accept=(2, 3), avoid=(0, 4)),
    FocusCase("U15_repair", "unseen_discourse", "我们坐地铁去，不对，我们打车去。", clause=2,
              accept=(2, 3), avoid=(0, 1, 4)),
    FocusCase("U16_given", "unseen_discourse", "把电脑关掉。", prompt="这台电脑还开着呢。",
              accept=(3,), avoid=(0, 1, 2, 4)),
    # Guards & ambiguity on unseen sentences
    FocusCase("U17_guard_boss", "unseen_guard", "老板说，明天早上别迟到。", clause=1, expect_action=""),
    FocusCase("U18_guard_book", "unseen_guard", "书上写着，千万别放弃。", clause=1, expect_action=""),
    FocusCase("U19_guard_neg", "unseen_guard", "我没叫你留下来。", expect_action=""),
    FocusCase("U20_guard_hypo", "unseen_guard", "要是他求你别走，你怎么办？", clause=0, expect_action=""),
    FocusCase("U21_ambig_q", "unseen_guard", "你晚上有空吗？", expect_action=""),
    FocusCase("U22_impatient", "unseen_guard", "你能不能别闹了？", forbid_actions=("probe",)),
    FocusCase("U23_infer_plead", "unseen_guard", "再等一下好吗？", expect_action="plead"),
    FocusCase("U24_infer_remind", "unseen_guard", "别忘了锁门。", expect_action="remind",
              accept=(3, 4), avoid=()),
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


def _band_tilt(y, idx):
    """Return (mid_high_minus_low_db, high_minus_low_db) over given frame indices."""
    fr = frames(y, 720)
    idx = np.clip(idx, 0, len(fr) - 1)
    spec = np.abs(rfft(fr[idx] * np.hanning(720), n=1024, axis=1)) ** 2
    hz = np.linspace(0., 12000., spec.shape[1])
    low = np.mean(spec[:, (hz >= 100) & (hz <= 800)]) + 1e-13
    mid = np.mean(spec[:, (hz >= 1800) & (hz <= 4200)]) + 1e-13
    hi = np.mean(spec[:, (hz >= 4500) & (hz <= 8500)]) + 1e-13
    return float(10. * np.log10(mid / low)), float(10. * np.log10(hi / low))


def _measure_delivery(y, perf, center_idx):
    hz, corr, _ = period_track(y, lo=69., hi=480.)
    st = 12. * np.log2(hz / 200.)
    st[corr < 0.6] = np.nan
    amp = gaussian_filter1d(db(rms(frames(y, 480), 1)), 1.)
    spans = perf.spans
    # Per-syllable stats
    lv, dur, reg, sharp, rise, per, mh, hl = [], [], [], [], [], [], [], []
    traces = []
    lex = []
    for s in spans:
        lex.append((s.hanzi, s.onset, s.final, s.tone))
        n = max(1, s.end_fr - s.split_fr)
        idx = np.clip(landmarks(s.split_fr, s.end_fr), 0, len(st) - 1)
        f0 = st[idx]
        v = f0[np.isfinite(f0)]
        lv.append(float(np.mean(amp[idx])))
        dur.append(float(np.log(n * 5.)))
        reg.append(float(np.median(v)) if len(v) >= 5 else np.nan)
        sharp.append(float(np.mean(amp[idx[:4]]) - np.mean(amp[idx[-4:]])))
        rise.append(float(np.mean(f0[-2:]) - np.mean(f0[:2])) if np.isfinite(f0[:2]).all() and np.isfinite(f0[-2:]).all() else np.nan)
        per.append(float(np.median(corr[idx])))
        m, h = _band_tilt(y, idx)
        mh.append(m)
        hl.append(h)
        traces.append(f0)
    # Build 12-dim utterance delivery signature relative to sentence means
    c = center_idx
    p = max(0, c - 1)
    e = len(spans) - 1
    lv = np.asarray(lv)
    dur = np.asarray(dur)
    reg = np.asarray(reg)
    # Remove sentence mean for level, duration, register
    lv_c = lv - np.mean(lv)
    dur_c = dur - np.mean(dur)
    reg_c = reg - np.nanmean(reg) if np.isfinite(reg).any() else reg
    sig = np.array([
        lv_c[p], lv_c[c], lv_c[e],           # prep, nucleus, end level
        dur_c[p], dur_c[c], dur_c[e],        # prep, nucleus, end log_ms
        reg_c[c], reg_c[e],                  # nucleus, end register
        sharp[c],                            # attack sharpness (early - late dB)
        rise[e],                             # final pitch rise/fall
        mh[c], mh[e],                        # vocal effort / brightness at nucleus & end
        per[c], per[e],                      # periodicity (breathiness) at nucleus & end
    ], dtype=float)
    return sig, tuple(lex), np.asarray(traces)


class _Proxy:
    def __init__(self, lex, traces):
        self.lexical = lex
        self.pitch = traces


def run_delivery_probe(actors, opts: Options, affect: str, label: str, write_audio: bool = False):
    sigs = []  # shape (n_voice * n_lines, n_acts, 14)
    deltas_by_act = {a: [] for a in ACTS}
    tones_all = []
    # Also render one equal-RMS audition strip for female voice on wait_loc
    strip = []
    gap = np.zeros(int(24000 * 0.35), dtype=np.float32)

    for v, actor in enumerate(actors):
        for lid, text, cidx in FIXED_LINES:
            y_ref, p_ref = actor.render(f"[{affect}]{text}", options=opts)
            ref_rms = float(np.sqrt(np.mean(y_ref * y_ref)))
            sig_ref, lex_ref, tr_ref = _measure_delivery(y_ref, p_ref, cidx)
            if write_audio and v == 0 and lid == "wait_loc":
                strip.append(y_ref)
                strip.append(gap)
            group = []
            for act in ACTS:
                y, p = actor.render(f"[{affect}，{act}]{text}", options=opts)
                y_eq = _rms_match(y, ref_rms)
                sig, lex, tr = _measure_delivery(y_eq, p, cidx)
                d = sig - sig_ref
                group.append(d)
                deltas_by_act[act].append(d)
                tones_all.extend(risk(_Proxy(lex_ref, tr_ref), _Proxy(lex, tr)))
                if write_audio and v == 0 and lid == "wait_loc":
                    strip.append(y_eq)
                    strip.append(gap)
            sigs.append(np.stack(group))

    sigs = np.asarray(sigs)  # (N, 8, 14)
    # Standardized distance matrix across the 8 acts (z-scored per feature across all acts)
    feat_names = (
        "prep_db", "nuc_db", "end_db",
        "prep_dur", "nuc_dur", "end_dur",
        "nuc_st", "end_st", "nuc_sharp_db", "end_rise_st",
        "nuc_midhi_db", "end_midhi_db", "nuc_per", "end_per",
    )
    scale = np.array([1.5, 1.5, 1.5, 0.12, 0.12, 0.12, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.08, 0.08])
    normed = sigs / scale[None, None, :]
    dist = np.zeros((len(ACTS), len(ACTS)))
    for i in range(len(ACTS)):
        for j in range(len(ACTS)):
            diff = normed[:, i, :] - normed[:, j, :]
            dist[i, j] = float(np.nanmedian(np.sqrt(np.nanmean(diff * diff, axis=1))))

    # Leave-one-line-out nearest-centroid classification on equal-RMS fixed-center features!
    # (N = 2 voices * 6 lines = 12 groups)
    n_groups = sigs.shape[0]
    correct = 0
    total = 0
    confusion = np.zeros((len(ACTS), len(ACTS)), dtype=int)
    for g in range(n_groups):
        train_idx = [k for k in range(n_groups) if k % len(FIXED_LINES) != g % len(FIXED_LINES)]
        centroids = np.nanmedian(normed[train_idx], axis=0)  # (8, 14)
        for a in range(len(ACTS)):
            x = normed[g, a]
            d_c = np.sqrt(np.nanmean((centroids - x[None, :]) ** 2, axis=1))
            pred = int(np.argmin(d_c))
            confusion[a, pred] += 1
            correct += int(pred == a)
            total += 1

    medians = {
        a: {feat_names[k]: float(np.nanmedian(np.asarray(deltas_by_act[a])[:, k]))
            for k in range(len(feat_names))}
        for a in ACTS
    }
    pairs = []
    for i in range(len(ACTS)):
        for j in range(i + 1, len(ACTS)):
            pairs.append((dist[i, j], ACTS[i], ACTS[j]))
    pairs.sort()

    if write_audio and strip:
        write_wave(OUT / f"{label}_fixed_center_eqrms.wav", np.concatenate(strip))

    report = {
        "affect": affect,
        "options": vars(opts),
        "feature_names": feat_names,
        "medians": medians,
        "distance_matrix": dist.tolist(),
        "closest_pairs": [(round(d, 3), a, b) for d, a, b in pairs[:10]],
        "lolo_accuracy": f"{correct}/{total}",
        "lolo_correct": correct,
        "lolo_total": total,
        "confusion": confusion.tolist(),
        "tone": combine(tones_all),
    }
    write_report(label + ".json", report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="E16b_delivery")
    ap.add_argument("--affect", default="中性")
    ap.add_argument("--unseen", action="store_true")
    ap.add_argument("--delivery", action="store_true")
    ap.add_argument("--audio", action="store_true")
    args = ap.parse_args()
    if args.unseen:
        actor = Actor()
        rep = evaluate_plan(actor, E15B_OPTIONS, UNSEEN_CASES)
        write_report(args.label + "_unseen.json", rep)
        ov = rep["overall"]
        print(f"UNSEEN 24-case generalization: passed {ov['passed']}/{ov['total']} | "
              f"focus {ov['focus_hit']}/{ov['focus_total']} | avoid {ov['avoid_hit']}/{ov['avoid_total']} | "
              f"action {ov['action_ok']}/{ov['action_total']} | fp {ov['false_triggers']}")
        for r in rep["rows"]:
            if not r["passed"]:
                print(f"  FAIL {r['id']:16s} [{r['clause_text']}] chosen={r['chosen_idx']}({r['chosen_char']},{r['chosen_source']}) "
                      f"accept={r['accept']} avoid={r['avoid']} act={r['action']!r}(exp={r['expect_action']!r})")
    if args.delivery:
        rep = run_delivery_probe(cast(), E15B_OPTIONS, args.affect, args.label + "_eqrms", write_audio=args.audio)
        print(f"\nFIXED-CENTER EQUAL-RMS ({args.affect}): LOLO acc = {rep['lolo_accuracy']}, tone = {rep['tone']}")
        print("Closest pairs (most confusable under fixed center + equal RMS):")
        for d, a, b in rep["closest_pairs"]:
            print(f"  {a} vs {b}: {d:.3f}")
        print("\nPer-act median acoustic deltas (relative to neutral fixed-center):")
        hdr = f"{'act':4s} {'prep':>5s} {'nuc':>5s} {'end':>5s} {'nDur':>5s} {'eDur':>5s} {'nSt':>5s} {'eSt':>5s} {'shrp':>5s} {'eRis':>5s} {'nMH':>5s} {'eMH':>5s} {'ePer':>5s}"
        print(hdr)
        for a in ACTS:
            m = rep["medians"][a]
            print(f"{a:4s} {m['prep_db']:+5.2f} {m['nuc_db']:+5.2f} {m['end_db']:+5.2f} "
                  f"{m['nuc_dur']:+5.2f} {m['end_dur']:+5.2f} {m['nuc_st']:+5.2f} {m['end_st']:+5.2f} "
                  f"{m['nuc_sharp_db']:+5.2f} {m['end_rise_st']:+5.2f} {m['nuc_midhi_db']:+5.2f} "
                  f"{m['end_midhi_db']:+5.2f} {m['end_per']:+5.3f}")


if __name__ == "__main__":
    main()
