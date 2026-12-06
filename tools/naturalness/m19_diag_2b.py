"""M19 Phase 2B Step 1: verify hybrid (10-bin cep[0:24] + 5-bin cep[24:64]) ceiling and high-cep recovery.

Evaluates 5 conditions on the 8 ``reference_control`` probe sentences:
1. ``true_10low_5high``: true 10-bin cep[0:24] + true 5-bin cep[24:64] (target hybrid ceiling).
2. ``true_10low_plus_s10_high``: true 10-bin cep[0:24] + Stage 10 clock cep[24:64].
3. ``true_10low_plus_cond_mean_5high``: true 10-bin cep[0:24] + contextual mean 5-bin cep[24:64].
4. ``true_10low_plus_coupled_retr_5high``: true 10-bin cep[0:24] + coupled-retrieval 5-bin cep[24:64]
   (selected from purity-filtered training tokens via low-cep match + high-cep seam DP).
5. ``oracle_purity_dp_5bin``: Viterbi DP over top-32 purity-filtered clean tokens per phone
   minimizing 5-bin cep[0:24] target RMSE + 0.35 * boundary seam RMSE.

Run (evaluation env):
    PYTHONPATH = pybot-eval-site;pybot-ruler-site
    HF_HUB_OFFLINE = 1
    python -X utf8 -B -m tools.naturalness.m19_diag_2b
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import pickle

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_CEP, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import _interp_phase_bins_cubic
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.align_en_stage10 import _bin_segment
from exp_20_pybot_larynx.crossling.en_articulation import classify_articulatory_class, resolve_en_allophone
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import _EN_BIN_CENTERS, normalize_stress
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m16_study import pcm_distance
from .m19_diag import TRAIN_TOKENS, _utt_log_ref
from .m19_diag_1b import BIN_CENTERS_10, _to_log_env
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r2_diag import _factor_cases, _factor_wav_path

OUT = SAMPLES / "m19_coupled_envelope/diag_2b"
CACHE = REPO_ROOT.parent / ".cache"

MODES = (
    "true_10low_5high",
    "true_10low_plus_s10_high",
    "true_10low_plus_cond_mean_5high",
    "true_10low_plus_coupled_retr_5high",
    "oracle_purity_dp_5bin",
)
ANCHORS = (
    "full_envelope",
    "true_cep64_frame",
    "split_low_frame_high_5bin",
    "cep64_10bin",
    "baseline",
    "true_cep64_5bin",
    "clock",
    "oracle_corpus_5bin",
)
TOP_K = 32
SEAM_W = 0.35


def _load_clean_tables(probe_ids: set[str]):
    with TRAIN_TOKENS.open("rb") as fh:
        data = pickle.load(fh)
    train_ids = set(data.get("train_ids") or [])
    if train_ids & probe_ids:
        raise AssertionError(f"Probe IDs leaked into training set: {sorted(train_ids & probe_ids)}")

    by_ipa = defaultdict(list)
    acc_pns = defaultdict(list)
    acc_pn = defaultdict(list)
    acc_ps = defaultdict(list)
    acc_p = defaultdict(list)
    acc_ipa = defaultdict(list)

    n_clean = 0
    for tok in data["tokens"]:
        if tok.get("utt_id") in probe_ids:
            raise AssertionError(f"Probe token {tok.get('utt_id')} leaked into training tokens")
        if not tok.get("purity_ok", False):
            continue
        cep5 = tok.get("cep_5")
        if cep5 is None or cep5.shape != (5, N_CEP) or not np.all(np.isfinite(cep5)):
            continue
        ipa = str(tok["ipa"])
        phone = str(tok.get("allophone") or ipa)
        prev_cls = int(tok["prev_cls"])
        next_cls = int(tok["next_cls"])
        stress = normalize_stress(tok.get("stress"), ipa)
        c = np.asarray(cep5, dtype=np.float32)
        by_ipa[ipa].append((c[:, :24], c[:, 24:], prev_cls, next_cls, stress))

        hi = c[:, 24:]
        acc_pns[(prev_cls, phone, next_cls, stress)].append(hi)
        acc_pn[(phone, next_cls, stress)].append(hi)
        acc_ps[(phone, stress)].append(hi)
        acc_p[phone].append(hi)
        acc_ipa[ipa].append(hi)
        n_clean += 1

    pools = {}
    for ipa, items in by_ipa.items():
        pools[ipa] = {
            "low": np.stack([x[0] for x in items], axis=0),
            "high": np.stack([x[1] for x in items], axis=0),
            "prev_cls": np.asarray([x[2] for x in items], dtype=np.int16),
            "next_cls": np.asarray([x[3] for x in items], dtype=np.int16),
            "stress": np.asarray([x[4] for x in items], dtype=np.int16),
        }

    means = {
        "pns": {k: np.mean(v, axis=0, dtype=np.float64) for k, v in acc_pns.items() if len(v) >= 3},
        "pn": {k: np.mean(v, axis=0, dtype=np.float64) for k, v in acc_pn.items() if len(v) >= 3},
        "ps": {k: np.mean(v, axis=0, dtype=np.float64) for k, v in acc_ps.items() if len(v) >= 2},
        "p": {k: np.mean(v, axis=0, dtype=np.float64) for k, v in acc_p.items()},
        "ipa": {k: np.mean(v, axis=0, dtype=np.float64) for k, v in acc_ipa.items()},
    }
    return pools, means, n_clean


def _phone_contexts(phones: list[dict]) -> list[tuple[str, str, int, int, int, float]]:
    n_p = len(phones)
    out = []
    for i, p in enumerate(phones):
        ipa = str(p.get("ipa", "ə")).strip()
        prev_p = phones[i - 1] if i > 0 else None
        next_p = phones[i + 1] if i + 1 < n_p else None
        pause_prev = float(prev_p.get("pause_after_ms", 0.0)) if prev_p is not None else 999.0
        pause_after = float(p.get("pause_after_ms", 0.0)) if next_p is not None else 999.0
        same_w_next = bool(next_p is not None and pause_after < 20.0 and int(next_p.get("word_idx", -1)) == int(p.get("word_idx", i)))
        next_ipa_raw = None if (next_p is None or pause_after >= 20.0) else str(next_p.get("ipa", ""))
        phone = str(p.get("phone") or resolve_en_allophone(ipa, next_ipa_raw, same_w_next))
        prev_ph = "sil" if (prev_p is None or pause_prev >= 25.0) else str(prev_p.get("ipa") or "sil")
        next_ph = "sil" if (next_p is None or pause_after >= 25.0) else str(next_p.get("ipa") or "sil")
        prev_cls = 0 if prev_ph == "sil" else int(classify_articulatory_class(prev_ph))
        next_cls = 0 if next_ph == "sil" else int(classify_articulatory_class(next_ph))
        stress = normalize_stress(p.get("stress"), ipa)
        out.append((ipa, phone, prev_cls, next_cls, stress, pause_prev))
    return out


def _lookup_mean_high(means: dict, ctx: tuple[str, str, int, int, int, float]) -> np.ndarray:
    ipa, phone, prev_cls, next_cls, stress, _ = ctx
    for table, key in (
        (means["pns"], (prev_cls, phone, next_cls, stress)),
        (means["pn"], (phone, next_cls, stress)),
        (means["ps"], (phone, stress)),
        (means["p"], phone),
        (means["ipa"], ipa),
    ):
        val = table.get(key)
        if val is not None:
            return val
    raise KeyError(f"Missing contextual high-cep mean for {ctx}")


def _viterbi_select(
    contexts: list[tuple[str, str, int, int, int, float]],
    targets_5_low: list[np.ndarray],
    pools: dict,
    *,
    seam_key: str,
    context_penalty: float,
) -> list[int]:
    unary_list = []
    cand_indices = []
    seam_feats = []

    for ctx, tgt in zip(contexts, targets_5_low):
        ipa, _, prev_cls, next_cls, stress, _ = ctx
        pool = pools[ipa]
        low_rmse = np.sqrt(np.mean((pool["low"] - tgt[None, :, :]) ** 2, axis=(1, 2))).astype(np.float64)
        if context_penalty > 0.0:
            ctx_pen = context_penalty * (
                (pool["prev_cls"] != prev_cls).astype(np.float64)
                + (pool["next_cls"] != next_cls).astype(np.float64)
                + 0.75 * (pool["stress"] != stress).astype(np.float64)
            )
            score = low_rmse + ctx_pen
        else:
            score = low_rmse
        k = min(TOP_K, len(score))
        top = np.argpartition(score, k - 1)[:k]
        top = top[np.argsort(score[top])]
        unary_list.append(score[top])
        cand_indices.append(top)
        seam_feats.append(pool[seam_key][top].astype(np.float64))

    dp = [unary_list[0].copy()]
    back = []
    for m in range(1, len(contexts)):
        pause_prev = contexts[m][5]
        if pause_prev >= 25.0:
            trans = np.zeros((len(unary_list[m - 1]), len(unary_list[m])), dtype=np.float64)
        else:
            p_end = seam_feats[m - 1][:, -1, :]
            c_st = seam_feats[m][:, 0, :]
            trans = SEAM_W * np.sqrt(np.mean((p_end[:, None, :] - c_st[None, :, :]) ** 2, axis=2))
        total = dp[m - 1][:, None] + trans + unary_list[m][None, :]
        bp = np.argmin(total, axis=0)
        dp.append(total[bp, np.arange(len(unary_list[m]))])
        back.append(bp)

    best = [0] * len(contexts)
    best[-1] = int(np.argmin(dp[-1]))
    for m in range(len(contexts) - 2, -1, -1):
        best[m] = int(back[m][best[m + 1]])
    return [int(cand_indices[m][best[m]]) for m in range(len(contexts))]


def run(out: Path = OUT, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    diag1 = {r["id"]: r for r in read_json(SAMPLES / "m19_coupled_envelope/diag/result.json")["rows"]}
    diag1b = {r["id"]: r for r in read_json(SAMPLES / "m19_coupled_envelope/diag_1b/result.json")["rows"]}
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }
    short, long = _factor_cases()
    cases = short + long

    pools, means, n_clean = _load_clean_tables(set(cases))
    log(f"Loaded {n_clean} purity-filtered training tokens across {len(pools)} IPAs")

    aligner = load_aligner()
    judge = UTMOS22()

    rows = []
    for uid in cases:
        text = ref_rows[uid]["text"]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        ref = analyze(original)
        phones, spans, base, subharm = base_control(text, seed)
        ref_spans = align(aligner, original, ref, phones)
        clock = put_on_clock(base, spans, ref, ref_spans)

        n_fr = len(ref.voiced)
        speech_mask = np.zeros(n_fr, dtype=bool)
        for a, b in ref_spans:
            if b > a:
                speech_mask[a:b] = True

        cep_ref_raw = log_env_to_cep(ref.log_env, n_cep=N_CEP)
        log_ref = _utt_log_ref(ref)
        cep_ref_norm = log_env_to_cep(ref.log_env - log_ref, n_cep=N_CEP)
        cep_clock = log_env_to_cep(clock.log_env, n_cep=N_CEP)

        contexts = _phone_contexts(phones)
        targets_5_low_norm = []
        cep_10_low_raw = np.zeros((n_fr, 24), dtype=np.float64)
        cep_5_high_true = np.zeros((n_fr, N_CEP - 24), dtype=np.float64)
        cep_5_high_mean = np.zeros((n_fr, N_CEP - 24), dtype=np.float64)

        for ctx, (a, b) in zip(contexts, ref_spans):
            if b <= a:
                targets_5_low_norm.append(np.zeros((5, 24), dtype=np.float32))
                continue
            nf = b - a
            u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)

            c10_low = _bin_segment(cep_ref_raw[a:b, :24], 10)
            cep_10_low_raw[a:b] = _interp_phase_bins_cubic(c10_low, u_ph, BIN_CENTERS_10)

            c5_high = _bin_segment(cep_ref_raw[a:b, 24:], 5)
            cep_5_high_true[a:b] = _interp_phase_bins(c5_high, u_ph, _EN_BIN_CENTERS)

            m_high = _lookup_mean_high(means, ctx)
            cep_5_high_mean[a:b] = _interp_phase_bins(m_high, u_ph, _EN_BIN_CENTERS)

            targets_5_low_norm.append(_bin_segment(cep_ref_norm[a:b, :24], 5).astype(np.float32))

        retr_high_picks = _viterbi_select(
            contexts, targets_5_low_norm, pools, seam_key="high", context_penalty=0.08
        )
        dp_5bin_picks = _viterbi_select(
            contexts, targets_5_low_norm, pools, seam_key="low", context_penalty=0.0
        )

        cep_5_high_retr = np.zeros((n_fr, N_CEP - 24), dtype=np.float64)
        cep_5_dp = np.zeros((n_fr, N_CEP), dtype=np.float64)
        for ctx, (a, b), r_idx, d_idx in zip(contexts, ref_spans, retr_high_picks, dp_5bin_picks):
            if b <= a:
                continue
            nf = b - a
            u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
            pool = pools[ctx[0]]
            cep_5_high_retr[a:b] = _interp_phase_bins(pool["high"][r_idx].astype(np.float64), u_ph, _EN_BIN_CENTERS)

            tok_5 = np.concatenate([pool["low"][d_idx], pool["high"][d_idx]], axis=1).astype(np.float64)
            cep_5_dp[a:b, :24] = _interp_phase_bins_cubic(tok_5[:, :24], u_ph, _EN_BIN_CENTERS)
            cep_5_dp[a:b, 24:] = _interp_phase_bins(tok_5[:, 24:], u_ph, _EN_BIN_CENTERS)

        # Shift oracle_purity_dp_5bin back from utt_log_ref-normalized scale to raw log_env scale.
        env_dp_5bin = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
        env_dp_5bin[speech_mask] = np.clip(cep_to_log_env(cep_5_dp[speech_mask], n_bins=N_BINS) + log_ref, -16.0, 6.0)

        env_variants = {
            "true_10low_5high": _to_log_env(np.concatenate([cep_10_low_raw, cep_5_high_true], axis=1), speech_mask),
            "true_10low_plus_s10_high": _to_log_env(np.concatenate([cep_10_low_raw, cep_clock[:, 24:]], axis=1), speech_mask),
            "true_10low_plus_cond_mean_5high": _to_log_env(np.concatenate([cep_10_low_raw, cep_5_high_mean], axis=1), speech_mask),
            "true_10low_plus_coupled_retr_5high": _to_log_env(np.concatenate([cep_10_low_raw, cep_5_high_retr], axis=1), speech_mask),
            "oracle_purity_dp_5bin": env_dp_5bin,
        }

        mel_ref = mel_frames(visible_wave(decode(_factor_wav_path(uid, "human"))), SR)
        utmos_scores = {}
        mel_scores = {}
        for m in ANCHORS:
            src = diag1b[uid] if m in diag1b[uid]["utmos22"] else diag1[uid]
            utmos_scores[m] = src["utmos22"][m]
            mel_scores[m] = src["mel_lsd_db"][m]

        folder = out / "wavs" / uid
        wav_shas = {}
        for mode, env_mat in env_variants.items():
            ctrl = clock.copy()
            ctrl.log_env = env_mat
            wave = render(ctrl, seed, subharm)
            if len(wave) != len(original):
                raise ValueError(f"Length mismatch for {uid}/{mode}: {len(wave)} != {len(original)}")
            dst = folder / f"{mode}.wav"
            save_wave(dst, wave)
            wav_shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "m19_diag_2b"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 score for {uid}/{mode}")
            utmos_scores[mode] = val
            mel_scores[mode] = pcm_distance(mel_ref, dst)

        rows.append({
            "id": uid,
            "stratum": "short" if uid in short else "long",
            "utmos22": utmos_scores,
            "mel_lsd_db": mel_scores,
            "wav_sha256": wav_shas,
        })
        log(
            f"{uid}: 10+5={utmos_scores['true_10low_5high']:.3f} "
            f"+s10_hi={utmos_scores['true_10low_plus_s10_high']:.3f} "
            f"+mean_hi={utmos_scores['true_10low_plus_cond_mean_5high']:.3f} "
            f"+retr_hi={utmos_scores['true_10low_plus_coupled_retr_5high']:.3f} "
            f"dp_5b={utmos_scores['oracle_purity_dp_5bin']:.3f}"
        )

    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in rows]))
    env_gap = float(np.mean([r["utmos22"]["full_envelope"] for r in rows])) - clock_mean

    summary = []
    for mode in (*ANCHORS, *MODES):
        u_vals = [r["utmos22"][mode] for r in rows]
        m_vals = [r["mel_lsd_db"][mode] for r in rows]
        u_mean = float(np.mean(u_vals))
        summary.append({
            "mode": mode,
            "utmos22_mean": u_mean,
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_clock": u_mean - clock_mean,
            "pct_of_full_env_gain": 100.0 * (u_mean - clock_mean) / env_gap if env_gap > 0 else None,
            "mel_lsd_mean": float(np.mean(m_vals)),
        })
    summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    payload = {
        "schema": "m19-phase2b-diag-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "n_clean_tokens": n_clean,
        "full_env_minus_clock": env_gap,
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "result.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs Clock | % of `full_envelope` Gain | Mel-LSD ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_clock']:+.3f} | {s['pct_of_full_env_gain']:+.1f}% | {s['mel_lsd_mean']:.3f} |"
        )
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
