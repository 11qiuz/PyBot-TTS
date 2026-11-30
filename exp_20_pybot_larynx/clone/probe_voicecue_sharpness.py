"""Diagnose and fix MMSE spectral blurring on the VOICE-CUE carrier (199-utt enrollment)."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.distance import cdist, pdist
from unittest.mock import patch

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import probe_audible_bank_residual as prior
from exp_20_pybot_larynx.clone import probe_voicecue_voiced_prediction as vp
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import centered
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import (
    PHASE,
    LabeledBank,
    category,
    frame_features,
    interp_rows,
    sample,
)
from exp_20_pybot_larynx.clone.probe_bank01_oracle import measured_region
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_feedback02_rms import EVENT_STEP, features as flux_features
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import coeff, vowel_vectors
from exp_20_pybot_larynx.clone.probe_timbre_coupling_cross import aligned_carriers
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

OUT = prior.SAMPLES / "voicecue_sharp_dev"
CACHE_PATH = OUT / "enroll_199_cache.pkl"
CAL_CACHE_PATH = OUT / "calibration_40.pkl"
N_COEFF = 80
DB = 20.0 / np.log(10.0)
CLIP_NP = 14.0 / DB
BANK_PATH = prior.SAMPLES / "arctic_label_bank"

# 8 articulatory classes covering all 39 phone categories + '#'
CLASS_NAMES = (
    "front_v",
    "back_v",
    "rhotic_liq",
    "nasal",
    "labial",
    "coronal",
    "pal_vel",
    "glot_pau",
)
PHONE_CLASS = {}
for _cls_idx, _phones in enumerate(
    (
        ("i", "ɪ", "eɪ", "ɛ", "æ", "aɪ"),
        ("ɑ", "ɔ", "oʊ", "u", "ʊ", "ʌ", "aʊ", "ɔɪ"),
        ("ɹ", "l", "ɝ"),
        ("m", "n", "ŋ"),
        ("p", "b", "f", "v", "w"),
        ("t", "d", "s", "z", "θ", "ð"),
        ("ʃ", "ʒ", "tʃ", "dʒ", "k", "g", "j"),
        ("h", "#"),
    )
):
    for _p in _phones:
        PHONE_CLASS[_p] = _cls_idx


def _class_onehot(phone_cat: str) -> np.ndarray:
    vec = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    idx = PHONE_CLASS.get(phone_cat, 7)
    vec[idx] = 1.0
    return vec


def setup_fast(studio, banks, calibration, row):
    """Bit-exact fast equivalent of probe_voicecue_voiced_prediction.setup()."""
    builder = english.build_en_stage10_control
    synthesize(row["text"], "bdl", studio=studio)
    perf, opts, clip, spans = (
        studio.control.copy(),
        studio.options.copy(),
        studio.clip,
        tuple(studio.spans),
    )
    controls = {}
    orig_render = studio._render_larynx_v2

    def fake_render(control, **kwargs):
        studio.control, studio.options = control.copy(), kwargs
        return np.zeros(int(control.n_samples), dtype=np.float32)

    try:
        studio._render_larynx_v2 = fake_render
        for target in prior.READERS:
            def swap(plans, pitch, voiced, knowledge, **kwargs):
                lj, diag = builder(plans, pitch, voiced, knowledge, **kwargs)
                alt, _ = builder(plans, pitch, voiced, banks["rms"], **kwargs)
                return prior.lock_shape(lj, alt), diag

            with patch.object(english, "build_en_stage10_control", swap):
                synthesize(row["text"], target, studio=studio)
            raw_ctrl = studio.control.copy()
            corrected = prior.correct(raw_ctrl, spans, calibration, "rms", target, "new", "bdl")
            controls[target] = prior.lock_shape(perf, corrected)
    finally:
        studio._render_larynx_v2 = orig_render
    return perf, opts, clip, spans, controls


def load_or_build_calibration(studio, banks):
    cal_ids, _, _ = prior.splits()
    expected_ids = [r["sentence"] for r in cal_ids]
    if CAL_CACHE_PATH.is_file():
        payload = pickle.loads(CAL_CACHE_PATH.read_bytes())
        if payload.get("ids") == expected_ids:
            return payload["calibration"]
    calibration = prior.fit(studio, banks, cal_ids)
    OUT.mkdir(parents=True, exist_ok=True)
    CAL_CACHE_PATH.write_bytes(pickle.dumps({"ids": expected_ids, "calibration": calibration}, protocol=4))
    return calibration


def _span_meta(text: str, spans) -> list[dict]:
    plan_phones = plan_en_v2(text)["phones"]
    assert [p["ipa"] for p in plan_phones] == [s.phone for s in spans], (
        f"Span mismatch for {text!r}: {len(plan_phones)} vs {len(spans)}"
    )
    return plan_phones


def load_or_build_enroll_cache(studio, banks, calibration):
    whole_train = [r["id"] for r in prior.load_json(prior.MATCHED / "training.json")["selected"]]
    if CACHE_PATH.is_file():
        payload = pickle.loads(CACHE_PATH.read_bytes())
        if payload.get("ids") == whole_train:
            print(f"Loaded enrollment cache: {len(payload['utts'])} utterances", flush=True)
            return payload["utts"]

    enrollment = prior.data.by_key(prior.data.load_manifest())
    utts = []
    for idx, sid in enumerate(whole_train):
        row = dict(sentence=sid, text=enrollment["bdl", sid]["text"])
        perf, _, clip, spans, controls = setup_fast(studio, banks, calibration, row)
        plan_phones = _span_meta(row["text"], spans)
        waves = {
            s: prior._rms_norm(
                prior.data.active_region(prior.data.read_wav_24k(prior.data.REPO / enrollment[s, sid]["path"])),
                target_dbfs=-20,
            )
            for s in prior.READERS
        }
        measured, common, _ = aligned_carriers(clip, perf, waves)
        voiced = perf.voiced
        good_f0 = voiced & (perf.f0_hz > 40.0)
        med_lf0 = float(np.median(np.log(perf.f0_hz[good_f0]))) if good_f0.any() else float(np.log(120.0))
        all_lv = np.mean(perf.log_env, axis=1)
        med_lv = float(np.median(all_lv[voiced])) if voiced.any() else 0.0
        rel_lf0 = np.where(good_f0, np.log(np.maximum(perf.f0_hz, 40.0)) - med_lf0, 0.0).astype(np.float32)
        rel_lv = (all_lv - med_lv).astype(np.float32)

        span_records = []
        for s, p in zip(spans, plan_phones, strict=True):
            span_records.append(
                dict(
                    start=int(s.start),
                    end=int(s.end),
                    phone=s.phone,
                    cat=category(s.phone),
                    stress=int(p.get("stress") or 0),
                    word_init=bool(p.get("is_word_initial", False)),
                    word_final=bool(p.get("is_word_final", False)),
                    phrase_final=bool(p.get("is_phrase_final", False)),
                )
            )
        utt_entry = dict(
            sid=sid,
            voiced=voiced.astype(bool),
            common=common.astype(bool),
            rel_lf0=rel_lf0,
            rel_lv=rel_lv,
            spans=span_records,
            base_cep={
                sp: dct(controls[sp].log_env, norm="ortho", axis=1)[:, 1 : N_COEFF + 1].astype(np.float32)
                for sp in prior.READERS
            },
            meas_cep={
                sp: dct(measured[sp].log_env, norm="ortho", axis=1)[:, 1 : N_COEFF + 1].astype(np.float32)
                for sp in prior.READERS
            },
        )
        utts.append(utt_entry)
        if (idx + 1) % 25 == 0 or idx + 1 == len(whole_train):
            print(f"cached enrollment {idx + 1}/{len(whole_train)} ({sid})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_bytes(pickle.dumps({"ids": whole_train, "utts": utts}, protocol=4))
    return utts


def _extract_utt_features_from_ctrl(ctrl, spans, plan_phones):
    voiced = ctrl.voiced
    good_f0 = voiced & (ctrl.f0_hz > 40.0)
    med_lf0 = float(np.median(np.log(ctrl.f0_hz[good_f0]))) if good_f0.any() else float(np.log(120.0))
    all_lv = np.mean(ctrl.log_env, axis=1)
    med_lv = float(np.median(all_lv[voiced])) if voiced.any() else 0.0
    rel_lf0 = np.where(good_f0, np.log(np.maximum(ctrl.f0_hz, 40.0)) - med_lf0, 0.0)
    rel_lv = all_lv - med_lv
    cep = dct(ctrl.log_env, norm="ortho", axis=1)[:, 1 : N_COEFF + 1]
    span_records = [
        dict(
            start=int(s.start),
            end=int(s.end),
            phone=s.phone,
            cat=category(s.phone),
            stress=int(p.get("stress") or 0),
            word_init=bool(p.get("is_word_initial", False)),
            word_final=bool(p.get("is_word_final", False)),
            phrase_final=bool(p.get("is_phrase_final", False)),
        )
        for s, p in zip(spans, plan_phones, strict=True)
    ]
    return voiced, rel_lf0, rel_lv, cep, span_records


def phone_states_rich(cep, voiced, rel_lf0, rel_lv, span_records):
    n_spans = len(span_records)
    for i, s in enumerate(span_records):
        lo, hi = s["start"], s["end"]
        t = np.arange(lo, hi)
        sel = t[voiced[t]]
        if not len(sel):
            continue
        left = np.maximum(lo, sel - 2)
        right = np.minimum(hi - 1, sel + 2)
        phase = (sel - lo + 0.5) / max(1, hi - lo)
        log_dur = np.full(len(sel), np.log(max(1, hi - lo)), dtype=np.float64)

        left_cat = "#"
        if i > 0 and max(lo, span_records[i - 1]["start"]) - min(hi, span_records[i - 1]["end"]) <= 3:
            left_cat = span_records[i - 1]["cat"]
        right_cat = "#"
        if i + 1 < n_spans and max(lo, span_records[i + 1]["start"]) - min(hi, span_records[i + 1]["end"]) <= 3:
            right_cat = span_records[i + 1]["cat"]

        l_oh = np.broadcast_to(_class_onehot(left_cat), (len(sel), len(CLASS_NAMES)))
        r_oh = np.broadcast_to(_class_onehot(right_cat), (len(sel), len(CLASS_NAMES)))
        flags = np.broadcast_to(
            np.array(
                [
                    float(s["stress"] == 1),
                    float(s["stress"] == 2),
                    float(s["word_init"]),
                    float(s["word_final"]),
                    float(s["phrase_final"]),
                ],
                dtype=np.float64,
            ),
            (len(sel), 5),
        )
        feats = np.column_stack(
            (
                cep[sel, :16],
                cep[right, :8] - cep[left, :8],
                phase,
                phase ** 2,
                log_dur,
                rel_lf0[sel],
                rel_lv[sel],
                flags,
                l_oh,
                r_oh,
            )
        )
        yield s["cat"], sel, feats


def fit_context199(enroll_utts, ridge_alpha: float = 2.0):
    groups = defaultdict(list)
    for utt in enroll_utts:
        sid = utt["sid"]
        voiced, common = utt["voiced"], utt["common"]
        rel_lf0, rel_lv = utt["rel_lf0"], utt["rel_lv"]
        spans = utt["spans"]
        for sp in prior.READERS:
            base_cep = utt["base_cep"][sp].astype(np.float64)
            meas_cep = utt["meas_cep"][sp].astype(np.float64)
            residual = meas_cep - base_cep
            for phone, t, x in phone_states_rich(base_cep, voiced, rel_lf0, rel_lv, spans):
                ok = common[t]
                if ok.sum() >= 3:
                    groups[sp, phone].append((sid, x[ok], residual[t[ok]]))
    models = {}
    for key, chunks in groups.items():
        n = len({sid for sid, _, _ in chunks})
        if n < 4:
            continue
        x = np.concatenate([c[1] for c in chunks])
        y = np.concatenate([c[2] for c in chunks])
        w = np.concatenate([np.full(len(c[1]), 1.0 / (len(chunks) * len(c[1]))) for c in chunks])
        offset = w @ x
        scale = np.maximum(0.2, np.sqrt(w @ ((x - offset) ** 2)))
        z = np.clip((x - offset) / scale, -3.0, 3.0)
        z_mean = w @ z
        z -= z_mean
        mean = w @ y
        ridge = np.linalg.solve((z.T * w) @ z + ridge_alpha * np.eye(z.shape[1]), (z.T * w) @ (y - mean))
        models[key] = (offset, scale, z_mean, mean, ridge, n / (n + 4.0))
    return models


def _predict_cep_delta(cep, voiced, rel_lf0, rel_lv, span_records, speaker, models, sigma: float = 0.7):
    edits = np.zeros((len(voiced), N_COEFF), dtype=np.float64)
    mask = np.zeros(len(voiced), dtype=bool)
    for phone, t, x in phone_states_rich(cep, voiced, rel_lf0, rel_lv, span_records):
        fit = models.get((speaker, phone))
        if fit is None:
            continue
        offset, scale, z_mean, mean, ridge, shrink = fit
        z = np.clip((x - offset) / scale, -3.0, 3.0) - z_mean
        edits[t] = shrink * (mean + z @ ridge)
        mask[t] = True
    smoothed = gaussian_filter1d(edits, sigma, axis=0, mode="nearest")
    return smoothed, mask


def apply_cep_delta(ctrl, delta_cep, mask):
    edge = distance_transform_edt(np.pad(mask, 1))[1:-1]
    taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(edge / 3.0, 1.0))
    wide = np.zeros_like(ctrl.log_env)
    wide[:, 1 : N_COEFF + 1] = delta_cep
    delta = np.clip(idct(wide, norm="ortho", axis=1), -CLIP_NP, CLIP_NP)
    out = exchange_envelope(ctrl, ctrl.log_env + delta * taper[:, None], mask)
    assert_matched(ctrl, out, mask)
    return out


def fit_gv_sharp(enroll_utts, ridge_alpha: float = 2.0, n_folds: int = 5):
    """Fit speaker-calibrated OOF sharpness and dynamic GV ratios on the 199 enrollment utts."""
    # Partition deterministically by utterance index mod n_folds
    oof_preds = {sp: [] for sp in prior.READERS}
    oof_meas = {sp: [] for sp in prior.READERS}
    oof_devs_pred = {sp: [] for sp in prior.READERS}
    oof_devs_meas = {sp: [] for sp in prior.READERS}
    per_phone_pred = defaultdict(list)
    per_phone_meas = defaultdict(list)

    for fold in range(n_folds):
        tr = [u for i, u in enumerate(enroll_utts) if i % n_folds != fold]
        va = [u for i, u in enumerate(enroll_utts) if i % n_folds == fold]
        fold_models = fit_context199(tr, ridge_alpha=ridge_alpha)
        for u in va:
            voiced, common = u["voiced"], u["common"]
            rel_lf0, rel_lv, spans = u["rel_lf0"], u["rel_lv"], u["spans"]
            for sp in prior.READERS:
                base_cep = u["base_cep"][sp].astype(np.float64)
                meas_cep = u["meas_cep"][sp].astype(np.float64)
                delta_cep, mask = _predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, spans, sp, fold_models)
                sel = mask & common
                if sel.sum() < 10:
                    continue
                pred_cep = base_cep[sel] + delta_cep[sel]
                true_cep = meas_cep[sel]
                oof_preds[sp].append(pred_cep)
                oof_meas[sp].append(true_cep)
                oof_devs_pred[sp].append(pred_cep - pred_cep.mean(axis=0, keepdims=True))
                oof_devs_meas[sp].append(true_cep - true_cep.mean(axis=0, keepdims=True))
                for s in spans:
                    t = np.arange(s["start"], s["end"])
                    ok = sel[t]
                    if ok.sum() >= 2:
                        idx = t[ok]
                        per_phone_pred[sp, s["cat"]].append((u["sid"], base_cep[idx] + delta_cep[idx]))
                        per_phone_meas[sp, s["cat"]].append((u["sid"], meas_cep[idx]))

    stats = {}
    for sp in prior.READERS:
        p_all = np.concatenate(oof_preds[sp], axis=0)
        m_all = np.concatenate(oof_meas[sp], axis=0)
        dp_all = np.concatenate(oof_devs_pred[sp], axis=0)
        dm_all = np.concatenate(oof_devs_meas[sp], axis=0)
        r_sharp_global = np.clip(
            np.sqrt(np.mean(m_all ** 2, axis=0)) / np.maximum(1e-6, np.sqrt(np.mean(p_all ** 2, axis=0))),
            0.90,
            1.45,
        )
        r_gv_global = np.clip(
            np.sqrt(np.mean(dm_all ** 2, axis=0)) / np.maximum(1e-6, np.sqrt(np.mean(dp_all ** 2, axis=0))),
            0.90,
            1.45,
        )
        # Keep k=1..8 sharpness at 1.0 (only k>=9 carries formant sharpness)
        r_sharp_global[:8] = 1.0
        r_sharp_phone = {}
        for (s_sp, ph), p_chunks in per_phone_pred.items():
            if s_sp != sp:
                continue
            m_chunks = per_phone_meas[s_sp, ph]
            n_utts = len({c[0] for c in p_chunks})
            p_ph = np.concatenate([c[1] for c in p_chunks], axis=0)
            m_ph = np.concatenate([c[1] for c in m_chunks], axis=0)
            r_raw = np.clip(
                np.sqrt(np.mean(m_ph ** 2, axis=0)) / np.maximum(1e-6, np.sqrt(np.mean(p_ph ** 2, axis=0))),
                0.90,
                1.45,
            )
            w_ph = n_utts / (n_utts + 10.0)
            r_blend = w_ph * r_raw + (1.0 - w_ph) * r_sharp_global
            r_blend[:8] = 1.0
            r_sharp_phone[ph] = r_blend
        stats[sp] = dict(
            r_sharp_global=r_sharp_global,
            r_gv_global=r_gv_global,
            r_sharp_phone=r_sharp_phone,
        )
    return stats


def predict_gv_sharp(
    ctrl,
    spans,
    plan_phones,
    speaker: str,
    models,
    gv_stats,
    beta_sharp: float,
    beta_gv: float,
    per_phone_sharp: bool = True,
):
    voiced, rel_lf0, rel_lv, base_cep, span_records = _extract_utt_features_from_ctrl(ctrl, spans, plan_phones)
    delta_cep, mask = _predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, span_records, speaker, models)
    pred_cep = base_cep + delta_cep
    if not mask.any():
        return ctrl, mask

    st = gv_stats[speaker]
    r_gv = 1.0 + beta_gv * (st["r_gv_global"] - 1.0)
    utt_mean = pred_cep[mask].mean(axis=0, keepdims=True)
    dev = pred_cep - utt_mean

    if per_phone_sharp:
        r_sharp_arr = np.broadcast_to(1.0 + beta_sharp * (st["r_sharp_global"] - 1.0), pred_cep.shape).copy()
        for s in span_records:
            ph_r = st["r_sharp_phone"].get(s["cat"])
            if ph_r is not None:
                r_sharp_arr[s["start"] : s["end"]] = 1.0 + beta_sharp * (ph_r - 1.0)
        new_cep = utt_mean * r_sharp_arr + dev * r_gv[None, :]
        # For k=1..8 (indices 0..7), preserve utterance mean exactly
        new_cep[:, :8] = utt_mean[:, :8] + dev[:, :8] * r_gv[None, :8]
    else:
        r_sharp = 1.0 + beta_sharp * (st["r_sharp_global"] - 1.0)
        r_sharp[:8] = 1.0
        new_cep = utt_mean * r_sharp[None, :] + dev * r_gv[None, :]

    final_delta = new_cep - base_cep
    return apply_cep_delta(ctrl, final_delta, mask), mask


def predict_exemplar_voiced(
    ctrl,
    spans,
    plan_phones,
    speaker: str,
    models,
    bank: LabeledBank,
    alpha: float = 0.75,
    top_m: int = 6,
    trans_weight: float = 0.15,
    gv_stats=None,
    beta_sharp: float = 0.0,
    beta_gv: float = 0.0,
):
    voiced, rel_lf0, rel_lv, base_cep, span_records = _extract_utt_features_from_ctrl(ctrl, spans, plan_phones)
    delta_cep, mask = _predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, span_records, speaker, models)

    # Collect eligible voiced spans present in LabeledBank
    nodes = []
    for i, s in enumerate(spans):
        n = s.end - s.start
        cat = category(s.phone)
        if n < 3 or voiced[s.start : s.end].mean() < 0.5 or cat not in bank.by_phone:
            continue
        cats, duration = frame_features(spans, ctrl, i)
        others, length, signature, target = bank.by_phone[cat]
        baseline = sample(ctrl, (s.start, s.end), PHASE)[0]
        feat = log_env_to_cep(centered(baseline), n_cep=12)[:, 1:]
        distance = np.mean(np.abs(signature - feat[None, :, :]), axis=(1, 2)) / 3.0
        distance += 0.85 * (others[:, 1] != cats[1]) + 0.85 * (others[:, 2] != cats[2])
        distance += 0.5 * np.abs(length - duration)
        keep = np.argsort(distance, kind="stable")[:16]
        weights = np.exp(-1.5 * (distance[keep] - distance[keep].min()))
        avg_cep80 = np.tensordot(weights / weights.sum(), target[keep, :, :80], axes=1)
        cands = keep[: min(top_m, len(keep))]
        nodes.append(
            dict(
                span=s,
                cands=cands,
                unary=distance[cands],
                avg=avg_cep80,
                start_cep=target[cands, 0, 1:25],
                end_cep=target[cands, -1, 1:25],
                targets=target[cands, :, :80],
            )
        )

    # Viterbi DP over top_m candidates for adjacent voiced spans
    detail_env = np.zeros_like(ctrl.log_env)
    ex_mask = mask.copy()
    if nodes:
        dp_cost = [nodes[0]["unary"].copy()]
        back = []
        for idx in range(1, len(nodes)):
            prev_n, cur_n = nodes[idx - 1], nodes[idx]
            adjacent = cur_n["span"].start - prev_n["span"].end <= 3
            prev_c = dp_cost[-1]
            if adjacent:
                # Pairwise RMS over 24 DCT coefficients
                diff = prev_n["end_cep"][:, None, :] - cur_n["start_cep"][None, :, :]
                trans = trans_weight * np.sqrt(np.mean(diff ** 2, axis=2))
                total = prev_c[:, None] + trans
                best_prev = np.argmin(total, axis=0)
                cur_c = cur_n["unary"] + total[best_prev, np.arange(len(cur_n["cands"]))]
            else:
                best_idx = int(np.argmin(prev_c))
                best_prev = np.full(len(cur_n["cands"]), best_idx, dtype=int)
                cur_c = cur_n["unary"] + prev_c[best_idx]
            dp_cost.append(cur_c)
            back.append(best_prev)

        chosen_idx = [0] * len(nodes)
        chosen_idx[-1] = int(np.argmin(dp_cost[-1]))
        for idx in range(len(nodes) - 2, -1, -1):
            chosen_idx[idx] = int(back[idx][chosen_idx[idx + 1]])

        for node, c_i in zip(nodes, chosen_idx, strict=True):
            s = node["span"]
            n = s.end - s.start
            curve = node["targets"][c_i] - node["avg"]
            phase = ((np.arange(n) + 0.5) / n) * len(PHASE) - 0.5
            env_diff = cep_to_log_env(interp_rows(curve, phase), n_bins=ctrl.log_env.shape[1])
            env_diff -= env_diff.mean(axis=1, keepdims=True)
            v_sl = voiced[s.start : s.end]
            detail_env[s.start : s.end][v_sl] = env_diff[v_sl]
            ex_mask[s.start : s.end] |= v_sl

    detail_env = gaussian_filter1d(detail_env, 0.6, axis=0, mode="nearest")
    detail_cep = dct(detail_env, norm="ortho", axis=1)[:, 1 : N_COEFF + 1]

    # Combine context199 (+ optional mild gv_sharp) + alpha * exemplar detail
    if gv_stats is not None and (beta_sharp != 0.0 or beta_gv != 0.0):
        pred_cep = base_cep + delta_cep
        st = gv_stats[speaker]
        r_gv = 1.0 + beta_gv * (st["r_gv_global"] - 1.0)
        utt_mean = pred_cep[mask].mean(axis=0, keepdims=True)
        dev = pred_cep - utt_mean
        r_sharp_arr = np.broadcast_to(1.0 + beta_sharp * (st["r_sharp_global"] - 1.0), pred_cep.shape).copy()
        for s in span_records:
            ph_r = st["r_sharp_phone"].get(s["cat"])
            if ph_r is not None:
                r_sharp_arr[s["start"] : s["end"]] = 1.0 + beta_sharp * (ph_r - 1.0)
        new_cep = utt_mean * r_sharp_arr + dev * r_gv[None, :]
        new_cep[:, :8] = utt_mean[:, :8] + dev[:, :8] * r_gv[None, :8]
        combined_delta = (new_cep - base_cep) + alpha * detail_cep
    else:
        combined_delta = delta_cep + alpha * detail_cep

    return apply_cep_delta(ctrl, combined_delta, ex_mask), ex_mask


def predict_state48(ctrl, spans, speaker: str, npz_path: Path):
    """Exact reproduction of VOICE-CUE-02 48-utterance state predictor from saved npz."""
    d = np.load(npz_path, allow_pickle=True)
    keys = [tuple(k) for k in d["keys"]]
    models = {
        k: tuple(d[name][i] for name in ("offset", "scale", "z_mean", "mean", "ridge", "shrink"))
        for i, k in enumerate(keys)
    }
    outs, mask = vp.predict(ctrl, spans, speaker, models)
    return outs["state"], mask


def _spectral_metrics(wav: np.ndarray, bdl_oracle_wav: np.ndarray, rms_oracle_wav: np.ndarray, target: str):
    c = measured_controls(wav)
    cb = measured_controls(bdl_oracle_wav)
    cr = measured_controls(rms_oracle_wav)
    n = min(len(c.voiced), len(cb.voiced), len(cr.voiced))
    v = c.voiced[:n] & cb.voiced[:n] & cr.voiced[:n]
    freqs = np.linspace(0.0, SR / 2.0, c.log_env.shape[1])
    m8 = freqs <= 8000.0
    m38 = (freqs >= 3800.0) & (freqs < 6000.0)

    def cdb(ctrl):
        e = ctrl.log_env[:n][v] * DB
        return e - e.mean(axis=1, keepdims=True)

    X = cdb(c)
    B_full = cdb(cb)
    R_full = cdb(cr)
    O_full, RO_full = (B_full, R_full) if target == "bdl" else (R_full, B_full)

    X8, O8, RO8 = X[:, m8], O_full[:, m8], RO_full[:, m8]
    D = RO8 - O8
    ax_tot = float(np.sum((X8 - O8) * D) / (np.sum(D ** 2) + 1e-12))
    Xm, Om, ROm = X8.mean(0, keepdims=True), O8.mean(0, keepdims=True), RO8.mean(0, keepdims=True)
    Xd, Od, ROd = X8 - Xm, O8 - Om, RO8 - ROm
    ax_mn = float(np.sum((Xm - Om) * (ROm - Om)) / (np.sum((ROm - Om) ** 2) + 1e-12))
    ax_dyn = float(np.sum((Xd - Od) * (ROd - Od)) / (np.sum((ROd - Od) ** 2) + 1e-12))

    cd = dct(X, norm="ortho", axis=1)
    return dict(
        ax_tot=ax_tot,
        ax_mn=ax_mn,
        ax_dyn=ax_dyn,
        dyn_std=float(np.sqrt(np.mean(Xd ** 2))),
        std38_6k=float(X[:, m38].std(axis=1).mean()),
        dct9_25=float(np.sqrt(np.mean(cd[:, 9:25] ** 2))),
        dct25_65=float(np.sqrt(np.mean(cd[:, 25:65] ** 2))),
    )


def _seam_flux_p95(wav: np.ndarray, mask: np.ndarray) -> float:
    jump, rms = flux_features(wav)
    # Map 5-ms frame mask to 2.5-ms event steps
    step_mask = np.repeat(mask, 2)
    mlen = min(len(step_mask), len(jump))
    active = step_mask[:mlen] & (rms[:mlen] > 10 ** (-36.0 / 20.0))
    if not active.any():
        return 0.0
    return float(np.quantile(jump[:mlen][active], 0.95))


def evaluate_sentence(
    studio,
    banks,
    calibration,
    row,
    takes,
    centers,
    variants_fn,
    *,
    save_dir: Path | None = None,
    save_modes: tuple[str, ...] = (),
):
    sid = row["sentence"]
    perf, opts, clip, spans, controls = setup_fast(studio, banks, calibration, row)
    plan_phones = _span_meta(row["text"], spans)
    natural = {
        sp: prior._rms_norm(prior.data.active_region(takes[sp, sid]), target_dbfs=-20)
        for sp in prior.READERS
    }
    measured, common, _ = aligned_carriers(clip, perf, natural)
    phones = np.zeros(len(perf.voiced), dtype=bool)
    for s in spans:
        phones[s.start : s.end] = True
    voiced = phones & perf.voiced
    mask = voiced & common

    # Build controls for all variants before audio synthesis
    ctrl_variants = {}
    masks = {}
    for sp in prior.READERS:
        ctrl = controls[sp]
        vmap = variants_fn(ctrl, spans, plan_phones, sp)
        vmap["oracle"] = measured_region(ctrl, measured[sp], mask)
        ctrl_variants[sp] = vmap
        masks[sp] = voiced

    # Render oracle first (needed for ax_tot / ax_dyn)
    sounds = {
        sp: {k: prior.synthesize_larynx_v2(c, **opts) for k, c in ctrl_variants[sp].items()}
        for sp in prior.READERS
    }
    gold_mel = {sp: prior.mel_frames(natural[sp], SR) for sp in prior.READERS}

    report = {}
    for sp in prior.READERS:
        ctrl = controls[sp]
        shapes = {k: mel_contour(w, ctrl, mask) for k, w in sounds[sp].items()}
        cells = {}
        for k, wav in sounds[sp].items():
            extracted = coeff(prior.output_shape(wav, len(perf.voiced)))
            spec = _spectral_metrics(wav, sounds["bdl"]["oracle"], sounds["rms"]["oracle"], sp)
            cells[k] = dict(
                to_oracle=prior.paired_rms(shapes[k], shapes["oracle"]),
                take_mel=prior.score(gold_mel[sp], prior._rms_norm(prior.data.active_region(wav), target_dbfs=-20)),
                gallery=prior.paired_rms(prior.descriptor(wav).ravel(), centers[sp]),
                seam_flux_p95=_seam_flux_p95(wav, masks[sp]),
                **spec,
                vowels={p: v.tolist() for p, v in vowel_vectors(spans, voiced, extracted).items()},
            )
        report[sp] = dict(all_voiced=int(voiced.sum()), eligible=int(mask.sum()), cells=cells)
        if save_dir is not None and save_modes:
            to_save = {k: sounds[sp][k] for k in save_modes if k in sounds[sp]}
            prior.write_listening_wavs(save_dir, f"{sid}_{sp}", to_save)
    return dict(sentence=sid, text=row["text"], speakers=report)


def summarize_rows(rows, vowel_list):
    gallery = prior.load_json(prior.SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")["gallery"]
    modes = list(rows[0]["speakers"]["bdl"]["cells"].keys())
    scalar_keys = (
        "to_oracle",
        "take_mel",
        "gallery",
        "ax_tot",
        "ax_mn",
        "ax_dyn",
        "dyn_std",
        "std38_6k",
        "dct9_25",
        "dct25_65",
        "seam_flux_p95",
    )
    summary = {}
    for i, sp in enumerate(prior.READERS):
        other_i = 1 - i
        ratings = [r["speakers"][sp] for r in rows]
        sp_sum = {}
        for m in modes:
            cell = {
                k: float(np.mean([x["cells"][m][k] for x in ratings]))
                for k in scalar_keys
            }
            # Swap-speaker win counts if other_* exists
            if m.startswith("other_"):
                own_m = m[len("other_") :]
                if own_m in modes:
                    for metric in ("to_oracle", "take_mel", "ax_tot", "ax_dyn"):
                        own_arr = np.array([x["cells"][own_m][metric] for x in ratings])
                        oth_arr = np.array([x["cells"][m][metric] for x in ratings])
                        cell[f"own_better_than_{m}_{metric}"] = int((own_arr < oth_arr).sum())
            # Vowel spread & energy distance to own vs other gallery
            spreads, e_own, e_other = [], [], []
            for p in vowel_list:
                pts = [x["cells"][m]["vowels"][p] for x in ratings if p in x["cells"][m]["vowels"]]
                if p not in gallery or len(pts) < 4:
                    continue
                gt_all = np.array(list(gallery[p].values()))
                own_gt = gt_all[:, i]
                oth_gt = gt_all[:, other_i]
                if len(own_gt) < 4:
                    continue
                denom = pdist(own_gt).mean()
                sp_d = pdist(pts).mean()
                spreads.append(sp_d / denom)
                e_own.append((2 * cdist(pts, own_gt).mean() - sp_d - denom) / denom)
                oth_d = pdist(oth_gt).mean()
                e_other.append((2 * cdist(pts, oth_gt).mean() - sp_d - oth_d) / denom)
            cell["vowel_spread_mean"] = float(np.mean(spreads)) if spreads else 0.0
            cell["vowel_energy_own"] = float(np.mean(e_own)) if e_own else 0.0
            cell["vowel_energy_other"] = float(np.mean(e_other)) if e_other else 0.0
            sp_sum[m] = cell
        summary[sp] = sp_sum
    return summary


def print_summary_table(title: str, summary: dict, modes: list[str]):
    print(f"\n=== {title} ===")
    hdr = (
        f"  {'mode':18s} | {'to_ora':6s} {'tk_mel':6s} | {'ax_tot':6s} {'ax_mn':6s} {'ax_dyn':6s} | "
        f"{'dyn_s':5s} {'s38_6':5s} {'d9_25':5s} {'d25_65':6s} | {'v_spr':5s} {'v_own':5s} {'flux95':6s}"
    )
    for sp in prior.READERS:
        print(f"[{sp.upper()}]")
        print(hdr)
        for m in modes:
            c = summary[sp][m]
            print(
                f"  {m:18s} | {c['to_oracle']:6.3f} {c['take_mel']:6.3f} | "
                f"{c['ax_tot']:+6.3f} {c['ax_mn']:+6.3f} {c['ax_dyn']:+6.3f} | "
                f"{c['dyn_std']:5.2f} {c['std38_6k']:5.2f} {c['dct9_25']:5.2f} {c['dct25_65']:6.2f} | "
                f"{c['vowel_spread_mean']:5.3f} {c['vowel_energy_own']:5.3f} {c['seam_flux_p95']:6.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--ridge", type=float, default=2.0)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    studio = prior.PhoneCapture()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    calibration = load_or_build_calibration(studio, banks)
    enroll_utts = load_or_build_enroll_cache(studio, banks, calibration)
    if args.cache_only:
        return

    # Splits: 20 dev texts (disjoint from enroll_199 and b0303)
    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    _, first, _ = prior.splits()
    anchor = next(r for r in first if r["sentence"] == "b0303")
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    enroll_ids = {u["sid"] for u in enroll_utts}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(enroll_ids) == 199 and len(dev_ids) == 20
    assert not (enroll_ids & dev_ids) and not (enroll_ids & unseen_ids) and not (dev_ids & unseen_ids)
    assert "b0303" not in (enroll_ids | dev_ids | unseen_ids)

    centers, _, _ = prior.real_centers()
    vowel_list = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["vowel_list"]
    label_banks = {s: LabeledBank.load(BANK_PATH / f"test_{s}_bank.npz") for s in prior.READERS}
    state48_npz = prior.SAMPLES / "voicecue_unseen/voiced_48_models.npz"

    # Train 199-utterance models + OOF gv_sharp stats
    print("Training context199 and 5-fold OOF gv_sharp...", flush=True)
    models199 = fit_context199(enroll_utts, ridge_alpha=args.ridge)
    gv_stats = fit_gv_sharp(enroll_utts, ridge_alpha=args.ridge)
    for sp in prior.READERS:
        st = gv_stats[sp]
        print(
            f"  {sp} OOF ratios: r_sharp_global[8:24] mean={st['r_sharp_global'][8:24].mean():.3f}, "
            f"[24:64] mean={st['r_sharp_global'][24:64].mean():.3f}, r_gv_global[:24] mean={st['r_gv_global'][:24].mean():.3f}",
            flush=True,
        )

    # Sanity check: state48 matches archived b0303_bdl_state.wav
    takes_all = prior.recordings([anchor, *dev_rows])
    perf, opts, _, spans, controls = setup_fast(studio, banks, calibration, anchor)
    st48_ctrl, _ = predict_state48(controls["bdl"], spans, "bdl", state48_npz)
    st48_wav = prior.synthesize_larynx_v2(st48_ctrl, **opts)
    archived = prior.data.read_wav_24k(prior.SAMPLES / "voicecue_voiced_prediction/b0303_bdl_state.wav")
    gain = float((st48_wav @ archived) / (st48_wav @ st48_wav))
    diff_rms = float(np.sqrt(np.mean((st48_wav * gain - archived) ** 2)))
    assert diff_rms < 1e-4, f"state48 mismatch vs archived: {diff_rms}"
    print(f"Sanity check passed: b0303 state48 RMS residual vs archived = {diff_rms:.2e}", flush=True)

    # Define candidate variants on dev
    gv_grid = ((0.5, 0.5), (0.75, 0.75), (1.0, 0.75))
    ex_alphas = (0.5, 0.75, 1.0)

    def make_variants(ctrl, sp_spans, plan_phones, sp):
        other_sp = "rms" if sp == "bdl" else "bdl"
        voiced, rel_lf0, rel_lv, base_cep, span_records = _extract_utt_features_from_ctrl(ctrl, sp_spans, plan_phones)
        d_ctx, m_ctx = _predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, span_records, sp, models199)
        d_oth_ctx, m_oth_ctx = _predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, span_records, other_sp, models199)

        out = {
            "base": ctrl,
            "state48": predict_state48(ctrl, sp_spans, sp, state48_npz)[0],
            "context199": apply_cep_delta(ctrl, d_ctx, m_ctx),
            "other_context199": apply_cep_delta(ctrl, d_oth_ctx, m_oth_ctx),
        }
        for bs, bg in gv_grid:
            tag = f"gv_{int(round(bs * 100))}_{int(round(bg * 100))}"
            out[tag] = predict_gv_sharp(ctrl, sp_spans, plan_phones, sp, models199, gv_stats, bs, bg)[0]
        # Swap control for primary gv_sharp candidate (0.75, 0.75) and (1.0, 0.75)
        out["other_gv_75_75"] = predict_gv_sharp(
            ctrl, sp_spans, plan_phones, other_sp, models199, gv_stats, 0.75, 0.75
        )[0]
        out["other_gv_100_75"] = predict_gv_sharp(
            ctrl, sp_spans, plan_phones, other_sp, models199, gv_stats, 1.0, 0.75
        )[0]
        for a in ex_alphas:
            tag = f"ex_{int(round(a * 100))}"
            out[tag] = predict_exemplar_voiced(ctrl, sp_spans, plan_phones, sp, models199, label_banks[sp], alpha=a)[0]
        out["other_ex_75"] = predict_exemplar_voiced(
            ctrl, sp_spans, plan_phones, other_sp, models199, label_banks[other_sp], alpha=0.75
        )[0]
        out["combo_50_50"] = predict_exemplar_voiced(
            ctrl, sp_spans, plan_phones, sp, models199, label_banks[sp], alpha=0.50,
            gv_stats=gv_stats, beta_sharp=0.50, beta_gv=0.50,
        )[0]
        out["other_combo_50_50"] = predict_exemplar_voiced(
            ctrl, sp_spans, plan_phones, other_sp, models199, label_banks[other_sp], alpha=0.50,
            gv_stats=gv_stats, beta_sharp=0.50, beta_gv=0.50,
        )[0]
        return out

    anchor_res = evaluate_sentence(studio, banks, calibration, anchor, takes_all, centers, make_variants)
    dev_res = []
    for i, r in enumerate(dev_rows):
        res = evaluate_sentence(studio, banks, calibration, r, takes_all, centers, make_variants)
        dev_res.append(res)
        print(f"dev {i + 1}/20 ({r['sentence']}) done", flush=True)

    modes_order = list(dev_res[0]["speakers"]["bdl"]["cells"].keys())
    dev_summary = summarize_rows(dev_res, vowel_list)
    anchor_summary = summarize_rows([anchor_res], vowel_list)

    print_summary_table("DEV 20 SENTENCES", dev_summary, modes_order)
    print_summary_table("ANCHOR b0303", anchor_summary, modes_order)

    # Save trained 199-utt artifacts for unseen confirmation
    model_bundle = dict(
        ridge_alpha=args.ridge,
        models199=models199,
        gv_stats=gv_stats,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "sharp_models_199.pkl").write_bytes(pickle.dumps(model_bundle, protocol=4))
    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=dev_res))
    prior.write_json(OUT / "summary.json", dict(dev=dev_summary, anchor=anchor_summary))


if __name__ == "__main__":
    main()
