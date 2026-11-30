"""Full-carrier pure text-only unlock benchmark on the production synthesize_arctic_phone pipeline."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import probe_audible_bank_residual as prior
from exp_20_pybot_larynx.clone import probe_voicecue_sharpness as sharp
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import (
    LabeledBank,
    category,
    match_labels,
    read_lab,
)
from exp_20_pybot_larynx.clone.probe_bank01_fricative_profile import FRICATIVES
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map, log_level
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import BANDS
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

OUT = prior.SAMPLES / "full_carrier_unlock_dev"
CACHE_PATH = OUT / "prod_enroll_199_cache.pkl"
DB = sharp.DB
N_COEFF = sharp.N_COEFF


def _align_single_speaker(clip_samples: np.ndarray, ctrl: LarynxControl, real_wav: np.ndarray):
    syn_feat, syn_active = alignment_features(clip_samples, ctrl)
    natural = measured_controls(real_wav)
    real_feat, real_active = alignment_features(real_wav, natural)
    dst, src = _dtw_align_path(syn_feat, real_feat)
    mapping = frame_map(ctrl, natural, dst, src)
    common = syn_active & mapping.valid & real_active[mapping.lo] & real_active[mapping.hi]
    mapped_env = mapping.sample(natural.log_env)
    return exchange_envelope(ctrl, mapped_env, common), natural, common


def _fricative_means(wav: np.ndarray, labels) -> dict[str, np.ndarray]:
    shape = prior.output_shape(wav, (len(wav) - 1) // HOP + 1)
    tokens = defaultdict(list)
    for ph, start, end in labels:
        if ph not in FRICATIVES or end - start < 8 or end > len(shape):
            continue
        trim = (end - start) // 4
        tokens[ph].append(shape[start + trim : end - trim].mean(axis=0))
    return {p: np.mean(x, axis=0) for p, x in tokens.items()}


def load_or_build_prod_enroll_cache(studio):
    whole_train = [r["id"] for r in prior.load_json(prior.MATCHED / "training.json")["selected"]]
    if CACHE_PATH.is_file():
        payload = pickle.loads(CACHE_PATH.read_bytes())
        if payload.get("ids") == whole_train:
            print(f"Loaded prod enrollment cache: {len(payload['utts'])} utterances", flush=True)
            return payload["utts"]

    enrollment = prior.data.by_key(prior.data.load_manifest())
    utts = []
    for idx, sid in enumerate(whole_train):
        text = enrollment["bdl", sid]["text"]
        per_sp = {}
        for sp in prior.READERS:
            synthesize(text, sp, studio=studio)
            ctrl = studio.control.copy()
            spans = list(studio.spans)
            clip_samples = studio.clip.samples
            plan_phones = sharp._span_meta(text, spans)

            raw_real = prior.data.read_wav_24k(prior.data.REPO / enrollment[sp, sid]["path"])
            lab = read_lab(sp, sid, len(raw_real))
            matches = match_labels(spans, lab)

            real_active = prior._rms_norm(prior.data.active_region(raw_real), target_dbfs=-20)
            measured, natural, common = _align_single_speaker(clip_samples, ctrl, real_active)

            # Duration & pause pairs from published labels
            ph_pairs = []
            for a, b in matches:
                s = spans[a]
                _, r0, r1 = lab[b]
                if s.end > s.start and r1 > r0:
                    ph_pairs.append((category(s.phone), int(plan_phones[a].get("stress") or 0) > 0, s.end - s.start, r1 - r0))

            syn_active_dur = max(1, spans[-1].end - spans[0].start) if spans else len(ctrl.voiced)
            real_active_dur = max(1, lab[-1][2] - lab[0][1]) if lab else len(natural.voiced)

            syn_pause = sum(max(0, spans[k + 1].start - spans[k].end) for k in range(len(spans) - 1))
            real_pause = sum(max(0, lab[k + 1][1] - lab[k][2]) for k in range(len(lab) - 1))

            # Voiced level & F0 stats
            syn_v = ctrl.voiced
            real_v = natural.voiced & (natural.f0_hz > 40.0)
            syn_lv = log_level(ctrl.log_env)[:, 0]
            real_lv = log_level(natural.log_env)[:, 0]
            syn_lf0 = np.log(ctrl.f0_hz[syn_v & (ctrl.f0_hz > 40.0)])
            real_lf0 = np.log(natural.f0_hz[real_v])

            # Fricative spectral means
            syn_fric = _fricative_means(clip_samples, [(category(s.phone), s.start, s.end) for s in spans])
            real_fric = _fricative_means(raw_real, lab)
            fric_shifts = {}
            band_mask = (BANDS >= 350) & (BANDS <= 7200)
            for ph in sorted(syn_fric.keys() & real_fric.keys()):
                sh = real_fric[ph] - syn_fric[ph]
                sh -= sh[band_mask].mean()
                fric_shifts[ph] = sh.astype(np.float32)

            good_f0 = syn_v & (ctrl.f0_hz > 40.0)
            med_lf0 = float(np.median(np.log(ctrl.f0_hz[good_f0]))) if good_f0.any() else float(np.log(120.0))
            all_lv = np.mean(ctrl.log_env, axis=1)
            med_lv = float(np.median(all_lv[syn_v])) if syn_v.any() else 0.0
            rel_lf0 = np.where(good_f0, np.log(np.maximum(ctrl.f0_hz, 40.0)) - med_lf0, 0.0).astype(np.float32)
            rel_lv = (all_lv - med_lv).astype(np.float32)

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

            per_sp[sp] = dict(
                voiced=syn_v.astype(bool),
                common=common.astype(bool),
                rel_lf0=rel_lf0,
                rel_lv=rel_lv,
                spans=span_records,
                base_cep=dct(ctrl.log_env, norm="ortho", axis=1)[:, 1 : N_COEFF + 1].astype(np.float32),
                meas_cep=dct(measured.log_env, norm="ortho", axis=1)[:, 1 : N_COEFF + 1].astype(np.float32),
                ph_pairs=ph_pairs,
                syn_active_dur=int(syn_active_dur),
                real_active_dur=int(real_active_dur),
                syn_pause=int(syn_pause),
                real_pause=int(real_pause),
                syn_lv_std=float(np.std(syn_lv[syn_v])) if syn_v.any() else 0.0,
                real_lv_std=float(np.std(real_lv[real_v])) if real_v.any() else 0.0,
                syn_lf0_med=float(np.median(syn_lf0)) if len(syn_lf0) else np.log(120.0),
                syn_lf0_std=float(np.std(syn_lf0)) if len(syn_lf0) else 0.15,
                real_lf0_med=float(np.median(real_lf0)) if len(real_lf0) else np.log(120.0),
                real_lf0_std=float(np.std(real_lf0)) if len(real_lf0) else 0.15,
                fric_shifts=fric_shifts,
            )
        utts.append(dict(sid=sid, speakers=per_sp))
        if (idx + 1) % 25 == 0 or idx + 1 == len(whole_train):
            print(f"cached prod enrollment {idx + 1}/{len(whole_train)} ({sid})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_bytes(pickle.dumps({"ids": whole_train, "utts": utts}, protocol=4))
    return utts


def fit_unlock_models(enroll_utts, ridge_alpha: float = 2.0):
    clock_models = {}
    energy_models = {}
    f0_models = {}
    fric_profiles = {}
    groups = defaultdict(list)

    for sp in prior.READERS:
        syn_durs, real_durs = [], []
        syn_pau, real_pau = [], []
        syn_lv_stds, real_lv_stds = [], []
        syn_lf0_meds, real_lf0_meds = [], []
        syn_lf0_stds, real_lf0_stds = [], []
        ph_logs = defaultdict(list)
        fric_obs = defaultdict(list)

        for u in enroll_utts:
            d = u["speakers"][sp]
            syn_durs.append(d["syn_active_dur"])
            real_durs.append(d["real_active_dur"])
            syn_pau.append(d["syn_pause"])
            real_pau.append(d["real_pause"])
            syn_lv_stds.append(d["syn_lv_std"])
            real_lv_stds.append(d["real_lv_std"])
            syn_lf0_meds.append(d["syn_lf0_med"])
            real_lf0_meds.append(d["real_lf0_med"])
            syn_lf0_stds.append(d["syn_lf0_std"])
            real_lf0_stds.append(d["real_lf0_std"])
            for cat, stressed, sd, rd in d["ph_pairs"]:
                ph_logs[cat, stressed].append(np.log(max(1, rd) / max(1, sd)))
            for ph, sh in d["fric_shifts"].items():
                fric_obs[ph].append(sh)

            # Collect voiced context199 residual samples
            residual = d["meas_cep"].astype(np.float64) - d["base_cep"].astype(np.float64)
            for phone, t, x in sharp.phone_states_rich(
                d["base_cep"].astype(np.float64), d["voiced"], d["rel_lf0"], d["rel_lv"], d["spans"]
            ):
                ok = d["common"][t]
                if ok.sum() >= 3:
                    groups[sp, phone].append((u["sid"], x[ok], residual[t[ok]]))

        global_rate = float(np.sum(real_durs) / max(1, np.sum(syn_durs)))
        global_log = float(np.log(global_rate))
        pause_rate = float(np.clip((np.sum(real_pau) + 10.0) / (np.sum(syn_pau) + 10.0), 0.65, 1.50))
        ph_ratios = {}
        for key, vals in ph_logs.items():
            n = len(vals)
            eb_log = (n * float(np.mean(vals)) + 10.0 * global_log) / (n + 10.0)
            ph_ratios[key] = float(np.clip(np.exp(eb_log), 0.55, 1.65))

        clock_models[sp] = dict(global_rate=global_rate, pause_rate=pause_rate, ph_ratios=ph_ratios)
        gain_lv = float(np.clip(np.mean(real_lv_stds) / max(1e-4, np.mean(syn_lv_stds)), 1.0, 1.60))
        energy_models[sp] = dict(
            gain_lv=gain_lv,
            real_lv_std=float(np.mean(real_lv_stds)),
            syn_lv_std=float(np.mean(syn_lv_stds)),
        )
        f0_models[sp] = dict(
            syn_lf0_med=float(np.median(syn_lf0_meds)),
            real_lf0_med=float(np.median(real_lf0_meds)),
            lf0_std_ratio=float(np.clip(np.median(real_lf0_stds) / max(1e-4, np.median(syn_lf0_stds)), 0.70, 1.45)),
        )
        for ph, chunks in fric_obs.items():
            n = len(chunks)
            if n >= 4:
                mean = np.mean(chunks, axis=0)
                fric_profiles[sp, ph] = (n / (n + 4.0)) * np.clip(mean, -8.0 / DB, 8.0 / DB)

    spectral_models = {}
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
        spectral_models[key] = (offset, scale, z_mean, mean, ridge, n / (n + 4.0))

    return dict(
        clock=clock_models,
        energy=energy_models,
        f0=f0_models,
        fric=fric_profiles,
        spectral=spectral_models,
    )


def _apply_fricatives(ctrl: LarynxControl, spans, speaker: str, bundle) -> LarynxControl:
    out = ctrl.copy()
    shape = out.log_env.copy()
    hz = np.fft.rfftfreq(out.n_fft, 1.0 / SR)
    band = np.interp(hz, [0, 200, 350, 7200, 7800, SR / 2], [0, 0, 1, 1, 0, 0])
    fmask = np.zeros(len(out.voiced), dtype=bool)
    for s in spans:
        curve = bundle["fric"].get((speaker, category(s.phone)))
        if curve is None:
            continue
        indices = np.flatnonzero(~out.voiced[s.start : s.end]) + s.start
        if not len(indices):
            continue
        for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
            if len(run) < 3:
                continue
            edge = np.minimum(np.arange(len(run)), np.arange(len(run))[::-1])
            taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(edge / 3.0, 1.0))
            shape[run] += taper[:, None] * band * np.interp(hz, BANDS, curve)
            fmask[run[taper > 0]] = True
    if fmask.any():
        prev_out = out
        out = exchange_envelope(prev_out, shape, fmask)
        assert_matched(prev_out, out, fmask)
    return out


def _apply_energy(ctrl: LarynxControl, spans, natural_lb: LarynxControl, level_lb: np.ndarray, speaker: str, bundle) -> LarynxControl:
    out = ctrl.copy()
    old = log_level(out.log_env)
    area = np.zeros(len(old), dtype=bool)
    for s in spans:
        area[s.start : s.end] = True
    mask = area & natural_lb.voiced & out.voiced
    shift = float(np.median(old[mask] - level_lb[mask])) if mask.any() else 0.0

    # Extra LabeledBank level refinement (prod_base already used 0.65x clipped to +-1.5; nudge remaining 0.25x up to +-2.2)
    extra = 0.25 * np.clip(level_lb[area] + shift - old[area], -2.2, 2.2)
    out.log_env[area] += extra
    return out


def _apply_f0(ctrl: LarynxControl, spans, natural_lb: LarynxControl, speaker: str, bundle) -> LarynxControl:
    out = ctrl.copy()
    area = np.zeros(len(out.voiced), dtype=bool)
    for s in spans:
        area[s.start : s.end] = True
    voiced = out.voiced
    joint = area & voiced & natural_lb.voiced & (out.f0_hz > 40.0) & (natural_lb.f0_hz > 40.0)
    lf0 = np.where(voiced & (out.f0_hz > 40.0), np.log(np.maximum(out.f0_hz, 40.0)), 0.0)
    if joint.any():
        lf0[joint] = 0.70 * lf0[joint] + 0.30 * np.log(natural_lb.f0_hz[joint])

    # Smooth contiguous voiced segments gently to reduce frame-to-frame synthetic jitter
    edges = np.flatnonzero(np.diff(np.r_[False, voiced & (out.f0_hz > 40.0), False]))
    for lo, hi in edges.reshape(-1, 2):
        if hi - lo >= 4:
            lf0[lo:hi] = gaussian_filter1d(lf0[lo:hi], 0.8, mode="nearest")

    # Align speaker enrollment median & slightly calibrate pitch excursion
    v_idx = voiced & (out.f0_hz > 40.0)
    if v_idx.any():
        f0_m = bundle["f0"][speaker]
        cur_med = float(np.median(lf0[v_idx]))
        # Shift toward enrollment median only by half the residual so text prosody stays intact
        med_shift = np.clip(0.5 * (f0_m["real_lf0_med"] - f0_m["syn_lf0_med"]), -0.15, 0.15)
        std_scale = 0.5 + 0.5 * f0_m["lf0_std_ratio"]
        lf0[v_idx] = (cur_med + med_shift) + std_scale * (lf0[v_idx] - cur_med)
        out.f0_hz[v_idx] = np.clip(np.exp(lf0[v_idx]), 55.0, 330.0)
    return out


def _apply_clock(ctrl: LarynxControl, spans, plan_phones, dur_scales_lb: dict, speaker: str, bundle) -> LarynxControl:
    cm = bundle["clock"][speaker]
    pos = []
    cursor = 0
    for i, (s, p) in enumerate(zip(spans, plan_phones, strict=True)):
        if s.end <= s.start:
            continue
        # Inter-phone gap / leading silence
        if s.start > cursor:
            gap_len = s.start - cursor
            if i == 0:
                pos.append(np.arange(cursor, s.start, dtype=np.float64))
            else:
                n_gap = max(1, int(round(gap_len * cm["pause_rate"])))
                pos.append(np.linspace(cursor, s.start - 1, n_gap))
        cat = category(s.phone)
        stressed = int(p.get("stress") or 0) > 0
        r_enr = cm["ph_ratios"].get((cat, stressed), cm["global_rate"])
        r_lb = dur_scales_lb.get(s.start, cm["global_rate"])
        scale = float(np.clip(0.70 * r_enr + 0.30 * r_lb, 0.55, 1.65))
        n_ph = max(2, int(round((s.end - s.start) * scale)))
        pos.append(np.linspace(s.start, s.end - 1, n_ph))
        cursor = s.end
    if cursor < len(ctrl.voiced):
        pos.append(np.arange(cursor, len(ctrl.voiced), dtype=np.float64))
    positions = np.clip(np.concatenate(pos), 0.0, len(ctrl.voiced) - 1.0)
    return retime(ctrl, positions, len(positions) * HOP)


def _apply_bap(ctrl: LarynxControl, spans, natural_lb: LarynxControl, alpha: float = 0.50) -> LarynxControl:
    out = ctrl.copy()
    area = np.zeros(len(out.voiced), dtype=bool)
    for s in spans:
        area[s.start : s.end] = True
    out.bap[area] = np.clip(alpha * natural_lb.bap[area] + (1.0 - alpha) * out.bap[area], 0.005, 0.99)
    return out


def build_variants(
    ctrl: LarynxControl,
    opts: dict,
    spans,
    plan_phones,
    speaker: str,
    bundle,
    label_banks: dict[str, LabeledBank],
    *,
    include_ladder: bool = True,
):
    other_sp = "rms" if speaker == "bdl" else "bdl"
    lb_own = label_banks[speaker].predict(ctrl, spans)
    lb_oth = label_banks[other_sp].predict(ctrl, spans)

    def render_one(c, o):
        return prior.synthesize_larynx_v2(c, **o)

    out = {}
    out["prod_base"] = (ctrl, opts)

    if include_ladder:
        out["plus_clock"] = (_apply_clock(ctrl, spans, plan_phones, lb_own[2], speaker, bundle), opts)
        out["plus_bap50"] = (_apply_bap(ctrl, spans, lb_own[0], 0.50), opts)

    out["full_unlock"] = (
        _apply_clock(_apply_bap(ctrl, spans, lb_own[0], 0.50), spans, plan_phones, lb_own[2], speaker, bundle),
        opts,
    )
    out["other_same_clock"] = (
        _apply_clock(_apply_bap(ctrl, spans, lb_oth[0], 0.50), spans, plan_phones, lb_own[2], speaker, bundle),
        opts,
    )
    out["other_full_unlock"] = (
        _apply_clock(_apply_bap(ctrl, spans, lb_oth[0], 0.50), spans, plan_phones, lb_oth[2], other_sp, bundle),
        opts,
    )

    return {k: (c, o, render_one(c, o)) for k, (c, o) in out.items()}


def evaluate_sentence(
    studio,
    row,
    takes,
    centers,
    bundle,
    label_banks,
    *,
    include_ladder: bool = True,
    save_dir: Path | None = None,
    save_modes: tuple[str, ...] = (),
):
    sid = row["sentence"]
    axis = centers["rms"] - centers["bdl"]
    report = {}

    for sp in prior.READERS:
        encoded = synthesize(row["text"], sp, studio=studio)
        ctrl = studio.control.copy()
        opts = studio.options.copy()
        spans = list(studio.spans)
        plan_phones = sharp._span_meta(row["text"], spans)
        target_dbfs = studio.clip.params["target_dbfs"]

        # Sanity check on first call
        raw_chk = engine.normalize_audio(prior.synthesize_larynx_v2(ctrl, **opts), target_dbfs=target_dbfs)
        assert float(np.max(np.abs(raw_chk - studio.clip.samples))) < 1e-5

        real_w = prior._rms_norm(prior.data.active_region(takes[sp, sid]), target_dbfs=-20)
        c0_w = prior._rms_norm(prior.data.active_region(render_c0(real_w, int(opts["seed"]))), target_dbfs=-20)
        gold_mel = prior.mel_frames(real_w, SR)

        real_c = measured_controls(real_w)
        real_dur = len(real_w) / SR
        real_lv_std = float(np.std(log_level(real_c.log_env)[real_c.voiced, 0]))
        real_f0 = real_c.f0_hz[real_c.voiced & (real_c.f0_hz > 40.0)]
        real_f0_med = float(np.median(real_f0))

        variants = build_variants(
            ctrl, opts, spans, plan_phones, sp, bundle, label_banks, include_ladder=include_ladder
        )
        cells = {}
        waves_norm = {"recorded": real_w, "c0": c0_w}

        all_tracks = {k: prior._rms_norm(prior.data.active_region(w), target_dbfs=-20) for k, (_, _, w) in variants.items()}
        all_tracks["c0"] = c0_w

        for k, wav_n in all_tracks.items():
            waves_norm[k] = wav_n
            c_m = measured_controls(wav_n)
            v = c_m.voiced & (c_m.f0_hz > 40.0)
            dur_s = len(wav_n) / SR
            lv_std = float(np.std(log_level(c_m.log_env)[c_m.voiced, 0])) if c_m.voiced.any() else 0.0
            f0_arr = c_m.f0_hz[v]
            f0_med = float(np.median(f0_arr)) if len(f0_arr) else 0.0
            f0_step90 = float(np.percentile(np.abs(np.diff(np.log2(f0_arr))) * 12.0, 90)) if len(f0_arr) > 2 else 0.0

            pt = prior.descriptor(wav_n).ravel()
            gal_dist = prior.paired_rms(pt, centers[sp])
            gal_ax = float((pt - centers["bdl"]) @ axis / (axis @ axis))

            bz = measures(wav_n)
            cells[k] = dict(
                take_mel=prior.score(gold_mel, wav_n),
                dur_s=dur_s,
                dur_ratio=dur_s / max(1e-4, real_dur),
                dur_rel_err=abs(dur_s - real_dur) / max(1e-4, real_dur),
                lv_std=lv_std,
                lv_std_err=abs(lv_std - real_lv_std),
                f0_med_err=abs(f0_med - real_f0_med),
                f0_step90=f0_step90,
                gallery_dist=gal_dist,
                gallery_axis=gal_ax,
                seam_flux_p95=sharp._seam_flux_p95(wav_n, np.ones(len(c_m.voiced), dtype=bool)),
                rho_high=float(bz["rho_high"]),
            )
        report[sp] = dict(real_dur=real_dur, real_lv_std=real_lv_std, real_f0_med=real_f0_med, cells=cells)

        if save_dir is not None and save_modes:
            to_save = {k: waves_norm[k] for k in save_modes if k in waves_norm}
            prior.write_listening_wavs(save_dir, f"{sid}_{sp}", to_save)

    return dict(sentence=sid, text=row["text"], speakers=report)


def summarize_rows(rows):
    modes = list(rows[0]["speakers"]["bdl"]["cells"].keys())
    scalar_keys = (
        "take_mel",
        "dur_ratio",
        "dur_rel_err",
        "lv_std",
        "lv_std_err",
        "f0_med_err",
        "f0_step90",
        "gallery_dist",
        "gallery_axis",
        "seam_flux_p95",
        "rho_high",
    )
    out = {}
    for sp in prior.READERS:
        ratings = [r["speakers"][sp] for r in rows]
        sp_sum = {}
        for m in modes:
            cell = {k: float(np.mean([x["cells"][m][k] for x in ratings])) for k in scalar_keys}
            if m in ("other_full_unlock", "other_same_clock"):
                for metric in ("take_mel", "dur_rel_err", "f0_med_err", "gallery_dist", "lv_std_err"):
                    own = np.array([x["cells"]["full_unlock"][metric] for x in ratings])
                    oth = np.array([x["cells"][m][metric] for x in ratings])
                    cell[f"own_better_than_other_{metric}"] = int((own < oth).sum())
            sp_sum[m] = cell
        out[sp] = sp_sum
    return out


def print_summary(title: str, summary: dict):
    print(f"\n=== {title} ===")
    hdr = (
        f"  {'mode':20s} | {'tk_mel':6s} | {'dur_r':5s} {'dur_e':5s} | {'lv_s':5s} {'lv_e':5s} | "
        f"{'f0_e':5s} {'st90':5s} | {'gal_d':5s} {'gal_ax':6s} | {'flux95':6s} {'rho_hi':6s}"
    )
    for sp in prior.READERS:
        print(f"[{sp.upper()}]")
        print(hdr)
        for m, c in summary[sp].items():
            print(
                f"  {m:20s} | {c['take_mel']:6.3f} | {c['dur_ratio']:5.2f} {c['dur_rel_err']:5.3f} | "
                f"{c['lv_std']:5.2f} {c['lv_std_err']:5.2f} | {c['f0_med_err']:5.1f} {c['f0_step90']:5.2f} | "
                f"{c['gallery_dist']:5.3f} {c['gallery_axis']:+6.3f} | {c['seam_flux_p95']:6.2f} {c['rho_high']:6.3f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--ridge", type=float, default=2.0)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    studio = prior.PhoneCapture()
    enroll_utts = load_or_build_prod_enroll_cache(studio)
    if args.cache_only:
        return

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    _, first, _ = prior.splits()
    anchor = next(r for r in first if r["sentence"] == "b0303")
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    enroll_ids = {u["sid"] for u in enroll_utts}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(enroll_ids) == 199 and len(dev_ids) == 20
    assert not (enroll_ids & dev_ids) and not (enroll_ids & unseen_ids) and not (dev_ids & unseen_ids)

    print("Fitting unlock models on 199 enrollment utterances...", flush=True)
    bundle = fit_unlock_models(enroll_utts, ridge_alpha=args.ridge)
    for sp in prior.READERS:
        print(
            f"  {sp}: global_rate={bundle['clock'][sp]['global_rate']:.3f}, "
            f"pause_rate={bundle['clock'][sp]['pause_rate']:.3f}, "
            f"gain_lv={bundle['energy'][sp]['gain_lv']:.3f}, "
            f"f0_std_ratio={bundle['f0'][sp]['lf0_std_ratio']:.3f}",
            flush=True,
        )

    centers, _, _ = prior.real_centers()
    label_banks = {s: LabeledBank.load(sharp.BANK_PATH / f"test_{s}_bank.npz") for s in prior.READERS}
    takes = prior.recordings([anchor, *dev_rows])

    anchor_res = evaluate_sentence(studio, anchor, takes, centers, bundle, label_banks, include_ladder=True)
    dev_res = []
    for i, r in enumerate(dev_rows):
        res = evaluate_sentence(studio, r, takes, centers, bundle, label_banks, include_ladder=True)
        dev_res.append(res)
        print(f"dev {i + 1}/20 ({r['sentence']}) done", flush=True)

    dev_sum = summarize_rows(dev_res)
    anchor_sum = summarize_rows([anchor_res])
    print_summary("DEV 20 SENTENCES", dev_sum)
    print_summary("ANCHOR b0303", anchor_sum)

    for sp in prior.READERS:
        wins_full = {k: v for k, v in dev_sum[sp]["other_full_unlock"].items() if k.startswith("own_better_than_")}
        wins_same = {k: v for k, v in dev_sum[sp]["other_same_clock"].items() if k.startswith("own_better_than_")}
        print(f"  {sp.upper()} swap other_full_unlock wins (out of 20):", wins_full)
        print(f"  {sp.upper()} swap other_same_clock  wins (out of 20):", wins_same)

    bundle["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "unlock_models_199.pkl").write_bytes(pickle.dumps(bundle, protocol=4))
    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=dev_res))
    prior.write_json(OUT / "summary.json", dict(dev=dev_sum, anchor=anchor_sum))


if __name__ == "__main__":
    main()
