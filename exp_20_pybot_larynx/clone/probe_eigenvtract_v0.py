"""EigenTract v0: single-anchor donor + strictly monotone VTLN + 0-6kHz residual (3/12/199-shot, no .lab)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import math
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.fft import dct, idct
from scipy.optimize import minimize
from scipy.signal import resample_poly

from exp_20_pybot_larynx import HOP, N_FFT, SR
from exp_20_pybot_larynx.clone import probe_rms_antibuzz_dsp as ab
from exp_20_pybot_larynx.clone.lsf_ops import enforce_lsf_spacing, env_to_lpc, lpc_to_log_env, lpc_to_lsf_fast, lsf_to_lpc_batch
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_voicecue_sharpness import _seam_flux_p95
from exp_20_pybot_larynx.clone.profile import extract_clone_profile
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

prior = ab.prior
unlock = ab.unlock
OUT = prior.SAMPLES / "eigenvtract_v0_dev"
CACHE_PATH = OUT / "anchor_enroll_199_cache.pkl"
DB = 20.0 / math.log(10.0)

ANCHOR_OF = {"bdl": "rms", "rms": "bdl"}
BUDGETS = ((3, 3), (12, 3), (199, 1))
MODES = ("1_baseline_v9", "2_anchor_only", "3_anchor_vtln", "4_anchor_vtln_res", "5_full_v0", "c0")
HZ = np.fft.rfftfreq(N_FFT, 1.0 / SR)
MASK_6K = HZ <= 6000.0
MASK_FIT = (HZ >= 100.0) & (HZ <= 6000.0)
TAPER_6K = 0.5 * (1.0 + np.cos(np.pi * np.clip((HZ - 5500.0) / 1000.0, 0.0, 1.0)))
BAP_ALPHA = np.array([0.30, 0.45, 0.65, 0.85, 0.90, 0.90], dtype=np.float64)


def clean_render(ctrl: LarynxControl, seed: int = 123) -> np.ndarray:
    return ab.synthesize_larynx_v2_tapered(
        ctrl,
        glottal_mode="parametric_lf",
        pulse_edge_taper=64,
        subharm_strength=0.0,
        uv_level_boost_db=0.0,
        seed=int(seed),
    )


def synthesize_anchor_ctrl(studio, text: str, bank, seed: int = 123) -> tuple[LarynxControl, np.ndarray]:
    vp = engine.VoiceParams.from_dict({"seed": int(seed), "clone_profile_id": ""})
    active_rules = [
        studio._all_rules[name]
        for name in engine.RULE_NAMES
        if vp.rules_enabled.get(name, True) and name in studio._all_rules
    ]
    builder = english.build_en_stage10_control

    def swap(plans, pitch, voiced, knowledge, _b=bank, **kwargs):
        return builder(plans, pitch, voiced, _b, **kwargs)

    with studio._synth_lock:
        with patch.object(english, "build_en_stage10_control", swap):
            ctrl, _ = engine.build_utterance_control(
                text,
                "anc",
                studio._kb,
                studio._arbiter,
                active_rules,
                vp,
                project_pure_en_to_zh=False,
                clone_target_profile=None,
                phone_spans=[],
            )
    ctrl = ctrl.copy()
    vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
    if vm.any() and bank.speaker_f0_med_hz > 40.0:
        cur_med = float(np.median(ctrl.f0_hz[vm]))
        ctrl.f0_hz[vm] = np.clip(ctrl.f0_hz[vm] * (float(bank.speaker_f0_med_hz) / cur_med), 55.0, 350.0)
    wav = clean_render(ctrl, seed=seed)
    return ctrl, wav


def monotone_warp_lsf(lsf: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """Strictly order-preserving g'(w) > 0 frequency warp parameterized by segment slope multipliers."""
    slopes = np.clip(np.asarray(slopes, dtype=np.float64), 0.78, 1.28)
    nyq = 0.5 * SR
    if len(slopes) == 1:
        w_in = np.array([0.0, 6500.0, nyq], dtype=np.float64) * (math.pi / nyq)
        w_out = np.array([0.0, float(slopes[0]) * 6500.0, nyq], dtype=np.float64) * (math.pi / nyq)
    elif len(slopes) == 3:
        k1 = slopes[0] * 1200.0
        k2 = k1 + slopes[1] * 1600.0
        k3 = k2 + slopes[2] * 2700.0
        assert 0.0 < k1 < k2 < k3 < nyq - 200.0
        w_in = np.array([0.0, 1200.0, 2800.0, 5500.0, nyq], dtype=np.float64) * (math.pi / nyq)
        w_out = np.array([0.0, k1, k2, k3, nyq], dtype=np.float64) * (math.pi / nyq)
    else:
        raise ValueError(f"Unsupported warp slope dim {len(slopes)}")
    assert np.all(np.diff(w_out) > 0.0)
    warped = np.interp(lsf, w_in, w_out)
    warped = enforce_lsf_spacing(warped, min_sep=0.010)
    assert np.all(np.diff(warped, axis=1) > 0.0)
    return warped


def warp_lpc_log_env(e_src: np.ndarray, slopes: np.ndarray, a_src=None, g_src=None, lsf_src=None) -> tuple[np.ndarray, np.ndarray]:
    if a_src is None or g_src is None:
        a_src, g_src = env_to_lpc(e_src, order=24, n_fft=N_FFT)
    if lsf_src is None:
        lsf_src = lpc_to_lsf_fast(a_src)
    lsf_w = monotone_warp_lsf(lsf_src, slopes)
    a_w = lsf_to_lpc_batch(lsf_w)
    lp_src = lpc_to_log_env(a_src, g_src, n_fft=N_FFT)
    lp_w = lpc_to_log_env(a_w, g_src, n_fft=N_FFT)
    # Center both on 0-6 kHz speech passband so pole warp preserves energy scale cleanly
    lp_src0 = lp_src - lp_src[:, MASK_FIT].mean(axis=1, keepdims=True)
    lp_w0 = lp_w - lp_w[:, MASK_FIT].mean(axis=1, keepdims=True)
    return e_src + (lp_w0 - lp_src0) * TAPER_6K[None, :], lp_w0


def _active_duration_s(wav_24k: np.ndarray) -> float:
    return float(len(prior.data.active_region(wav_24k))) / SR


def load_or_build_anchor_enroll_cache(studio, banks) -> list[dict]:
    enroll_ids = pickle.loads((unlock.CACHE_PATH).read_bytes())["ids"]
    if CACHE_PATH.exists():
        cached = pickle.loads(CACHE_PATH.read_bytes())
        if cached.get("ids") == enroll_ids and cached.get("version") == "v0_en_clean":
            print(f"Loaded anchor enrollment cache: {len(cached['utts'])} utterances", flush=True)
            return cached["utts"]

    items = prior.data.by_key(prior.data.load_manifest())
    utts = []
    for idx, sid in enumerate(enroll_ids):
        text = items["bdl", sid]["text"]
        assert text == items["rms", sid]["text"]
        per_sp = {}
        for tgt_sp in prior.READERS:
            anc_sp = ANCHOR_OF[tgt_sp]
            anc_ctrl, anc_w = synthesize_anchor_ctrl(studio, text, banks[anc_sp], seed=123)
            raw_real = prior.data.read_wav_24k(prior.data.REPO / items[tgt_sp, sid]["path"])
            real_active = prior._rms_norm(prior.data.active_region(raw_real), target_dbfs=-20)
            tgt_c = measured_controls(real_active)
            _, f0_b1, voi_b1, bap_real = analyze_true_harmonic_env(real_active, bap_scale=1.0)

            anc_active = prior._rms_norm(prior.data.active_region(anc_w), target_dbfs=-20)
            f1, a1 = alignment_features(anc_w, anc_ctrl)
            f2, _ = alignment_features(real_active, tgt_c)
            p1, p2 = _dtw_align_path(f1, f2)
            fm = frame_map(anc_ctrl, tgt_c, p1, p2)
            vm = fm.valid & a1 & anc_ctrl.voiced & (fm.sample(tgt_c.voiced.astype(float)) > 0.5)

            ix = np.flatnonzero(vm)[::2]
            e_anc = anc_ctrl.log_env[ix]
            e_tgt = fm.sample(tgt_c.log_env)[ix]
            a_anc, _ = env_to_lpc(e_anc - e_anc.mean(1, keepdims=True), order=24, n_fft=N_FFT)
            lsf_anc = lpc_to_lsf_fast(a_anc).astype(np.float32)

            v_anc = anc_ctrl.voiced & (anc_ctrl.f0_hz > 40.0)
            v_tgt = tgt_c.voiced & (tgt_c.f0_hz > 40.0)
            v_b1 = voi_b1 & (f0_b1 > 40.0)
            per_sp[tgt_sp] = dict(
                lsf_anc=lsf_anc,
                e_anc_fit=e_anc[:, MASK_6K].astype(np.float32),
                e_tgt_fit=e_tgt[:, MASK_6K].astype(np.float32),
                anc_dur=float(len(anc_active) / SR),
                real_dur=float(len(real_active) / SR),
                anc_lf0=np.log(anc_ctrl.f0_hz[v_anc]).astype(np.float32),
                tgt_lf0=np.log(tgt_c.f0_hz[v_tgt]).astype(np.float32),
                tgt_bap_med=np.median(bap_real[v_b1], axis=0).astype(np.float32),
                real_active_wav_path=items[tgt_sp, sid]["path"],
            )
        utts.append(dict(sid=sid, text=text, targets=per_sp))
        if (idx + 1) % 25 == 0 or idx + 1 == len(enroll_ids):
            print(f"cached anchor enrollment {idx + 1}/{len(enroll_ids)} ({sid})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_bytes(pickle.dumps({"version": "v0_en_clean", "ids": enroll_ids, "utts": utts}, protocol=4))
    return utts


def build_subsets(enroll_utts) -> list[tuple[int, int, list[dict]]]:
    n_tot = len(enroll_utts)
    subsets = []
    # Distinct deterministic subsets for n=3 and n=12 + full n=199
    perm3 = np.random.default_rng(707).permutation(n_tot)
    for k in range(3):
        idx = sorted(perm3[k * 3 : (k + 1) * 3].tolist())
        subsets.append((3, k, [enroll_utts[i] for i in idx]))
    perm12 = np.random.default_rng(808).permutation(n_tot)
    for k in range(3):
        idx = sorted(perm12[k * 12 : (k + 1) * 12].tolist())
        subsets.append((12, k, [enroll_utts[i] for i in idx]))
    subsets.append((n_tot, 0, enroll_utts))
    return subsets


def fit_eigenvtract_v0(sub_utts: list[dict], target_sp: str, n_utts: int) -> dict:
    # Concatenate frames and subsample uniformly up to 480 frames for fast bounded LSF optimization
    lsf_all = np.vstack([u["targets"][target_sp]["lsf_anc"] for u in sub_utts]).astype(np.float64)
    e_tgt_all = np.vstack([u["targets"][target_sp]["e_tgt_fit"] for u in sub_utts]).astype(np.float64)
    step = max(1, len(lsf_all) // 480)
    lsf_sub = lsf_all[::step][:480]
    e_tgt_sub = e_tgt_all[::step][:480]

    # Target LPC on 0-6 kHz for matching poles
    e_tgt_full = np.zeros((len(e_tgt_sub), len(HZ)), dtype=np.float64)
    e_tgt_full[:, MASK_6K] = e_tgt_sub
    e_tgt_full[:, ~MASK_6K] = e_tgt_sub[:, -1:]
    a_t, g_t = env_to_lpc(e_tgt_full - e_tgt_full[:, MASK_FIT].mean(1, keepdims=True), order=24, n_fft=N_FFT)
    lp_tgt0 = lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    lp_tgt0 -= lp_tgt0[:, MASK_FIT].mean(axis=1, keepdims=True)
    e_tgt0 = e_tgt_sub - e_tgt_sub[:, MASK_FIT[MASK_6K]].mean(axis=1, keepdims=True)

    # Constant dummy gains so lpc_to_log_env compares pure spectral shape on 0-6 kHz
    g_ones = np.ones(len(lsf_sub), dtype=np.float64)
    init = np.array([1.0], dtype=np.float64) if n_utts <= 3 else np.array([1.0, 1.0, 1.0], dtype=np.float64)
    bounds = [(0.78, 1.28)] * len(init)

    def obj(x):
        lsf_w = monotone_warp_lsf(lsf_sub, x)
        a_w = lsf_to_lpc_batch(lsf_w)
        lp_w = lpc_to_log_env(a_w, g_ones, n_fft=N_FFT)
        lp_w0 = lp_w[:, MASK_FIT] - lp_w[:, MASK_FIT].mean(axis=1, keepdims=True)
        diff = lp_tgt0[:, MASK_FIT] - lp_w0
        reg = 0.002 * float(np.sum((x - 1.0) ** 2))
        return float(np.mean(diff * diff)) + reg

    opt = minimize(obj, init, method="Powell", bounds=bounds, options={"maxiter": 60, "ftol": 1e-4})
    slopes = np.clip(opt.x, 0.78, 1.28)

    # Fit 12-dim DCT residual + tilt inside 0-6 kHz after applying fitted monotone warp
    lsf_w = monotone_warp_lsf(lsf_sub, slopes)
    lp_w = lpc_to_log_env(lsf_to_lpc_batch(lsf_w), g_ones, n_fft=N_FFT)
    lp_w0 = lp_w[:, MASK_6K] - lp_w[:, MASK_FIT].mean(axis=1, keepdims=True)
    res_raw = np.mean(e_tgt0 - lp_w0, axis=0)
    res_cep = dct(res_raw, type=2, norm="ortho")
    res_cep[12:] = 0.0
    w_res = n_utts / (n_utts + 4.0)
    res_0_6k = np.clip(w_res * idct(res_cep, type=2, norm="ortho"), -6.0 / DB, 6.0 / DB)
    res_full = np.zeros(len(HZ), dtype=np.float64)
    res_full[MASK_6K] = res_0_6k
    res_full *= TAPER_6K

    # Scalar speaking rate & F0 statistics & 6-band BAP target
    dur_rats = [u["targets"][target_sp]["real_dur"] / max(0.1, u["targets"][target_sp]["anc_dur"]) for u in sub_utts]
    w_rate = n_utts / (n_utts + 3.0)
    dur_scale = float(np.clip(1.0 + w_rate * (float(np.median(dur_rats)) - 1.0), 0.72, 1.35))

    anc_lf0 = np.concatenate([u["targets"][target_sp]["anc_lf0"] for u in sub_utts])
    tgt_lf0 = np.concatenate([u["targets"][target_sp]["tgt_lf0"] for u in sub_utts])
    tgt_f0_med = float(np.exp(np.median(tgt_lf0)))
    std_rat = float(np.std(tgt_lf0) / max(0.02, float(np.std(anc_lf0))))
    w_f0s = n_utts / (n_utts + 4.0)
    lf0_std_scale = float(np.clip(1.0 + w_f0s * (std_rat - 1.0), 0.75, 1.35))

    tgt_bap_med = np.median(np.stack([u["targets"][target_sp]["tgt_bap_med"] for u in sub_utts]), axis=0)
    bap_w = BAP_ALPHA * (n_utts / (n_utts + 2.0))

    return dict(
        n_utts=n_utts,
        target=target_sp,
        anchor=ANCHOR_OF[target_sp],
        slopes=slopes.tolist(),
        res_full=res_full.astype(np.float64),
        dur_scale=dur_scale,
        tgt_f0_med=tgt_f0_med,
        lf0_std_scale=lf0_std_scale,
        tgt_bap_med=tgt_bap_med.astype(np.float64),
        bap_blend=bap_w.astype(np.float64),
        sids=[u["sid"] for u in sub_utts],
    )


def build_v9_profile(sub_utts: list[dict], target_sp: str, tag: str) -> VoiceCloneProfile:
    waves = []
    for u in sub_utts:
        p = prior.data.REPO / u["targets"][target_sp]["real_active_wav_path"]
        waves.append(prior.data.active_region(prior.data.read_wav_24k(p)))
    prof = extract_clone_profile(waves, name=tag, profile_id=tag)
    return replace(prof, profile_id=tag)


def apply_eigenvtract(anc_ctrl: LarynxControl, model: dict, step: int) -> LarynxControl:
    """Apply steps 2..5 incrementally: 2=anchor, 3=+vtln, 4=+residual, 5=+f0/bap/rate."""
    c = anc_ctrl.copy()
    if step == 2:
        return c

    vm = c.voiced
    if vm.any():
        e_v = c.log_env[vm]
        a_v, g_v = env_to_lpc(e_v, order=24, n_fft=N_FFT)
        lsf_v = lpc_to_lsf_fast(a_v)
        new_v, _ = warp_lpc_log_env(e_v, np.asarray(model["slopes"]), a_src=a_v, g_src=g_v, lsf_src=lsf_v)
        if step >= 4:
            new_v = new_v + model["res_full"][None, :]
        shape = c.log_env.copy()
        shape[vm] = new_v
        c = exchange_envelope(c, shape, vm)
        assert_matched(anc_ctrl, c, vm)

    if step >= 5:
        v_f0 = c.voiced & (c.f0_hz > 40.0)
        if v_f0.any():
            lf0 = np.log(c.f0_hz[v_f0])
            cur_med = float(np.median(lf0))
            tgt_med = math.log(max(55.0, model["tgt_f0_med"]))
            lf0_new = tgt_med + model["lf0_std_scale"] * (lf0 - cur_med)
            c.f0_hz[v_f0] = np.clip(np.exp(lf0_new), 55.0, 350.0)
        if c.voiced.any():
            w = model["bap_blend"][None, :]
            c.bap[c.voiced] = np.clip(w * model["tgt_bap_med"][None, :] + (1.0 - w) * c.bap[c.voiced], 0.005, 0.99)
        if abs(model["dur_scale"] - 1.0) > 1e-3:
            n_fr = len(c.voiced)
            n_out = max(4, int(round(n_fr * model["dur_scale"])))
            pos = np.linspace(0.0, n_fr - 1.0, n_out)
            c = retime(c, pos, n_out * HOP)

    return c


def score_waveform(wav_raw: np.ndarray, target_sp: str, other_sp: str, real_w: np.ndarray, gold_mel24, gold_mel12, real_bz: dict, centers, real_dur: float, real_f0_med: float) -> dict:
    axis = centers["rms"] - centers["bdl"]
    wn = prior._rms_norm(prior.data.active_region(wav_raw), target_dbfs=-20)
    wn12 = resample_poly(wn, 1, 2)
    pt = prior.descriptor(wn).ravel()
    d_tgt = prior.paired_rms(pt, centers[target_sp])
    d_oth = prior.paired_rms(pt, centers[other_sp])

    c_m = measured_controls(wn)
    v = c_m.voiced & (c_m.f0_hz > 40.0)
    f0_med = float(np.median(c_m.f0_hz[v])) if v.any() else 0.0
    bz = measures(wn)
    buzz_score = float(abs(bz["rho_mid"] - real_bz["rho_mid"]) + abs(bz["rho_high"] - real_bz["rho_high"]) + 0.02 * abs(bz["v_air"] - real_bz["v_air"]))

    return dict(
        mel_full=prior.score(gold_mel24, wn),
        mel_6k=prior.score(gold_mel12, wn12, sr=SR // 2),
        gallery_dist=d_tgt,
        gallery_axis=float((pt - centers["bdl"]) @ axis / (axis @ axis)),
        id_correct=int(d_tgt < d_oth),
        dur_rel_err=abs(len(wn) / SR - real_dur) / max(1e-4, real_dur),
        f0_med_err=abs(f0_med - real_f0_med),
        buzz_score=buzz_score,
        rho_mid=float(bz["rho_mid"]),
        rho_high=float(bz["rho_high"]),
        v_air=float(bz["v_air"]),
        seam_flux_p95=_seam_flux_p95(wn, np.ones(len(c_m.voiced), dtype=bool)),
    )


def summarize_budget(rows, key: str) -> dict:
    metrics = ("mel_full", "mel_6k", "gallery_dist", "gallery_axis", "id_correct", "dur_rel_err", "f0_med_err", "buzz_score", "seam_flux_p95")
    out = {}
    for m in MODES:
        out[m] = {k: float(np.mean([r[key][m][k] for r in rows])) for k in metrics}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    enroll_utts = load_or_build_anchor_enroll_cache(studio, banks)
    subsets = build_subsets(enroll_utts)

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    enroll_ids = {u["sid"] for u in enroll_utts}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(enroll_ids) == 199 and len(dev_ids) == 20
    assert not (enroll_ids & dev_ids) and not (enroll_ids & unseen_ids) and not (dev_ids & unseen_ids)

    models = {}
    v9_slots = {}
    for n_utts, seed_idx, sub in subsets:
        for tgt_sp in prior.READERS:
            tag = f"etv0_{tgt_sp}_n{n_utts}_s{seed_idx}"
            models[tgt_sp, n_utts, seed_idx] = fit_eigenvtract_v0(sub, tgt_sp, n_utts)
            prof = build_v9_profile(sub, tgt_sp, f"v9_{tag}")
            with studio._clone_lock:
                studio._clone_profiles[prof.profile_id] = prof
            v9_slots[tgt_sp, n_utts, seed_idx] = prof.profile_id
            m = models[tgt_sp, n_utts, seed_idx]
            print(
                f"fit {tag:18s}: slopes={np.round(m['slopes'], 3).tolist()} dur={m['dur_scale']:.3f} f0={m['tgt_f0_med']:.1f}Hz",
                flush=True,
            )

    centers, _, _ = prior.real_centers()
    takes = prior.recordings(dev_rows)

    eval_rows = []
    for i, r in enumerate(dev_rows):
        sid = r["sentence"]
        text = r["text"]
        text_seed = int(hashlib.sha256(text.encode("utf8")).hexdigest()[:6], 16)
        per_tgt = {}
        for tgt_sp in prior.READERS:
            anc_sp = ANCHOR_OF[tgt_sp]
            real_w = prior._rms_norm(prior.data.active_region(takes[tgt_sp, sid]), target_dbfs=-20)
            real_c = measured_controls(real_w)
            real_dur = len(real_w) / SR
            real_f0_med = float(np.median(real_c.f0_hz[real_c.voiced & (real_c.f0_hz > 40.0)]))
            real_bz = measures(real_w)
            gold_mel24 = prior.mel_frames(real_w, SR)
            gold_mel12 = prior.mel_frames(resample_poly(real_w, 1, 2), SR // 2)

            anc_ctrl, anc_w = synthesize_anchor_ctrl(studio, text, banks[anc_sp], seed=text_seed)
            anc_score = score_waveform(anc_w, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
            c0_w = ab.unlock.render_c0(real_w, text_seed)
            c0_score = score_waveform(c0_w, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

            by_budget = {}
            for n_utts, seed_idx, _ in subsets:
                key = f"n{n_utts}_s{seed_idx}"
                slot = v9_slots[tgt_sp, n_utts, seed_idx]
                clip_v9 = studio.synthesize_segment(text, {"seed": text_seed, "clone_profile_id": slot}, english_phone_transform=(lambda c, s: c))
                mod = models[tgt_sp, n_utts, seed_idx]
                cells = {
                    "1_baseline_v9": score_waveform(clip_v9.samples, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "2_anchor_only": anc_score,
                    "c0": c0_score,
                }
                for step, mname in ((3, "3_anchor_vtln"), (4, "4_anchor_vtln_res"), (5, "5_full_v0")):
                    cm = apply_eigenvtract(anc_ctrl, mod, step)
                    wm = clean_render(cm, seed=text_seed)
                    cells[mname] = score_waveform(wm, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
                by_budget[key] = cells
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"dev {i + 1}/20 ({sid}) done", flush=True)

    summary = {}
    print("\n=== 20-DEV EIGENTRACT v0 5-STEP ABLATION (NO .lab) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()} | Anchor Donor: {ANCHOR_OF[tgt_sp].upper()}]")
        tgt_rows = [r["targets"][tgt_sp] for r in eval_rows]
        for n_utts, n_seeds in BUDGETS:
            seed_sums = [summarize_budget(tgt_rows, f"n{n_utts}_s{k}") for k in range(n_seeds)]
            agg = {}
            for m in MODES:
                agg[m] = {
                    k: dict(
                        mean=float(np.mean([ss[m][k] for ss in seed_sums])),
                        std=float(np.std([ss[m][k] for ss in seed_sums])),
                    )
                    for k in seed_sums[0][m]
                }
            summary[tgt_sp][f"n{n_utts}"] = agg
            print(f"  -- n={n_utts} ({n_seeds} seed(s)) --")
            for m in MODES:
                c = agg[m]
                print(
                    f"    {m:18s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
                    f"full={c['mel_full']['mean']:.3f} | gal_d={c['gallery_dist']['mean']:.3f} "
                    f"ax={c['gallery_axis']['mean']:+.3f} id={100*c['id_correct']['mean']:4.0f}% | "
                    f"dur_e={c['dur_rel_err']['mean']:.3f} f0_e={c['f0_med_err']['mean']:4.1f} "
                    f"bz={c['buzz_score']['mean']:.3f} flux={c['seam_flux_p95']['mean']:.2f}"
                )

    protocol = dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        budgets=BUDGETS,
        modes=MODES,
        anchor_of=ANCHOR_OF,
    )
    prior.write_json(OUT / "protocol.json", protocol)
    (OUT / "models.pkl").write_bytes(pickle.dumps(dict(models=models, code_sha256=protocol["code_sha256"]), protocol=4))
    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
