"""Parallel 20-dev benchmark: Path 1 (V9 + pure-DSP anti-buzz + rate) vs Path 2 (bug-fixed EigenTract v0.1)."""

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
from exp_20_pybot_larynx.clone.lsf_ops import (
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
)
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_voicecue_sharpness import _seam_flux_p95
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

prior = ab.prior
unlock = ab.unlock
OUT = prior.SAMPLES / "parallel_v9_etv01_dev"
CACHE_PATH = OUT / "enroll_cache_v01.pkl"
DB = 20.0 / math.log(10.0)

ANCHOR_OF = {"bdl": "rms", "rms": "bdl"}
BUDGETS = ((3, 3), (12, 3))
MODES = ("1_v9_base", "2_v9_clean", "3_v9_clean_rate", "4_et_v01_vtln", "5_et_v01_full", "c0")
HZ = np.fft.rfftfreq(N_FFT, 1.0 / SR)
W_GRID = np.linspace(0.0, math.pi, len(HZ), dtype=np.float64)
MASK_6K = HZ <= 6000.0
MASK_FIT = (HZ >= 100.0) & (HZ <= 6000.0)
TAPER_6K = 0.5 * (1.0 + np.cos(np.pi * np.clip((HZ - 5500.0) / 1000.0, 0.0, 1.0)))
BAP_ALPHAS_6 = np.array([0.45, 0.45, 0.65, 0.85, 0.90, 0.90], dtype=np.float64)


def clean_render(ctrl: LarynxControl, seed: int = 123) -> np.ndarray:
    return ab.synthesize_larynx_v2_tapered(
        ctrl,
        glottal_mode="parametric_lf",
        pulse_edge_taper=64,
        subharm_strength=0.0,
        uv_level_boost_db=0.0,
        seed=int(seed),
    )


def _active_rules(studio, vp: engine.VoiceParams):
    return [
        studio._all_rules[name]
        for name in engine.RULE_NAMES
        if vp.rules_enabled.get(name, True) and name in studio._all_rules
    ]


def synthesize_lj_base_dur(studio, text: str, seed: int = 123) -> float:
    vp = engine.VoiceParams.from_dict({"seed": int(seed), "clone_profile_id": ""})
    with studio._synth_lock:
        ctrl, _ = engine.build_utterance_control(
            text,
            "lj",
            studio._kb,
            studio._arbiter,
            _active_rules(studio, vp),
            vp,
            project_pure_en_to_zh=False,
            clone_target_profile=None,
            phone_spans=[],
        )
    wav = clean_render(ctrl, seed=seed)
    return float(len(prior.data.active_region(wav)) / SR)


def synthesize_anchor_ctrl_v01(studio, text: str, bank, seed: int = 123) -> tuple[LarynxControl, np.ndarray]:
    """Build anchor control with apply_voice_params + explicit male glottal Rd/tilt calibration."""
    vp = engine.VoiceParams.from_dict({"seed": int(seed), "clone_profile_id": ""})
    active_rules = _active_rules(studio, vp)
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
    ctrl = engine.apply_voice_params(ctrl, vp, seed).copy()
    vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
    if vm.any() and bank.speaker_f0_med_hz > 40.0:
        cur_med = float(np.median(ctrl.f0_hz[vm]))
        ctrl.f0_hz[vm] = np.clip(ctrl.f0_hz[vm] * (float(bank.speaker_f0_med_hz) / cur_med), 55.0, 350.0)
        f0_med = float(np.median(ctrl.f0_hz[vm]))
        if f0_med < 165.0:
            low_f0_w = float(np.clip((165.0 - f0_med) / 50.0, 0.0, 1.0))
            if ctrl.rd is not None:
                ctrl.rd[vm] = np.clip(
                    np.maximum(ctrl.rd[vm] + 0.32 * low_f0_w, 0.85 + 0.25 * low_f0_w),
                    0.70,
                    1.65,
                )
            if ctrl.glottal_tilt_db_per_oct is not None:
                ctrl.glottal_tilt_db_per_oct[vm] = np.clip(
                    ctrl.glottal_tilt_db_per_oct[vm] - 1.35 * low_f0_w,
                    -2.5,
                    1.5,
                )
    wav = clean_render(ctrl, seed=seed)
    return ctrl, wav


def monotone_warp_knots(slopes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly increasing `(w_in, w_out)` knot vectors in `[0, pi]`."""
    slopes = np.clip(np.asarray(slopes, dtype=np.float64), 0.82, 1.22)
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
    return w_in, w_out


def warp_env_and_res_monotone(
    e_src: np.ndarray,
    slopes: np.ndarray,
    a_src: np.ndarray | None = None,
    g_src: np.ndarray | None = None,
    lsf_src: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp both 24-order LPC poles and non-all-pole residual consistently without double-peaking."""
    e_arr = np.asarray(e_src, dtype=np.float64)
    if a_src is None or g_src is None:
        a_src, g_src = env_to_lpc(e_arr, order=24, n_fft=N_FFT)
    if lsf_src is None:
        lsf_src = lpc_to_lsf_fast(a_src)
    lsf_clean = enforce_lsf_spacing(lsf_src, min_sep=0.010)
    lp_src = lpc_to_log_env(lsf_to_lpc_batch(lsf_clean), g_src, n_fft=N_FFT)
    res_src = e_arr - lp_src

    w_in, w_out = monotone_warp_knots(slopes)
    lsf_w = enforce_lsf_spacing(np.interp(lsf_clean, w_in, w_out), min_sep=0.010)
    assert np.all(np.diff(lsf_w, axis=1) > 0.0)
    lp_w = lpc_to_log_env(lsf_to_lpc_batch(lsf_w), g_src, n_fft=N_FFT)

    n_bins = len(W_GRID)
    w_lookup = np.interp(W_GRID, w_out, w_in)
    pos = np.clip(w_lookup * ((n_bins - 1) / math.pi), 0.0, float(n_bins - 1))
    i0 = np.minimum(np.floor(pos).astype(np.intp), n_bins - 2)
    frac = (pos - i0)[None, :]
    res_w = (1.0 - frac) * res_src[:, i0] + frac * res_src[:, i0 + 1]

    e_warped = lp_w + res_w
    lp_w0 = lp_w - lp_w[:, MASK_FIT].mean(axis=1, keepdims=True)
    return e_warped, lp_w0


def run_identity_unit_test() -> None:
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, math.pi, len(HZ))
    e_syn = -2.0 * (x / math.pi) + 0.6 * np.sin(3.5 * x) + 0.08 * rng.standard_normal((8, len(HZ)))
    ew, _ = warp_env_and_res_monotone(e_syn, np.array([1.0, 1.0, 1.0]))
    err = float(np.max(np.abs(ew - e_syn)))
    assert err < 1e-10, f"Identity warp failed: max_err={err}"
    print(f"Identity warp unit test passed (max_err={err:.2e})", flush=True)


def build_subsets(enroll_ids: list[str]) -> list[tuple[int, int, list[str]]]:
    """Exact same perm3/perm12 splits as probe_eigenvtract_v0.py."""
    n_tot = len(enroll_ids)
    subsets = []
    perm3 = np.random.default_rng(707).permutation(n_tot)
    for k in range(3):
        idx = sorted(perm3[k * 3 : (k + 1) * 3].tolist())
        subsets.append((3, k, [enroll_ids[i] for i in idx]))
    perm12 = np.random.default_rng(808).permutation(n_tot)
    for k in range(3):
        idx = sorted(perm12[k * 12 : (k + 1) * 12].tolist())
        subsets.append((12, k, [enroll_ids[i] for i in idx]))
    return subsets


def load_or_build_enroll_cache_v01(studio, banks, used_sids: set[str]) -> dict[str, dict]:
    ordered_sids = sorted(used_sids)
    if CACHE_PATH.exists():
        cached = pickle.loads(CACHE_PATH.read_bytes())
        if cached.get("version") == "v01_parallel_45" and cached.get("ids") == ordered_sids:
            print(f"Loaded v0.1 enrollment cache: {len(cached['by_sid'])} utterances", flush=True)
            return cached["by_sid"]

    items = prior.data.by_key(prior.data.load_manifest())
    by_sid = {}
    for idx, sid in enumerate(ordered_sids):
        text = items["bdl", sid]["text"]
        assert text == items["rms", sid]["text"]
        v9_base_dur = synthesize_lj_base_dur(studio, text, seed=123)
        per_sp = {}
        for tgt_sp in prior.READERS:
            anc_sp = ANCHOR_OF[tgt_sp]
            anc_ctrl, anc_w = synthesize_anchor_ctrl_v01(studio, text, banks[anc_sp], seed=123)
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

            # Bug 1 fix: both anchor and target 24-order LPC/LSF computed on true full-band spectra
            a_anc, _ = env_to_lpc(e_anc - e_anc.mean(1, keepdims=True), order=24, n_fft=N_FFT)
            a_tgt, _ = env_to_lpc(e_tgt - e_tgt.mean(1, keepdims=True), order=24, n_fft=N_FFT)
            lsf_anc = enforce_lsf_spacing(lpc_to_lsf_fast(a_anc), min_sep=0.010).astype(np.float32)
            lsf_tgt = enforce_lsf_spacing(lpc_to_lsf_fast(a_tgt), min_sep=0.010).astype(np.float32)

            v_anc = anc_ctrl.voiced & (anc_ctrl.f0_hz > 40.0)
            v_tgt = tgt_c.voiced & (tgt_c.f0_hz > 40.0)
            v_b1 = voi_b1 & (f0_b1 > 40.0)
            per_sp[tgt_sp] = dict(
                lsf_anc=lsf_anc,
                lsf_tgt=lsf_tgt,
                e_anc_full=e_anc.astype(np.float16),
                e_tgt_fit=e_tgt[:, MASK_6K].astype(np.float32),
                anc_dur=float(len(anc_active) / SR),
                real_dur=float(len(real_active) / SR),
                anc_lf0=np.log(anc_ctrl.f0_hz[v_anc]).astype(np.float32),
                tgt_lf0=np.log(tgt_c.f0_hz[v_tgt]).astype(np.float32),
                tgt_bap_med=np.median(bap_real[v_b1], axis=0).astype(np.float32),
                real_active_wav_path=items[tgt_sp, sid]["path"],
            )
        by_sid[sid] = dict(sid=sid, text=text, v9_base_dur=v9_base_dur, targets=per_sp)
        if (idx + 1) % 10 == 0 or idx + 1 == len(ordered_sids):
            print(f"cached v0.1 enrollment {idx + 1}/{len(ordered_sids)} ({sid})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_bytes(pickle.dumps({"version": "v01_parallel_45", "ids": ordered_sids, "by_sid": by_sid}, protocol=4))
    return by_sid


def fit_et_v01(sub_utts: list[dict], target_sp: str, n_utts: int) -> dict:
    lsf_anc_all = np.vstack([u["targets"][target_sp]["lsf_anc"] for u in sub_utts]).astype(np.float64)
    lsf_tgt_all = np.vstack([u["targets"][target_sp]["lsf_tgt"] for u in sub_utts]).astype(np.float64)
    e_anc_all = np.vstack([u["targets"][target_sp]["e_anc_full"] for u in sub_utts]).astype(np.float64)
    e_tgt_all = np.vstack([u["targets"][target_sp]["e_tgt_fit"] for u in sub_utts]).astype(np.float64)

    step = max(1, len(lsf_anc_all) // 480)
    lsf_sub = lsf_anc_all[::step][:480]
    lsf_tgt_sub = lsf_tgt_all[::step][:480]
    e_anc_sub = e_anc_all[::step][:480]
    e_tgt_sub = e_tgt_all[::step][:480]

    g_ones = np.ones(len(lsf_sub), dtype=np.float64)
    lp_tgt = lpc_to_log_env(lsf_to_lpc_batch(lsf_tgt_sub), g_ones, n_fft=N_FFT)
    lp_tgt_fit = lp_tgt[:, MASK_FIT] - lp_tgt[:, MASK_FIT].mean(axis=1, keepdims=True)

    init = np.array([1.0], dtype=np.float64) if n_utts <= 3 else np.array([1.0, 1.0, 1.0], dtype=np.float64)
    bounds = [(0.82, 1.22)] * len(init)

    def obj(x):
        w_in, w_out = monotone_warp_knots(x)
        lsf_w = enforce_lsf_spacing(np.interp(lsf_sub, w_in, w_out), min_sep=0.010)
        lp_w = lpc_to_log_env(lsf_to_lpc_batch(lsf_w), g_ones, n_fft=N_FFT)
        lp_w_fit = lp_w[:, MASK_FIT] - lp_w[:, MASK_FIT].mean(axis=1, keepdims=True)
        diff = lp_tgt_fit - lp_w_fit
        reg = 0.01 * float(np.sum((x - 1.0) ** 2))
        return float(np.mean(diff * diff)) + reg

    opt = minimize(obj, init, method="Powell", bounds=bounds, options={"maxiter": 60, "ftol": 1e-4})
    slopes = np.clip(opt.x, 0.82, 1.22)

    # Fit smooth 12-DCT residual delta against consistent co-warped anchor envelope
    e_anc_w, _ = warp_env_and_res_monotone(e_anc_sub, slopes, lsf_src=lsf_sub)
    e_anc_w0 = e_anc_w[:, MASK_6K] - e_anc_w[:, MASK_FIT].mean(axis=1, keepdims=True)
    e_tgt0 = e_tgt_sub - e_tgt_sub[:, MASK_FIT[MASK_6K]].mean(axis=1, keepdims=True)
    res_raw = np.mean(e_tgt0 - e_anc_w0, axis=0)
    res_cep = dct(res_raw, type=2, norm="ortho")
    res_cep[12:] = 0.0
    w_res = n_utts / (n_utts + 4.0)
    res_0_6k = np.clip(w_res * idct(res_cep, type=2, norm="ortho"), -4.5 / DB, 4.5 / DB)
    res_full = np.zeros(len(HZ), dtype=np.float64)
    res_full[MASK_6K] = res_0_6k
    res_full *= TAPER_6K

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
    bap_w = BAP_ALPHAS_6 * (n_utts / (n_utts + 2.0))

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
        bap_w=bap_w.astype(np.float64),
        sids=[u["sid"] for u in sub_utts],
    )


def fit_v9_addon(sub_utts: list[dict], target_sp: str, n_utts: int) -> dict:
    dur_rats = [u["targets"][target_sp]["real_dur"] / max(0.1, u["v9_base_dur"]) for u in sub_utts]
    w_rate = n_utts / (n_utts + 3.0)
    dur_scale = float(np.clip(1.0 + w_rate * (float(np.median(dur_rats)) - 1.0), 0.72, 1.35))
    tgt_bap_med = np.median(np.stack([u["targets"][target_sp]["tgt_bap_med"] for u in sub_utts]), axis=0)
    bap_w = BAP_ALPHAS_6 * (n_utts / (n_utts + 2.0))
    return dict(dur_scale=dur_scale, tgt_bap_med=tgt_bap_med.astype(np.float64), bap_w=bap_w.astype(np.float64))


def apply_graded_bap_shift(ctrl: LarynxControl, tgt_bap_med: np.ndarray, bap_w: np.ndarray) -> LarynxControl:
    out = ctrl.copy()
    vm = out.voiced
    if vm.any():
        med_cur = np.median(out.bap[vm], axis=0)
        tgt_frame = np.clip(tgt_bap_med[None, :] + (out.bap[vm] - med_cur[None, :]), 0.005, 0.99)
        b_new = np.clip(bap_w[None, :] * tgt_frame + (1.0 - bap_w[None, :]) * out.bap[vm], 0.005, 0.99)
        b0_cap = max(0.18, float(tgt_bap_med[0]) * 1.5)
        b_new[:, 0] = np.minimum(b_new[:, 0], b0_cap)
        out.bap[vm] = b_new
    return out


def render_v9_upgraded(ctrl: LarynxControl, opts: dict, addon: dict, with_rate: bool) -> np.ndarray:
    c = apply_graded_bap_shift(ctrl, addon["tgt_bap_med"], addon["bap_w"])
    if with_rate and abs(addon["dur_scale"] - 1.0) > 1e-3:
        n_fr = len(c.voiced)
        n_out = max(4, int(round(n_fr * addon["dur_scale"])))
        pos = np.linspace(0.0, n_fr - 1.0, n_out)
        c = retime(c, pos, n_out * HOP)
    o_use = {**opts, "uv_level_boost_db": 0.0, "subharm_strength": 0.0}
    return ab.synthesize_larynx_v2_tapered(c, pulse_edge_taper=64, **o_use)


def apply_et_v01(anc_ctrl: LarynxControl, model: dict, full: bool) -> tuple[LarynxControl, dict]:
    c = anc_ctrl.copy()
    vm = c.voiced
    delta_stats = {"p95_db": 0.0, "max_db": 0.0}
    if vm.any():
        e_v = c.log_env[vm]
        a_v, g_v = env_to_lpc(e_v, order=24, n_fft=N_FFT)
        lsf_v = enforce_lsf_spacing(lpc_to_lsf_fast(a_v), min_sep=0.010)
        new_v, _ = warp_env_and_res_monotone(e_v, np.asarray(model["slopes"]), a_src=a_v, g_src=g_v, lsf_src=lsf_v)
        if full:
            new_v = new_v + model["res_full"][None, :]
        shape = c.log_env.copy()
        shape[vm] = new_v
        c = exchange_envelope(c, shape, vm)
        assert_matched(anc_ctrl, c, vm)

        d = c.log_env[vm][:, MASK_FIT] - anc_ctrl.log_env[vm][:, MASK_FIT]
        d = (d - d.mean(axis=1, keepdims=True)) * DB
        delta_stats = {"p95_db": float(np.percentile(np.abs(d), 95)), "max_db": float(np.max(np.abs(d)))}

    if full:
        v_f0 = c.voiced & (c.f0_hz > 40.0)
        if v_f0.any():
            lf0 = np.log(c.f0_hz[v_f0])
            cur_med = float(np.median(lf0))
            tgt_med = math.log(max(55.0, model["tgt_f0_med"]))
            lf0_new = tgt_med + model["lf0_std_scale"] * (lf0 - cur_med)
            c.f0_hz[v_f0] = np.clip(np.exp(lf0_new), 55.0, 350.0)
        c = apply_graded_bap_shift(c, model["tgt_bap_med"], model["bap_w"])
        if abs(model["dur_scale"] - 1.0) > 1e-3:
            n_fr = len(c.voiced)
            n_out = max(4, int(round(n_fr * model["dur_scale"])))
            pos = np.linspace(0.0, n_fr - 1.0, n_out)
            c = retime(c, pos, n_out * HOP)

    return c, delta_stats


def build_v9_profile(sub_utts: list[dict], target_sp: str, tag: str) -> VoiceCloneProfile:
    waves = []
    for u in sub_utts:
        p = prior.data.REPO / u["targets"][target_sp]["real_active_wav_path"]
        waves.append(prior.data.active_region(prior.data.read_wav_24k(p)))
    prof = extract_clone_profile(waves, name=tag, profile_id=tag)
    return replace(prof, profile_id=tag)


def score_waveform(
    wav_raw: np.ndarray,
    target_sp: str,
    other_sp: str,
    gold_mel24,
    gold_mel12,
    real_bz: dict,
    centers,
    real_dur: float,
    real_f0_med: float,
) -> dict:
    axis = centers["rms"] - centers["bdl"]
    wn = prior._rms_norm(prior.data.active_region(wav_raw), target_dbfs=-20)
    wn12 = resample_poly(wn, 1, 2)
    pt = prior.descriptor(wn).ravel()
    d_tgt = prior.paired_rms(pt, centers[target_sp])
    d_oth = prior.paired_rms(pt, centers[other_sp])

    bz = measures(wn)
    f0_med = float(bz["f0"]) if bz.get("f0") is not None else 0.0
    n_fr_flux = max(1, (len(wn) - 1) // HOP + 1)
    buzz_score = float(
        abs(bz["rho_mid"] - real_bz["rho_mid"])
        + abs(bz["rho_high"] - real_bz["rho_high"])
        + 0.02 * abs(bz["v_air"] - real_bz["v_air"])
    )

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
        seam_flux_p95=_seam_flux_p95(wn, np.ones(n_fr_flux, dtype=bool)),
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
    run_identity_unit_test()

    enroll_ids = pickle.loads(unlock.CACHE_PATH.read_bytes())["ids"]
    subsets = build_subsets(enroll_ids)
    used_sids = {sid for _, _, sids in subsets for sid in sids}

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(enroll_ids) == 199 and len(dev_ids) == 20
    assert not (set(enroll_ids) & dev_ids) and not (set(enroll_ids) & unseen_ids) and not (dev_ids & unseen_ids)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    by_sid = load_or_build_enroll_cache_v01(studio, banks, used_sids)

    et_models = {}
    v9_addons = {}
    v9_slots = {}
    for n_utts, seed_idx, sub_sids in subsets:
        sub_utts = [by_sid[s] for s in sub_sids]
        for tgt_sp in prior.READERS:
            tag = f"p01_{tgt_sp}_n{n_utts}_s{seed_idx}"
            et_models[tgt_sp, n_utts, seed_idx] = fit_et_v01(sub_utts, tgt_sp, n_utts)
            v9_addons[tgt_sp, n_utts, seed_idx] = fit_v9_addon(sub_utts, tgt_sp, n_utts)
            prof = build_v9_profile(sub_utts, tgt_sp, f"v9_{tag}")
            with studio._clone_lock:
                studio._clone_profiles[prof.profile_id] = prof
            v9_slots[tgt_sp, n_utts, seed_idx] = prof.profile_id
            m = et_models[tgt_sp, n_utts, seed_idx]
            a = v9_addons[tgt_sp, n_utts, seed_idx]
            print(
                f"fit {tag:18s}: slopes={np.round(m['slopes'], 3).tolist()} et_dur={m['dur_scale']:.3f} "
                f"v9_dur={a['dur_scale']:.3f} f0={m['tgt_f0_med']:.1f}Hz",
                flush=True,
            )

    centers, _, _ = prior.real_centers()
    takes = prior.recordings(dev_rows)

    eval_rows = []
    sanity = {sp: dict(rd=[], tilt=[], vtln_p95=[], vtln_max=[], full_p95=[], full_max=[]) for sp in prior.READERS}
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

            anc_ctrl, _ = synthesize_anchor_ctrl_v01(studio, text, banks[anc_sp], seed=text_seed)
            if anc_ctrl.voiced.any():
                if anc_ctrl.rd is not None:
                    sanity[tgt_sp]["rd"].append(float(np.median(anc_ctrl.rd[anc_ctrl.voiced])))
                if anc_ctrl.glottal_tilt_db_per_oct is not None:
                    sanity[tgt_sp]["tilt"].append(float(np.median(anc_ctrl.glottal_tilt_db_per_oct[anc_ctrl.voiced])))

            c0_w = unlock.render_c0(real_w, text_seed)
            c0_score = score_waveform(c0_w, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

            by_budget = {}
            for n_utts, seed_idx, _ in subsets:
                key = f"n{n_utts}_s{seed_idx}"
                slot = v9_slots[tgt_sp, n_utts, seed_idx]
                clip_v9 = studio.synthesize_segment(
                    text,
                    {"seed": text_seed, "clone_profile_id": slot},
                    english_phone_transform=(lambda c, s: c),
                )
                v9_ctrl = studio.control.copy()
                v9_opts = studio.options.copy()
                addon = v9_addons[tgt_sp, n_utts, seed_idx]
                w_v9_clean = render_v9_upgraded(v9_ctrl, v9_opts, addon, with_rate=False)
                w_v9_clean_rate = render_v9_upgraded(v9_ctrl, v9_opts, addon, with_rate=True)

                mod = et_models[tgt_sp, n_utts, seed_idx]
                c_vtln, ds_vtln = apply_et_v01(anc_ctrl, mod, full=False)
                w_vtln = clean_render(c_vtln, seed=text_seed)
                c_full, ds_full = apply_et_v01(anc_ctrl, mod, full=True)
                w_full = clean_render(c_full, seed=text_seed)

                sanity[tgt_sp]["vtln_p95"].append(ds_vtln["p95_db"])
                sanity[tgt_sp]["vtln_max"].append(ds_vtln["max_db"])
                sanity[tgt_sp]["full_p95"].append(ds_full["p95_db"])
                sanity[tgt_sp]["full_max"].append(ds_full["max_db"])

                by_budget[key] = {
                    "1_v9_base": score_waveform(clip_v9.samples, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "2_v9_clean": score_waveform(w_v9_clean, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "3_v9_clean_rate": score_waveform(w_v9_clean_rate, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "4_et_v01_vtln": score_waveform(w_vtln, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "5_et_v01_full": score_waveform(w_full, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "c0": c0_score,
                }
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"dev {i + 1}/20 ({sid}) done", flush=True)

    print("\n=== SANITY GATES (3 BUG FIXES) ===", flush=True)
    sanity_summary = {}
    for tgt_sp in prior.READERS:
        s = sanity[tgt_sp]
        rd_med = float(np.median(s["rd"]))
        tilt_med = float(np.median(s["tilt"]))
        vtln_p95 = float(np.mean(s["vtln_p95"]))
        vtln_max = float(np.max(s["vtln_max"]))
        full_p95 = float(np.mean(s["full_p95"]))
        full_max = float(np.max(s["full_max"]))
        sanity_summary[tgt_sp] = dict(
            rd_med=rd_med,
            tilt_med=tilt_med,
            vtln_p95_db=vtln_p95,
            vtln_max_db=vtln_max,
            full_p95_db=full_p95,
            full_max_db=full_max,
        )
        print(
            f"  [{tgt_sp.upper()}] anc rd_med={rd_med:.3f} tilt_med={tilt_med:+.3f} dB/oct | "
            f"|d| vtln p95={vtln_p95:.2f} max={vtln_max:.2f} dB | full p95={full_p95:.2f} max={full_max:.2f} dB",
            flush=True,
        )
        assert 1.00 <= rd_med <= 1.38, f"{tgt_sp} rd_med {rd_med:.3f} out of range [1.00, 1.38]"
        assert -1.0 <= tilt_med <= 0.5, f"{tgt_sp} tilt_med {tilt_med:.3f} out of range [-1.0, 0.5]"
        assert vtln_p95 < 8.5, f"{tgt_sp} vtln p95 too big: {vtln_p95:.2f}"
        assert full_p95 < 9.5, f"{tgt_sp} full p95 too big: {full_p95:.2f}"

    summary = {}
    print("\n=== 20-DEV PARALLEL BENCHMARK: PATH 1 (V9+DSP+RATE) vs PATH 2 (EIGENTRACT v0.1) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()} | ET Anchor: {ANCHOR_OF[tgt_sp].upper()}]")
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
                    f"    {m:16s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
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
    (OUT / "models.pkl").write_bytes(
        pickle.dumps(
            dict(et_models=et_models, v9_addons=v9_addons, code_sha256=protocol["code_sha256"]),
            protocol=4,
        )
    )
    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(dev=summary, sanity=sanity_summary))


if __name__ == "__main__":
    main()
