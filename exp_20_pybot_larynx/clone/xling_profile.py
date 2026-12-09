"""Cross-lingual voice cloning adapter for Stage 13 synthesis.

Uses full-schema Stage 13 SF source profiles (`sf_s13_{zh,en}_profile.json`) for
same-language cloning, and split-band V5 LSF + closed-loop Mel-36 LTAS alignment for
cross-lingual cloning so timbre improves across F/M/en->zh speakers without harming pronunciation.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace as dc_replace
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.fft import rfftfreq

from exp_20_pybot_larynx import EXP_DIR, HOP, N_FFT, SR
from exp_20_pybot_larynx.clone.adapter import (
    _build_3formant_knots,
    _cached_codebook_lsf,
    _coral_transform,
    _warp_log_env_3formant,
    apply_clone_to_control,
    enforce_lsf_spacing,
    env_to_lpc,
    estimate_clone_vtln,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
    sharpen_lsf_formant_gaps_2band,
)
from exp_20_pybot_larynx.clone.gmm_ot import GMMOTConfig, apply_articulatory_gmm_ot
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _dequantize_cep_int8,
    cep_to_log_env,
    decode_manifold_codebook_with_format_b64,
    load_base_male_speaker_profile,
    load_base_speaker_profile,
    load_voiced_pool,
    log_env_to_cep,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
    voiced_pool_path_for,
)
from exp_20_pybot_larynx.clone.speaking_habit import (
    apply_habit_to_control,
    habit_from_voice_profile,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent

MULTILINGUAL_DIR = EXP_DIR / "multilingual"
SF_S13_ZH_PROFILE_PATH = MULTILINGUAL_DIR / "sf_s13_zh_profile.json"
SF_S13_EN_PROFILE_PATH = MULTILINGUAL_DIR / "sf_s13_en_profile.json"
SF_S13_JA_PROFILE_PATH = MULTILINGUAL_DIR / "sf_s13_ja_profile.json"
SF_S13_KO_PROFILE_PATH = MULTILINGUAL_DIR / "sf_s13_ko_profile.json"
SF_S13_ZH_POOL_PATH = MULTILINGUAL_DIR / "sf_s13_zh_pool.npz"
SF_S13_EN_POOL_PATH = MULTILINGUAL_DIR / "sf_s13_en_pool.npz"
SF_S13_JA_POOL_PATH = MULTILINGUAL_DIR / "sf_s13_ja_pool.npz"
SF_S13_KO_POOL_PATH = MULTILINGUAL_DIR / "sf_s13_ko_pool.npz"
SF_LEGACY_ZH_PROFILE_PATH = EXP_DIR / "crossling_data" / "sf_zh_profile.json"

MALE_S16_ZH_PROFILE_PATH = MULTILINGUAL_DIR / "male_s16_zh_profile.json"
MALE_S16_EN_PROFILE_PATH = MULTILINGUAL_DIR / "male_s16_en_profile.json"
MALE_S16_JA_PROFILE_PATH = MULTILINGUAL_DIR / "male_s16_ja_profile.json"
MALE_S16_KO_PROFILE_PATH = MULTILINGUAL_DIR / "male_s16_ko_profile.json"
MALE_S16_ZH_POOL_PATH = MULTILINGUAL_DIR / "male_s16_zh_pool.npz"
MALE_S16_EN_POOL_PATH = MULTILINGUAL_DIR / "male_s16_en_pool.npz"
MALE_S16_JA_POOL_PATH = MULTILINGUAL_DIR / "male_s16_ja_pool.npz"
MALE_S16_KO_POOL_PATH = MULTILINGUAL_DIR / "male_s16_ko_pool.npz"
MALE_EN_P4_PROFILE_PATH = MULTILINGUAL_DIR / "male_en_p4_en_profile.json"
MALE_EN_P4_POOL_PATH = MULTILINGUAL_DIR / "male_en_p4_en_pool.npz"
SF_EN_P4_PROFILE_PATH = MULTILINGUAL_DIR / "sf_en_p4_en_profile.json"
SF_EN_P4_POOL_PATH = MULTILINGUAL_DIR / "sf_en_p4_en_pool.npz"

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_N_BINS = N_FFT // 2 + 1
_M_NORM_CB = (_FREQS >= 250.0) & (_FREQS <= 7200.0)
_HI_TAPER = np.where(_FREQS > 8500.0, np.clip(1.0 - (_FREQS - 8500.0) / 2200.0, 0.0, 1.0), 1.0)
_LO_BP = np.clip((_FREQS - 60.0) / 80.0, 0.0, 1.0) * _HI_TAPER


@dataclass(frozen=True)
class XlingCloneConfig:
    """Parameters governing cross-lingual & same-language Stage 13/14 timbre cloning."""

    strength_scale: float = 1.022
    ot_lo: float = 0.45
    ot_hi: float = 0.75
    xfer_lo: float = 0.68
    xfer_hi: float = 0.84
    res_w: float = 0.80
    k_top: int = 4
    temp_scale: float = 0.42
    lsf_gap_sharpen: float = 1.20
    cep_contrast_w: float = 0.22
    alpha_ltas: float = 0.80
    uv_blend: float = 0.0
    env_mel_blend: float = 0.0
    en_post_f0_max_step_st: float = 0.70
    ceiling: str | None = None
    # P3: Split-band CMN-invariant Mel-DCT covariance OT
    mel_coral_ot: bool = True
    mel_coral_d0: int = 4
    mel_coral_d1: int = 42
    mel_coral_split_k: int = 10
    mel_coral_alpha_lo: float = 0.20
    mel_coral_alpha_hi: float = 0.78
    mel_coral_reg: float = 0.60
    # P3c: Scale-invariant same-language Mel-CORAL OT protecting F1-F2 & consonants
    mel_coral_same_rel: bool = True
    mel_coral_same_d0: int = 8
    mel_coral_same_split_k: int = 12
    mel_coral_same_alpha_lo: float = 0.14
    mel_coral_same_alpha_hi: float = 0.72
    mel_coral_same_reg_rel: float = 0.35
    # M5: State-conditioned articulatory GMM-OT & synth-domain cross-lingual source anchoring
    mel_gmm_ot: bool = False
    gmm_ot_n_states: int = 12
    use_synth_source_for_xling: bool = False
    protect_vowel_hiatus: bool = False
    gmm_ot_cfg: GMMOTConfig | None = None


DEFAULT_XLING_CLONE_CONFIG = XlingCloneConfig()
M5_GMM_OT_CANDIDATE_CONFIG = XlingCloneConfig(
    mel_gmm_ot=True,
    gmm_ot_n_states=12,
    use_synth_source_for_xling=True,
)


@lru_cache(maxsize=6)
def load_sf_s13_source_profile(lang: str) -> VoiceCloneProfile:
    """Load cached full-schema Stage 13/14/15 SF source profile and voiced pool for `zh`, `en`, `ja`, or `ko`."""
    norm_lang = str(lang or "zh").strip().lower()
    candidates = (
        ("en", SF_S13_EN_PROFILE_PATH, SF_S13_EN_POOL_PATH),
        ("ja", SF_S13_JA_PROFILE_PATH, SF_S13_JA_POOL_PATH),
        ("ko", SF_S13_KO_PROFILE_PATH, SF_S13_KO_POOL_PATH),
        ("zh", SF_S13_ZH_PROFILE_PATH, SF_S13_ZH_POOL_PATH),
    )
    for tag, prof_p, pool_p in candidates:
        if (norm_lang == tag or tag == "zh") and prof_p.is_file():
            prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
            if pool_p.is_file():
                prof.voiced_pool = load_voiced_pool(pool_p)
            elif voiced_pool_path_for(prof_p).is_file():
                prof.voiced_pool = load_voiced_pool(voiced_pool_path_for(prof_p))
            return prof
    return load_base_speaker_profile()


@lru_cache(maxsize=2)
def _load_xling_source_profile(fallback_lang: str) -> VoiceCloneProfile:
    if SF_LEGACY_ZH_PROFILE_PATH.is_file():
        return VoiceCloneProfile.from_json(SF_LEGACY_ZH_PROFILE_PATH.read_text(encoding="utf-8"))
    return load_sf_s13_source_profile(fallback_lang)


@lru_cache(maxsize=6)
def load_male_s16_source_profile(lang: str) -> VoiceCloneProfile:
    """Load cached Stage 16 male source profile and voiced pool for `zh`, `en`, `ja`, or `ko`."""
    norm_lang = str(lang or "zh").strip().lower()
    candidates = (
        ("en", MALE_S16_EN_PROFILE_PATH, MALE_S16_EN_POOL_PATH),
        ("ja", MALE_S16_JA_PROFILE_PATH, MALE_S16_JA_POOL_PATH),
        ("ko", MALE_S16_KO_PROFILE_PATH, MALE_S16_KO_POOL_PATH),
        ("zh", MALE_S16_ZH_PROFILE_PATH, MALE_S16_ZH_POOL_PATH),
    )
    for tag, prof_p, pool_p in candidates:
        if (norm_lang == tag or tag == "zh") and prof_p.is_file():
            prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
            if pool_p.is_file():
                prof.voiced_pool = load_voiced_pool(pool_p)
            elif voiced_pool_path_for(prof_p).is_file():
                prof.voiced_pool = load_voiced_pool(voiced_pool_path_for(prof_p))
            return prof
    return load_base_male_speaker_profile()


@lru_cache(maxsize=2)
def load_male_en_p4_source_profile() -> VoiceCloneProfile:
    """Load pure-English P4 male source profile and voiced pool when installed."""
    if MALE_EN_P4_PROFILE_PATH.is_file():
        prof = VoiceCloneProfile.from_json(MALE_EN_P4_PROFILE_PATH.read_text(encoding="utf-8"))
        if MALE_EN_P4_POOL_PATH.is_file():
            prof.voiced_pool = load_voiced_pool(MALE_EN_P4_POOL_PATH)
        return prof
    return load_male_s16_source_profile("en")


@lru_cache(maxsize=2)
def load_sf_en_p4_source_profile() -> VoiceCloneProfile:
    """Load pure-English P5 female source profile and voiced pool when installed."""
    if SF_EN_P4_PROFILE_PATH.is_file():
        prof = VoiceCloneProfile.from_json(SF_EN_P4_PROFILE_PATH.read_text(encoding="utf-8"))
        if SF_EN_P4_POOL_PATH.is_file():
            prof.voiced_pool = load_voiced_pool(SF_EN_P4_POOL_PATH)
        return prof
    return load_sf_s13_source_profile("en")


def _canonical_base_id(base_id: str | None) -> str:
    low = str(base_id or "sf").strip().lower()
    if low in ("", "sf", "sf_female", "sf_female_s15", "female"):
        return "sf"
    if low in ("male", "male_s16"):
        return "male"
    aliases = {
        "bass": "zhen_male_bass",
        "zhen_male_bass": "zhen_male_bass",
        "baritone": "zhen_male_baritone",
        "zhen_male_baritone": "zhen_male_baritone",
        "alto": "zhen_female_alto",
        "zhen_female_alto": "zhen_female_alto",
        "bright": "zhen_female_bright",
        "zhen_female_bright": "zhen_female_bright",
    }
    return aliases.get(low, str(base_id).strip())


def load_base_source_profile(
    base_id: str = "sf",
    lang: str = "zh",
    *,
    hq_packs_dir: Path | str | None = None,
    use_male_en_p4: bool = False,
    use_sf_en_p4: bool = False,
) -> VoiceCloneProfile:
    """Load language-matched source `VoiceCloneProfile` + voiced pool for a base speaker ID."""
    bid = _canonical_base_id(base_id)
    if bid == "sf":
        if use_sf_en_p4 and str(lang or "zh").strip().lower() == "en" and SF_EN_P4_PROFILE_PATH.is_file():
            return load_sf_en_p4_source_profile()
        return load_sf_s13_source_profile(lang)
    if bid == "male":
        if use_male_en_p4 and str(lang or "zh").strip().lower() == "en" and MALE_EN_P4_PROFILE_PATH.is_file():
            return load_male_en_p4_source_profile()
        return load_male_s16_source_profile(lang)
    from exp_20_pybot_larynx.multilingual.base_selector import (
        HQ_PACKS_DIR,
        ZHEN_REGISTER_BASE_IDS,
        get_default_base_router,
    )

    try:
        prof = get_default_base_router(hq_packs_dir=hq_packs_dir).load_base_source_profile(bid, lang=lang)
        if prof is not None:
            return prof
    except KeyError:
        pass
    if bid in ZHEN_REGISTER_BASE_IDS:
        hq_dir = Path(hq_packs_dir) if hq_packs_dir is not None else HQ_PACKS_DIR
        norm_lang = str(lang or "zh").strip().lower()
        for lg in ((norm_lang, "zh") if norm_lang != "zh" else ("zh", "en")):
            prof_p = hq_dir / f"{bid}_{lg}_profile.json"
            pool_p = hq_dir / f"{bid}_{lg}_pool.npz"
            if prof_p.is_file():
                prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
                if pool_p.is_file():
                    prof.voiced_pool = load_voiced_pool(pool_p)
                return prof
    return load_sf_s13_source_profile(lang)


def _blend_rows(tgt_rows: list[list[float]], src_rows: list[list[float]], keep_tgt_w: float) -> list[list[float]]:
    if not tgt_rows or not src_rows or len(tgt_rows) != len(src_rows):
        return tgt_rows
    w = float(np.clip(keep_tgt_w, 0.0, 1.0))
    out: list[list[float]] = []
    for t_r, s_r in zip(tgt_rows, src_rows):
        if len(t_r) != len(s_r):
            out.append(list(t_r))
        else:
            out.append([round(w * float(tv) + (1.0 - w) * float(sv), 5) for tv, sv in zip(t_r, s_r)])
    return out


def _blend_vec(tgt_vec: list[float], src_vec: list[float], keep_tgt_w: float) -> list[float]:
    if not tgt_vec or not src_vec or len(tgt_vec) != len(src_vec):
        return tgt_vec
    w = float(np.clip(keep_tgt_w, 0.0, 1.0))
    return [round(w * float(tv) + (1.0 - w) * float(sv), 5) for tv, sv in zip(tgt_vec, src_vec)]


def build_xling_adapted_target(
    src_prof: VoiceCloneProfile,
    tgt_prof: VoiceCloneProfile,
    *,
    is_cross_lingual: bool,
    cfg: XlingCloneConfig = DEFAULT_XLING_CLONE_CONFIG,
) -> VoiceCloneProfile:
    """Adapt target profile for cross-lingual synthesis while preserving speaker invariants."""
    if not is_cross_lingual:
        return tgt_prof

    keep_uv = 1.0 - float(np.clip(cfg.uv_blend, 0.0, 1.0))
    keep_mel = 1.0 - float(np.clip(cfg.env_mel_blend, 0.0, 1.0))
    if keep_uv >= 0.9999 and keep_mel >= 0.9999:
        return tgt_prof

    uv_ceps = _blend_rows(list(tgt_prof.uv_strata_ceps_q16), list(src_prof.uv_strata_ceps_q16), keep_uv)
    uv_rel = keep_uv * float(tgt_prof.unvoiced_rel_level_np) + (1.0 - keep_uv) * float(src_prof.unvoiced_rel_level_np)
    uv_tilt = keep_uv * float(tgt_prof.unvoiced_tilt_slope) + (1.0 - keep_uv) * float(src_prof.unvoiced_tilt_slope)
    mel_q32 = (
        _blend_vec(list(tgt_prof.true_env_mel_q32), list(src_prof.true_env_mel_q32), keep_mel)
        if keep_mel < 0.9999
        else tgt_prof.true_env_mel_q32
    )
    return dc_replace(
        tgt_prof,
        uv_strata_ceps_q16=uv_ceps,
        unvoiced_rel_level_np=round(float(uv_rel), 5),
        unvoiced_tilt_slope=round(float(uv_tilt), 5),
        true_env_mel_q32=mel_q32,
    )


def _apply_xling_split_v5_lsf_and_ltas(
    c_pre_lsf: LarynxControl,
    c_full: LarynxControl,
    tgt_prof: VoiceCloneProfile,
    *,
    strength: float,
    cfg: XlingCloneConfig,
) -> tuple[LarynxControl, bool]:
    """Apply split-band V5 LSF medoid transfer (F1-F2 guard, F3-F12 push) + Mel-36 LTAS alignment."""
    cb_b64 = str(getattr(tgt_prof, "manifold_codebook_b64", "") or "")
    vm = c_full.voiced & (c_full.f0_hz > 40.0)
    if not cb_b64 or not np.any(vm) or strength <= 0.15:
        return c_full, False

    (
        cb_v_cep,
        _cb_v_bap,
        _cb_u_cep,
        _tv_std_4_16,
        cb_v_env,
        lsf_cb,
        res_cb,
        cb_v_env_mean,
        sd_lsf,
        mu_cep_k,
        sd_cep_k,
        f_cb,
        f_cb_norm2,
        cb_gap_med_2b,
        cb_std_6_28,
        *_rest,
    ) = _cached_codebook_lsf(cb_b64, N_FFT, SR)
    codebook_kv = int(len(cb_v_cep))
    if codebook_kv < 8 or len(lsf_cb) != codebook_kv:
        return c_full, False

    out = c_full.copy()
    v_env_in = c_pre_lsf.log_env[vm]
    pre_pwr = np.sum(np.exp(2.0 * v_env_in), axis=1)
    q_v3 = v_env_in - np.mean(v_env_in[:, _M_NORM_CB], axis=1, keepdims=True)
    n_cv = int(cb_v_cep.shape[1])

    ltas_raw = np.clip(cb_v_env_mean - np.mean(q_v3, axis=0), -1.35, 1.35)
    q_ltas_ord = 20 if len(q_v3) >= 120 else 12
    ltas_sm = cep_to_log_env(log_env_to_cep(ltas_raw[None, :], n_cep=q_ltas_ord), n_bins=_N_BINS)[0]
    q_ltas = q_v3 + (0.92 * np.clip(ltas_sm, -1.35, 1.35) * _HI_TAPER)[None, :]
    c_q = log_env_to_cep(q_ltas, n_cep=n_cv)

    a_q, g_q = env_to_lpc(q_ltas, order=24, n_fft=N_FFT)
    lsf_q = lpc_to_lsf_fast(a_q)
    res_q = q_ltas - lpc_to_log_env(a_q, g_q, n_fft=N_FFT)

    ot_vec = np.full(24, float(cfg.ot_hi), dtype=np.float64)
    ot_vec[:6] = float(cfg.ot_lo)
    ramp = float(np.clip((len(lsf_q) - 12) / 60.0, 0.0, 1.0))
    lsf_q_ot = lsf_q
    if ramp > 1e-4 and len(lsf_q) >= 16:
        mu_q, sd_q = np.mean(lsf_q, axis=0), np.maximum(np.std(lsf_q, axis=0), 0.015)
        mu_c, sd_c = np.mean(lsf_cb, axis=0), np.maximum(np.std(lsf_cb, axis=0), 0.015)
        sd_rat = np.clip(sd_c / sd_q, 0.72, 1.40)
        d_lsf = (mu_c - mu_q)[None, :] + (sd_rat - 1.0)[None, :] * (lsf_q - mu_q[None, :])
        lsf_q_ot = enforce_lsf_spacing(
            np.sort(
                np.clip(
                    lsf_q + (ramp * ot_vec)[None, :] * np.clip(d_lsf, -0.26, 0.26),
                    0.01,
                    math.pi - 0.01,
                ),
                axis=1,
            ),
            min_sep=0.012,
        )

    if len(c_q) >= 16:
        mu_qk = 0.5 * np.mean(c_q[:, 2:16], axis=0) + 0.5 * mu_cep_k
        sd_qk = np.maximum(0.5 * np.std(c_q[:, 2:16], axis=0) + 0.5 * sd_cep_k, 0.04)
    else:
        mu_qk, sd_qk = mu_cep_k, sd_cep_k

    f_q = np.hstack([lsf_q_ot[:, :14] / sd_lsf, ((c_q[:, 2:16] - mu_qk) / sd_qk) * 0.65])
    d2 = np.maximum(
        np.sum(f_q * f_q, axis=1, keepdims=True) + f_cb_norm2[None, :] - 2.0 * (f_q @ f_cb.T),
        0.0,
    )
    kt = min(max(2, int(cfg.k_top)), codebook_kv)
    ik = np.argpartition(d2, kt - 1, axis=1)[:, :kt]
    d2k = np.take_along_axis(d2, ik, axis=1)
    temp = max(1.0, float(np.median(d2k[:, 0])) * float(cfg.temp_scale))
    wk = np.exp(-(d2k - np.min(d2k, axis=1, keepdims=True)) / temp)
    wk /= np.maximum(np.sum(wk, axis=1, keepdims=True), 1e-12)
    lsf_ex = np.einsum("nk,nkp->np", wk, lsf_cb[ik])
    res_ex = np.einsum("nk,nkb->nb", wk, res_cb[ik])

    xfer_vec = np.full(24, float(cfg.xfer_hi), dtype=np.float64)
    xfer_vec[:6] = float(cfg.xfer_lo)
    lsf_out = (1.0 - xfer_vec[None, :]) * lsf_q_ot + xfer_vec[None, :] * lsf_ex

    vi = vm.astype(np.int8)
    dv = np.diff(np.pad(vi, (1, 1)))
    pos = 0
    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
        sl = int(e_i - s_i)
        if sl >= 4:
            seg = lsf_out[pos : pos + sl]
            pad = np.pad(seg, ((1, 1), (0, 0)), mode="edge")
            lsf_out[pos : pos + sl] = 0.06 * pad[:-2] + 0.88 * pad[1:-1] + 0.06 * pad[2:]
        pos += sl

    lsf_out = enforce_lsf_spacing(lsf_out, min_sep=0.012)
    if float(cfg.lsf_gap_sharpen) > 0.0:
        lsf_out = sharpen_lsf_formant_gaps_2band(
            lsf_out,
            lsf_cb,
            sr=SR,
            strength=float(cfg.lsf_gap_sharpen),
            min_sep=0.013,
            ref_gap_meds=cb_gap_med_2b,
        )
    a_out = lsf_to_lpc_batch(lsf_out)
    res_w = float(np.clip(cfg.res_w, 0.0, 0.92))
    recon_v = lpc_to_log_env(a_out, g_q, n_fft=N_FFT) + ((1.0 - res_w) * res_q + res_w * res_ex)

    cep_cw = float(cfg.cep_contrast_w)
    if cep_cw > 0.0 and len(recon_v) >= 16 and len(cb_std_6_28) == 22:
        c_rec = log_env_to_cep(recon_v, n_cep=32)
        sd_rec = np.maximum(np.std(c_rec[:, 6:28], axis=0), 0.015)
        mu_rec = np.mean(c_rec[:, 6:28], axis=0)
        g_raw = np.clip(cb_std_6_28 / sd_rec, 1.0, 1.45)
        g_eff = 1.0 + cep_cw * (g_raw - 1.0)
        dc = np.zeros_like(c_rec)
        dc[:, 6:28] = (c_rec[:, 6:28] - mu_rec) * (g_eff - 1.0)[None, :]
        recon_v = recon_v + cep_to_log_env(dc, n_bins=_N_BINS)

    alpha_ltas = float(cfg.alpha_ltas)
    if alpha_ltas > 0.0:
        r_m = log_env_to_mel_dct(normalize_env_shared_band(recon_v, _FREQS), n_dim=48, sr=SR)
        c_m = log_env_to_mel_dct(normalize_env_shared_band(cb_v_env, _FREQS), n_dim=48, sr=SR)
        d_mu = np.zeros(48, dtype=np.float64)
        d_mu[1:36] = alpha_ltas * (np.mean(c_m[:, 1:36], axis=0) - np.mean(r_m[:, 1:36], axis=0))
        ltas_corr = np.clip(mel_dct_to_log_env(d_mu[None, :], n_bins=_N_BINS, sr=SR)[0], -1.6, 1.6) * _LO_BP
        recon_v = recon_v + ltas_corr[None, :]

    post_pv = np.sum(np.exp(2.0 * recon_v), axis=1)
    recon_v += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pv, 1e-18)))[:, None]
    w_cb = float(np.clip((strength - 0.15) / 0.75, 0.0, 1.0))
    out.log_env[vm] = np.clip((1.0 - w_cb) * v_env_in + w_cb * recon_v, -16.0, 5.0)
    return out, True


def _slice_control(ctrl: LarynxControl, start_fr: int, end_fr: int) -> LarynxControl:
    return LarynxControl(
        f0_hz=np.asarray(ctrl.f0_hz[start_fr:end_fr], dtype=np.float64).copy(),
        voiced=np.asarray(ctrl.voiced[start_fr:end_fr], dtype=bool).copy(),
        log_env=np.asarray(ctrl.log_env[start_fr:end_fr], dtype=np.float64).copy(),
        bap=np.asarray(ctrl.bap[start_fr:end_fr], dtype=np.float64).copy(),
        glottal_tilt_db_per_oct=(
            np.asarray(ctrl.glottal_tilt_db_per_oct[start_fr:end_fr], dtype=np.float64).copy()
            if ctrl.glottal_tilt_db_per_oct is not None
            else None
        ),
        jitter_frac=(
            np.asarray(ctrl.jitter_frac[start_fr:end_fr], dtype=np.float64).copy()
            if ctrl.jitter_frac is not None
            else None
        ),
        shimmer_frac=(
            np.asarray(ctrl.shimmer_frac[start_fr:end_fr], dtype=np.float64).copy()
            if ctrl.shimmer_frac is not None
            else None
        ),
        n_samples=(end_fr - start_fr) * HOP,
        rd=(
            np.asarray(ctrl.rd[start_fr:end_fr], dtype=np.float64).copy()
            if ctrl.rd is not None
            else None
        ),
    )


def _group_language_spans(events: Sequence[PhoneEvent], n_fr: int) -> list[tuple[str | None, int, int]]:
    non_pause = [e for e in events if not e.is_pause and int(e.end_fr) > int(e.start_fr)]
    if not non_pause:
        return [(None, 0, n_fr)] if n_fr > 0 else []

    lang_runs: list[tuple[str, int, int]] = []
    for e in non_pause:
        ra = max(0, min(n_fr, int(e.start_fr)))
        rb = max(ra, min(n_fr, int(e.end_fr)))
        if rb <= ra:
            continue
        if lang_runs and lang_runs[-1][0] == e.lang:
            prev_l, prev_a, prev_b = lang_runs[-1]
            lang_runs[-1] = (prev_l, prev_a, max(prev_b, rb))
        else:
            lang_runs.append((e.lang, ra, rb))

    pieces: list[tuple[str | None, int, int]] = []
    cur = 0
    for lang, ra, rb in lang_runs:
        if ra > cur:
            pieces.append((None, cur, ra))
        start = max(cur, ra)
        if rb > start:
            pieces.append((lang, start, rb))
            cur = rb
    if cur < n_fr:
        pieces.append((None, cur, n_fr))
    return pieces


_MEL_CORAL_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = OrderedDict()


def _coral_transform_rel(
    x_src: np.ndarray,
    x_tgt: np.ndarray,
    reg_rel: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant CORAL covariance OT using diagonal-relative shrinkage."""
    xs = np.asarray(x_src, dtype=np.float64)
    xt = np.asarray(x_tgt, dtype=np.float64)
    ms = np.mean(xs, axis=0)
    mt = np.mean(xt, axis=0)
    cs_raw = np.cov((xs - ms).T)
    ct_raw = np.cov((xt - mt).T)
    if cs_raw.ndim == 0:
        cs_raw = np.array([[float(cs_raw)]], dtype=np.float64)
        ct_raw = np.array([[float(ct_raw)]], dtype=np.float64)
    ds = np.maximum(np.diag(cs_raw), 1e-4)
    dt = np.maximum(np.diag(ct_raw), 1e-4)
    rr = float(np.clip(reg_rel, 1e-4, 0.99))
    cs = (1.0 - rr) * cs_raw + rr * np.diag(ds)
    ct = (1.0 - rr) * ct_raw + rr * np.diag(dt)
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    w = ((vs * (np.maximum(es, 1e-4) ** -0.5)) @ vs.T) @ ((vt * (np.maximum(et, 1e-4) ** 0.5)) @ vt.T)
    return ms.astype(np.float64), mt.astype(np.float64), w.astype(np.float64)


def _get_mel_coral_ot_mats(
    src_prof: VoiceCloneProfile,
    tgt_prof: VoiceCloneProfile,
    *,
    d0: int,
    d1: int,
    reg: float,
    use_rel_reg: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute cached split-band VTLN-warped Mel-DCT covariance OT transform `(mt, w_ot)`."""
    src_pool = getattr(src_prof, "voiced_pool", None)
    tgt_pool = getattr(tgt_prof, "voiced_pool", None)
    tgt_cb = str(getattr(tgt_prof, "manifold_codebook_b64", "") or "")
    has_src_pool = isinstance(src_pool, dict) and "mel48_q" in src_pool
    has_tgt_pool = isinstance(tgt_pool, dict) and "mel48_q" in tgt_pool
    if not has_src_pool or (not has_tgt_pool and not tgt_cb):
        return None

    tgt_tag = f"pool:{tgt_pool['pool_hash']}" if has_tgt_pool else f"cb:{hash(tgt_cb)}"
    key = (str(src_pool["pool_hash"]), tgt_tag, int(d0), int(d1), round(float(reg), 4), bool(use_rel_reg))
    hit = _MEL_CORAL_CACHE.get(key)
    if hit is not None:
        _MEL_CORAL_CACHE.move_to_end(key)
        return hit

    if has_tgt_pool:
        m_tgt_all = _dequantize_cep_int8(tgt_pool["mel48_mid"], tgt_pool["mel48_half"], tgt_pool["mel48_q"])
    else:
        cb_raw, _, _, _, is_mel = decode_manifold_codebook_with_format_b64(tgt_cb)
        if len(cb_raw) < 24:
            return None
        if is_mel:
            m_tgt_all = cb_raw
        else:
            m_tgt_all = log_env_to_mel_dct(cep_to_log_env(cb_raw, n_bins=_N_BINS), n_dim=48, sr=SR)

    m_src_all = _dequantize_cep_int8(src_pool["mel48_mid"], src_pool["mel48_half"], src_pool["mel48_q"])
    alpha_raw, _ = estimate_clone_vtln(src_prof, tgt_prof)
    knots_3f = _build_3formant_knots(src_prof, tgt_prof, alpha_raw, 0.90, sr=SR)
    src_env = normalize_env_shared_band(mel_dct_to_log_env(m_src_all, n_bins=_N_BINS, sr=SR), _FREQS)
    if knots_3f is not None:
        src_env = _warp_log_env_3formant(src_env, knots_3f[0], knots_3f[1], sr=SR, n_fft=N_FFT)
    m_src_sub = log_env_to_mel_dct(src_env, n_dim=48, sr=SR)[:, d0:d1]
    m_tgt_sub = m_tgt_all[:, d0:d1]
    if use_rel_reg:
        _, mt, w_ot = _coral_transform_rel(m_src_sub, m_tgt_sub, reg_rel=float(reg))
    else:
        _, mt, w_ot = _coral_transform(m_src_sub, m_tgt_sub, reg=float(reg))
    res = (mt, w_ot)
    _MEL_CORAL_CACHE[key] = res
    while len(_MEL_CORAL_CACHE) > 32:
        _MEL_CORAL_CACHE.popitem(last=False)
    return res


def _apply_mel_coral_ot(
    ctrl: LarynxControl,
    src_pool_prof: VoiceCloneProfile,
    tgt_prof: VoiceCloneProfile,
    *,
    strength: float,
    cfg: XlingCloneConfig,
    is_xling: bool = True,
) -> tuple[LarynxControl, bool]:
    """Apply CMN-invariant split-band Mel-DCT covariance OT preserving mean LTAS and F1-F2."""
    if not bool(cfg.mel_coral_ot) or strength <= 0.15:
        return ctrl, False
    vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
    if int(np.count_nonzero(vm)) < 8:
        return ctrl, False

    use_same_rel = (not is_xling) and bool(cfg.mel_coral_same_rel)
    raw_d0 = int(cfg.mel_coral_same_d0 if use_same_rel else cfg.mel_coral_d0)
    d0 = max(1, min(46, raw_d0))
    d1 = max(d0 + 2, min(48, int(cfg.mel_coral_d1)))
    reg_v = float(cfg.mel_coral_same_reg_rel if use_same_rel else cfg.mel_coral_reg)
    split_k = int(cfg.mel_coral_same_split_k if use_same_rel else cfg.mel_coral_split_k)
    alpha_lo = float(cfg.mel_coral_same_alpha_lo if use_same_rel else cfg.mel_coral_alpha_lo)
    alpha_hi = float(cfg.mel_coral_same_alpha_hi if use_same_rel else cfg.mel_coral_alpha_hi)

    mats = _get_mel_coral_ot_mats(
        src_pool_prof,
        tgt_prof,
        d0=d0,
        d1=d1,
        reg=reg_v,
        use_rel_reg=use_same_rel,
    )
    if mats is None:
        return ctrl, False
    mt, w_ot = mats

    out = ctrl.copy()
    v_in = out.log_env[vm]
    pre_pwr = np.sum(np.exp(2.0 * v_in), axis=1)
    q_norm = v_in - np.mean(v_in[:, _M_NORM_CB], axis=1, keepdims=True)
    m_q_all = log_env_to_mel_dct(q_norm, n_dim=48, sr=SR)
    m_in = m_q_all[:, d0:d1]

    m_ot = mt + (m_in - mt) @ w_ot
    s_w = float(np.clip((strength - 0.15) / 0.75, 0.0, 1.0))
    alpha_vec = np.full(d1 - d0, alpha_hi * s_w, dtype=np.float64)
    if split_k > d0:
        n_lo = min(split_k - d0, d1 - d0)
        alpha_vec[:n_lo] = alpha_lo * s_w

    d_mel = np.zeros_like(m_q_all)
    d_mel[:, d0:d1] = (m_ot - m_in) * alpha_vec[None, :]
    corr_env = np.clip(mel_dct_to_log_env(d_mel, n_bins=_N_BINS, sr=SR), -2.2, 2.2) * _LO_BP[None, :]
    recon_v = v_in + corr_env
    post_pwr = np.sum(np.exp(2.0 * recon_v), axis=1)
    recon_v += (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    out.log_env[vm] = np.clip(recon_v, -16.0, 5.0)
    return out, True


def _slice_events(events: Sequence[PhoneEvent] | None, start_fr: int, end_fr: int) -> list[PhoneEvent] | None:
    if not events:
        return None
    out: list[PhoneEvent] = []
    for e in events:
        sa = max(start_fr, int(e.start_fr))
        sb = min(end_fr, int(e.end_fr))
        if sb > sa:
            out.append(dc_replace(e, start_fr=sa - start_fr, end_fr=sb - start_fr))
    return out


def _ensure_voiced_boundary_safety(ctrl: LarynxControl) -> None:
    """Keep unvoiced F0 zeroed and strip degenerate sub-40 Hz voiced flags at boundaries."""
    bad_v = ctrl.voiced & (~np.isfinite(ctrl.f0_hz) | (ctrl.f0_hz <= 40.0))
    if np.any(bad_v):
        ctrl.voiced[bad_v] = False
        ctrl.f0_hz[bad_v] = 0.0
    if np.any(~ctrl.voiced):
        ctrl.f0_hz[~ctrl.voiced] = 0.0
    if np.any(ctrl.voiced):
        ctrl.f0_hz[ctrl.voiced] = np.clip(ctrl.f0_hz[ctrl.voiced], 55.0, 520.0)


def _apply_post_timbre_ot(
    ctrl: LarynxControl,
    src_pool_prof: VoiceCloneProfile,
    tgt_eff: VoiceCloneProfile,
    *,
    run_lang: str,
    strength: float,
    cfg: XlingCloneConfig,
    is_xling: bool,
    events: Sequence[PhoneEvent] | None,
) -> tuple[LarynxControl, bool, bool]:
    """Apply post-F0 slew guard and either M5 ArticulatoryGMMOT or P3/P3c Mel-CORAL OT."""
    from exp_20_pybot_larynx.multilingual.renderer import slew_limit_voiced_f0

    if run_lang in ("en", "ja", "ko") and float(cfg.en_post_f0_max_step_st) > 0.0:
        slew_limit_voiced_f0(ctrl.f0_hz, ctrl.voiced, max_step_st=float(cfg.en_post_f0_max_step_st), n_iter=12)
    if run_lang == "ko" or bool(cfg.mel_gmm_ot):
        _ensure_voiced_boundary_safety(ctrl)

    mel_gmm_applied = False
    mel_coral_applied = False
    if bool(cfg.mel_gmm_ot):
        base_gmm = cfg.gmm_ot_cfg or GMMOTConfig()
        gmm_cfg = dc_replace(
            base_gmm,
            n_states=int(cfg.gmm_ot_n_states) if cfg.gmm_ot_cfg is None else int(base_gmm.n_states),
            min_strength=0.15,
            mean_aligned_already=True,
            frames_in_target_space=True,
        )
        ctrl, mel_gmm_applied = apply_articulatory_gmm_ot(
            ctrl,
            src_pool_prof,
            tgt_eff,
            events=events,
            strength=float(strength),
            cfg=gmm_cfg,
        )
    if not mel_gmm_applied:
        ctrl, mel_coral_applied = _apply_mel_coral_ot(
            ctrl, src_pool_prof, tgt_eff, strength=float(strength), cfg=cfg, is_xling=is_xling
        )
    return ctrl, mel_coral_applied, mel_gmm_applied


def _clone_single_run(
    sub: LarynxControl,
    run_lang: str,
    tgt_prof: VoiceCloneProfile,
    *,
    is_xling: bool,
    strength: float,
    base_coherent_phasor: np.ndarray | None,
    cfg: XlingCloneConfig,
    events: Sequence[PhoneEvent] | None = None,
    base_id: str = "sf",
    habit_strength: float = 0.0,
    hq_packs_dir: Path | str | None = None,
    deep_habit: bool = False,
    clone_f0: bool = True,
    use_male_en_p4: bool = False,
    use_sf_en_p4: bool = False,
    src_profile_override: VoiceCloneProfile | None = None,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any]]:
    bid = _canonical_base_id(base_id)
    h_str = float(np.clip(habit_strength, 0.0, 1.0))
    if not is_xling:
        if src_profile_override is not None:
            src_prof = src_profile_override
        else:
            src_prof = (
                load_base_source_profile(
                    bid,
                    run_lang,
                    hq_packs_dir=hq_packs_dir,
                    use_male_en_p4=use_male_en_p4,
                    use_sf_en_p4=use_sf_en_p4,
                )
                if (use_male_en_p4 or use_sf_en_p4)
                else load_base_source_profile(bid, run_lang, hq_packs_dir=hq_packs_dir)
            )
        c_out, eff_ph, clone_meta = apply_clone_to_control(
            sub,
            src_prof,
            tgt_prof,
            strength=float(strength),
            clone_f0=bool(clone_f0),
            clone_glottal=True,
            base_coherent_phasor=base_coherent_phasor,
            ceiling=cfg.ceiling,
        )
        c_out, mel_coral_applied, mel_gmm_applied = _apply_post_timbre_ot(
            c_out,
            src_prof,
            tgt_prof,
            run_lang=run_lang,
            strength=float(strength),
            cfg=cfg,
            is_xling=False,
            events=events,
        )
        habit_meta: dict[str, Any] | None = None
        if h_str > 1e-4:
            c_out, habit_meta = apply_habit_to_control(
                c_out,
                events,
                habit_from_voice_profile(src_prof),
                habit_from_voice_profile(tgt_prof),
                strength=h_str,
                apply_uv_shift=(clone_meta.get("uv_mode") != "v3_6stratum"),
                deep_mode=bool(deep_habit and run_lang in ("zh", "en")),
                lang=run_lang,
            )
            rec_h = float(habit_meta.get("recommended_subharm_strength", 0.0) or 0.0)
            if rec_h > float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0):
                clone_meta = {**clone_meta, "recommended_subharm_strength": round(rec_h, 4)}
        return c_out, eff_ph, {
            **clone_meta,
            "base_id": bid,
            "src_profile_id": src_prof.profile_id,
            "clone_f0": bool(clone_f0),
            "is_cross_lingual": False,
            "xling_split_lsf": False,
            "mel_coral_ot": mel_coral_applied,
            "mel_gmm_ot": mel_gmm_applied,
            "speaking_habit": habit_meta,
        }

    if src_profile_override is not None:
        src_pool_prof = src_profile_override
    else:
        src_pool_prof = (
            load_base_source_profile(
                bid,
                run_lang,
                hq_packs_dir=hq_packs_dir,
                use_male_en_p4=use_male_en_p4,
                use_sf_en_p4=use_sf_en_p4,
            )
            if (use_male_en_p4 or use_sf_en_p4)
            else load_base_source_profile(bid, run_lang, hq_packs_dir=hq_packs_dir)
        )
    eff_cfg = cfg
    if bid == "sf":
        if use_sf_en_p4 and run_lang == "en":
            src_prof = src_pool_prof
            if cfg == DEFAULT_XLING_CLONE_CONFIG:
                eff_cfg = dc_replace(
                    cfg,
                    use_synth_source_for_xling=True,
                    strength_scale=0.86,
                    mel_coral_d0=8,
                    mel_coral_split_k=12,
                    mel_coral_alpha_lo=0.05,
                    mel_coral_alpha_hi=0.72,
                )
        else:
            src_prof = src_pool_prof if bool(cfg.use_synth_source_for_xling) else _load_xling_source_profile(run_lang)
    elif bid.startswith("zhen_"):
        # Per-register ZH+EN calibration anchored against the selected register's source profile/pool.
        src_prof = src_pool_prof
        if cfg == DEFAULT_XLING_CLONE_CONFIG:
            eff_cfg = dc_replace(
                cfg,
                strength_scale=0.90,
                mel_coral_d0=8,
                mel_coral_split_k=12,
                mel_coral_alpha_lo=0.06,
                mel_coral_alpha_hi=0.72,
            )
    else:
        # Never anchor non-SF (e.g. male_s16) runs against female SF_LEGACY_ZH_PROFILE_PATH.
        # When caller leaves default config, protect Mel[1..7] F1-F2 clarity during male->male xling OT.
        src_prof = src_pool_prof
        if cfg == DEFAULT_XLING_CLONE_CONFIG:
            eff_cfg = dc_replace(
                cfg,
                strength_scale=0.86,
                mel_coral_d0=8,
                mel_coral_split_k=12,
                mel_coral_alpha_lo=0.05,
                mel_coral_alpha_hi=0.72,
            )
    adapted_tgt = build_xling_adapted_target(src_prof, tgt_prof, is_cross_lingual=True, cfg=eff_cfg)
    eff_s = float(np.clip(float(strength) * float(eff_cfg.strength_scale), 0.0, 1.0))
    c_full, eff_ph, clone_meta = apply_clone_to_control(
        sub,
        src_prof,
        adapted_tgt,
        strength=eff_s,
        clone_f0=bool(clone_f0),
        clone_glottal=True,
        base_coherent_phasor=base_coherent_phasor,
        ceiling=eff_cfg.ceiling,
    )
    split_applied = False
    if getattr(adapted_tgt, "manifold_codebook_b64", ""):
        tgt_nocb = dc_replace(adapted_tgt, manifold_codebook_b64="", voiced_pool=None)
        c_pre, _, _ = apply_clone_to_control(
            sub,
            src_prof,
            tgt_nocb,
            strength=eff_s,
            clone_f0=bool(clone_f0),
            clone_glottal=True,
            base_coherent_phasor=base_coherent_phasor,
            ceiling=eff_cfg.ceiling,
        )
        c_full, split_applied = _apply_xling_split_v5_lsf_and_ltas(
            c_pre, c_full, adapted_tgt, strength=eff_s, cfg=eff_cfg
        )

    c_full, mel_coral_applied, mel_gmm_applied = _apply_post_timbre_ot(
        c_full,
        src_pool_prof,
        adapted_tgt,
        run_lang=run_lang,
        strength=eff_s,
        cfg=eff_cfg,
        is_xling=True,
        events=events,
    )
    habit_meta_x: dict[str, Any] | None = None
    if h_str > 1e-4:
        c_full, habit_meta_x = apply_habit_to_control(
            c_full,
            events,
            habit_from_voice_profile(src_pool_prof),
            habit_from_voice_profile(tgt_prof),
            strength=h_str,
            apply_uv_shift=(clone_meta.get("uv_mode") != "v3_6stratum"),
            deep_mode=bool(deep_habit and run_lang in ("zh", "en")),
            lang=run_lang,
        )
        rec_h = float(habit_meta_x.get("recommended_subharm_strength", 0.0) or 0.0)
        if rec_h > float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0):
            clone_meta = {**clone_meta, "recommended_subharm_strength": round(rec_h, 4)}
    return c_full, eff_ph, {
        **clone_meta,
        "base_id": bid,
        "src_profile_id": src_prof.profile_id,
        "clone_f0": bool(clone_f0),
        "is_cross_lingual": True,
        "xling_split_lsf": split_applied,
        "mel_coral_ot": mel_coral_applied,
        "mel_gmm_ot": mel_gmm_applied,
        "speaking_habit": habit_meta_x,
    }


def _extract_enrollment_mel48(tgt_prof: VoiceCloneProfile) -> np.ndarray | None:
    """Decode `[N, 48]` target enrollment Mel-DCT matrix from `voiced_pool` or codebook."""
    pool = getattr(tgt_prof, "voiced_pool", None)
    if isinstance(pool, dict) and "mel48_q" in pool:
        mel = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
        if len(mel) >= 4 and np.all(np.isfinite(mel)):
            return np.asarray(mel, dtype=np.float64)
    cb_b64 = getattr(tgt_prof, "manifold_codebook_b64", "")
    if cb_b64:
        try:
            cb_raw, cb_fmt = decode_manifold_codebook_with_format_b64(cb_b64)
            if cb_fmt == "mel48":
                mel = np.asarray(cb_raw, dtype=np.float64)
            else:
                mel = log_env_to_mel_dct(cep_to_log_env(cb_raw, n_bins=_N_BINS), n_dim=48, sr=SR)
            if len(mel) >= 4 and np.all(np.isfinite(mel)):
                return mel
        except Exception:
            pass
    return None


def _apply_hq_stage(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    tgt_prof: VoiceCloneProfile,
    *,
    src_prof_ref: VoiceCloneProfile | None,
    strength: float,
    seam_params: Any | None,
    timbre_field: Any | None = None,
    hq_refine_cfg: Any | None = None,
    hq_packs_dir: Path | str | None = None,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply M12 `PiecewiseTimbreExperts` (ZH/EN when available) or M8 `ScaledTimbreField` + `refine_hq_control`."""
    from exp_20_pybot_larynx.clone.hq_refine import refine_hq_control
    from exp_20_pybot_larynx.clone.local_expert_field import (
        PiecewiseTimbreExperts,
        load_default_timbre_expert,
    )
    from exp_20_pybot_larynx.clone.scaled_timbre_field import load_default_scaled_timbre_field

    out = ctrl
    vm = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    pre_target_mel_mid: np.ndarray | None = None
    use_local_expert = False
    if timbre_field is False:
        field = None
    elif timbre_field is not None:
        field = timbre_field
        use_local_expert = isinstance(field, PiecewiseTimbreExperts)
    else:
        ev_langs = {getattr(e, "lang", "") for e in (events or ()) if not getattr(e, "is_pause", False)}
        is_zhen = bool(ev_langs) and ev_langs.issubset({"zh", "en"})
        expert = None
        if is_zhen:
            exp_override = (Path(hq_packs_dir) / "local_experts_zhen_200spk.npz") if hq_packs_dir is not None else None
            expert = load_default_timbre_expert(path_override=exp_override)
        if expert is not None:
            field = expert
            use_local_expert = True
        else:
            sf_override = (
                Path(hq_packs_dir) / "scaled_timbre_field_hq.npz"
                if (hq_packs_dir is not None and (Path(hq_packs_dir) / "scaled_timbre_field_hq.npz").is_file())
                else None
            )
            field = load_default_scaled_timbre_field(path_override=sf_override)

    field_meta: dict[str, Any] = {
        "applied": False,
        "field_kind": (
            "piecewise_local_experts"
            if use_local_expert
            else ("scaled_timbre_field" if field is not None else "none")
        ),
        "local_expert_field": bool(use_local_expert),
        "n_donors": int(len(field.donor_ids)) if field is not None else 0,
    }

    if field is not None and float(strength) > 0.15 and np.any(vm):
        enr_mel = _extract_enrollment_mel48(tgt_prof)
        if enr_mel is not None:
            mix = float(np.clip(float(strength) / 0.90, 0.0, 1.0))
            base_mel = log_env_to_mel_dct(normalize_env_shared_band(out.log_env, _FREQS), n_dim=48, sr=SR)
            desc = field.describe(enr_mel)
            if use_local_expert:
                pred_mel = field.predict_contrastive(
                    base_mel,
                    desc,
                    vm,
                    f0_hz=out.f0_hz,
                    events=events,
                    target_f0_hz=float(getattr(tgt_prof, "f0_median_hz", 0.0) or 0.0),
                )
            else:
                use_default_bands = timbre_field is None
                pred_mel = field.predict_contrastive(
                    base_mel,
                    desc,
                    vm,
                    f0_hz=out.f0_hz,
                    events=events,
                    gain_lo=0.0 if use_default_bands else None,
                    gain_mid=0.60 if use_default_bands else None,
                    gain_hi=0.0 if use_default_bands else None,
                )
            if mix < 1.0:
                pred_mel = base_mel + mix * (pred_mel - base_mel)
            v_env = out.log_env[vm]
            pre_pwr = np.sum(np.exp(2.0 * v_env), axis=1)
            new_env = out.log_env.copy()
            new_env[vm] += mel_dct_to_log_env(pred_mel[vm] - base_mel[vm], n_bins=_N_BINS, sr=SR)
            post_pwr = np.sum(np.exp(2.0 * new_env[vm]), axis=1)
            new_env[vm] = np.clip(
                new_env[vm] + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None],
                -16.0,
                5.0,
            )
            out = LarynxControl(
                f0_hz=out.f0_hz.copy(),
                log_env=np.nan_to_num(new_env, nan=0.0, posinf=5.0, neginf=-16.0),
                bap=out.bap.copy(),
                voiced=out.voiced.copy(),
            )
            pre_target_mel_mid = pred_mel[vm, 8:24]
            field_meta["applied"] = True
            field_meta["mix"] = round(mix, 4)

    out, hq_meta = refine_hq_control(
        out,
        events,
        src_prof_ref,
        tgt_prof,
        timbre_field=field,
        seam_params=seam_params,
        cfg=hq_refine_cfg,
        pre_target_mel_mid=pre_target_mel_mid,
    )
    return out, {
        "quality_tier": "hq",
        "scaled_timbre_field": field_meta,
        "hq_refine": hq_meta,
    }


def apply_xling_clone_to_control(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent],
    tgt_prof: VoiceCloneProfile,
    *,
    strength: float = 0.90,
    target_enroll_lang: str | None = None,
    base_coherent_phasor: np.ndarray | None = None,
    seam_params: Any | None = None,
    cfg: XlingCloneConfig | None = None,
    base_id: str = "sf",
    habit_strength: float = 0.0,
    quality_tier: str = "realtime",
    timbre_field: Any | None = None,
    hq_refine_cfg: Any | None = None,
    hq_packs_dir: Path | str | None = None,
    deep_habit: bool = False,
    clone_f0: bool = True,
    use_male_en_p4: bool = False,
    use_sf_en_p4: bool = False,
    src_profile_override: VoiceCloneProfile | None = None,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any]]:
    """Apply language-aware cloning (same-lang full V9; cross-lang split-band V5 LSF + Mel-36 LTAS)."""
    from exp_20_pybot_larynx.multilingual.renderer import (
        _bridge_language_seam,
        _concat_controls,
        _equalize_language_run_levels,
    )

    eff_tier = str(quality_tier or "realtime").strip().lower()
    if eff_tier not in ("realtime", "hq"):
        raise ValueError(f"Unsupported quality_tier={quality_tier!r}; expected 'realtime' or 'hq'.")

    bid = _canonical_base_id(base_id)
    eff_cfg = cfg or DEFAULT_XLING_CLONE_CONFIG
    n_fr = len(ctrl.voiced)
    non_pause = [e for e in events if not e.is_pause]
    langs_present = list(dict.fromkeys(e.lang for e in non_pause))
    enroll_norm = str(target_enroll_lang).strip().lower() if target_enroll_lang else None

    if len(langs_present) <= 1:
        run_lang = langs_present[0] if langs_present else "zh"
        is_xling = bool(run_lang != enroll_norm) if enroll_norm else bool(run_lang != "zh")
        eff_p4 = bool(use_male_en_p4 and bid == "male" and run_lang == "en")
        eff_sf_p4 = bool(use_sf_en_p4 and bid == "sf" and run_lang == "en")
        out_ctrl, eff_ph, clone_meta = _clone_single_run(
            ctrl,
            run_lang,
            tgt_prof,
            is_xling=is_xling,
            strength=strength,
            base_coherent_phasor=base_coherent_phasor,
            cfg=eff_cfg,
            events=events,
            base_id=bid,
            habit_strength=habit_strength,
            hq_packs_dir=hq_packs_dir,
            deep_habit=deep_habit,
            clone_f0=bool(clone_f0),
            use_male_en_p4=eff_p4,
            use_sf_en_p4=eff_sf_p4,
            src_profile_override=src_profile_override,
        )
        clone_meta["xling_mode"] = "single_lang_matched"
        clone_meta["run_lang"] = run_lang
        if eff_tier == "hq":
            src_ref = (
                load_base_source_profile(
                    bid,
                    run_lang,
                    hq_packs_dir=hq_packs_dir,
                    use_male_en_p4=eff_p4,
                    use_sf_en_p4=eff_sf_p4,
                )
                if (eff_p4 or eff_sf_p4)
                else load_base_source_profile(bid, run_lang, hq_packs_dir=hq_packs_dir)
            )
            out_ctrl, hq_stage_meta = _apply_hq_stage(
                out_ctrl,
                events,
                tgt_prof,
                src_prof_ref=src_ref,
                strength=strength,
                seam_params=seam_params,
                timbre_field=timbre_field,
                hq_refine_cfg=hq_refine_cfg,
                hq_packs_dir=hq_packs_dir,
            )
            clone_meta = {**clone_meta, **hq_stage_meta}
        return out_ctrl, eff_ph, clone_meta

    pieces = _group_language_spans(events, n_fr)
    out_parts: list[tuple[LarynxControl, float]] = []
    run_metas: list[dict[str, Any]] = []
    eff_phasor = base_coherent_phasor
    rec_subh = 0.0

    for p_lang, pa, pb in pieces:
        sub = _slice_control(ctrl, pa, pb)
        if p_lang is None:
            out_parts.append((sub, 0.0))
            continue
        is_xling = bool(p_lang != enroll_norm) if enroll_norm else bool(p_lang != "zh")
        sub_out, sub_ph, sub_meta = _clone_single_run(
            sub,
            p_lang,
            tgt_prof,
            is_xling=is_xling,
            strength=strength,
            base_coherent_phasor=base_coherent_phasor,
            cfg=eff_cfg,
            events=_slice_events(events, pa, pb),
            base_id=bid,
            habit_strength=habit_strength,
            hq_packs_dir=hq_packs_dir,
            deep_habit=deep_habit,
            clone_f0=bool(clone_f0),
        )
        out_parts.append((sub_out, 0.0))
        if eff_phasor is base_coherent_phasor and sub_ph is not None:
            eff_phasor = sub_ph
        rec_subh = max(rec_subh, float(sub_meta.get("recommended_subharm_strength", 0.0) or 0.0))
        run_metas.append(
            {
                "lang": p_lang,
                "frames": [pa, pb],
                "base_id": bid,
                "src_profile_id": sub_meta.get("src_profile_id"),
                "is_cross_lingual": is_xling,
                "trueharm_v9": bool(sub_meta.get("trueharm_v9")),
                "xling_split_lsf": bool(sub_meta.get("xling_split_lsf")),
                "mel_coral_ot": bool(sub_meta.get("mel_coral_ot")),
                "mel_gmm_ot": bool(sub_meta.get("mel_gmm_ot")),
                "manifold_mode": sub_meta.get("manifold_mode"),
                "speaking_habit": sub_meta.get("speaking_habit"),
            }
        )

    stitched = _concat_controls(out_parts)
    if seam_params is not None and getattr(seam_params, "enabled", False):
        _equalize_language_run_levels(stitched, events, seam_params)
        _bridge_language_seam(stitched, events, seam_params)

    out_meta: dict[str, Any] = {
        "xling_mode": "multi_run_matched",
        "base_id": bid,
        "runs": run_metas,
        "target_enroll_lang": enroll_norm,
        "mel_coral_ot": any(bool(r.get("mel_coral_ot")) for r in run_metas),
        "mel_gmm_ot": any(bool(r.get("mel_gmm_ot")) for r in run_metas),
        "recommended_subharm_strength": round(rec_subh, 4),
    }
    if eff_tier == "hq":
        primary_lang = langs_present[0] if langs_present else "zh"
        src_ref = load_base_source_profile(bid, primary_lang, hq_packs_dir=hq_packs_dir)
        stitched, hq_stage_meta = _apply_hq_stage(
            stitched,
            events,
            tgt_prof,
            src_prof_ref=src_ref,
            strength=strength,
            seam_params=seam_params,
            timbre_field=timbre_field,
            hq_refine_cfg=hq_refine_cfg,
            hq_packs_dir=hq_packs_dir,
        )
        out_meta = {**out_meta, **hq_stage_meta}

    return stitched, eff_phasor, out_meta
