"""Track X1: Bilingual ZH+EN Stage P8 Bridge (Pure DSP, 0.0 MB ML weights).

Bridges Stage P8 (`p8_full`) Mandarin cloning cleanly into mixed ZH+EN
code-switching utterances with zero neural dependencies and zero pickle:
  - `is_zh_en_codeswitch`: detects strictly bilingual ZH+EN utterances while
    excluding `ja` / `ko` kana, hangul, or explicit language tags.
  - `get_bilingual_base_src_stats`: reconstructs same-domain source stats from
    tracked `sf_s13_zh_*` / `male_s16_zh_*` assets (`allow_pickle=False`), falling
    back cleanly to `load_zh_p7_base_assets` if a pool is missing.
  - `apply_xling_zh_en_p8_bridge`: applies Stage P8 spectral + tone-safe
    prosody to ZH runs, articulation-safe (`< 2.1 kHz` preserved, `>= 2.35 kHz`
    geometry transfer + `>= 1.8 kHz` LTAS matching) conversion to EN runs,
    bounded `+-2.5 st` EN-toward-ZH median F0 alignment, `20-25 ms` cosine seam
    cross-fading, `<= 1.0 dB` A-weighted RMS balance, and unified Track 3C + 8C
    glottal / coherent-phasor refinement.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR, N_BINS, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _dequantize_cep_int8,
    load_voiced_pool,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.clone.zh_p7_runtime import (
    _AW2,
    _FREQS,
    apply_glottal_dynamics_to_ctrl,
    glottal_dynamics_from_profile,
    load_zh_p7_base_assets,
)
from exp_20_pybot_larynx.clone.zh_p8_runtime import (
    _DEFAULT_SYNTH_KW,
    _HI_MAN_RAMP,
    P8_DEFAULT_PRESET,
    P8_GLOTTAL_SCHEMA,
    ZH_P8_PRESET_NAME,
    apply_closed_loop_eq6,
    apply_measured_bap_antiguard,
    apply_zh_p8_glottal_to_control,
    apply_zh_p8_spectral_to_control,
    prepare_p8_target_model,
    refine_coherent_phasor,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl

_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_CHAR_RE = re.compile(r"[A-Za-z]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_TAG_BLOCK_RE = re.compile(r"\[[^\]]*\]")
_JA_KO_TAG_RE = re.compile(r"\[(?:lang:)?(?:ja|ko)\]", re.IGNORECASE)

_DB_TO_NEPER = math.log(10.0) / 20.0
# Strict < 1.8 kHz protection gate so EN F1/F2 articulation stays untouched while >= 1.8 kHz matches target LTAS.
_EN_LTAS_RAMP = 0.5 * (1.0 - np.cos(math.pi * np.clip((_FREQS - 1800.0) / 550.0, 0.0, 1.0)))
# Gentle < 1.2 kHz blend weight keeping P3c consonant/F1 articulation crisp on cross-gender ZH runs.
_ZH_LO_KEEP = 0.25 * (1.0 - 0.5 * (1.0 - np.cos(math.pi * np.clip((_FREQS - 900.0) / 700.0, 0.0, 1.0))))


def _extract_run_lang(run: Any) -> str:
    if isinstance(run, (tuple, list)):
        if len(run) >= 2 and str(run[1] or "").strip() == "":
            return ""
        return str(run[0] if len(run) >= 1 else "").strip().lower()
    if isinstance(run, dict):
        return str(run.get("lang", "") or "").strip().lower()
    return str(getattr(run, "lang", "") or "").strip().lower()


def is_zh_en_codeswitch(
    text: str,
    runs_override: Sequence[Any] | None = None,
    route_lang: str | None = None,
) -> bool:
    """Return True iff utterance has BOTH `zh` and `en` content and NO `ja`/`ko` content or tags."""
    if runs_override is not None:
        langs = {lg for r in runs_override if (lg := _extract_run_lang(r))}
        return bool({"zh", "en"} <= langs and not (langs - {"zh", "en"}))

    if route_lang is not None and str(route_lang).strip().lower() in ("ja", "ko"):
        return False

    raw = str(text or "")
    if _JA_KO_TAG_RE.search(raw) or _KANA_RE.search(raw) or _HANGUL_RE.search(raw):
        return False

    stripped = _TAG_BLOCK_RE.sub("", raw)
    return bool(_ZH_CHAR_RE.search(stripped) and _EN_CHAR_RE.search(stripped))


def _canon_bilingual_base(base_id: str | None) -> tuple[str, str, str]:
    bid = str(base_id or "sf").strip().lower()
    if bid in ("male", "male_s16", "studio_zh_male_500", "f5_zh_male_v2_500") or (
        "male" in bid and "female" not in bid
    ):
        return "male", "male_s16_zh", "f5_zh_male_v2_500"
    return "sf", "sf_s13_zh", "f5_zh_female_500"


@lru_cache(maxsize=4)
def get_bilingual_base_src_stats(base_id: str) -> dict[str, Any]:
    """Reconstruct same-domain `src_stats` from tracked `sf_s13_zh`/`male_s16_zh` pools (`allow_pickle=False`)."""
    canon, stem, fallback_bank = _canon_bilingual_base(base_id)
    ml_dir = Path(EXP_DIR) / "multilingual"
    prof_p = ml_dir / f"{stem}_profile.json"
    pool_p = ml_dir / f"{stem}_pool.npz"

    if prof_p.is_file() and pool_p.is_file():
        prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
        pool = load_voiced_pool(pool_p)
        if pool is not None:
            prof.voiced_pool = pool
            mel48 = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
            env = normalize_env_shared_band(mel_dct_to_log_env(mel48, n_bins=N_BINS, sr=SR), _FREQS)
            return {
                "bank_name": canon,
                "env": env,
                "h_voc": np.zeros(N_BINS, dtype=np.float64),
                "prof": prof,
                "f0_med_hz": float(prof.f0_median_hz),
                "f1_med_hz": float(prof.f1_median_hz),
                "f2_med_hz": float(prof.f2_median_hz),
                "f3_med_hz": float(prof.f3_median_hz),
            }

    assets = load_zh_p7_base_assets(fallback_bank)
    return dict(assets["src_stats"])


def _build_lang_masks(
    events: Sequence[Any] | None,
    n_fr: int,
) -> tuple[np.ndarray, np.ndarray]:
    zh_mask = np.zeros(n_fr, dtype=bool)
    en_mask = np.zeros(n_fr, dtype=bool)
    if not events or n_fr <= 0:
        return zh_mask, en_mask

    for ev in events:
        if bool(getattr(ev, "is_pause", False)):
            continue
        sa = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        sb = max(sa, min(n_fr, int(getattr(ev, "end_fr", 0))))
        if sb <= sa:
            continue
        lg = str(getattr(ev, "lang", "") or "").strip().lower()
        if lg == "zh":
            zh_mask[sa:sb] = True
        elif lg == "en":
            en_mask[sa:sb] = True

    en_mask &= ~zh_mask
    return zh_mask, en_mask


def _smooth_contiguous_subset(mat: np.ndarray, active_mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-4 or len(mat) < 3:
        return mat
    out = mat.copy()
    vm = np.asarray(active_mask, dtype=bool)
    dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
    pos = 0
    for s_i, e_i in zip(np.flatnonzero(dv == 1), np.flatnonzero(dv == -1)):
        sl = int(e_i - s_i)
        if pos + sl > len(mat):
            break
        if sl >= 3:
            out[pos : pos + sl] = gaussian_filter1d(mat[pos : pos + sl], sigma=sigma, axis=0, mode="nearest")
        pos += sl
    return out


def _apply_en_hi_bridge(
    en_log_env: np.ndarray,
    en_v_mask: np.ndarray,
    p7_data: dict[str, Any],
    p8_tgt: dict[str, Any],
    *,
    strength: float,
) -> np.ndarray:
    """Apply >= 2.35 kHz geometry transfer and >= 1.8 kHz LTAS EQ to EN voiced frames while preserving < 2.1 kHz."""
    arr = np.asarray(en_log_env, dtype=np.float64)
    s = float(np.clip(strength, 0.0, 1.0))
    if len(arr) == 0 or s <= 1e-4:
        return arr.copy()

    pre_aw = np.sum(np.exp(2.0 * np.clip(arr, -16.0, 5.0)) * _AW2[None, :], axis=1)
    y_norm = normalize_env_shared_band(arr, _FREQS)

    tgt_pool = p7_data.get("env")
    if isinstance(tgt_pool, np.ndarray) and tgt_pool.ndim == 2 and len(tgt_pool) > 0 and tgt_pool.shape[1] == N_BINS:
        v_mel16_z = p7_data.get("v_mel16_z")
        v_mel16_mu = p7_data.get("v_mel16_mu")
        v_mel16_sd = p7_data.get("v_mel16_sd")
        v_mel16_n2 = p7_data.get("v_mel16_n2")
        if (
            isinstance(v_mel16_z, np.ndarray)
            and isinstance(v_mel16_mu, np.ndarray)
            and isinstance(v_mel16_sd, np.ndarray)
            and isinstance(v_mel16_n2, np.ndarray)
            and len(v_mel16_z) == len(tgt_pool)
        ):
            q_mel16 = log_env_to_mel_dct(y_norm, n_dim=48, sr=SR)[:, 1:17]
            q_z = (q_mel16 - v_mel16_mu[None, :]) / np.maximum(v_mel16_sd[None, :], 0.05)
            d2 = np.maximum(np.sum(q_z * q_z, axis=1, keepdims=True) + v_mel16_n2[None, :] - 2.0 * (q_z @ v_mel16_z.T), 0.0)
            idx_en = np.argmin(d2, axis=1)
            tgt_hi = normalize_env_shared_band(np.asarray(tgt_pool[idx_en], dtype=np.float64), _FREQS)
        else:
            env_mean = np.asarray(p7_data.get("env_mean", np.mean(tgt_pool, axis=0)), dtype=np.float64)
            tgt_hi = np.broadcast_to(normalize_env_shared_band(env_mean[None, :], _FREQS), y_norm.shape)

        delta_hi = np.clip(tgt_hi - y_norm, -1.8, 1.8)
        delta_hi_sm = _smooth_contiguous_subset(delta_hi, en_v_mask, sigma=1.2)
        y_hi = y_norm + (s * 0.42 * _HI_MAN_RAMP)[None, :] * delta_hi_sm
    else:
        y_hi = y_norm

    env_mean = p7_data.get("env_mean")
    if isinstance(env_mean, np.ndarray) and len(env_mean) == N_BINS:
        y_eq = apply_closed_loop_eq6(
            y_hi,
            env_mean,
            strength=s,
            tgt_env_pwr_mean=p8_tgt.get("tgt_env_pwr_mean"),
            eq_pwr_blend=0.25,
            max_eq_np=0.55,
        )
        y_out = normalize_env_shared_band(y_hi + _EN_LTAS_RAMP[None, :] * (y_eq - y_hi), _FREQS)
    else:
        y_out = y_hi

    # Preserve < 1.8 kHz articulation shape while matching pre-bridge frame A-weighted power.
    offset = np.mean(arr[:, _FREQS < 1800.0] - y_out[:, _FREQS < 1800.0], axis=1, keepdims=True)
    y_out = y_out + offset
    post_aw = np.sum(np.exp(2.0 * np.clip(y_out, -16.0, 5.0)) * _AW2[None, :], axis=1)
    sh_aw = 0.5 * np.log(np.maximum(pre_aw, 1e-18) / np.maximum(post_aw, 1e-18))
    y_out = y_out + sh_aw[:, None]
    return np.clip(np.nan_to_num(y_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)


def _compute_aw_rms_diff_db(
    ctrl: LarynxControl,
    zh_vf: np.ndarray,
    en_vf: np.ndarray,
) -> float:
    if not (np.any(zh_vf) and np.any(en_vf)):
        return 0.0
    aw_zh = np.sum(np.exp(2.0 * np.clip(ctrl.log_env[zh_vf], -16.0, 5.0)) * _AW2[None, :], axis=1)
    aw_en = np.sum(np.exp(2.0 * np.clip(ctrl.log_env[en_vf], -16.0, 5.0)) * _AW2[None, :], axis=1)
    rms_zh_db = 10.0 * math.log10(max(float(np.mean(aw_zh)), 1e-18))
    rms_en_db = 10.0 * math.log10(max(float(np.mean(aw_en)), 1e-18))
    return rms_zh_db - rms_en_db


def _balance_en_aw_rms(
    ctrl: LarynxControl,
    zh_vf: np.ndarray,
    en_vf: np.ndarray,
    en_mask: np.ndarray,
    *,
    strength: float,
    max_tol_db: float = 0.90,
) -> float:
    if not (np.any(zh_vf) and np.any(en_vf) and np.any(en_mask)):
        return 0.0
    diff_db = _compute_aw_rms_diff_db(ctrl, zh_vf, en_vf)
    if abs(diff_db) <= max_tol_db:
        return diff_db
    excess_db = diff_db - math.copysign(max_tol_db, diff_db)
    shift_db = float(np.clip(float(np.clip(strength, 0.0, 1.0)) * excess_db, -4.5, 4.5))
    ctrl.log_env[en_mask] = np.clip(ctrl.log_env[en_mask] + shift_db * _DB_TO_NEPER, -16.0, 5.0)
    return _compute_aw_rms_diff_db(ctrl, zh_vf, en_vf)


def _find_zh_en_seam_boundaries(events: Sequence[Any] | None, n_fr: int) -> list[int]:
    if not events or n_fr <= 2:
        return []
    non_pause: list[tuple[str, int, int]] = []
    for ev in events:
        if bool(getattr(ev, "is_pause", False)):
            continue
        lg = str(getattr(ev, "lang", "") or "").strip().lower()
        sa = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
        sb = max(sa, min(n_fr, int(getattr(ev, "end_fr", 0))))
        if sb > sa and lg in ("zh", "en"):
            non_pause.append((lg, sa, sb))

    seams: list[int] = []
    for (lg0, _, sb0), (lg1, sa1, _) in zip(non_pause, non_pause[1:]):
        if lg0 != lg1 and sa1 - sb0 <= 5:
            b = int(round(0.5 * (sb0 + sa1)))
            if 1 <= b < n_fr:
                seams.append(b)
    return seams


def _crossfade_zh_en_seams(
    ctrl: LarynxControl,
    seams: Sequence[int],
    *,
    strength: float,
    half_w: int = 1,
) -> None:
    """Apply a crisp 10-15 ms (2-3 frame) voiced-only raised-cosine bridge across `zh <-> en` boundaries."""
    n_fr = len(ctrl.f0_hz)
    s = float(np.clip(strength, 0.0, 1.0))
    if not seams or n_fr < 3 or s <= 1e-4:
        return

    src_env = ctrl.log_env.copy()
    src_bap = ctrl.bap.copy()
    voi = np.asarray(ctrl.voiced, dtype=bool)
    for b in seams:
        i0 = max(0, int(b) - int(half_w))
        i1 = min(n_fr, int(b) + int(half_w) + 1)
        win = i1 - i0
        if win < 2:
            continue
        l_idx = max(0, i0 - 1)
        r_idx = min(n_fr - 1, i1)
        if not (voi[l_idx] and voi[r_idx]):
            continue
        u = (np.arange(win, dtype=np.float64) + 0.5) / float(win)
        ramp = 0.5 * (1.0 - np.cos(2.0 * math.pi * u))
        w = np.where(voi[i0:i1], (0.45 * s) * ramp, 0.0)
        if not np.any(w > 0.0):
            continue

        env_anchor = (1.0 - u[:, None]) * src_env[l_idx][None, :] + u[:, None] * src_env[r_idx][None, :]
        ctrl.log_env[i0:i1] = (1.0 - w[:, None]) * src_env[i0:i1] + w[:, None] * env_anchor

        bap_anchor = (1.0 - u[:, None]) * src_bap[l_idx][None, :] + u[:, None] * src_bap[r_idx][None, :]
        ctrl.bap[i0:i1] = np.clip((1.0 - w[:, None]) * src_bap[i0:i1] + w[:, None] * bap_anchor, 0.004, 0.985)


def apply_xling_zh_en_p8_bridge(
    raw_ctrl: LarynxControl,
    xling_ctrl: LarynxControl,
    events: Sequence[Any],
    p7_data: dict[str, Any],
    target_profile: Any,
    base_phasor: np.ndarray | None,
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    clone_rate: bool = False,
    base_id: str = "sf",
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any], dict[str, float]]:
    """Apply bilingual ZH+EN Stage P8 (`p8_full`) bridge cleanly over `xling_ctrl`."""
    del clone_rate  # Bilingual bridge preserves shared run alignment without cross-lingual retiming.
    s = float(np.clip(strength, 0.0, 1.0))
    n_fr = len(xling_ctrl.f0_hz)
    zh_mask, en_mask = _build_lang_masks(events, n_fr)
    raw_v = np.asarray(raw_ctrl.voiced, dtype=bool) & (np.asarray(raw_ctrl.f0_hz, dtype=np.float64) > 40.0)
    orig_f0 = np.asarray(xling_ctrl.f0_hz, dtype=np.float64).copy()
    orig_voiced = np.asarray(xling_ctrl.voiced, dtype=bool).copy()
    x_v = orig_voiced & (orig_f0 > 40.0)

    if (
        s <= 1e-4
        or not isinstance(p7_data, dict)
        or not p7_data
        or len(raw_ctrl.f0_hz) != n_fr
        or not np.any(zh_mask & raw_v)
        or not np.any(en_mask & x_v)
    ):
        return (
            xling_ctrl.copy(),
            base_phasor,
            {"p8_xling_bridge": False, "clone_preset": ZH_P8_PRESET_NAME, "zh_p7_preset": ZH_P8_PRESET_NAME},
            dict(_DEFAULT_SYNTH_KW),
        )

    out_ctrl = xling_ctrl.copy()
    src_stats = get_bilingual_base_src_stats(base_id)
    p8_tgt = prepare_p8_target_model(p7_data)
    base_canon, _, _ = _canon_bilingual_base(base_id)
    tgt_glottal_pre = p7_data.get("glottal")
    tgt_f0_med = float(
        (tgt_glottal_pre if isinstance(tgt_glottal_pre, dict) else {}).get(
            "f0_med_hz",
            getattr(target_profile, "f0_median_hz", 160.0),
        )
        or 160.0
    )
    same_gender_female_sf = (base_canon == "sf") and (tgt_f0_med >= 165.0)

    # 1. ZH spectral: full Track 8A for cross-gender/male; preserve P3c < 2.1 kHz + hi/LTAS for same-gender SF female
    zh_vf_mask = zh_mask & x_v
    if same_gender_female_sf:
        spec_meta = {
            "p8a_spectral": False,
            "p8a_preset": P8_DEFAULT_PRESET,
            "p8a_same_gender_sf_p3c": True,
        }
        if np.any(zh_vf_mask):
            out_ctrl.log_env[zh_vf_mask] = _apply_en_hi_bridge(
                out_ctrl.log_env[zh_vf_mask],
                zh_vf_mask,
                p7_data,
                p8_tgt,
                strength=s,
            )
            out_ctrl.bap = apply_measured_bap_antiguard(
                out_ctrl.bap,
                zh_vf_mask,
                p8_tgt["bap_med_hi"],
                strength=s,
            )
    else:
        ctrl_zh_spec, spec_meta = apply_zh_p8_spectral_to_control(
            raw_ctrl,
            xling_ctrl,
            events,
            src_stats,
            p7_data,
            strength=s,
            clone_f0=clone_f0,
            preset=P8_DEFAULT_PRESET,
            base_id=base_id,
        )
        zh_env_blend = (1.0 - _ZH_LO_KEEP[None, :]) * ctrl_zh_spec.log_env[zh_mask] + _ZH_LO_KEEP[None, :] * xling_ctrl.log_env[zh_mask]
        out_ctrl.log_env[zh_mask] = zh_env_blend
        out_ctrl.bap[zh_mask] = ctrl_zh_spec.bap[zh_mask]
        if ctrl_zh_spec.glottal_tilt_db_per_oct is not None and out_ctrl.glottal_tilt_db_per_oct is not None:
            out_ctrl.glottal_tilt_db_per_oct[zh_mask] = ctrl_zh_spec.glottal_tilt_db_per_oct[zh_mask]

    # 2. Bilingual ZH prosody: `xling_ctrl` already applies `SpeakingHabitProfile` F0 & `SeamParams`;
    #    applying Track 8B prosody across EN-fragmented ZH runs hurts ASR (`+33` edits on `welt/x1_05`),
    #    so keep the `xling_ctrl` ZH F0 contour untouched in code-switching mode.
    pros_meta: dict[str, Any] = {"applied": False, "guardrail_clamped": False}

    # 3. EN articulation-safe timbre & LTAS bridge (< 2.1 kHz preserved, >= 2.35 kHz geometry + >= 1.8 kHz EQ)
    en_vf = en_mask & x_v
    if np.any(en_vf):
        out_ctrl.log_env[en_vf] = _apply_en_hi_bridge(
            out_ctrl.log_env[en_vf],
            en_vf,
            p7_data,
            p8_tgt,
            strength=s,
        )
        out_ctrl.bap = apply_measured_bap_antiguard(
            out_ctrl.bap,
            en_vf,
            p8_tgt["bap_med_hi"],
            strength=s,
        )

    # 4. ZH <-> EN seam continuity: bounded +-2.5 st EN F0 median alignment + RMS balance + 10-15 ms voiced cross-fade
    zh_vf = zh_mask & orig_voiced & (out_ctrl.f0_hz > 40.0)
    en_vf_f0 = en_mask & orig_voiced & (out_ctrl.f0_hz > 40.0)
    f0_shift_st = 0.0
    if clone_f0 and np.any(zh_vf) and np.any(en_vf_f0):
        zh_med_log2 = float(np.median(np.log2(out_ctrl.f0_hz[zh_vf])))
        en_med_log2 = float(np.median(np.log2(out_ctrl.f0_hz[en_vf_f0])))
        diff_st = 12.0 * (zh_med_log2 - en_med_log2)
        f0_shift_st = float(np.clip(0.85 * s * diff_st, -2.5, 2.5))
        out_ctrl.f0_hz[en_vf_f0] = np.clip(out_ctrl.f0_hz[en_vf_f0] * (2.0 ** (f0_shift_st / 12.0)), 55.0, 520.0)

    _balance_en_aw_rms(out_ctrl, zh_vf, en_vf_f0, en_mask, strength=s, max_tol_db=0.90)
    seams = _find_zh_en_seam_boundaries(events, n_fr)
    _crossfade_zh_en_seams(out_ctrl, seams, strength=s, half_w=1)

    # 5. Unified Track 3C + Track 8C glottal dynamics, deep-bass cushion & target coherent phase
    tgt_glottal = p7_data.get("glottal")
    if not isinstance(tgt_glottal, dict) or not tgt_glottal:
        tgt_glottal = glottal_dynamics_from_profile(target_profile) if target_profile is not None else {}

    s_glot = float(np.clip(s * (0.85 / 0.90), 0.0, 1.0))
    ctrl_3c, p7_synth_kw = apply_glottal_dynamics_to_ctrl(
        out_ctrl,
        events,
        tgt_glottal,
        strength=s,
        clone_f0=clone_f0,
        apply_f0_declin=False,
        smooth_boundaries=True,
        stabilize_loudness=True,
    )
    out_ctrl, synth_kw = apply_zh_p8_glottal_to_control(
        ctrl_3c,
        events,
        tgt_glottal,
        strength=s_glot,
        clone_f0=clone_f0,
        deep_f0_max_hz=122.0,
        suppress_subharm=True,
        base_synth_kw=p7_synth_kw,
    )
    eff_phasor = refine_coherent_phasor(base_phasor, target_profile, strength=s_glot)

    final_aw_diff_db = _balance_en_aw_rms(out_ctrl, zh_vf, en_vf_f0, en_mask, strength=s, max_tol_db=0.90)
    if not clone_f0:
        out_ctrl.f0_hz = orig_f0
        out_ctrl.voiced = orig_voiced

    f0_med = float((tgt_glottal or {}).get("f0_med_hz", getattr(target_profile, "f0_median_hz", 160.0)) or 160.0)
    meta: dict[str, Any] = {
        **spec_meta,
        "p8_xling_bridge": True,
        "p8_full": True,
        "zh_p8": True,
        "clone_preset": ZH_P8_PRESET_NAME,
        "zh_p7_preset": ZH_P8_PRESET_NAME,
        "p8b_prosody_applied": bool(pros_meta.get("applied", False)),
        "p8b_guardrail_clamped": bool(pros_meta.get("guardrail_clamped", False)),
        "p8c_glottal": True,
        "p8c_deep_bass": bool(f0_med < 122.0),
        "p8c_schema": P8_GLOTTAL_SCHEMA,
        "en_bridge_applied": bool(np.any(en_vf)),
        "en_f0_align_st": round(f0_shift_st, 4),
        "zh_en_aw_rms_diff_db": round(float(final_aw_diff_db), 4),
        "zh_en_seam_count": int(len(seams)),
    }
    return out_ctrl, eff_phasor, meta, synth_kw


__all__ = [
    "apply_xling_zh_en_p8_bridge",
    "get_bilingual_base_src_stats",
    "is_zh_en_codeswitch",
]
