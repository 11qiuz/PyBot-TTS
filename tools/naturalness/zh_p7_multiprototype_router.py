"""Stage P7 Track 3B: Zero-ML Multi-Prototype Base Router & Low-Male Register Calibration."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import N_FFT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile_from_wavs,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.clone.xling_profile import XlingCloneConfig
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env
from exp_20_pybot_larynx.multilingual import renderer as _mr
from pybot_webui.engine import LarynxStudioEngine

from . import zh_nat_p6_bank as _p6b
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    OUT_ROOT as P6_OUT_ROOT,
    _bank_patches,
    _human_ref_acoustic_stats,
    _read_24k_pcm,
    _run_stage_b_controls,
    _score_zh_arms,
    _xling_override_patch,
    load_p6_zh_eval_texts,
)
from .zh_nat_p6_male_diag import _ceiling_override_patch, _skip_refine_hq_patch, _stage1_clone_patch
from .zh_nat_p6_male_v2 import BANK_NAME as MALE_V2_BANK
from .zh_nat_p6_studio_male import BANK_NAME as STUDIO_MALE_BANK, NEUVILLETTE_MANIFEST, audit_s_sh_separation
from .zh_p7_highorder_clone import OUT_ROOT as P7_OUT_ROOT, SRC_MALE_REF, _materialize_p7_refs
from .zh_p7_phase2_clone import (
    _P72ClonePatch,
    build_same_domain_source_stats,
    extract_contiguous_target_pool,
    fit_p72_pair_model,
)

_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_LTAS_MASK = (_FREQS >= 80.0) & (_FREQS <= 8000.0)

_REF_BROADCAST_SYL_RATE_HZ = 5.66
_REF_TARGET_BRI_DB = 5.20

# Weights & scales for deterministic 0.0 MB multi-prototype routing.
_DEFAULT_ROUTER_WEIGHTS: dict[str, float] = {
    "f0_st_scale": 3.0,
    "f0_w": 1.00,
    "formant_scale": 0.12,
    "formant_w": 0.60,
    "ltas_scale": 0.08,
    "ltas_w": 0.35,
}

BASE_PROTOTYPES: dict[str, dict[str, Any]] = {
    STUDIO_MALE_BANK: {
        "bank_name": STUDIO_MALE_BANK,
        "canon_base": "male",
        "base_policy": "male_s16",
        "register": "low_male",
        "default_f0_hz": 90.04,
        "default_formants_hz": (369.5, 1748.6, 2850.2),
        "default_syl_rate_hz": 4.983,
        "default_bri_db": 4.69,
        "ml_weights_mb": 0.0,
    },
    MALE_V2_BANK: {
        "bank_name": MALE_V2_BANK,
        "canon_base": "male",
        "base_policy": "male_s16",
        "register": "mid_male",
        "default_f0_hz": 139.10,
        "default_formants_hz": (434.7, 1658.1, 2797.1),
        "default_syl_rate_hz": 5.664,
        "default_bri_db": 5.32,
        "ml_weights_mb": 0.0,
    },
    "f5_zh_female_500": {
        "bank_name": "f5_zh_female_500",
        "canon_base": "sf",
        "base_policy": "female_sf",
        "register": "female",
        "default_f0_hz": 266.09,
        "default_formants_hz": (472.1, 2049.5, 3417.2),
        "default_syl_rate_hz": 5.360,
        "default_bri_db": 5.07,
        "ml_weights_mb": 0.0,
    },
}

_BANK_PROFILE_CACHE: dict[tuple[str, str], VoiceCloneProfile] = {}


def _load_bank_profile(bank_name: str, out_root: Path) -> VoiceCloneProfile | None:
    bdir = Path(out_root) / bank_name
    prof_p = bdir / f"{bank_name}_zh_profile.json"
    kb_p = bdir / f"knowledge_{bank_name}.npz"
    if not (prof_p.is_file() and kb_p.is_file()):
        return None
    key = (str(out_root.resolve()), bank_name)
    cached = _BANK_PROFILE_CACHE.get(key)
    if cached is not None:
        return cached
    prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
    _BANK_PROFILE_CACHE[key] = prof
    return prof


def _compute_base_rate_and_clarity(
    syl_rate_hz: float,
    bri_db: float,
    *,
    same_domain_voiced: bool = True,
) -> tuple[float, float, float]:
    """Derive base-only rate & clarity normalization (`rate_comp`, `voiced_pres_np`, `uv_crisp_np`)."""
    sr = float(syl_rate_hz) if math.isfinite(syl_rate_hz) and syl_rate_hz > 1.0 else _REF_BROADCAST_SYL_RATE_HZ
    raw_ratio = _REF_BROADCAST_SYL_RATE_HZ / sr
    rate_comp = round(float(np.clip(raw_ratio, 1.0, 1.14)), 4) if raw_ratio > 1.07 else 1.0

    bri = float(bri_db) if math.isfinite(bri_db) else _REF_TARGET_BRI_DB
    if bri < 4.85:
        if same_domain_voiced:
            # Same-domain 3A/P7.2 already matches target voiced LTAS via H_voc: zero voiced drift, gentle UV crispness.
            presence_np = 0.0
            uv_crisp_np = round(float(np.clip(0.16 * (_REF_TARGET_BRI_DB - bri), 0.0, 0.08)), 4)
        else:
            presence_np = round(float(np.clip(0.35 * (_REF_TARGET_BRI_DB - bri), 0.0, 0.22)), 4)
            uv_crisp_np = 0.0
    else:
        presence_np = 0.0
        uv_crisp_np = 0.0
    return rate_comp, presence_np, uv_crisp_np


def _voiced_env_from_profile(prof: Any) -> np.ndarray | None:
    ceps = getattr(prof, "voiced_ceps_q32", None)
    if not ceps:
        return None
    arr = np.asarray(ceps, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    env = cep_to_log_env(arr[None, :], n_bins=len(_FREQS))[0]
    return normalize_env_shared_band(env[None, :], _FREQS)[0]


def _extract_formants(prof: Any, fallback: tuple[float, float, float] | None = None) -> tuple[float, float, float] | None:
    f1 = float(getattr(prof, "f1_median_hz", 0.0) or 0.0)
    f2 = float(getattr(prof, "f2_median_hz", 0.0) or 0.0)
    f3 = float(getattr(prof, "f3_median_hz", 0.0) or 0.0)
    if all(math.isfinite(x) and x > 50.0 for x in (f1, f2, f3)):
        return (f1, f2, f3)
    return fallback


class _RateClarityPatch:
    """Reusable context manager normalizing slow base cadence & consonant clarity without breaking Stage B."""

    def __init__(
        self,
        rate_comp: float = 1.0,
        post_presence_np: float = 0.0,
        *,
        uv_crisp_np: float = 0.0,
    ) -> None:
        self.rate_comp = float(rate_comp)
        self.post_presence_np = float(post_presence_np)
        self.uv_crisp_np = float(uv_crisp_np)
        self._p_build: Any = None
        self._p_synth: Any = None

    def __enter__(self) -> _RateClarityPatch:
        real_build = _mr.build_multilingual_native_utterance
        real_synth = _mr.synthesize_larynx_v2
        rate_comp = self.rate_comp
        post_presence_np = self.post_presence_np
        uv_crisp_np = self.uv_crisp_np

        # Optional voiced presence (0.0 by default when paired with same-domain 3A/P7.2).
        pres_curve = post_presence_np * np.exp(-0.5 * ((np.log2(np.maximum(_FREQS, 80.0) / 2300.0)) / 0.55) ** 2)
        pres_curve *= np.where(_FREQS < 500.0, 0.0, np.clip((_FREQS - 500.0) / 350.0, 0.0, 1.0))
        pres_curve *= np.where(_FREQS > 4800.0, np.clip(1.0 - (_FREQS - 4800.0) / 1000.0, 0.0, 1.0), 1.0)

        # Gentle active-unvoiced burst crispness shelf (2.0-8.2 kHz); keeps `s` (~7.8 kHz) >= +3.5 kHz above `ʂ` (~4.2 kHz).
        uv_curve = uv_crisp_np * np.clip((_FREQS - 1600.0) / 3200.0, 0.0, 1.0) * np.where(
            _FREQS > 8400.0, np.clip(1.0 - (_FREQS - 8400.0) / 2000.0, 0.0, 1.0), 1.0
        )

        def _wrapped_build(*args: Any, **kwargs: Any) -> Any:
            cr = kwargs.get("clone_rate", None)
            params = kwargs.get("params", None)
            eff_cr = bool(cr) if cr is not None else bool(getattr(params, "clone_rate", False))
            if (not eff_cr) and abs(rate_comp - 1.0) > 1e-4:
                if params is not None and hasattr(params, "speed"):
                    try:
                        kwargs["params"] = replace(params, speed=float(params.speed) * rate_comp)
                    except TypeError:
                        import copy

                        p_copy = copy.copy(params)
                        setattr(p_copy, "speed", float(params.speed) * rate_comp)
                        kwargs["params"] = p_copy
                else:
                    kwargs["speed"] = float(kwargs.get("speed", 1.0)) * rate_comp
            return real_build(*args, **kwargs)

        def _wrapped_synth(ctrl: Any, *args: Any, **kwargs: Any) -> Any:
            if abs(post_presence_np) <= 1e-4 and abs(uv_crisp_np) <= 1e-4:
                return real_synth(ctrl, *args, **kwargs)
            voiced = np.asarray(ctrl.voiced, dtype=bool)
            vm = voiced & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
            log_env = np.asarray(ctrl.log_env, dtype=np.float64)
            # Active unvoiced frames strictly exclude silence (`log_env` ~ -16.0)
            uv_active = (~voiced) & (np.max(log_env[:, 8:], axis=1) > -11.5)
            out_env = log_env
            changed = False
            if abs(post_presence_np) > 1e-4 and np.any(vm):
                out_env = out_env.copy()
                out_env[vm] = np.clip(out_env[vm] + pres_curve[None, :], -16.0, 5.0)
                changed = True
            if abs(uv_crisp_np) > 1e-4 and np.any(uv_active):
                if not changed:
                    out_env = out_env.copy()
                out_env[uv_active] = np.clip(out_env[uv_active] + uv_curve[None, :], -16.0, 5.0)
                changed = True
            if changed:
                return real_synth(replace(ctrl, log_env=out_env), *args, **kwargs)
            return real_synth(ctrl, *args, **kwargs)

        self._p_build = patch.object(_mr, "build_multilingual_native_utterance", _wrapped_build)
        self._p_synth = patch.object(_mr, "synthesize_larynx_v2", _wrapped_synth)
        self._p_build.__enter__()
        self._p_synth.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        r2 = self._p_synth.__exit__(exc_type, exc, tb) if self._p_synth is not None else False
        r1 = self._p_build.__exit__(exc_type, exc, tb) if self._p_build is not None else False
        self._p_build = None
        self._p_synth = None
        return bool(r1 or r2)


def select_best_base_prototype(
    tgt_prof: VoiceCloneProfile,
    *,
    out_root: Path = P6_OUT_ROOT,
    weights: dict[str, float] | None = None,
    same_domain_voiced: bool = True,
) -> dict[str, Any]:
    """Deterministically route `tgt_prof` to the nearest `0.0 MB` Mandarin prototype by F0 + F1-F3 + LTAS."""
    w = {**_DEFAULT_ROUTER_WEIGHTS, **(weights or {})}
    tgt_f0 = float(getattr(tgt_prof, "f0_median_hz", 0.0) or 0.0)
    tgt_forms = _extract_formants(tgt_prof)
    tgt_env = _voiced_env_from_profile(tgt_prof)

    # Check which prototypes are actually materialized on disk under out_root.
    avail_profiles: dict[str, VoiceCloneProfile | None] = {}
    for bank_name in BASE_PROTOTYPES:
        bp = _load_bank_profile(bank_name, out_root)
        if bp is not None:
            avail_profiles[bank_name] = bp

    # Fall back to all registered prototypes with static metadata if out_root has none (e.g., isolated unit tests).
    candidates = list(avail_profiles.keys()) if avail_profiles else list(BASE_PROTOTYPES.keys())

    distances: dict[str, dict[str, float]] = {}
    ranked: list[tuple[float, str, float, float, float]] = []

    for bank_name in sorted(candidates):
        spec = BASE_PROTOTYPES[bank_name]
        bp = avail_profiles.get(bank_name)
        base_f0 = float(bp.f0_median_hz) if bp is not None else float(spec["default_f0_hz"])
        base_forms = _extract_formants(bp, spec["default_formants_hz"]) if bp is not None else spec["default_formants_hz"]
        base_syl = float(bp.syllable_rate_hz) if bp is not None else float(spec["default_syl_rate_hz"])
        base_bri = float(bp.bri_formant_sharp_db) if bp is not None else float(spec["default_bri_db"])
        base_env = _voiced_env_from_profile(bp) if bp is not None else None

        if math.isfinite(tgt_f0) and tgt_f0 > 20.0 and math.isfinite(base_f0) and base_f0 > 20.0:
            f0_st = abs(12.0 * math.log2(tgt_f0 / base_f0))
        else:
            f0_st = 0.0

        if tgt_forms is not None and base_forms is not None:
            form_rmse = float(
                np.sqrt(np.mean((np.log(np.asarray(tgt_forms, dtype=np.float64)) - np.log(np.asarray(base_forms, dtype=np.float64))) ** 2))
            )
        else:
            form_rmse = 0.0

        if tgt_env is not None and base_env is not None:
            tv = tgt_env[_LTAS_MASK]
            bv = base_env[_LTAS_MASK]
            denom = float(np.linalg.norm(tv) * np.linalg.norm(bv))
            ltas_cos = float(np.clip(np.dot(tv, bv) / max(denom, 1e-12), -1.0, 1.0))
            ltas_dist = 1.0 - ltas_cos
        else:
            ltas_cos = 1.0
            ltas_dist = 0.0

        total = (
            float(w["f0_w"]) * (f0_st / float(w["f0_st_scale"]))
            + float(w["formant_w"]) * (form_rmse / float(w["formant_scale"]))
            + float(w["ltas_w"]) * (ltas_dist / float(w["ltas_scale"]))
        )
        rate_comp, presence_np, uv_crisp_np = _compute_base_rate_and_clarity(
            base_syl, base_bri, same_domain_voiced=same_domain_voiced
        )
        distances[bank_name] = {
            "total": round(float(total), 6),
            "f0_st": round(float(f0_st), 4),
            "formant_log_rmse": round(float(form_rmse), 6),
            "ltas_cos": round(float(ltas_cos), 6),
            "ltas_cos_dist": round(float(ltas_dist), 6),
            "base_f0_hz": round(float(base_f0), 2),
            "base_syl_rate_hz": round(float(base_syl), 3),
        }
        ranked.append((float(total), bank_name, rate_comp, presence_np, uv_crisp_np))

    ranked.sort(key=lambda item: (item[0], item[1]))
    best_total, best_bank, rate_comp, presence_np, uv_crisp_np = ranked[0]
    best_spec = BASE_PROTOTYPES[best_bank]
    return {
        "bank_name": best_bank,
        "canon_base": best_spec["canon_base"],
        "base_policy": best_spec["base_policy"],
        "rate_comp": float(rate_comp),
        "presence_np": float(presence_np),
        "uv_crisp_np": float(uv_crisp_np),
        "score": round(float(best_total), 6),
        "distances": distances,
        "overridden": False,
    }


def get_routed_base_patches(
    tgt_prof: VoiceCloneProfile,
    *,
    bank_override: str | None = None,
    p6_out_root: Path = P6_OUT_ROOT,
    p7_out_root: Path = P7_OUT_ROOT,
    same_domain_voiced: bool = True,
    rate_comp_override: float | None = None,
    voiced_presence_np: float | None = None,
    uv_crisp_np: float | None = None,
) -> tuple[dict[str, Any], list[Any], dict[str, Any]]:
    """Return `(routing_info, patches, src_stats)` for the routed (or overridden) `0.0 MB` base prototype."""
    routing = select_best_base_prototype(tgt_prof, out_root=p6_out_root, same_domain_voiced=same_domain_voiced)
    if bank_override is not None:
        if bank_override not in BASE_PROTOTYPES:
            raise ValueError(f"Unknown base prototype {bank_override!r}; expected one of {tuple(BASE_PROTOTYPES)}")
        ov_spec = BASE_PROTOTYPES[bank_override]
        bp = _load_bank_profile(bank_override, p6_out_root)
        base_syl = float(bp.syllable_rate_hz) if bp is not None else float(ov_spec["default_syl_rate_hz"])
        base_bri = float(bp.bri_formant_sharp_db) if bp is not None else float(ov_spec["default_bri_db"])
        rate_comp, presence_np, uv_crisp = _compute_base_rate_and_clarity(
            base_syl, base_bri, same_domain_voiced=same_domain_voiced
        )
        ov_dist = routing["distances"].get(bank_override, {}).get("total", 0.0)
        routing = {
            **routing,
            "bank_name": bank_override,
            "canon_base": ov_spec["canon_base"],
            "base_policy": ov_spec["base_policy"],
            "rate_comp": float(rate_comp),
            "presence_np": float(presence_np),
            "uv_crisp_np": float(uv_crisp),
            "score": float(ov_dist),
            "overridden": True,
        }

    eff_rate = float(rate_comp_override) if rate_comp_override is not None else float(routing["rate_comp"])
    eff_v_pres = float(voiced_presence_np) if voiced_presence_np is not None else float(routing["presence_np"])
    eff_uv_crisp = float(uv_crisp_np) if uv_crisp_np is not None else float(routing["uv_crisp_np"])
    if rate_comp_override is not None or voiced_presence_np is not None or uv_crisp_np is not None:
        routing = {**routing, "rate_comp": eff_rate, "presence_np": eff_v_pres, "uv_crisp_np": eff_uv_crisp}

    bank_name = str(routing["bank_name"])
    canon_base = str(routing["canon_base"])
    patches: list[Any] = list(_bank_patches(p6_out_root, bank_name, canon_base))
    if abs(eff_rate - 1.0) > 1e-4 or abs(eff_v_pres) > 1e-4 or abs(eff_uv_crisp) > 1e-4:
        patches.append(_RateClarityPatch(rate_comp=eff_rate, post_presence_np=eff_v_pres, uv_crisp_np=eff_uv_crisp))

    src_stats = build_same_domain_source_stats(bank_name, out_root=p7_out_root)
    return routing, patches, src_stats


def _coral_hi_patches(base_patches: list[Any]) -> list[Any]:
    cfg_no_coral = XlingCloneConfig(mel_coral_ot=False)
    return [
        *base_patches,
        _ceiling_override_patch({"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60, "coral_gap_sharpen": 1.10, "coral_cep_contrast_w": 0.50}),
        _stage1_clone_patch(apply_husky_bap=True),
        _xling_override_patch(cfg=cfg_no_coral),
        _skip_refine_hq_patch(),
    ]


def eval_routed_welt_ablation(*, out_root: Path = P7_OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run Track 3B routing verification + fast `ZH_DEV10` `welt` comparison + Stage B `8/8` check."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_p7_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p7_ssb0073", profile_id="p7_eval_ssb0073")
    ssb5_prof = extract_clone_profile_from_wavs(ref_map["ssb0005"], name="p7_ssb0005", profile_id="p7_eval_ssb0005")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[ssb5_prof.profile_id] = ssb5_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
        sparkle_prof = eng._clone_profiles["hsr_sparkle_zh"]

    target_profs = {
        "welt": welt_prof,
        "ssb0073": ssb73_prof,
        "sparkle": sparkle_prof,
        "ssb0005": ssb5_prof,
    }
    routing_table = {sp: select_best_base_prototype(tp, out_root=P6_OUT_ROOT) for sp, tp in target_profs.items()}

    _, v2_patches, src_v2 = get_routed_base_patches(welt_prof, bank_override=MALE_V2_BANK, p6_out_root=P6_OUT_ROOT, p7_out_root=out_root)
    rt_info, st_patches, src_st = get_routed_base_patches(welt_prof, p6_out_root=P6_OUT_ROOT, p7_out_root=out_root)
    if rt_info["bank_name"] != STUDIO_MALE_BANK:
        raise RuntimeError(f"Expected welt to route to {STUDIO_MALE_BANK}, got {rt_info}")

    welt_wavs = [_read_24k_pcm(p)[0] for p in ref_map["welt"]]
    welt_pool = extract_contiguous_target_pool(welt_wavs, welt_prof)
    pm_v2 = fit_p72_pair_model(src_v2, welt_pool)
    pm_st = fit_p72_pair_model(src_st, welt_pool)

    arms: list[dict[str, Any]] = [
        {"speaker": "welt", "foil": "ssb0073", "arm": "v2_p6_v2_coral_hi", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "hq", "patches": _coral_hi_patches(v2_patches), "base_bank": MALE_V2_BANK},
        {"speaker": "welt", "foil": "ssb0073", "arm": "v2_p72_a4", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "realtime", "patches": [*v2_patches, _P72ClonePatch(pm_v2, mode="p72_a4_class12_cep64_viterbi")], "base_bank": MALE_V2_BANK},
        {"speaker": "welt", "foil": "ssb0073", "arm": "v2_p72_a5", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "realtime", "patches": [*v2_patches, _P72ClonePatch(pm_v2, mode="p72_a5_class12_strong_viterbi")], "base_bank": MALE_V2_BANK},
        {"speaker": "welt", "foil": "ssb0073", "arm": "routed_p6_v2_coral_hi", "mode": "s13", "pid": "hsr_welt_zh", "policy": rt_info["base_policy"], "quality_tier": "hq", "patches": _coral_hi_patches(st_patches), "base_bank": STUDIO_MALE_BANK},
        {"speaker": "welt", "foil": "ssb0073", "arm": "routed_p72_a4", "mode": "s13", "pid": "hsr_welt_zh", "policy": rt_info["base_policy"], "quality_tier": "realtime", "patches": [*st_patches, _P72ClonePatch(pm_st, mode="p72_a4_class12_cep64_viterbi")], "base_bank": STUDIO_MALE_BANK},
        {"speaker": "welt", "foil": "ssb0073", "arm": "routed_p72_a5", "mode": "s13", "pid": "hsr_welt_zh", "policy": rt_info["base_policy"], "quality_tier": "realtime", "patches": [*st_patches, _P72ClonePatch(pm_st, mode="p72_a5_class12_strong_viterbi")], "base_bank": STUDIO_MALE_BANK},
    ]

    captured_w16: list[np.ndarray] = []
    real_to_16k = _p6b._to_16k

    def _cap_to_16k(w24: np.ndarray) -> np.ndarray:
        w16 = real_to_16k(w24)
        captured_w16.append(w16)
        return w16

    with patch.object(_p6b, "_to_16k", _cap_to_16k):
        scored, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)

    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

        jm = JudgeModels(load_asr=False)
        emb_v2 = jm.embed(load_audio_16k_mono(SRC_MALE_REF))
        neu_m = read_json(NEUVILLETTE_MANIFEST)
        neu_paths = [Path(u["path"]) for u in neu_m.get("utterances", [])[:6] if Path(u["path"]).is_file()]
        emb_st = np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in neu_paths], axis=0), axis=0)
        emb_st = emb_st / max(float(np.linalg.norm(emb_st)), 1e-12)

        n_utt = len(dev10)
        for idx_a, spec in enumerate(arms):
            key = f"{spec['speaker']}/{spec['arm']}"
            row = scored[key]
            sl = captured_w16[idx_a * n_utt : (idx_a + 1) * n_utt]
            src_emb = emb_v2 if spec["base_bank"] == MALE_V2_BANK else emb_st
            ss_own = float(np.mean([float(np.dot(jm.embed(w16), src_emb)) for w16 in sl]))
            ss_v2 = float(np.mean([float(np.dot(jm.embed(w16), emb_v2)) for w16 in sl]))
            row["sim_src_base"] = round(ss_own, 4)
            row["sim_src_v2"] = round(ss_v2, 4)
            row["margin_src"] = round(float(row.get("sim_target", 0.0)) - ss_own, 4)
            row["duration_total_s"] = round(sum(len(w16) for w16 in sl) / 16000.0, 2)

    controls = _run_stage_b_controls(
        eng,
        welt_prof,
        base_policy=rt_info["base_policy"],
        patches=[*st_patches, _P72ClonePatch(pm_st, mode="p72_a4_class12_cep64_viterbi")],
    )
    if not controls["all_ok"]:
        raise RuntimeError(f"Stage B controls FAILED for routed {STUDIO_MALE_BANK}: {controls}")

    s_sh_audits = {
        b: audit_s_sh_separation(P6_OUT_ROOT / b / f"knowledge_{b}.npz", min_delta_hz=1800.0)
        for b in BASE_PROTOTYPES
    }
    if not all(a["passed"] for a in s_sh_audits.values()):
        raise RuntimeError(f"s vs sh gate FAILED: {s_sh_audits}")

    doc = {
        "schema": "zh-nat-p7-3b-router-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "routing_table": routing_table,
        "s_sh_audits": s_sh_audits,
        "controls_welt_routed_p72_a4": controls,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored,
    }
    write_json(out_root / "p7_3b_router_ablation.json", doc)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P7 Track 3B Multi-Prototype Router & Low-Male Calibration.")
    ap.add_argument("--out-root", type=Path, default=P7_OUT_ROOT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    doc = eval_routed_welt_ablation(out_root=args.out_root, skip_judge=args.skip_judge)
    print("Routing Table:")
    for sp, info in doc["routing_table"].items():
        print(
            f"  {sp:8s} -> {info['bank_name']:20s} "
            f"(rate_comp={info['rate_comp']}, presence_np={info['presence_np']}, uv_crisp_np={info['uv_crisp_np']}, score={info['score']})"
        )
    print("Controls:", doc["controls_welt_routed_p72_a4"])
    for k, r in doc["arms"].items():
        print(
            f"  {k:28s} | dur={r.get('duration_total_s', '-')}s | CER={r.get('cer', '-')} ({r.get('total_edits', '-')}) | "
            f"sim={r.get('sim_target', '-')} | src_base={r.get('sim_src_base', '-')} | mar_src={r.get('margin_src', '-')}"
        )


if __name__ == "__main__":
    main()
