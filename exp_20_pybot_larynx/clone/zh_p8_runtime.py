"""Stage P8 Production Runtime Facade (`p8_full`, 0.0 MB ML weights, zero-pickle).

Orchestrates the decoupled Stage P8 submodules (`zh_p8_timbre`, `zh_p8_prosody`,
`zh_p8_glottal`) via `apply_zh_p8_full_pipeline` and re-exports all public symbols.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx.clone.zh_p7_runtime import (
    apply_glottal_dynamics_to_ctrl,
    glottal_dynamics_from_profile,
    soft_limit_crest,
)
from exp_20_pybot_larynx.clone.zh_p8_glottal import (
    _DEFAULT_SYNTH_KW,
    P8_GLOTTAL_SCHEMA,
    apply_zh_p8_glottal_to_control,
    refine_coherent_phasor,
    smooth_voiced_interpulse_cushion,
)
from exp_20_pybot_larynx.clone.zh_p8_prosody import (
    apply_zh_p8_prosody_to_control,
    extract_zh_p8_prosody,
    p8_prosody_from_json_bytes,
    p8_prosody_to_json_bytes,
    zh_p8_prosody_from_profile,
)
from exp_20_pybot_larynx.clone.zh_p8_timbre import (
    _HI_MAN_RAMP,
    _P8_CFG,
    NASAL_BACK_ID,
    NASAL_FRONT_ID,
    N_P8_CLASSES,
    P8_DEFAULT_PRESET,
    P8_PHONE_CLASSES,
    P8_SPECTRAL_PRESETS,
    _apply_p8_spectral_core,
    _resolve_adaptive_var_w,
    align_events_to_p8_buckets,
    apply_binwise_variance_restore,
    apply_closed_loop_eq6,
    apply_measured_bap_antiguard,
    apply_zh_p8_spectral_to_control,
    compute_articulation_lo_mask,
    compute_delta_cep_contiguous,
    compute_measured_tilt_bias,
    ipa_to_p8_class,
    prepare_p8_target_model,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl

ZH_P8_PRESET_NAME = "p8_full"


def apply_zh_p8_full_pipeline(
    raw_ctrl: LarynxControl,
    cloned_ctrl: LarynxControl,
    events: Sequence[Any],
    src_stats: dict[str, Any],
    p7_data: dict[str, Any],
    target_profile: Any,
    base_phasor: np.ndarray | None,
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    clone_rate: bool = False,
    base_id: str | None = None,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, Any], dict[str, float]]:
    """Run unified Stage P8 (`p8_full`) Mandarin pipeline: Track 8A -> Track 8B -> Track 8C -> Phasor."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or not isinstance(p7_data, dict) or not p7_data:
        return cloned_ctrl.copy(), base_phasor, {
            "p8_full": False,
            "zh_p8": False,
            "clone_preset": ZH_P8_PRESET_NAME,
            "zh_p7_preset": ZH_P8_PRESET_NAME,
        }, dict(_DEFAULT_SYNTH_KW)

    # 1. Track 8A: Dual-band decoupled spectral conversion with adaptive gender/base var_w
    ctrl_8a, spec_meta = apply_zh_p8_spectral_to_control(
        raw_ctrl,
        cloned_ctrl,
        events,
        src_stats,
        p7_data,
        strength=s,
        clone_f0=clone_f0,
        preset=P8_DEFAULT_PRESET,
        base_id=base_id,
    )

    # 2. Track 8B: Zero-transcript tone-topology-safe prosody (effective strength 0.75 at s=0.90)
    raw_pros = p7_data.get("p8_prosody")
    if isinstance(raw_pros, (np.ndarray, bytes, bytearray, str)):
        tgt_prosody = p8_prosody_from_json_bytes(raw_pros, target_profile)
    elif isinstance(raw_pros, dict):
        tgt_prosody = raw_pros
    else:
        tgt_prosody = zh_p8_prosody_from_profile(target_profile)

    s_pros = float(np.clip(s * (0.75 / 0.90), 0.0, 1.0))
    ctrl_8b, pros_meta = apply_zh_p8_prosody_to_control(
        ctrl_8a,
        events,
        tgt_prosody,
        strength=s_pros,
        clone_f0=clone_f0,
        clone_rate=clone_rate,
        apply_global_rate=False,
    )
    eff_events = pros_meta.get("events") if pros_meta.get("events") is not None else events

    # 3. Track 3C -> Track 8C: Glottal dynamics + deep-bass dip cushion (effective strength 0.85 at s=0.90)
    tgt_glottal = p7_data.get("glottal")
    if not isinstance(tgt_glottal, dict) or not tgt_glottal:
        tgt_glottal = glottal_dynamics_from_profile(target_profile) if target_profile is not None else {}

    s_glot = float(np.clip(s * (0.85 / 0.90), 0.0, 1.0))
    ctrl_3c, p7_synth_kw = apply_glottal_dynamics_to_ctrl(
        ctrl_8b,
        eff_events,
        tgt_glottal,
        strength=s,
        clone_f0=clone_f0,
        apply_f0_declin=False,
        smooth_boundaries=True,
        stabilize_loudness=True,
    )
    ctrl_8c, synth_kw = apply_zh_p8_glottal_to_control(
        ctrl_3c,
        eff_events,
        tgt_glottal,
        strength=s_glot,
        clone_f0=clone_f0,
        base_synth_kw=p7_synth_kw,
    )

    # 4. Target coherent phase blend
    eff_phasor = refine_coherent_phasor(base_phasor, target_profile, strength=s_glot)

    f0_med = float((tgt_glottal or {}).get("f0_med_hz", 160.0) or 160.0)
    meta: dict[str, Any] = {
        **spec_meta,
        "p8_full": True,
        "zh_p8": True,
        "clone_preset": ZH_P8_PRESET_NAME,
        "zh_p7_preset": ZH_P8_PRESET_NAME,
        "p8b_prosody_applied": bool(pros_meta.get("applied", False)),
        "p8b_guardrail_clamped": bool(pros_meta.get("guardrail_clamped", False)),
        "p8c_glottal": True,
        "p8c_deep_bass": bool(f0_med < 122.0),
        "p8c_schema": P8_GLOTTAL_SCHEMA,
        "events": eff_events,
    }
    return ctrl_8c, eff_phasor, meta, synth_kw


__all__ = [
    "NASAL_BACK_ID",
    "NASAL_FRONT_ID",
    "N_P8_CLASSES",
    "P8_DEFAULT_PRESET",
    "P8_GLOTTAL_SCHEMA",
    "P8_PHONE_CLASSES",
    "P8_SPECTRAL_PRESETS",
    "ZH_P8_PRESET_NAME",
    "align_events_to_p8_buckets",
    "apply_binwise_variance_restore",
    "apply_closed_loop_eq6",
    "apply_measured_bap_antiguard",
    "apply_zh_p8_full_pipeline",
    "apply_zh_p8_glottal_to_control",
    "apply_zh_p8_prosody_to_control",
    "apply_zh_p8_spectral_to_control",
    "compute_articulation_lo_mask",
    "compute_delta_cep_contiguous",
    "compute_measured_tilt_bias",
    "extract_zh_p8_prosody",
    "ipa_to_p8_class",
    "p8_prosody_from_json_bytes",
    "p8_prosody_to_json_bytes",
    "prepare_p8_target_model",
    "refine_coherent_phasor",
    "smooth_voiced_interpulse_cushion",
    "soft_limit_crest",
    "zh_p8_prosody_from_profile",
]
