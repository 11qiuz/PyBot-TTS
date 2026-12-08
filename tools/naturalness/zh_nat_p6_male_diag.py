"""Stage P6 Mandarin Male-to-Male Cloning Root-Cause Diagnostic & Sweep (`0.0 MB` ML weights).

Traces `c1..7` / `q8_24` across every Stage 1 -> Stage 2 -> Stage 3 -> Vocoder substep
and sweeps `v9_coral_viterbi` vs `v5_lsf_medoid`, husky BAP, `mel_coral_ot`, and
`refine_hq_control` without touching any production files under `exp_20_pybot_larynx/`
or `pybot_webui/`.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import html as html_lib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from numpy.fft import rfftfreq
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, N_BAP, N_FFT, SR
from exp_20_pybot_larynx.clone import adapter as _ad
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile_from_wavs,
    load_voiced_pool,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.clone.xling_profile import (
    DEFAULT_XLING_CLONE_CONFIG,
    XlingCloneConfig,
    _apply_hq_stage,
    _apply_post_timbre_ot,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _synth_paras
from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav
from .en_nat_step3_diag import band_stats_ctrl
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    OUT_ROOT,
    _audio_data_uri,
    _bank_patches,
    _human_ref_acoustic_stats,
    _materialize_baseline_refs,
    _score_zh_arms,
    _xling_override_patch,
    load_p6_zh_eval_texts,
)


@contextmanager
def _ceiling_override_patch(overrides: dict[str, float]):
    """Temporarily merge preset knob overrides onto `adapter._ceiling_cfg`."""
    real_fn = _ad._ceiling_cfg

    def _wrapped(ceiling: str | None = None) -> dict[str, float]:
        base = real_fn(ceiling)
        if ceiling != "baseline":
            base.update({k: float(v) for k, v in overrides.items()})
        return base

    with patch("exp_20_pybot_larynx.clone.adapter._ceiling_cfg", _wrapped):
        yield


@contextmanager
def _stage1_clone_patch(*, bypass_coral_vit: bool = False, apply_husky_bap: bool = False):
    """Intercept `xling_profile.apply_clone_to_control` to isolate Stage 1 behavior."""
    from exp_20_pybot_larynx.clone import xling_profile as _xp

    real_fn = _xp.apply_clone_to_control

    def _wrapped(*args, **kwargs):
        args_l = list(args)
        tgt_orig = kwargs.get("tgt") if "tgt" in kwargs else args_l[2]
        src_prof = kwargs.get("src") if "src" in kwargs else args_l[1]
        if bypass_coral_vit and getattr(tgt_orig, "voiced_pool", None) is not None:
            tgt_call = dc_replace(tgt_orig, voiced_pool=None)
            if "tgt" in kwargs:
                kwargs["tgt"] = tgt_call
            else:
                args_l[2] = tgt_call
        out, eff_ph, meta = real_fn(*args_l, **kwargs)
        s = float(meta.get("strength", kwargs.get("strength", 0.90)))
        clone_f0 = bool(kwargs.get("clone_f0", True))
        ceiling = kwargs.get("ceiling", None)
        v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
        if (
            apply_husky_bap
            and meta.get("manifold_mode") == "v9_coral_viterbi"
            and clone_f0
            and s > 0.15
            and np.any(v_mask)
            and src_prof.profile_id != tgt_orig.profile_id
        ):
            cfg = _ad._ceiling_cfg(ceiling)
            tgt_hnr_val = float(getattr(tgt_orig, "hnr_median_db", 0.0) or 0.0)
            husky_boost_cfg = float(cfg.get("husky_bap_boost", 0.0))
            husky_bap0_cfg = float(cfg.get("husky_bap0_boost", 0.0))
            husky_mid_cfg = float(cfg.get("husky_mid_bap_scale", 1.0))
            tgt_bap_arr = np.asarray(tgt_orig.bap6_voiced_median, dtype=np.float64)
            if (husky_boost_cfg > 0.0 or husky_bap0_cfg > 0.0) and 1.0 < tgt_hnr_val < 9.2:
                husky_wt = float(np.clip((9.2 - tgt_hnr_val) / 2.6, 0.0, 1.0))
                bap_h = out.bap[v_mask].copy()
                if husky_bap0_cfg > 0.0:
                    b0_gain = s * husky_bap0_cfg * husky_wt
                    b0_boosted = bap_h[:, 0] * (1.0 + b0_gain)
                    if len(tgt_bap_arr) == N_BAP and tgt_bap_arr[0] > 0.08:
                        b0_boosted = np.maximum(b0_boosted, s * min(0.46, tgt_bap_arr[0] * 1.45) * husky_wt)
                    bap_h[:, 0] = np.minimum(b0_boosted, 0.55)
                    bap_h[:, 1:3] = bap_h[:, 1:3] * (1.0 - s * (1.0 - husky_mid_cfg) * husky_wt)
                    bap_h[:, 3:] = bap_h[:, 3:] * (1.0 + 0.20 * s * husky_boost_cfg * husky_wt)
                bap_h = np.clip(bap_h, 0.005, 0.985)
                if len(tgt_bap_arr) == N_BAP and tgt_bap_arr[0] <= 0.04:
                    bap_h[:, 0] = np.minimum(bap_h[:, 0], cfg["bap0_ceiling"])
                out.bap[v_mask] = bap_h
            if ceiling != "baseline" and len(tgt_bap_arr) == N_BAP and np.all(np.isfinite(tgt_bap_arr)):
                out.bap[v_mask] = _ad._naturalize_highband_bap_untouched_b0(out.bap[v_mask], tgt_bap_arr, strength=s)
            meta = {**meta, "diag_husky_bap_forced": True}
        return out, eff_ph, meta

    with patch("exp_20_pybot_larynx.clone.xling_profile.apply_clone_to_control", _wrapped):
        yield


@contextmanager
def _skip_refine_hq_patch():
    """Bypass `hq_refine.refine_hq_control` inside `_apply_hq_stage` while keeping timbre_field."""
    with patch("exp_20_pybot_larynx.clone.hq_refine.refine_hq_control", lambda ctrl, *a, **kw: (ctrl, {"skipped": True})):
        yield


def _restore_voiced_env(ctrl: LarynxControl, v_mask: np.ndarray, new_v_env: np.ndarray, pre_pwr: np.ndarray) -> LarynxControl:
    out = ctrl.copy()
    post_p = np.sum(np.exp(2.0 * new_v_env), axis=1)
    adj = new_v_env + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_p, 1e-18)))[:, None]
    out.log_env[v_mask] = np.clip(adj, -16.0, 5.0)
    return out


def _agg_dyn(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "q8_24": round(float(np.mean([r["q8_24"] for r in rows])), 3),
        "c1_7_std": round(float(np.mean([r["c1_7"]["temporal_std_db"] for r in rows])), 3),
        "c1_7_flux": round(float(np.mean([r["c1_7"]["frame_flux_db"] for r in rows])), 3),
        "c8_23_std": round(float(np.mean([r["c8_23"]["temporal_std_db"] for r in rows])), 3),
    }


def run_c1_7_waterfall(*, out_root: Path = OUT_ROOT, log=print) -> dict[str, Any]:
    """Trace exact `c1..7`, `c8..23`, and `q8_24` across every Stage 1/2/3/Vocoder step."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    sample_utts = dev10[:3]
    ref_map = _materialize_baseline_refs(out_root)

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    with eng._clone_lock:
        welt_prof = eng._clone_profiles["hsr_welt_zh"]

    bdir = out_root / "f5_zh_male_500"
    kb = MultilingualIPAKnowledge.load(bdir / "knowledge_f5_zh_male_500.npz")
    dry_prof = VoiceCloneProfile.from_json((bdir / "f5_zh_male_500_dry_profile.json").read_text(encoding="utf-8"))
    src_prof = VoiceCloneProfile.from_json((bdir / "f5_zh_male_500_zh_profile.json").read_text(encoding="utf-8"))
    src_prof.voiced_pool = load_voiced_pool(bdir / "f5_zh_male_500_zh_pool.npz")
    coh = dry_prof.reconstruct_coherent_phasor()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    src_cb_b64 = str(getattr(src_prof, "source_codebook_b64", "") or getattr(src_prof, "manifold_codebook_b64", "") or "")

    targets = {"welt": welt_prof, "ssb0073": ssb73_prof}
    step_names = (
        "0_bare_dp_ctrl",
        "1_after_4f_warp",
        "2_after_eq_curve",
        "3_after_lsf_ot",
        "4a_coral_vit_rt",
        "4b_v5_medoid_rt",
        "5a_coral_vit_mel_coral",
        "5b_v5_medoid_mel_coral",
        "6a_coral_vit_experts",
        "6b_v5_medoid_experts",
        "7a_coral_vit_full_hq",
        "7b_v5_medoid_full_hq",
        "8_wav_bare",
        "8_wav_coral_vit_rt",
        "8_wav_v5_medoid_rt",
        "8_wav_coral_vit_full_hq",
        "8_wav_v5_medoid_full_hq",
    )

    summary_out: dict[str, Any] = {}
    with ExitStack() as stack:
        for cm in _bank_patches(out_root, "f5_zh_male_500", "male"):
            stack.enter_context(cm)
        for sp, tgt_prof in targets.items():
            per_step: dict[str, list[dict[str, Any]]] = {k: [] for k in step_names}
            tgt_pool = getattr(tgt_prof, "voiced_pool", None)
            p_dat = _ad._get_cached_voiced_pool_lsf(tgt_pool, n_fft=N_FFT, sr=SR) if isinstance(tgt_pool, dict) else None
            tgt_cb_b64 = str(getattr(tgt_prof, "manifold_codebook_b64", "") or "")
            cb_tup = _ad._cached_codebook_lsf(tgt_cb_b64, N_FFT, SR)
            t_lsf_mu_16, t_lsf_sd_16 = (p_dat["t_lsf_mu_16"], p_dat["t_lsf_sd_16"]) if p_dat is not None else (cb_tup[15], cb_tup[16])

            for uid, txt in sample_utts:
                ctrl_bare, meta_b = build_multilingual_native_utterance(
                    txt,
                    knowledge=kb,
                    base_policy="male",
                    quality_tier="hq",
                    target_profile=tgt_prof,
                    return_events=True,
                    seed=STUDIO_SEED,
                )
                events = meta_b["events"]
                v_mask = np.asarray(ctrl_bare.voiced, dtype=bool) & (np.asarray(ctrl_bare.f0_hz, dtype=np.float64) > 40.0)
                raw_v = ctrl_bare.log_env[v_mask].copy()
                pre_pwr = np.sum(np.exp(2.0 * raw_v), axis=1)
                env_v_n = normalize_env_shared_band(raw_v, freqs)

                out_k, src_k = _ad._build_4formant_knots(src_prof, tgt_prof, 0.90, sr=SR)
                w_v = _ad._warp_log_env_3formant(env_v_n, out_k, src_k, sr=SR, n_fft=N_FFT)
                eq_curve, s_lsf_mu, s_lsf_sd, _, _ = _ad._cached_v9_src_stats(
                    src_cb_b64,
                    tuple(round(float(x), 4) for x in src_prof.true_env_mel_q32),
                    tuple(round(float(x), 4) for x in tgt_prof.true_env_mel_q32),
                    tuple(round(float(x), 3) for x in out_k),
                    tuple(round(float(x), 3) for x in src_k),
                    0.90,
                    N_FFT,
                    SR,
                )
                w_v_eq = w_v + eq_curve[None, :]
                a_q, g_q = _ad.env_to_lpc(w_v_eq, order=24, n_fft=N_FFT)
                lsf_q = _ad.lpc_to_lsf_fast(a_q)
                res_q = w_v_eq - _ad.lpc_to_log_env(a_q, g_q, n_fft=N_FFT)
                z_q_lsf = (lsf_q[:, :16] - s_lsf_mu) / s_lsf_sd
                lsf_ot = lsf_q.copy()
                lsf_ot[:, :16] = (1.0 - 0.68) * lsf_q[:, :16] + 0.68 * (t_lsf_mu_16 + z_q_lsf * t_lsf_sd_16)
                lsf_ot = _ad.enforce_lsf_spacing(lsf_ot, min_sep=0.012)
                v_lsf_ot = _ad.lpc_to_log_env(_ad.lsf_to_lpc_batch(lsf_ot), g_q, n_fft=N_FFT) + res_q

                c1 = _restore_voiced_env(ctrl_bare, v_mask, w_v, pre_pwr)
                c2 = _restore_voiced_env(ctrl_bare, v_mask, w_v_eq, pre_pwr)
                c3 = _restore_voiced_env(ctrl_bare, v_mask, v_lsf_ot, pre_pwr)

                c4a, ph4a, m4a = _ad.apply_clone_to_control(
                    ctrl_bare, src_prof, tgt_prof, strength=0.90, clone_f0=True, clone_glottal=True, base_coherent_phasor=coh
                )
                tgt_nopool = dc_replace(tgt_prof, voiced_pool=None)
                c4b, ph4b, m4b = _ad.apply_clone_to_control(
                    ctrl_bare, src_prof, tgt_nopool, strength=0.90, clone_f0=True, clone_glottal=True, base_coherent_phasor=coh
                )
                if m4a.get("manifold_mode") != "v9_coral_viterbi" or m4b.get("manifold_mode") != "v5_lsf_medoid":
                    log(f"[Waterfall-Warn] {sp}/{uid}: modes={(m4a.get('manifold_mode'), m4b.get('manifold_mode'))}", flush=True)

                c5a, _, _ = _apply_post_timbre_ot(
                    c4a.copy(), src_prof, tgt_prof, run_lang="zh", strength=0.90, cfg=DEFAULT_XLING_CLONE_CONFIG, is_xling=False, events=events
                )
                c5b, _, _ = _apply_post_timbre_ot(
                    c4b.copy(), src_prof, tgt_prof, run_lang="zh", strength=0.90, cfg=DEFAULT_XLING_CLONE_CONFIG, is_xling=False, events=events
                )

                with _skip_refine_hq_patch():
                    c6a, _ = _apply_hq_stage(c5a.copy(), events, tgt_prof, src_prof_ref=src_prof, strength=0.90, seam_params=None)
                    c6b, _ = _apply_hq_stage(c5b.copy(), events, tgt_prof, src_prof_ref=src_prof, strength=0.90, seam_params=None)

                c7a, _ = _apply_hq_stage(c5a.copy(), events, tgt_prof, src_prof_ref=src_prof, strength=0.90, seam_params=None)
                c7b, _ = _apply_hq_stage(c5b.copy(), events, tgt_prof, src_prof_ref=src_prof, strength=0.90, seam_params=None)

                ctrl_map = {
                    "0_bare_dp_ctrl": ctrl_bare,
                    "1_after_4f_warp": c1,
                    "2_after_eq_curve": c2,
                    "3_after_lsf_ot": c3,
                    "4a_coral_vit_rt": c4a,
                    "4b_v5_medoid_rt": c4b,
                    "5a_coral_vit_mel_coral": c5a,
                    "5b_v5_medoid_mel_coral": c5b,
                    "6a_coral_vit_experts": c6a,
                    "6b_v5_medoid_experts": c6b,
                    "7a_coral_vit_full_hq": c7a,
                    "7b_v5_medoid_full_hq": c7b,
                }
                for sn, cc in ctrl_map.items():
                    per_step[sn].append(band_stats_ctrl(cc))

                for wkey, cc, ph in (
                    ("8_wav_bare", ctrl_bare, coh),
                    ("8_wav_coral_vit_rt", c4a, ph4a),
                    ("8_wav_v5_medoid_rt", c4b, ph4b),
                    ("8_wav_coral_vit_full_hq", c7a, ph4a),
                    ("8_wav_v5_medoid_full_hq", c7b, ph4b),
                ):
                    w = synthesize_larynx_v2(cc, coherent_phasor=ph, seed=STUDIO_SEED)
                    per_step[wkey].append(_band_stats_wav(w))

            summary_out[sp] = {sn: _agg_dyn(per_step[sn]) for sn in step_names}
            log(f"[P6-Male-Waterfall] {sp} done: bare={summary_out[sp]['0_bare_dp_ctrl']['c1_7_std']} -> 4a={summary_out[sp]['4a_coral_vit_rt']['c1_7_std']} / 4b={summary_out[sp]['4b_v5_medoid_rt']['c1_7_std']}", flush=True)

    doc = {
        "schema": "zh-nat-p6-male-waterfall-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "utterance_ids": [u for u, _ in sample_utts],
        "targets": summary_out,
    }
    write_json(out_root / "male_c1_7_waterfall.json", doc)

    md = [
        "# Stage P6 中文男声克隆 `c1..7` / `q8_24` 逐级瀑布图（`ZH_DEV10[:3]`）",
        "",
        "| 步骤 | Welt `c1..7` std/flux | Welt `q8_24` | Welt `c8..23` std | SSB0073 `c1..7` std/flux | SSB0073 `q8_24` | SSB0073 `c8..23` std |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sn in step_names:
        w_s, s_s = summary_out["welt"][sn], summary_out["ssb0073"][sn]
        md.append(
            f"| `{sn}` | {w_s['c1_7_std']}/{w_s['c1_7_flux']} | {w_s['q8_24']} | {w_s['c8_23_std']} | "
            f"{s_s['c1_7_std']}/{s_s['c1_7_flux']} | {s_s['q8_24']} | {s_s['c8_23_std']} |"
        )
    (out_root / "male_c1_7_waterfall.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def _male_arm_patches(out_root: Path, arm_name: str, *, use_p6_bank: bool = True) -> tuple[str, list[Any]]:
    """Return `(quality_tier, patches)` for a named male diagnostic sweep arm."""
    cfg_no_coral = XlingCloneConfig(mel_coral_ot=False)
    base_p = _bank_patches(out_root, "f5_zh_male_500", "male") if use_p6_bank else []

    if arm_name == "p6_default_hq":
        return "hq", base_p
    if arm_name in ("v5_medoid_hq", "prod_male_s16_v5_medoid"):
        return "hq", [*base_p, _stage1_clone_patch(bypass_coral_vit=True)]
    if arm_name == "v5_medoid_no_refine":
        return "hq", [*base_p, _stage1_clone_patch(bypass_coral_vit=True), _skip_refine_hq_patch()]
    if arm_name == "v5_medoid_no_coral_no_refine":
        return "hq", [
            *base_p,
            _stage1_clone_patch(bypass_coral_vit=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    if arm_name == "v5_medoid_rt":
        return "realtime", [
            *base_p,
            _stage1_clone_patch(bypass_coral_vit=True),
            _xling_override_patch(quality_tier="realtime", cfg=cfg_no_coral),
        ]
    if arm_name == "coral_vit_med_hq":
        return "hq", [
            *base_p,
            _ceiling_override_patch(
                {"coral_lsf_xfer": 0.45, "coral_res_weight": 0.35, "coral_gap_sharpen": 0.70, "coral_cep_contrast_w": 0.35}
            ),
        ]
    if arm_name == "coral_vit_hi_hq":
        return "hq", [
            *base_p,
            _ceiling_override_patch(
                {"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60, "coral_gap_sharpen": 1.10, "coral_cep_contrast_w": 0.50}
            ),
        ]
    if arm_name == "coral_vit_hi_husky":
        return "hq", [
            *base_p,
            _ceiling_override_patch(
                {"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60, "coral_gap_sharpen": 1.10, "coral_cep_contrast_w": 0.50}
            ),
            _stage1_clone_patch(apply_husky_bap=True),
        ]
    if arm_name == "coral_vit_hi_no_refine":
        return "hq", [
            *base_p,
            _ceiling_override_patch(
                {"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60, "coral_gap_sharpen": 1.10, "coral_cep_contrast_w": 0.50}
            ),
            _stage1_clone_patch(apply_husky_bap=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    if arm_name == "v5_medoid_low_ot":
        return "hq", [
            *base_p,
            _stage1_clone_patch(bypass_coral_vit=True),
            _ceiling_override_patch({"lsf_ot_weight": 0.25}),
            _skip_refine_hq_patch(),
        ]
    raise ValueError(f"Unknown male diag arm: {arm_name!r}")


MALE_SWEEP_ARMS: tuple[str, ...] = (
    "p6_default_hq",
    "v5_medoid_hq",
    "v5_medoid_no_refine",
    "v5_medoid_no_coral_no_refine",
    "v5_medoid_rt",
    "coral_vit_med_hq",
    "coral_vit_hi_hq",
    "coral_vit_hi_husky",
    "coral_vit_hi_no_refine",
    "v5_medoid_low_ot",
)


def run_male_cloning_sweep(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run 21-arm male cloning tuning sweep on `ZH_DEV10` (`welt` + `ssb0073`)."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_baseline_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof

    arms: list[dict[str, Any]] = []
    for sp, foil, pid in (("welt", "ssb0073", "hsr_welt_zh"), ("ssb0073", "welt", "p6_eval_ssb0073")):
        for arm_name in MALE_SWEEP_ARMS:
            qt, ps = _male_arm_patches(out_root, arm_name, use_p6_bank=True)
            arms.append({"speaker": sp, "foil": foil, "arm": arm_name, "mode": "s13", "pid": pid, "policy": "male_s16", "quality_tier": qt, "deep_habit": False, "patches": ps})

    qt_b, ps_b = _male_arm_patches(out_root, "prod_male_s16_v5_medoid", use_p6_bank=False)
    arms.append({"speaker": "welt", "foil": "ssb0073", "arm": "prod_male_s16_v5_medoid", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": qt_b, "deep_habit": False, "patches": ps_b})

    scored_arms, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)

    joint_rank: list[dict[str, Any]] = []
    for arm_name in MALE_SWEEP_ARMS:
        rw = scored_arms[f"welt/{arm_name}"]
        rs = scored_arms[f"ssb0073/{arm_name}"]
        if "sim_target" not in rw or "sim_target" not in rs:
            continue
        m_sim = 0.5 * (float(rw["sim_target"]) + float(rs["sim_target"]))
        m_mar = 0.5 * (float(rw["margin"]) + float(rs["margin"]))
        m_cer = 0.5 * (float(rw["cer"]) + float(rs["cer"]))
        m_c17 = 0.5 * (float(rw["c1_7"]["temporal_std_db"]) + float(rs["c1_7"]["temporal_std_db"]))
        score = m_sim + 0.35 * m_mar - 0.80 * m_cer + 0.04 * m_c17
        joint_rank.append(
            {
                "arm": arm_name,
                "score": round(score, 4),
                "mean_sim": round(m_sim, 4),
                "mean_margin": round(m_mar, 4),
                "mean_cer": round(m_cer, 4),
                "mean_c1_7_std": round(m_c17, 3),
                "welt_sim": rw["sim_target"],
                "welt_cer": rw["cer"],
                "ssb0073_sim": rs["sim_target"],
                "ssb0073_cer": rs["cer"],
            }
        )
    joint_rank.sort(key=lambda x: x["score"], reverse=True)
    top1 = joint_rank[0]["arm"] if joint_rank else "v5_medoid_hq"
    alt_cands = [r["arm"] for r in joint_rank if r["arm"] not in ("p6_default_hq", top1)]
    top2 = alt_cands[0] if alt_cands else "coral_vit_hi_husky"

    doc = {
        "schema": "zh-nat-p6-male-sweep-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "top1_arm": top1,
        "top2_arm": top2,
        "joint_ranking": joint_rank,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored_arms,
    }
    write_json(out_root / "male_zh_diag.json", doc)

    md = [
        "# Stage P6 中文男声定向调参扫描（`ZH_DEV10` · 21 组 · `0.0 MB` 权重）",
        "",
        f"- 联合排名 Top-1：`{top1}`，Top-2：`{top2}`",
        "",
        "| 目标 / 方案 | FB | `F0` (`Δst`) | `c1..7` std/flux | `CER_norm` (`ed/113`) | `CER_raw` | `sim_target` | `sim_foil` | `margin` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in scored_arms.items():
        cer_n = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        cer_r = f"{r['raw_cer']} ({r['raw_edits']})" if "raw_cer" in r else "-"
        md.append(
            f"| `{key}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']} | {cer_n} | {cer_r} | "
            f"{r.get('sim_target', '-')} | {r.get('sim_foil', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "male_zh_diag.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def build_p6_male_preview_html(
    *,
    out_root: Path = OUT_ROOT,
    top1_arm: str | None = None,
    top2_arm: str | None = None,
    log=print,
) -> Path:
    """Generate 6-paragraph Chinese *《看不见的女朋友》* 5-way Welt comparison HTML."""
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "male_diag_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    diag_p = out_root / "male_zh_diag.json"
    diag_doc = read_json(diag_p) if diag_p.is_file() else {}
    wf_p = out_root / "male_c1_7_waterfall.json"
    wf_doc = read_json(wf_p) if wf_p.is_file() else {}

    ranking = diag_doc.get("joint_ranking", [])
    if not top1_arm:
        non_def = [r["arm"] for r in ranking if r["arm"] != "p6_default_hq"]
        top1_arm = non_def[0] if non_def else "v5_medoid_hq"
    if not top2_arm:
        # Pick highest sim_target (or second best) from a distinct family if possible
        rest = [r["arm"] for r in ranking if r["arm"] not in ("p6_default_hq", top1_arm)]
        top2_arm = rest[0] if rest else "coral_vit_hi_husky"

    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ref_p = wav_dir / "welt_ref_preview.wav"
    ref_dur = _build_welt_ref_preview(ref_p)

    def _run_welt(qt: str, patches: list[Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": qt,
            "base_voice_policy": "male_s16",
            "deep_habit": False,
            "clone_profile_id": "hsr_welt_zh",
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    log(f"[P6-Male-Preview] Synthesizing Welt: top1={top1_arm}, top2={top2_arm}...", flush=True)
    qt_def, ps_def = _male_arm_patches(out_root, "p6_default_hq", use_p6_bank=True)
    qt_t1, ps_t1 = _male_arm_patches(out_root, top1_arm, use_p6_bank=True)
    qt_t2, ps_t2 = _male_arm_patches(out_root, top2_arm, use_p6_bank=True)

    raw_waves = {
        "welt_prod": _run_welt("hq", []),
        "welt_p6_def": _run_welt(qt_def, ps_def),
        "welt_p6_top1": _run_welt(qt_t1, ps_t1),
        "welt_p6_top2": _run_welt(qt_t2, ps_t2),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    uris = {"welt_ref": _audio_data_uri(ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        bs = _band_stats_wav(arr)
        meta_stats[k] = {
            "duration_s": round(len(arr) / float(SR), 2),
            "c1_7_std": bs["c1_7"]["temporal_std_db"],
            "c1_7_flux": bs["c1_7"]["frame_flux_db"],
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key)
        st_s = f" | {st['duration_s']}s | c1..7 std/flux={st['c1_7_std']}/{st['c1_7_flux']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    wf_rows = []
    wf_w = (wf_doc.get("targets") or {}).get("welt", {})
    wf_s = (wf_doc.get("targets") or {}).get("ssb0073", {})
    for sn, w_row in wf_w.items():
        s_row = wf_s.get(sn, {})
        wf_rows.append(
            f"<tr><td><code>{html_lib.escape(sn)}</code></td>"
            f"<td>{w_row['c1_7_std']}/{w_row['c1_7_flux']}</td><td>{w_row['q8_24']}</td>"
            f"<td>{s_row.get('c1_7_std', '-')}/{s_row.get('c1_7_flux', '-')}</td><td>{s_row.get('q8_24', '-')}</td></tr>"
        )

    sw_rows = []
    for k, r in (diag_doc.get("arms") or {}).items():
        sw_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td>"
            f"<td>{r.get('f0_med_hz', '-')} ({r.get('delta_f0_st', 0):+.2f})</td>"
            f"<td>{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']}</td>"
            f"<td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td>"
            f"<td>{r.get('sim_target', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    paras_html = "".join(f"<li>{html_lib.escape(t)}</li>" for t in zh_ex)
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P6 中文男声定向调参试听（Welt · 《看不见的女朋友》前6段）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 980px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #1f6feb; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 6px 8px; text-align: left; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>Stage P6 中文男声定向调参试听对比（Welt · 等响度 -20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 0.0 MB 权重 | Top-1：<code>{html_lib.escape(top1_arm)}</code> | Top-2：<code>{html_lib.escape(top2_arm)}</code></p>

<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）5路同台试听</h2>
  {_card("真人原声参考（Welt 干声）", f"{ref_dur}s", "welt_ref", "REF")}
  {_card("现役生产基线（male_s16 HQ）", "旧男声基座", "welt_prod", "PROD")}
  {_card("P6 默认（p6_default_hq: coral_vit 0.18/0.08）", "f5_zh_male_500", "welt_p6_def", "P6-DEF")}
  {_card(f"P6 调参 Top-1：{top1_arm}", f"quality_tier={qt_t1}", "welt_p6_top1", "TOP-1")}
  {_card(f"P6 调参 Top-2：{top2_arm}", f"quality_tier={qt_t2}", "welt_p6_top2", "TOP-2")}
</div>

<div class="panel">
  <h2>二、c1..7 / q8_24 逐级瀑布表（ZH_DEV10[:3]）</h2>
  <table>
    <thead><tr><th>步骤</th><th>Welt c1..7 std/flux</th><th>Welt q8_24</th><th>SSB0073 c1..7 std/flux</th><th>SSB0073 q8_24</th></tr></thead>
    <tbody>{''.join(wf_rows)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>三、21组男声克隆调参汇总（ZH_DEV10）</h2>
  <table>
    <thead><tr><th>方案</th><th>F0 (Δst)</th><th>c1..7 std/flux</th><th>CER_norm (ed)</th><th>sim_target</th><th>margin</th></tr></thead>
    <tbody>{''.join(sw_rows)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>四、试听文本（前 6 段）</h2>
  <ol>{paras_html}</ol>
</div>
</body>
</html>
"""
    out_html = out_root / "p6_male_diag_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P6-Male-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P6 Mandarin male-to-male cloning diagnostic & sweep.")
    ap.add_argument("action", choices=("waterfall", "sweep", "preview-html", "all"))
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--top1", type=str, default=None)
    ap.add_argument("--top2", type=str, default=None)
    args = ap.parse_args()

    if args.action in ("waterfall", "all"):
        run_c1_7_waterfall(out_root=args.out_root)
        print((args.out_root / "male_c1_7_waterfall.md").read_text(encoding="utf-8"), flush=True)
    if args.action in ("sweep", "all"):
        run_male_cloning_sweep(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "male_zh_diag.md").read_text(encoding="utf-8"), flush=True)
    if args.action in ("preview-html", "all"):
        build_p6_male_preview_html(out_root=args.out_root, top1_arm=args.top1, top2_arm=args.top2)


if __name__ == "__main__":
    main()
