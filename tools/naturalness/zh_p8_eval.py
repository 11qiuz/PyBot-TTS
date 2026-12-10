"""Stage P8 Phase 3: Independent Auditor, Integrator, & Full 4-Target Benchmark Harness.

Compares unpatched Stage P7 production against Track 8A (`zh_p8_spectral._P8ASpectralPatch`)
and Track 8A + Track 8B (`zh_p8_prosody._P8BProsodyPatch`) on `ZH_DEV10` across all 4 targets
(`welt`, `ssb0073`, `sparkle`, `ssb0005`) plus 6-paragraph `welt` / `sparkle` long-form stories,
with F5-335M and human references side-by-side in an equalized `-20 dBFS` HTML preview.

Strictly `0.0 MB` runtime neural network weights (`allow_pickle=False`).
Outputs under `exp_20_pybot_larynx/samples/zh_nat_p8/`:
  - `p8_phase3_eval.json`
  - `p8_phase3_eval.md`
  - `p8_phase3_preview.html`
  - `p8_phase3_wavs/*.wav`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import html as html_lib
import importlib
import math
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.zh_p7_runtime import ZH_P7_PRIOR_PATH, enroll_zh_p7_speaker
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _concat_with_pauses, _synth_paras
from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .en_nat_step3_diag import _longest_internal_unvoiced_gap_frames, _voiced_f0_stats, make_isolated_contrast_profile
from .invisible_gf_zh_demo import _build_sparkle_ref_preview
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import _human_ref_acoustic_stats, _read_24k_pcm, load_p6_zh_eval_texts, normalize_zh_cer_text
from .zh_nat_p6_male_v2 import BANK_NAME as MALE_V2_BANK, V2_F5_DIR
from .zh_p7_highorder_clone import _materialize_p7_refs
from .zh_p7_phase3_eval import (
    FEMALE_P6_BANK,
    TARGET_SPECS,
    _build_source_base_embeddings,
    audit_all_bases_s_sh,
    audit_audio_realism,
    audit_prior_zero_leakage,
    audit_source_modules_zero_ml,
    summarize_phase3_rankings,
)
from .zh_p8_diag import P8_OUT_ROOT, compute_4band_residuals, compute_4band_spectral_stats, compute_asr_error_breakdown

PHASE8_ARMS: tuple[str, ...] = (
    "p7_clean_traj",
    "p8_v3_spec",
    "p8_v3_spec_pros",
    "p8_v3_full",
)

PHASE8_GATES: dict[str, float] = {
    "mean_sim_min": 0.545,
    "mean_cer_max": 0.115,
    "ssb0073_sim_min": 0.45,
    "welt_sim_min": 0.50,
    "welt_cer_max": 0.16,
    "welt_story_sim_min": 0.61,
    "sparkle_story_sim_min": 0.69,
}


def _load_p8_modules() -> tuple[Any, Any, Any]:
    mod_8a = importlib.import_module("tools.naturalness.zh_p8_spectral")
    mod_8b = importlib.import_module("tools.naturalness.zh_p8_prosody")
    mod_8c = importlib.import_module("tools.naturalness.zh_p8_glottal")
    return mod_8a, mod_8b, mod_8c


def load_phase8_context(*, out_root: Path = P8_OUT_ROOT) -> dict[str, Any]:
    """Load unpatched engine, target profiles with P7 enrollment, 4-target WAVs, and Track 8A/8B/8C modules."""
    out_root.mkdir(parents=True, exist_ok=True)
    ref_map = _materialize_p7_refs()
    ref_wavs = {sp: [_read_24k_pcm(p)[0] for p in ref_map[sp]] for sp in TARGET_SPECS}

    eng = LarynxStudioEngine()
    eng.ensure_ready()

    profs: dict[str, VoiceCloneProfile] = {}
    with eng._clone_lock:
        profs["welt"] = eng._clone_profiles["hsr_welt_zh"]
        profs["sparkle"] = eng._clone_profiles["hsr_sparkle_zh"]
    profs["ssb0073"] = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p8_ssb0073", profile_id="p7_eval_ssb0073")
    profs["ssb0005"] = extract_clone_profile_from_wavs(ref_map["ssb0005"], name="p8_ssb0005", profile_id="p7_eval_ssb0005")
    for sp, prof in profs.items():
        if getattr(prof, "p7_data", None) is None:
            prof.p7_data = enroll_zh_p7_speaker(ref_wavs[sp], prof)
    with eng._clone_lock:
        for prof in profs.values():
            eng._clone_profiles[prof.profile_id] = prof

    mod_8a, mod_8b, mod_8c = _load_p8_modules()
    prosody_by_sp = {sp: mod_8b.extract_zh_p8_prosody(ref_wavs[sp], profs[sp]) for sp in TARGET_SPECS}
    prosody_by_pid = {profs[sp].profile_id: prosody_by_sp[sp] for sp in TARGET_SPECS}

    return {
        "eng": eng,
        "ref_map": ref_map,
        "ref_wavs": ref_wavs,
        "profs": profs,
        "mod_8a": mod_8a,
        "mod_8b": mod_8b,
        "mod_8c": mod_8c,
        "prosody_by_sp": prosody_by_sp,
        "prosody_by_pid": prosody_by_pid,
    }


def build_phase8_arms(
    ctx: dict[str, Any],
    *,
    spectral_preset: str | None = None,
    spectral_strength: float | None = None,
    prosody_strength: float = 0.75,
    selected_arms: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 8 v3 arms (`p7_clean_traj`, `p8_v3_spec`, `p8_v3_spec_pros`, `p8_v3_full`)."""
    mod_8a = ctx["mod_8a"]
    mod_8b = ctx["mod_8b"]
    mod_8c = ctx["mod_8c"]
    profs = ctx["profs"]
    prosody_by_sp = ctx["prosody_by_sp"]
    eff_preset = str(spectral_preset or getattr(mod_8a, "P8_DEFAULT_PRESET", "p8_decoupled_bal"))

    def _want(name: str) -> bool:
        return True if selected_arms is None else (name in selected_arms)

    arms: list[dict[str, Any]] = []
    for sp, ts in TARGET_SPECS.items():
        prof = profs[sp]
        base_spec = {
            "speaker": sp,
            "foil": ts["foil"],
            "pid": prof.profile_id,
            "policy": ts["policy"],
            "default_bank": ts["default_bank"],
        }
        if _want("p7_clean_traj"):
            arms.append({
                **base_spec,
                "arm": "p7_clean_traj",
                "imitation_strength": 0.90,
                "zh_p7_preset": "clean_traj",
                "patches": [],
            })
        if _want("p8_v3_spec"):
            arms.append({
                **base_spec,
                "arm": "p8_v3_spec",
                "imitation_strength": float(spectral_strength if spectral_strength is not None else 0.90),
                "zh_p7_preset": "clean_traj",
                "patches": [
                    mod_8a._P8ASpectralPatch(preset=eff_preset, strength_override=spectral_strength),
                ],
            })
        if _want("p8_v3_spec_pros"):
            arms.append({
                **base_spec,
                "arm": "p8_v3_spec_pros",
                "imitation_strength": float(spectral_strength if spectral_strength is not None else 0.90),
                "zh_p7_preset": "clean_traj",
                "patches": [
                    mod_8a._P8ASpectralPatch(preset=eff_preset, strength_override=spectral_strength),
                    mod_8b._P8BProsodyPatch(prosody_by_sp[sp], strength=float(prosody_strength)),
                ],
            })
        if _want("p8_v3_full"):
            arms.append({
                **base_spec,
                "arm": "p8_v3_full",
                "imitation_strength": float(spectral_strength if spectral_strength is not None else 0.90),
                "zh_p7_preset": "clean_traj",
                "patches": [
                    mod_8a._P8ASpectralPatch(preset=eff_preset, strength_override=spectral_strength),
                    mod_8b._P8BProsodyPatch(prosody_by_sp[sp], strength=float(prosody_strength)),
                    mod_8c._P8CGlottalPatch(),
                ],
            })
    return arms


def _run_prod_stage_b_controls(
    eng: LarynxStudioEngine,
    tgt_prof: VoiceCloneProfile,
    *,
    base_policy: str,
    patches: list[Any],
    zh_p7_preset: str = "clean_traj",
    imitation_strength: float = 0.90,
) -> dict[str, Any]:
    """Run exact 8/8 Stage B controllability checks via unpatched production `synthesize_segment`."""
    from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt

    real_synth_v2 = _mr.synthesize_larynx_v2
    pinned_route = dict(_rt.select_zh_p7_base(tgt_prof, base_policy=base_policy))
    ctrl_txt = "今天天气真好，我们一起出去散散步吧。"
    pid_tmp = tgt_prof.profile_id
    f0_lo = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    rt_sl = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_rt_sl", rate_ratio=0.82)
    rt_fs = make_isolated_contrast_profile(tgt_prof, profile_id=f"{pid_tmp}_rt_fs", rate_ratio=1.18)

    with eng._clone_lock:
        for p in (f0_lo, f0_hi, rt_sl, rt_fs):
            if getattr(tgt_prof, "p7_data", None) is not None:
                p.p7_data = {**tgt_prof.p7_data, "prof": p}
            eng._clone_profiles[p.profile_id] = p

    def _run_c(p_id: str = pid_tmp, **ov: Any):
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "base_voice_policy": base_policy,
            "clone_profile_id": p_id,
            "imitation_strength": float(imitation_strength),
            "habit_imitation_strength": 0.0,
            "deep_habit": False,
            "clone_f0": True,
            "clone_rate": False,
            "zh_p7_preset": zh_p7_preset,
            "seed": STUDIO_SEED,
        }
        pl.update(ov)
        return eng.synthesize_segment(ctrl_txt, pl)

    ctrl_box: list[Any] = []

    def _cap_v2(ctrl, *a, **kw):
        ctrl_box.append(ctrl)
        return real_synth_v2(ctrl, *a, **kw)

    with ExitStack() as stack:
        for cm in patches:
            stack.enter_context(cm)
        # Keep the routed base bank constant across synthetic f0_lo/f0_hi/rt_sl/rt_fs contrast profiles
        # so Stage B measures control orthogonality rather than cross-speaker router boundary flips.
        stack.enter_context(patch.object(_rt, "select_zh_p7_base", lambda *a, _pr=pinned_route, **kw: dict(_pr)))
        stack.enter_context(patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2))
        sp_d = {s: _run_c(speed=s).duration_s for s in (0.85, 1.0, 1.20)}
        ctrl_box.clear(); _run_c(pitch_shift_st=-3.0); f_m3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(pitch_shift_st=3.0); f_p3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(pitch_range=0.7); pr_l = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
        ctrl_box.clear(); _run_c(pitch_range=1.3); pr_h = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
        ctrl_box.clear(); rp06 = _run_c(pause_scale=0.6); g06 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
        ctrl_box.clear(); rp16 = _run_c(pause_scale=1.6); g16 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
        ctrl_box.clear(); _run_c(f0_lo.profile_id, clone_f0=False); cf0_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(f0_hi.profile_id, clone_f0=False); cf0_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(f0_lo.profile_id, clone_f0=True); cf1_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        ctrl_box.clear(); _run_c(f0_hi.profile_id, clone_f0=True); cf1_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
        cr0_l = _run_c(rt_sl.profile_id, clone_rate=False).duration_s
        cr0_h = _run_c(rt_fs.profile_id, clone_rate=False).duration_s
        cr1_l = _run_c(rt_sl.profile_id, clone_rate=True).duration_s
        cr1_h = _run_c(rt_fs.profile_id, clone_rate=True).duration_s

    res = {
        "speed_ok": bool(sp_d[0.85] > sp_d[1.0] > sp_d[1.20]),
        "pitch_ok": bool(abs(12.0 * math.log2(f_p3 / f_m3) - 6.0) < 0.1),
        "range_ok": bool(pr_h > pr_l + 2.0),
        "pause_ok": bool(g16 > g06 and rp16.duration_s > rp06.duration_s),
        "clone_f0_off_ok": bool(abs(12.0 * math.log2(cf0_h / cf0_l)) < 0.05),
        "clone_f0_on_ok": bool(12.0 * math.log2(cf1_h / cf1_l) > 2.5),
        "clone_rate_off_ok": bool(abs(cr0_l - cr0_h) < 1e-3),
        "clone_rate_on_ok": bool(cr1_l > cr1_h * 1.15),
    }
    res["all_ok"] = bool(all(res.values()))
    return res


def run_phase8_stage_b(
    ctx: dict[str, Any],
    *,
    arm_name: str = "p8_v3_full",
    spectral_preset: str | None = None,
    spectral_strength: float | None = None,
    prosody_strength: float = 0.75,
) -> dict[str, Any]:
    """Run Stage B 8/8 controllability audit on `welt`, `ssb0073`, and `sparkle`."""
    eng = ctx["eng"]
    arm_map = {
        f"{a['speaker']}/{a['arm']}": a
        for a in build_phase8_arms(
            ctx,
            spectral_preset=spectral_preset,
            spectral_strength=spectral_strength,
            prosody_strength=prosody_strength,
            selected_arms=(arm_name,),
        )
    }
    out: dict[str, Any] = {}
    for sp in ("welt", "ssb0073", "sparkle"):
        spec = arm_map[f"{sp}/{arm_name}"]
        res = _run_prod_stage_b_controls(
            eng,
            ctx["profs"][sp],
            base_policy=spec["policy"],
            patches=spec["patches"],
            zh_p7_preset=spec["zh_p7_preset"],
            imitation_strength=float(spec["imitation_strength"]),
        )
        out[sp] = {**res, "arm_tested": f"{sp}/{arm_name}", "policy": spec["policy"]}
    out["all_ok"] = bool(all(v["all_ok"] for v in out.values() if isinstance(v, dict)))
    return out


def build_p8_preview_html(
    *,
    ctx: dict[str, Any] | None = None,
    eval_doc: dict[str, Any] | None = None,
    out_root: Path = P8_OUT_ROOT,
    spectral_preset: str | None = None,
    spectral_strength: float | None = None,
    prosody_strength: float = 0.75,
    log=print,
) -> tuple[Path, dict[str, Any]]:
    """Build equalized `-20 dBFS` HTML preview (`REF / F5-335M / P7-CLEAN / P8-SPEC / P8-SPEC+PROS / P8-FULL`)."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono
    from .zh_nat_p6_bank import _audio_data_uri

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p8_phase3_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if eval_doc is None:
        ep = out_root / "p8_phase3_eval.json"
        eval_doc = read_json(ep) if ep.is_file() else {}
    if ctx is None:
        ctx = load_phase8_context(out_root=out_root)

    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    arm_map = {
        f"{a['speaker']}/{a['arm']}": a
        for a in build_phase8_arms(
            ctx,
            spectral_preset=spectral_preset,
            spectral_strength=spectral_strength,
            prosody_strength=prosody_strength,
        )
    }
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)
    ref_waves = {
        "welt": sf.read(welt_ref_p, dtype="float64")[0],
        "sparkle": sf.read(sparkle_ref_p, dtype="float64")[0],
    }

    story_banks: dict[str, str] = {}

    def _run_spec(spec: dict[str, Any]) -> tuple[np.ndarray, str]:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "base_voice_policy": spec["policy"],
            "clone_profile_id": spec["pid"],
            "imitation_strength": float(spec["imitation_strength"]),
            "habit_imitation_strength": 0.0,
            "deep_habit": False,
            "clone_f0": True,
            "clone_rate": False,
            "zh_p7_preset": spec["zh_p7_preset"],
            "seed": STUDIO_SEED,
        }
        bank_holder: list[str] = []

        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            waves: list[np.ndarray] = []
            for idx, txt in enumerate(zh_ex):
                rec = eng.synthesize_segment(txt, {**pl, "seed": STUDIO_SEED + idx})
                if not check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"]:
                    raise RuntimeError(f"Story sanity failed at paragraph {idx + 1} for {spec['speaker']}/{spec['arm']}")
                if rec.zh_p7_bank:
                    bank_holder.append(str(rec.zh_p7_bank))
                waves.append(np.asarray(rec.samples, dtype=np.float64))
            wav = _concat_with_pauses(waves, pause_s=0.45)
        return wav, (bank_holder[0] if bank_holder else spec["default_bank"])

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log("[P8-Phase3-Preview] Synthesizing Welt & Sparkle 6-paragraph story WAVs...", flush=True)
    raw_waves: dict[str, np.ndarray] = {}
    for sp, f5_sub in (("welt", "f5_story_welt"), ("sparkle", "f5_story_sparkle")):
        raw_waves[f"{sp}_f5_ceiling"] = _concat_f5(f5_sub)
        story_banks[f"{sp}_f5_ceiling"] = MALE_V2_BANK if sp == "welt" else FEMALE_P6_BANK
        for tag, arm_name in (
            ("p7_clean", "p7_clean_traj"),
            ("p8_v3_spec", "p8_v3_spec"),
            ("p8_v3_spec_pros", "p8_v3_spec_pros"),
            ("p8_v3_full", "p8_v3_full"),
        ):
            k = f"{sp}_{tag}"
            raw_waves[k], story_banks[k] = _run_spec(arm_map[f"{sp}/{arm_name}"])

    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    jm = JudgeModels(load_asr=False)
    src_embs = _build_source_base_embeddings(jm)
    centroids = {
        "welt": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["welt"]], axis=0), axis=0)),
        "sparkle": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["sparkle"]], axis=0), axis=0)),
    }

    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {
        "welt_ref": {"dur": round(len(ref_waves["welt"]) / float(SR), 2), **audit_audio_realism(ref_waves["welt"], ref_waves["welt"])},
        "sparkle_ref": {"dur": round(len(ref_waves["sparkle"]) / float(SR), 2), **audit_audio_realism(ref_waves["sparkle"], ref_waves["sparkle"])},
    }
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        sp = "welt" if k.startswith("welt_") else "sparkle"
        src_bank = story_banks[k]
        emb = jm.embed(_to_16k(arr))
        real_aud = audit_audio_realism(arr, ref_waves[sp])
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[src_bank])), 4),
            "src_bank": src_bank,
            **real_aud,
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key) or {}
        sim_s = f" | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if "sim_tgt" in st else ""
        real_s = (
            f" | crest={st['crest_db']}dB para_rng={st['para_aw_rng_db']}dB j6={st['j6_aw']}"
            f" | drop18={st['drop18']} drop24={st['drop24']} | hi-lo={st['hi_lo_db']:+.1f}dB (err={st['hi_lo_err_db']:+.1f}dB)"
            f" | real={st['realism_ok']} loud={st['loudness_ok']}"
            if "drop18" in st
            else ""
        )
        dur_s = f" | {st['dur']}s" if "dur" in st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + dur_s + sim_s + real_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td><td><code>{html_lib.escape(str(r.get('src_bank', '-')))}</code></td>"
            f"<td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td><td>{r.get('sim_target', '-')}</td>"
            f"<td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td><td>{r.get('margin_foil', '-')}</td></tr>"
        )

    ctrl_ok = (eval_doc.get("controls") or {}).get("all_ok", "-")
    ssh_ok = (eval_doc.get("base_s_sh_audit") or {}).get("all_ok", "-")
    best_arm = str(eval_doc.get("best_arm") or "p8_v3_full")

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P8 Phase 3 v3 对比试听（P7 Baseline vs 8A vs 8A+8B vs 8A+8B+8C Full）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 1080px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #238636; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 6px 8px; text-align: left; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>Stage P8 Phase 3 v3：Track 8A v3 + Track 8B v3 + Track 8C v3 对比试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | Stage B 8/8={ctrl_ok} | s-ʂ 门禁={ssh_ok} | 推荐方案：<code>{html_lib.escape(best_arm)}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P7 生产基线（p7_clean_traj）", "0.0 MB Stage P7 生产基线", "welt_p7_clean", "P7-CLEAN")}
  {_card("P8 v3 纯频谱轨道（p8_v3_spec）", "0.0 MB Track 8A v3 + P7声门/响度", "welt_p8_v3_spec", "P8-SPEC")}
  {_card("P8 v3 频谱+韵律（p8_v3_spec_pros）", "0.0 MB Track 8A v3 + Track 8B v3", "welt_p8_v3_spec_pros", "P8-SPEC+PROS")}
  {_card("P8 v3 全量方案（p8_v3_full）", "0.0 MB Track 8A v3 + Track 8B v3 + Track 8C v3", "welt_p8_v3_full", "P8-FULL")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P7 生产基线（p7_clean_traj）", "0.0 MB Stage P7 生产基线", "sparkle_p7_clean", "P7-CLEAN")}
  {_card("P8 v3 纯频谱轨道（p8_v3_spec）", "0.0 MB Track 8A v3 + P7声门/响度", "sparkle_p8_v3_spec", "P8-SPEC")}
  {_card("P8 v3 频谱+韵律（p8_v3_spec_pros）", "0.0 MB Track 8A v3 + Track 8B v3", "sparkle_p8_v3_spec_pros", "P8-SPEC+PROS")}
  {_card("P8 v3 全量方案（p8_v3_full）", "0.0 MB Track 8A v3 + Track 8B v3 + Track 8C v3", "sparkle_p8_v3_full", "P8-FULL")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人全量定量结果</h2>
  <table><thead><tr><th>方案</th><th>底音色</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th><th>margin_foil</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p8_phase3_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P8-Phase3-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html, meta_stats


def evaluate_phase8_gates(
    *,
    rankings: list[dict[str, Any]],
    scored: dict[str, Any],
    preview_realism: dict[str, Any],
    controls: dict[str, Any],
    s_sh_audit: dict[str, Any],
    zero_ml_ok: bool,
    prior_leakage_ok: bool,
    arm_to_check: str = "p8_v3_full",
) -> dict[str, Any]:
    """Check Stage P8 Phase 3 acceptance gates against explicit coordinator targets."""
    rk_map = {r["arm"]: r for r in rankings}
    rk = rk_map.get(arm_to_check) or {}
    tag_map = {
        "p7_clean_traj": "p7_clean",
        "p8_v3_spec": "p8_v3_spec",
        "p8_v3_spec_pros": "p8_v3_spec_pros",
        "p8_v3_full": "p8_v3_full",
    }
    tag = tag_map.get(arm_to_check, arm_to_check)
    w_row = scored.get(f"welt/{arm_to_check}") or {}
    s73_row = scored.get(f"ssb0073/{arm_to_check}") or {}
    w_st = preview_realism.get(f"welt_{tag}") or {}
    sp_st = preview_realism.get(f"sparkle_{tag}") or {}

    checks = {
        "zero_ml_ok": bool(zero_ml_ok),
        "prior_leakage_ok": bool(prior_leakage_ok),
        "s_sh_all_ok": bool(s_sh_audit.get("all_ok")),
        "stage_b_all_ok": bool(controls.get("all_ok")),
        "mean_sim_ok": float(rk.get("mean_sim", 0.0)) >= PHASE8_GATES["mean_sim_min"],
        "mean_cer_ok": float(rk.get("mean_cer", 1.0)) <= PHASE8_GATES["mean_cer_max"],
        "ssb0073_sim_ok": float(s73_row.get("sim_target", 0.0)) >= PHASE8_GATES["ssb0073_sim_min"],
        "welt_sim_ok": float(w_row.get("sim_target", 0.0)) >= PHASE8_GATES["welt_sim_min"],
        "welt_cer_ok": float(w_row.get("cer", 1.0)) <= PHASE8_GATES["welt_cer_max"],
        "welt_story_sim_ok": float(w_st.get("sim_tgt", 0.0)) >= PHASE8_GATES["welt_story_sim_min"],
        "sparkle_story_sim_ok": float(sp_st.get("sim_tgt", 0.0)) >= PHASE8_GATES["sparkle_story_sim_min"],
        "welt_realism_ok": bool(w_st.get("realism_ok")),
        "welt_loudness_ok": bool(w_st.get("loudness_ok")),
        "sparkle_realism_ok": bool(sp_st.get("realism_ok")),
        "sparkle_loudness_ok": bool(sp_st.get("loudness_ok")),
    }
    return {
        "arm_checked": arm_to_check,
        "thresholds": dict(PHASE8_GATES),
        "checks": checks,
        "all_gates_ok": bool(all(checks.values())),
    }


def run_phase8_benchmark(
    *,
    out_root: Path = P8_OUT_ROOT,
    prior_path: Path = ZH_P7_PRIOR_PATH,
    spectral_preset: str | None = None,
    spectral_strength: float | None = None,
    prosody_strength: float = 0.75,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run full Stage P8 Phase 3 benchmark + audits + Stage B 8/8 + 6-paragraph preview."""
    from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()

    s_sh_audit = audit_all_bases_s_sh(min_delta_hz=1800.0)
    zero_ml = audit_source_modules_zero_ml([
        Path(__file__).resolve().parent / "zh_p8_spectral.py",
        Path(__file__).resolve().parent / "zh_p8_prosody.py",
        Path(__file__).resolve().parent / "zh_p8_glottal.py",
        Path(__file__).resolve().parent / "zh_p8_diag.py",
        Path(__file__).resolve(),
    ])
    prior_audit = audit_prior_zero_leakage(prior_path)

    ctx = load_phase8_context(out_root=out_root)
    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    ref_wavs = ctx["ref_wavs"]
    human_spec_stats = {sp: compute_4band_spectral_stats(ref_wavs[sp]) for sp in TARGET_SPECS}
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    arms = build_phase8_arms(
        ctx,
        spectral_preset=spectral_preset,
        spectral_strength=spectral_strength,
        prosody_strength=prosody_strength,
    )

    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    arm_dyn: dict[str, dict[str, Any]] = {}
    arm_wavs: dict[str, list[np.ndarray]] = {}

    for spec in arms:
        key = f"{spec['speaker']}/{spec['arm']}"
        sp = spec["speaker"]
        wavs_out: list[np.ndarray] = []
        banks_used: set[str] = set()
        f0s: list[float] = []
        dyns: list[dict[str, Any]] = []
        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            for uid, txt in dev10:
                rec = eng.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "base_voice_policy": spec["policy"],
                        "clone_profile_id": spec["pid"],
                        "imitation_strength": float(spec["imitation_strength"]),
                        "habit_imitation_strength": 0.0,
                        "deep_habit": False,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": spec["zh_p7_preset"],
                        "seed": STUDIO_SEED,
                    },
                )
                if not check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"]:
                    raise RuntimeError(f"WAV sanity failed for {key}/{uid}")
                if rec.zh_p7_bank:
                    banks_used.add(str(rec.zh_p7_bank))
                if float(rec.f0_median_hz) > 40.0:
                    f0s.append(float(rec.f0_median_hz))
                arr = np.asarray(rec.samples, dtype=np.float64)
                wavs_out.append(arr)
                dyns.append(_band_stats_wav(arr))
                judge_jobs.append((key, uid, txt, _to_16k(arr)))

        syn_f0 = float(np.median(f0s)) if f0s else 0.0
        tgt_f0 = float(human_stats[sp]["f0_med_hz"])
        df0 = round(12.0 * math.log2(syn_f0 / tgt_f0), 2) if (syn_f0 > 40.0 and tgt_f0 > 40.0) else 0.0
        src_bank = sorted(banks_used)[0] if banks_used else spec["default_bank"]
        arm_wavs[key] = wavs_out
        arm_dyn[key] = {
            "speaker": sp,
            "foil": spec["foil"],
            "arm": spec["arm"],
            "src_bank": src_bank,
            "banks_used": sorted(banks_used),
            "f0_med_hz": round(syn_f0, 2),
            "delta_f0_st": df0,
            "c1_7": {k: round(float(np.mean([d["c1_7"][k] for d in dyns])), 3) for k in ("temporal_std_db", "frame_flux_db")},
        }
        log(f"[P8-Phase3] {key}: bank={src_bank} f0={syn_f0:.1f}Hz c1..7={arm_dyn[key]['c1_7']['temporal_std_db']}", flush=True)

    judge_out: dict[str, Any] = {}
    if not skip_judge:
        log(f"[P8-Phase3] Scoring {len(judge_jobs)} Mandarin WAVs with Judge...", flush=True)
        jm = JudgeModels(load_asr=True)
        src_embs = _build_source_base_embeddings(jm)
        centroids = {
            sp: _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ps], axis=0), axis=0))
            for sp, ps in ref_map.items()
        }
        embs = {(k, uid): jm.embed(w16) for k, uid, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "zh")), judge_jobs))

        for key, meta in arm_dyn.items():
            sp = meta["speaker"]
            foil = meta["foil"]
            src_bank = meta["src_bank"]
            tot_ed, tot_ref = 0, 0
            s_tgt, s_fl, s_src = [], [], []
            utt_rows: list[dict[str, Any]] = []
            for jk, uid, ref_txt, _ in judge_jobs:
                if jk != key:
                    continue
                hyp_txt = asrs[(jk, uid)]
                r_seq = normalize_zh_cer_text(ref_txt)
                h_seq = normalize_zh_cer_text(hyp_txt)
                ed = _edit_distance(r_seq, h_seq)
                tot_ed += ed
                tot_ref += len(r_seq)
                s_tgt.append(float(np.dot(embs[(jk, uid)], centroids[sp])))
                s_fl.append(float(np.dot(embs[(jk, uid)], centroids[foil])))
                s_src.append(float(np.dot(embs[(jk, uid)], src_embs[src_bank])))
                utt_rows.append({"id": uid, "ref": ref_txt, "hyp": hyp_txt, "edits": int(ed)})
            mt, mf, ms = float(np.mean(s_tgt)), float(np.mean(s_fl)), float(np.mean(s_src))
            syn_spec = compute_4band_spectral_stats(arm_wavs[key])
            judge_out[key] = {
                "cer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_chars": int(tot_ref),
                "sim_target": round(mt, 4),
                "sim_src_base": round(ms, 4),
                "margin_src": round(mt - ms, 4),
                "sim_foil": round(mf, 4),
                "margin_foil": round(mt - mf, 4),
                "margin": round(mt - mf, 4),
                "asr_breakdown": compute_asr_error_breakdown(utt_rows),
                "residuals_vs_human": compute_4band_residuals(syn_spec, human_spec_stats[sp]),
                "samples": sorted(utt_rows, key=lambda x: (-x["edits"], x["id"]))[:4],
            }

    scored = {k: {**arm_dyn[k], **judge_out.get(k, {})} for k in arm_dyn}
    rankings = summarize_phase3_rankings(scored, PHASE8_ARMS)
    best_arm = rankings[0]["arm"] if rankings else "p8_v3_full"
    controls = run_phase8_stage_b(
        ctx,
        arm_name="p8_v3_full",
        spectral_preset=spectral_preset,
        spectral_strength=spectral_strength,
        prosody_strength=prosody_strength,
    )

    doc: dict[str, Any] = {
        "schema": "zh-nat-p8-phase3-v3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "spectral_preset": str(spectral_preset or getattr(ctx["mod_8a"], "P8_DEFAULT_PRESET", "p8_decoupled_bal")),
        "prosody_strength": float(prosody_strength),
        "audit": {"zero_ml": zero_ml, "prior": prior_audit},
        "base_s_sh_audit": s_sh_audit,
        "best_arm": best_arm,
        "ranking": rankings,
        "controls": controls,
        "arms": scored,
    }
    out_html, preview_realism = build_p8_preview_html(
        ctx=ctx,
        eval_doc=doc,
        out_root=out_root,
        spectral_preset=spectral_preset,
        spectral_strength=spectral_strength,
        prosody_strength=prosody_strength,
        log=log,
    )
    doc["preview_html"] = str(out_html)
    doc["realism_audit"] = preview_realism
    gates = evaluate_phase8_gates(
        rankings=rankings,
        scored=scored,
        preview_realism=preview_realism,
        controls=controls,
        s_sh_audit=s_sh_audit,
        zero_ml_ok=bool(zero_ml.get("ok")),
        prior_leakage_ok=bool(prior_audit.get("leakage_ok")),
        arm_to_check="p8_v3_full",
    )
    doc["gates"] = gates
    write_json(out_root / "p8_phase3_eval.json", doc)

    ctrl_parts = ", ".join(f"{k}={v['all_ok']}" for k, v in controls.items() if isinstance(v, dict))
    md = [
        "# Stage P8 Phase 3 v3 综合评测报告（`0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_arm}`** (`spectral_preset={doc['spectral_preset']}`, `prosody_strength={prosody_strength}`)",
        f"- Stage B 可控性 (`8/8`, `p8_v3_full`)：all_ok=`{controls['all_ok']}` ({ctrl_parts})",
        f"- 基准库 `s - ʂ` 门禁 (>= 1800 Hz)：all_ok=`{s_sh_audit['all_ok']}`",
        f"- 全量门禁 (`p8_v3_full` vs Phase 8 targets)：all_gates_ok=`{gates['all_gates_ok']}`",
        "",
        "## 4目标汇总排行",
        "| 方案 | 综合分 | `mean_sim` | `mean_src` | `mean_margin_src` | `mean_cer` | `mean_|ΔF0|_st` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rk in rankings:
        md.append(
            f"| `{rk['arm']}` | {rk['score']} | {rk['mean_sim']} | {rk['mean_src']} | "
            f"{rk['mean_margin_src']:+.4f} | {rk['mean_cer']} | {rk['mean_abs_f0_st']} |"
        )
    md.extend([
        "",
        "## 长句听感与响度物理门禁（6段故事 WAV，-20 dBFS）",
        "| 样本 | `crest_db` | `para_aw_rng_db` | `j6_aw` | `syl_aw_sd_db` | `drop18` | `drop24` | `hi - lo (dB)` | `err vs ref (dB)` | `realism_ok` | `loudness_ok` | `sim_tgt` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|",
    ])
    for k, st in preview_realism.items():
        md.append(
            f"| `{k}` | {st['crest_db']} | {st['para_aw_rng_db']} | {st['j6_aw']} | {st['syl_aw_sd_db']} | "
            f"{st['drop18']} | {st['drop24']} | {st['hi_lo_db']:+.2f} | {st['hi_lo_err_db']:+.2f} | "
            f"{st['realism_ok']} | {st['loudness_ok']} | {st.get('sim_tgt', '-')} |"
        )
    md.extend([
        "",
        "## 分说话人明细",
        "| 目标 / 方案 | 底音色 | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{r.get('src_bank', '-')}` | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin_foil', '-')} |"
        )
    (out_root / "p8_phase3_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P8 Phase 3 benchmark & preview generator.")
    ap.add_argument("--out-root", type=Path, default=P8_OUT_ROOT)
    ap.add_argument("--spectral-preset", type=str, default=None)
    ap.add_argument("--spectral-strength", type=float, default=None)
    ap.add_argument("--prosody-strength", type=float, default=0.75)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    doc = run_phase8_benchmark(
        out_root=args.out_root,
        spectral_preset=args.spectral_preset,
        spectral_strength=args.spectral_strength,
        prosody_strength=float(args.prosody_strength),
        skip_judge=bool(args.skip_judge),
    )
    print(f"best_arm={doc['best_arm']} all_gates_ok={doc['gates']['all_gates_ok']} checks={doc['gates']['checks']}")


if __name__ == "__main__":
    main()
