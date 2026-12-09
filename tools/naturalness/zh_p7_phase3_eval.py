"""Stage P7 Phase 3: Independent Auditor, Integrator, & Full 4-Target Benchmark Harness.

Combines Track 3A (`zh_p7_eigenvtract_prior`), Track 3B (`zh_p7_multiprototype_router`),
and Track 3C (`zh_p7_glottal_rules`) with strictly 0.0 MB runtime neural network weights,
zero-duplicate `sim_src_base` capture, 8/8 Stage B controllability gates, `s - ʂ` audit,
and an equalized `-20 dBFS` HTML preview (`p7_phase3_preview.html`).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import html as html_lib
import importlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _concat_with_pauses, _synth_paras
from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .en_nat_step3_diag import _synth_s13
from .invisible_gf_zh_demo import _build_sparkle_ref_preview
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    OUT_ROOT as P6_OUT_ROOT,
    _audio_data_uri,
    _bank_patches,
    _human_ref_acoustic_stats,
    _read_24k_pcm,
    _run_stage_b_controls,
    _score_zh_arms,
    collect_p6_zh_excluded_texts,
    load_p6_zh_eval_texts,
    normalize_zh_cjk,
)
from .zh_nat_p6_male_v2 import BANK_NAME as MALE_V2_BANK, V2_F5_DIR, _v2_arm_patches
from .zh_nat_p6_studio_male import BANK_NAME as STUDIO_MALE_BANK, audit_s_sh_separation
from .zh_p7_highorder_clone import OUT_ROOT, SRC_FEMALE_REF, SRC_MALE_REF, _materialize_p7_refs
from .zh_p7_phase2_clone import (
    _P72ClonePatch,
    build_same_domain_source_stats,
    extract_contiguous_target_pool,
    fit_p72_pair_model,
)

FEMALE_P6_BANK = "f5_zh_female_500"
EIGEN_PRIOR_PATH = OUT_ROOT / "p7_eigenvtract_prior.npz"
FORBIDDEN_SPEAKERS = ("welt", "ssb0073", "sparkle", "ssb0005", "ssb0139", "ssb0966")
ML_IMPORT_MODULES = ("torch", "torchaudio", "onnxruntime", "transformers", "safetensors", "tensorflow")

TARGET_SPECS: dict[str, dict[str, str]] = {
    "welt": {"gender": "male", "foil": "ssb0073", "pid": "hsr_welt_zh", "policy": "male_s16", "default_bank": MALE_V2_BANK},
    "ssb0073": {"gender": "male", "foil": "welt", "pid": "p7_eval_ssb0073", "policy": "male_s16", "default_bank": MALE_V2_BANK},
    "sparkle": {"gender": "female", "foil": "ssb0005", "pid": "hsr_sparkle_zh", "policy": "female_sf", "default_bank": FEMALE_P6_BANK},
    "ssb0005": {"gender": "female", "foil": "sparkle", "pid": "p7_eval_ssb0005", "policy": "female_sf", "default_bank": FEMALE_P6_BANK},
}

PHASE3_ALL_ARMS: tuple[str, ...] = (
    "p6_default_hq",
    "p6_v2_coral_hi",
    "p72_a5",
    "3A_eigenvtract",
    "3B_routed_base",
    "3C_glottal",
    "3A+3B",
    "3A+3B+3C_balanced",
    "3A+3B+3C_strong",
)

PHASE35_ARMS: tuple[str, ...] = (
    "p6_default_hq",
    "p73_3A+3B",
    "p73_3A+3B+3C_balanced",
    "p735_bandsplit_crisp",
    "p735_bandsplit_hi",
    "p735_default_3C",
    "p735_full_polished",
    "p735_full_hi",
)

PHASE36_ARMS: tuple[str, ...] = (
    "p735_default_3C",
    "p736_smooth_natural",
    "p736_smooth_no_subharm",
)

PHASE37_ARMS: tuple[str, ...] = (
    "p736_smooth_no_subharm",
    "p737_clean_loud",
    "p737_timbre_hi",
)

PHASE38_ARMS: tuple[str, ...] = (
    "p737_clean_loud",
    "p738_clean_traj",
    "p738_timbre_traj",
)


def _studio_male_ref_paths(limit: int = 5) -> list[Path]:
    """Return clean studio reference clip paths used for `studio_zh_male_500` source embedding."""
    audit_p = P6_OUT_ROOT / STUDIO_MALE_BANK / "split_audit.json"
    if not audit_p.is_file():
        return []
    sa = read_json(audit_p)
    manifest_p = Path(str(sa.get("source_manifest") or ""))
    if not manifest_p.is_file():
        return []
    man = read_json(manifest_p)
    sel = set(sa.get("selected_ids") or ())
    paths: list[Path] = []
    for row in man.get("utterances", []):
        if row.get("id") in sel:
            wp = Path(str(row.get("path") or ""))
            if wp.is_file():
                paths.append(wp)
                if len(paths) >= int(limit):
                    break
    return paths


def _build_source_base_embeddings(jm: Any) -> dict[str, np.ndarray]:
    """Build speaker embeddings keyed by base bank name for accurate `sim_src_base` scoring."""
    from tools.judge.judge_cli import load_audio_16k_mono

    out: dict[str, np.ndarray] = {
        MALE_V2_BANK: jm.embed(load_audio_16k_mono(SRC_MALE_REF)),
        FEMALE_P6_BANK: jm.embed(load_audio_16k_mono(SRC_FEMALE_REF)),
    }
    studio_paths = _studio_male_ref_paths(limit=5)
    if studio_paths:
        embs = [jm.embed(load_audio_16k_mono(p)) for p in studio_paths]
        out[STUDIO_MALE_BANK] = _l2_norm(np.mean(np.stack(embs, axis=0), axis=0))
    else:
        out[STUDIO_MALE_BANK] = out[MALE_V2_BANK]
    return out


def audit_npz_zero_pickle_and_size(npz_path: Path, *, max_mb: float = 3.0) -> dict[str, Any]:
    """Verify `.npz` loads cleanly with `allow_pickle=False` and stays below `max_mb`."""
    if not npz_path.is_file():
        return {"exists": False, "ok": False, "error": f"Missing artifact: {npz_path}"}
    size_mb = float(npz_path.stat().st_size) / (1024.0 * 1024.0)
    with np.load(npz_path, allow_pickle=False) as d:
        keys = list(d.files)
        shapes = {k: tuple(int(x) for x in d[k].shape) for k in keys}
        dtypes = {k: str(d[k].dtype) for k in keys}
        has_object = any(dt == "object" for dt in dtypes.values())
    ok = (not has_object) and (size_mb <= float(max_mb)) and len(keys) > 0
    return {
        "exists": True,
        "path": str(npz_path),
        "size_mb": round(size_mb, 4),
        "max_mb": float(max_mb),
        "n_keys": len(keys),
        "keys": keys,
        "has_object_dtype": has_object,
        "ok": bool(ok),
    }


def audit_prior_zero_leakage(prior_npz: Path) -> dict[str, Any]:
    """Inspect offline prior metadata keys for speaker or evaluation-text leakage."""
    info = audit_npz_zero_pickle_and_size(prior_npz, max_mb=3.0)
    if not info.get("ok"):
        return {**info, "leakage_ok": False}

    excl_texts = collect_p6_zh_excluded_texts()
    leaked_items: list[str] = []
    n_speakers = None
    with np.load(prior_npz, allow_pickle=False) as d:
        for k in d.files:
            arr = d[k]
            if arr.dtype.kind in ("U", "S"):
                vals = [str(x) for x in arr.reshape(-1)]
                if "speaker" in k.lower() or "spk" in k.lower():
                    n_speakers = len(vals)
                for v in vals:
                    vl = v.strip().lower()
                    if any(fs in vl for fs in FORBIDDEN_SPEAKERS):
                        leaked_items.append(f"{k}:{v}")
                    vn = normalize_zh_cjk(v)
                    if vn and vn in excl_texts:
                        leaked_items.append(f"{k}:text:{vn[:16]}")
    return {
        **info,
        "n_speakers_recorded": n_speakers,
        "leaked_items": leaked_items,
        "leakage_ok": len(leaked_items) == 0,
    }


def audit_source_modules_zero_ml(module_paths: list[Path]) -> dict[str, Any]:
    """Static AST/import check ensuring Track 3A/3B/3C modules do not import neural ML runtimes."""
    hits: dict[str, list[str]] = {}
    for mp in module_paths:
        if not mp.is_file():
            hits[str(mp)] = ["MISSING_FILE"]
            continue
        txt = mp.read_text(encoding="utf-8")
        found: list[str] = []
        for line in txt.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                for mod in ML_IMPORT_MODULES:
                    if f" {mod}" in f" {stripped}" or f"from {mod}" in stripped:
                        found.append(stripped)
        if found:
            hits[str(mp)] = found
    return {"checked": [str(p) for p in module_paths], "violations": hits, "ok": len(hits) == 0}


def audit_all_bases_s_sh(*, min_delta_hz: float = 1800.0) -> dict[str, Any]:
    """Verify `s - ʂ` spectral-centroid separation across all 3 candidate 0.0 MB Mandarin bases."""
    banks = {
        "male_v2": P6_OUT_ROOT / MALE_V2_BANK / f"knowledge_{MALE_V2_BANK}.npz",
        "studio_male": P6_OUT_ROOT / STUDIO_MALE_BANK / f"knowledge_{STUDIO_MALE_BANK}.npz",
        "female_p6": P6_OUT_ROOT / FEMALE_P6_BANK / f"knowledge_{FEMALE_P6_BANK}.npz",
    }
    res: dict[str, Any] = {}
    all_ok = True
    for label, kb_p in banks.items():
        if not kb_p.is_file():
            res[label] = {"ok": False, "error": f"Missing KB {kb_p}"}
            all_ok = False
            continue
        r = audit_s_sh_separation(kb_p, min_delta_hz=min_delta_hz)
        res[label] = r
        if not r.get("passed", r.get("ok", False)):
            all_ok = False
    return {"bases": res, "min_delta_hz": float(min_delta_hz), "all_ok": bool(all_ok)}


def _load_track_modules() -> tuple[Any, Any, Any]:
    mod_a = importlib.import_module("tools.naturalness.zh_p7_eigenvtract_prior")
    mod_b = importlib.import_module("tools.naturalness.zh_p7_multiprototype_router")
    mod_c = importlib.import_module("tools.naturalness.zh_p7_glottal_rules")
    return mod_a, mod_b, mod_c


def load_phase3_context(
    *,
    out_root: Path = OUT_ROOT,
    prior_path: Path = EIGEN_PRIOR_PATH,
    with_tracks: bool = True,
) -> dict[str, Any]:
    """Load engine, materialized refs, target profiles, same-domain source stats, and Track 3A/3B/3C state."""
    ref_map = _materialize_p7_refs(out_root)
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p7_ssb0073", profile_id="p7_eval_ssb0073")
    ssb5_prof = extract_clone_profile_from_wavs(ref_map["ssb0005"], name="p7_ssb0005", profile_id="p7_eval_ssb0005")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[ssb5_prof.profile_id] = ssb5_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
        sparkle_prof = eng._clone_profiles["hsr_sparkle_zh"]

    profs = {
        "welt": welt_prof,
        "ssb0073": ssb73_prof,
        "sparkle": sparkle_prof,
        "ssb0005": ssb5_prof,
    }
    wavs_map = {sp: [_read_24k_pcm(p)[0] for p in ref_map[sp]] for sp in TARGET_SPECS}

    src_stats_by_bank = {
        MALE_V2_BANK: build_same_domain_source_stats(MALE_V2_BANK, out_root=out_root),
        FEMALE_P6_BANK: build_same_domain_source_stats(FEMALE_P6_BANK, out_root=out_root),
    }

    tgt_meta: dict[str, dict[str, Any]] = {}
    p72_default_models: dict[str, dict[str, Any]] = {}
    for sp, ts in TARGET_SPECS.items():
        prof = profs[sp]
        def_bank = ts["default_bank"]
        tgt_meta[sp] = {**ts, "prof": prof, "wavs": wavs_map[sp], "src_stats": src_stats_by_bank[def_bank]}
        pool = extract_contiguous_target_pool(wavs_map[sp], prof)
        tgt_meta[sp]["pool"] = pool
        p72_default_models[sp] = fit_p72_pair_model(src_stats_by_bank[def_bank], pool)

    ctx: dict[str, Any] = {
        "eng": eng,
        "ref_map": ref_map,
        "profs": profs,
        "wavs_map": wavs_map,
        "src_stats_by_bank": src_stats_by_bank,
        "tgt_meta": tgt_meta,
        "p72_default_models": p72_default_models,
    }

    if with_tracks:
        mod_a, mod_b, mod_c = _load_track_modules()
        prior = mod_a.load_eigenvtract_prior(prior_path)

        routed_by_sp: dict[str, dict[str, Any]] = {}
        routed_legacy_by_sp: dict[str, dict[str, Any]] = {}
        p72_routed_models: dict[str, dict[str, Any]] = {}
        eigen_default_models: dict[str, dict[str, Any]] = {}
        eigen_routed_models: dict[str, dict[str, Any]] = {}
        glottal_by_sp: dict[str, dict[str, Any]] = {}

        for sp, tm in tgt_meta.items():
            prof = tm["prof"]
            wavs = tm["wavs"]
            r_info, r_patches, r_src_stats = mod_b.get_routed_base_patches(prof)
            r_bank = str(r_info["bank_name"])
            src_stats_by_bank[r_bank] = r_src_stats
            routed_by_sp[sp] = {"info": r_info, "patches": r_patches, "src_stats": r_src_stats}
            if r_bank == STUDIO_MALE_BANK:
                leg_info, leg_patches, _ = mod_b.get_routed_base_patches(
                    prof,
                    same_domain_voiced=False,
                    rate_comp_override=1.1038,
                )
                routed_legacy_by_sp[sp] = {"info": leg_info, "patches": leg_patches, "src_stats": r_src_stats}
            else:
                routed_legacy_by_sp[sp] = routed_by_sp[sp]
            p72_routed_models[sp] = (
                p72_default_models[sp]
                if r_bank == tm["default_bank"]
                else fit_p72_pair_model(r_src_stats, tm["pool"])
            )
            tgt_eigen = mod_a.enroll_speaker_eigenvtract(wavs, prof, prior)
            eigen_default_models[sp] = {"src_stats": tm["src_stats"], "tgt_model": tgt_eigen, "pair_model": p72_default_models[sp]}
            eigen_routed_models[sp] = {"src_stats": r_src_stats, "tgt_model": tgt_eigen, "pair_model": p72_routed_models[sp]}
            glottal_by_sp[sp] = mod_c.extract_glottal_dynamics(wavs, prof)

        ctx.update(
            {
                "mod_a": mod_a,
                "mod_b": mod_b,
                "mod_c": mod_c,
                "prior": prior,
                "routed_by_sp": routed_by_sp,
                "routed_legacy_by_sp": routed_legacy_by_sp,
                "p72_routed_models": p72_routed_models,
                "eigen_default_models": eigen_default_models,
                "eigen_routed_models": eigen_routed_models,
                "glottal_by_sp": glottal_by_sp,
            }
        )

    return ctx


def _make_eigen_patch(
    mod_a: Any,
    *,
    src_stats: dict[str, Any],
    tgt_model: dict[str, Any],
    pair_model: dict[str, Any],
    strength: float,
    preset: str = "default",
) -> Any:
    """Instantiate `_P73AEigenPatch` supporting its exact signature cleanly."""
    import inspect

    cls = mod_a._P73AEigenPatch
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    kw: dict[str, Any] = {}
    if "src_stats" in params:
        kw["src_stats"] = src_stats
    if "tgt_model" in params:
        kw["tgt_model"] = tgt_model
    if "pair_model" in params:
        kw["pair_model"] = pair_model
    if "strength_override" in params:
        kw["strength_override"] = float(strength)
    elif "strength" in params:
        kw["strength"] = float(strength)
    if "preset" in params:
        kw["preset"] = str(preset)
    if kw:
        return cls(**kw)
    return cls(src_stats, tgt_model)


def _make_glottal_patch(
    mod_c: Any,
    *,
    tgt_glottal: dict[str, Any],
    strength: float,
    stabilize_loudness: bool | None = None,
    limit_crest: bool | None = None,
) -> Any:
    """Instantiate `_P73CGlottalPatch` cleanly."""
    import inspect

    cls = mod_c._P73CGlottalPatch
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    kw: dict[str, Any] = {}
    if "tgt_glottal" in params:
        kw["tgt_glottal"] = tgt_glottal
    if "strength_scale" in params:
        kw["strength_scale"] = float(strength) / 0.90
    elif "strength" in params:
        kw["strength"] = float(strength)
    if stabilize_loudness is not None and "stabilize_loudness" in params:
        kw["stabilize_loudness"] = bool(stabilize_loudness)
    if limit_crest is not None and "limit_crest" in params:
        kw["limit_crest"] = bool(limit_crest)
    if kw:
        return cls(**kw)
    return cls(tgt_glottal)


def build_phase3_arms(
    ctx: dict[str, Any],
    *,
    include_baselines: bool = True,
    selected_arms: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic ZH_DEV10 evaluation arm specs across baselines, track ablations, and combined systems."""
    tgt_meta = ctx["tgt_meta"]
    p72_def = ctx["p72_default_models"]
    m_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    f_patches = _bank_patches(P6_OUT_ROOT, FEMALE_P6_BANK, "sf")

    has_tracks = all(k in ctx for k in ("mod_a", "mod_c", "routed_by_sp"))
    arms: list[dict[str, Any]] = []

    def _want(name: str) -> bool:
        return True if selected_arms is None else (name in selected_arms)

    for sp, tm in tgt_meta.items():
        base_ps = m_patches if tm["gender"] == "male" else f_patches
        def_bank = tm["default_bank"]

        if include_baselines and _want("p6_default_hq"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p6_default_hq",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "hq",
                "src_bank": def_bank,
                "patches": base_ps,
            })
        if include_baselines and tm["gender"] == "male" and _want("p6_v2_coral_hi"):
            _, v2_hi_ps = _v2_arm_patches(P6_OUT_ROOT, "v2_coral_hi_no_refine")
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p6_v2_coral_hi",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "hq",
                "src_bank": def_bank,
                "patches": v2_hi_ps,
            })
        if include_baselines and _want("p72_a5"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p72_a5",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "realtime",
                "src_bank": def_bank,
                "patches": [*base_ps, _P72ClonePatch(p72_def[sp], mode="p72_a5_class12_strong_viterbi")],
            })

        if not has_tracks:
            continue

        mod_a = ctx["mod_a"]
        mod_c = ctx["mod_c"]
        r_entry = ctx["routed_by_sp"][sp]
        r_info = r_entry["info"]
        r_patches = r_entry["patches"]
        r_bank = str(r_info["bank_name"])
        r_policy = str(r_info["base_policy"])
        p72_r = ctx["p72_routed_models"][sp]
        eig_def = ctx["eigen_default_models"][sp]
        eig_r = ctx["eigen_routed_models"][sp]
        glot = ctx["glottal_by_sp"][sp]

        if _want("3A_eigenvtract"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "3A_eigenvtract",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "realtime",
                "src_bank": def_bank,
                "patches": [*base_ps, _make_eigen_patch(mod_a, **eig_def, strength=0.90)],
            })
        if _want("3B_routed_base"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "3B_routed_base",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [*r_patches, _P72ClonePatch(p72_r, mode="p72_a5_class12_strong_viterbi")],
            })
        if _want("3C_glottal"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "3C_glottal",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "realtime",
                "src_bank": def_bank,
                "patches": [
                    *base_ps,
                    _P72ClonePatch(p72_def[sp], mode="p72_a5_class12_strong_viterbi"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.90),
                ],
            })
        if _want("3A+3B"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "3A+3B",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [*r_patches, _make_eigen_patch(mod_a, **eig_r, strength=0.90)],
            })
        if _want("3A+3B+3C_balanced"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "3A+3B+3C_balanced",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.80),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.75),
                ],
            })
        if _want("3A+3B+3C_strong"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "3A+3B+3C_strong",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.95),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.95),
                ],
            })

    return arms


def build_phase35_arms(
    ctx: dict[str, Any],
    *,
    selected_arms: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 3.5 comparison arms (`p6_default_hq`, `p73_*`, and `p735_*` polished configs)."""
    tgt_meta = ctx["tgt_meta"]
    m_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    f_patches = _bank_patches(P6_OUT_ROOT, FEMALE_P6_BANK, "sf")
    mod_a = ctx["mod_a"]
    mod_c = ctx["mod_c"]
    routed_leg = ctx.get("routed_legacy_by_sp") or ctx["routed_by_sp"]
    arms: list[dict[str, Any]] = []

    def _want(name: str) -> bool:
        return True if selected_arms is None else (name in selected_arms)

    for sp, tm in tgt_meta.items():
        base_ps = m_patches if tm["gender"] == "male" else f_patches
        def_bank = tm["default_bank"]
        r_entry = ctx["routed_by_sp"][sp]
        r_info = r_entry["info"]
        r_patches = r_entry["patches"]
        r_bank = str(r_info["bank_name"])
        r_policy = str(r_info["base_policy"])
        leg_patches = routed_leg[sp]["patches"]
        eig_r = ctx["eigen_routed_models"][sp]
        glot = ctx["glottal_by_sp"][sp]

        if _want("p6_default_hq"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p6_default_hq",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "hq",
                "src_bank": def_bank,
                "patches": base_ps,
            })
        if _want("p73_3A+3B"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p73_3A+3B",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [*leg_patches, _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="default")],
            })
        if _want("p73_3A+3B+3C_balanced"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p73_3A+3B+3C_balanced",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *leg_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.80, preset="default"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.75),
                ],
            })
        if _want("p735_bandsplit_crisp"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p735_bandsplit_crisp",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [*r_patches, _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="bandsplit_crisp")],
            })
        if _want("p735_bandsplit_hi"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p735_bandsplit_hi",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [*r_patches, _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="bandsplit_hi")],
            })
        if _want("p735_default_3C"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p735_default_3C",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="default"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.85),
                ],
            })
        if _want("p735_full_polished"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p735_full_polished",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="bandsplit_crisp"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.85),
                ],
            })
        if _want("p735_full_hi"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p735_full_hi",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.92, preset="bandsplit_hi"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.85),
                ],
            })

    return arms


def score_arms_with_captured_src_sim(
    eng: LarynxStudioEngine,
    arms: list[dict[str, Any]],
    dev10: list[tuple[str, str]],
    ref_map: dict[str, list[Path]],
    human_stats: dict[str, Any],
    *,
    skip_judge: bool = False,
    log=print,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run `_score_zh_arms` with zero-duplicate 16 kHz audio capture for exact `sim_src_base`."""
    from . import zh_nat_p6_bank as _p6b

    captured_w16: list[np.ndarray] = []
    real_to_16k = _p6b._to_16k
    real_synth_s13 = _p6b._synth_s13
    n_utt_eval = len(dev10)

    def _cap_to_16k(w24: np.ndarray) -> np.ndarray:
        w16 = real_to_16k(w24)
        captured_w16.append(w16)
        return w16

    def _synth_s13_rate(*args: Any, **kwargs: Any):
        if arms and any("clone_rate" in a for a in arms):
            arm_idx = min(len(arms) - 1, len(captured_w16) // max(1, n_utt_eval))
            kwargs["clone_rate"] = bool(arms[arm_idx].get("clone_rate", kwargs.get("clone_rate", False)))
        return real_synth_s13(*args, **kwargs)

    with ExitStack() as st:
        st.enter_context(patch.object(_p6b, "_to_16k", _cap_to_16k))
        if any("clone_rate" in a for a in arms):
            st.enter_context(patch.object(_p6b, "_synth_s13", _synth_s13_rate))
        scored, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)

    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels

        if len(captured_w16) != len(arms) * len(dev10):
            raise RuntimeError(f"Captured audio count mismatch: {len(captured_w16)} vs {len(arms) * len(dev10)}")
        jm = JudgeModels(load_asr=False)
        src_embs = _build_source_base_embeddings(jm)
        n_utt = len(dev10)
        for idx_a, spec in enumerate(arms):
            key = spec.get("key") or f"{spec['speaker']}/{spec['arm']}"
            row = scored[key]
            src_bank = str(spec.get("src_bank") or TARGET_SPECS[spec["speaker"]]["default_bank"])
            src_emb = src_embs.get(src_bank, src_embs[MALE_V2_BANK])
            slice_w = captured_w16[idx_a * n_utt : (idx_a + 1) * n_utt]
            ss = float(np.mean([float(np.dot(jm.embed(w16), src_emb)) for w16 in slice_w]))
            row["src_bank"] = src_bank
            row["sim_src_base"] = round(ss, 4)
            row["margin_src"] = round(float(row.get("sim_target", 0.0)) - ss, 4)

    return scored, human_sim


def summarize_phase3_rankings(scored: dict[str, Any], arm_names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Aggregate 4-target mean `sim_target`, `sim_src_base`, `margin_src`, `cer`, and composite score."""
    rows: list[dict[str, Any]] = []
    for arm in arm_names:
        rs = [scored[f"{sp}/{arm}"] for sp in TARGET_SPECS if "sim_target" in scored.get(f"{sp}/{arm}", {})]
        if len(rs) != len(TARGET_SPECS):
            continue
        m_sim = float(np.mean([r["sim_target"] for r in rs]))
        m_src = float(np.mean([r["sim_src_base"] for r in rs]))
        m_mar = float(np.mean([r["margin_src"] for r in rs]))
        m_cer = float(np.mean([r["cer"] for r in rs]))
        m_f0_err = float(np.mean([abs(float(r.get("delta_f0_st", 0.0))) for r in rs]))
        score = m_sim + 0.35 * m_mar - 0.85 * m_cer
        rows.append(
            {
                "arm": arm,
                "score": round(score, 4),
                "mean_sim": round(m_sim, 4),
                "mean_src": round(m_src, 4),
                "mean_margin_src": round(m_mar, 4),
                "mean_cer": round(m_cer, 4),
                "mean_abs_f0_st": round(m_f0_err, 3),
            }
        )
    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows


def run_phase3_stage_b(ctx: dict[str, Any], *, arm_name: str = "3A+3B+3C_balanced") -> dict[str, Any]:
    """Run 8/8 Stage B controllability checks on `welt`, `ssb0073`, and `sparkle`."""
    eng = ctx["eng"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase3_arms(ctx, include_baselines=True)}
    out: dict[str, Any] = {}
    for sp in ("welt", "ssb0073", "sparkle"):
        key = f"{sp}/{arm_name}"
        if key not in arm_map:
            key = f"{sp}/p72_a5"
        spec = arm_map[key]
        res = _run_stage_b_controls(eng, ctx["tgt_meta"][sp]["prof"], base_policy=spec["policy"], patches=spec["patches"])
        out[sp] = {**res, "arm_tested": key, "policy": spec["policy"], "src_bank": spec["src_bank"]}
    out["all_ok"] = bool(all(v["all_ok"] for v in out.values() if isinstance(v, dict)))
    return out


def build_p73_preview_html(
    *,
    ctx: dict[str, Any] | None = None,
    eval_doc: dict[str, Any] | None = None,
    out_root: Path = OUT_ROOT,
    log=print,
) -> Path:
    """Build equalized `-20 dBFS` HTML comparison page (`REF / F5-335M / P6-BEST / P7.2-A5 / P7.3-BALANCED / P7.3-STRONG`)."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase3_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if eval_doc is None:
        ep = out_root / "p7_phase3_eval.json"
        eval_doc = read_json(ep) if ep.is_file() else {}
    if ctx is None:
        ctx = load_phase3_context(out_root=out_root, with_tracks=True)

    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase3_arms(ctx, include_baselines=True)}
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    def _run_spec(spec: dict[str, Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": str(spec.get("quality_tier") or "realtime"),
            "base_voice_policy": spec["policy"],
            "deep_habit": False,
            "clone_profile_id": spec["pid"],
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log("[P7.3-Preview] Synthesizing Welt & Sparkle long-form WAVs...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p6_best": _run_spec(arm_map["welt/p6_v2_coral_hi"]),
        "welt_p72_a5": _run_spec(arm_map["welt/p72_a5"]),
        "welt_p73_balanced": _run_spec(arm_map["welt/3A+3B+3C_balanced"]),
        "welt_p73_strong": _run_spec(arm_map["welt/3A+3B+3C_strong"]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p6_best": _run_spec(arm_map["sparkle/p6_default_hq"]),
        "sparkle_p72_a5": _run_spec(arm_map["sparkle/p72_a5"]),
        "sparkle_p73_balanced": _run_spec(arm_map["sparkle/3A+3B+3C_balanced"]),
        "sparkle_p73_strong": _run_spec(arm_map["sparkle/3A+3B+3C_strong"]),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    jm = JudgeModels(load_asr=False)
    src_embs = _build_source_base_embeddings(jm)
    centroids = {
        "welt": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["welt"]], axis=0), axis=0)),
        "sparkle": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["sparkle"]], axis=0), axis=0)),
    }

    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        sp = "welt" if k.startswith("welt_") else "sparkle"
        src_bank = MALE_V2_BANK if (sp == "welt" and "p73" not in k) else (
            arm_map[f"{sp}/3A+3B+3C_balanced"]["src_bank"] if "p73" in k else FEMALE_P6_BANK
        )
        emb = jm.embed(_to_16k(arr))
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[src_bank])), 4),
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key)
        st_s = f" | {st['dur']}s | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td><td><code>{html_lib.escape(str(r.get('src_bank', '-')))}</code></td>"
            f"<td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td><td>{r.get('sim_target', '-')}</td>"
            f"<td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    ctrl_ok = (eval_doc.get("controls") or {}).get("all_ok", "-")
    ssh_ok = (eval_doc.get("base_s_sh_audit") or {}).get("all_ok", "-")
    best_arm = str(eval_doc.get("best_arm") or "3A+3B+3C_balanced")
    hi_arm = str(eval_doc.get("highest_sim_arm") or "3A+3B+3C_strong")

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 3：Eigen-Vocal-Tract + 多原型路由 + 物理声门试听（Welt + Sparkle）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 1020px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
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
<h1>Stage P7 Phase 3：Eigen-Vocal-Tract + 多原型路由 + 物理声门规则试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | Stage B 8/8={ctrl_ok} | s-ʂ 门禁={ssh_ok} | 综合最佳：<code>{html_lib.escape(best_arm)}</code> | 高相似度：<code>{html_lib.escape(hi_arm)}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P6 基线最佳（p6_v2_coral_hi）", "0.0 MB 旧克隆器", "welt_p6_best", "P6-BEST")}
  {_card("P7.2 强基线（p72_a5）", "0.0 MB 12类 Viterbi", "welt_p72_a5", "P7.2-A5")}
  {_card("P7.3 平衡档（3A+3B+3C_balanced）", "0.0 MB Eigen + 路由 + 声门", "welt_p73_balanced", "P7.3-BAL")}
  {_card("P7.3 高保真强档（3A+3B+3C_strong）", "0.0 MB Eigen + 路由 + 声门", "welt_p73_strong", "P7.3-STR")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P6 基线最佳（p6_default_hq）", "0.0 MB 旧克隆器", "sparkle_p6_best", "P6-BEST")}
  {_card("P7.2 强基线（p72_a5）", "0.0 MB 12类 Viterbi", "sparkle_p72_a5", "P7.2-A5")}
  {_card("P7.3 平衡档（3A+3B+3C_balanced）", "0.0 MB Eigen + 路由 + 声门", "sparkle_p73_balanced", "P7.3-BAL")}
  {_card("P7.3 高保真强档（3A+3B+3C_strong）", "0.0 MB Eigen + 路由 + 声门", "sparkle_p73_strong", "P7.3-STR")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人全量定量结果</h2>
  <table><thead><tr><th>方案</th><th>底音色</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th><th>margin_foil</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase3_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7.3-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def run_phase3_benchmark(
    *,
    out_root: Path = OUT_ROOT,
    prior_path: Path = EIGEN_PRIOR_PATH,
    skip_judge: bool = False,
    with_tracks: bool = True,
    log=print,
) -> dict[str, Any]:
    """Run full Phase 3 audit + 4-target ZH_DEV10 benchmark + 8/8 Stage B controls."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    s_sh_audit = audit_all_bases_s_sh(min_delta_hz=1800.0)
    if not s_sh_audit["all_ok"]:
        raise RuntimeError(f"Base s-sh separation audit FAILED: {s_sh_audit}")

    audit_info: dict[str, Any] = {"s_sh": s_sh_audit}
    if with_tracks:
        track_files = [
            REPO_ROOT / "tools" / "naturalness" / "zh_p7_eigenvtract_prior.py",
            REPO_ROOT / "tools" / "naturalness" / "zh_p7_multiprototype_router.py",
            REPO_ROOT / "tools" / "naturalness" / "zh_p7_glottal_rules.py",
        ]
        zero_ml = audit_source_modules_zero_ml(track_files)
        leak = audit_prior_zero_leakage(prior_path)
        audit_info["zero_ml_imports"] = zero_ml
        audit_info["prior_audit"] = leak
        if not zero_ml["ok"]:
            raise RuntimeError(f"Zero-ML static import audit FAILED: {zero_ml}")
        if not leak.get("leakage_ok", False):
            raise RuntimeError(f"Prior zero-pickle/leakage audit FAILED: {leak}")

    ctx = load_phase3_context(out_root=out_root, prior_path=prior_path, with_tracks=with_tracks)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ctx["ref_map"].items()}
    arms = build_phase3_arms(ctx, include_baselines=True)
    scored, human_sim = score_arms_with_captured_src_sim(
        ctx["eng"],
        arms,
        dev10,
        ctx["ref_map"],
        human_stats,
        skip_judge=skip_judge,
        log=log,
    )

    arm_names = PHASE3_ALL_ARMS if with_tracks else ("p6_default_hq", "p72_a5")
    rankings = summarize_phase3_rankings(scored, arm_names)
    best_arm = rankings[0]["arm"] if rankings else ("3A+3B+3C_balanced" if with_tracks else "p72_a5")
    hi_arm = str(max(rankings, key=lambda x: x["mean_sim"])["arm"]) if rankings else best_arm

    controls = run_phase3_stage_b(ctx, arm_name=best_arm if with_tracks else "p72_a5")
    if not controls["all_ok"]:
        raise RuntimeError(f"Phase 3 Stage B controls FAILED: {controls}")

    routing_summary = (
        {sp: {"bank": v["info"]["bank_name"], "policy": v["info"]["base_policy"], "rate_comp": v["info"].get("rate_comp")} for sp, v in ctx["routed_by_sp"].items()}
        if with_tracks
        else {}
    )

    doc = {
        "schema": "zh-nat-p7-phase3-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "audit": audit_info,
        "routing": routing_summary,
        "best_arm": best_arm,
        "highest_sim_arm": hi_arm,
        "ranking": rankings,
        "controls": controls,
        "base_s_sh_audit": s_sh_audit,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ctx["ref_map"]},
        "arms": scored,
    }
    write_json(out_root / "p7_phase3_eval.json", doc)

    ctrl_parts = ", ".join(f"{k}={v['all_ok']}" for k, v in controls.items() if isinstance(v, dict))
    md = [
        "# Stage P7 Phase 3 全量评测（Eigen-Vocal-Tract + 多原型路由 + 物理声门规则，`0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_arm}`** | 最高相似度方案：**`{hi_arm}`**",
        f"- 可控性 Stage B (`8/8`)：all_ok=`{controls['all_ok']}` ({ctrl_parts})",
        f"- 基准库 `s - ʂ` 门禁 (>= 1800 Hz)：all_ok=`{s_sh_audit['all_ok']}`",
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
        "## 分说话人明细",
        "| 目标 / 方案 | 底音色 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{r.get('src_bank', '-')}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase3_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def _run_phase35_audit(prior_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    s_sh_audit = audit_all_bases_s_sh(min_delta_hz=1800.0)
    if not s_sh_audit["all_ok"]:
        raise RuntimeError(f"Base s-sh separation audit FAILED: {s_sh_audit}")
    track_files = [
        REPO_ROOT / "tools" / "naturalness" / "zh_p7_eigenvtract_prior.py",
        REPO_ROOT / "tools" / "naturalness" / "zh_p7_multiprototype_router.py",
        REPO_ROOT / "tools" / "naturalness" / "zh_p7_glottal_rules.py",
    ]
    zero_ml = audit_source_modules_zero_ml(track_files)
    leak = audit_prior_zero_leakage(prior_path)
    if not zero_ml["ok"]:
        raise RuntimeError(f"Zero-ML static import audit FAILED: {zero_ml}")
    if not leak.get("leakage_ok", False):
        raise RuntimeError(f"Prior zero-pickle/leakage audit FAILED: {leak}")
    return s_sh_audit, {"s_sh": s_sh_audit, "zero_ml_imports": zero_ml, "prior_audit": leak}


def run_phase35_stage_b(ctx: dict[str, Any], *, arm_name: str = "p735_full_polished") -> dict[str, Any]:
    """Run 8/8 Stage B controllability checks on `welt`, `ssb0073`, and `sparkle` for a Phase 3.5 arm."""
    eng = ctx["eng"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase35_arms(ctx)}
    out: dict[str, Any] = {}
    for sp in ("welt", "ssb0073", "sparkle"):
        spec = arm_map[f"{sp}/{arm_name}"]
        res = _run_stage_b_controls(eng, ctx["tgt_meta"][sp]["prof"], base_policy=spec["policy"], patches=spec["patches"])
        out[sp] = {**res, "arm_tested": f"{sp}/{arm_name}", "policy": spec["policy"], "src_bank": spec["src_bank"]}
    out["all_ok"] = bool(all(v["all_ok"] for v in out.values() if isinstance(v, dict)))
    return out


def build_p735_preview_html(
    *,
    ctx: dict[str, Any] | None = None,
    eval_doc: dict[str, Any] | None = None,
    out_root: Path = OUT_ROOT,
    log=print,
) -> Path:
    """Build equalized `-20 dBFS` HTML preview (`REF / F5-335M / P7.3-BALANCED / P7.3.5-BEST / P7.3.5-HI`)."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase35_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if eval_doc is None:
        ep = out_root / "p7_phase35_eval.json"
        eval_doc = read_json(ep) if ep.is_file() else {}
    if ctx is None:
        ctx = load_phase3_context(out_root=out_root, with_tracks=True)

    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase35_arms(ctx)}
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    best_arm = str(eval_doc.get("best_arm") or "p735_full_polished")
    if f"welt/{best_arm}" not in arm_map or best_arm in ("p6_default_hq", "p73_3A+3B", "p73_3A+3B+3C_balanced"):
        best_arm = "p735_full_polished"
    hi_arm = str(eval_doc.get("highest_sim_arm") or "p735_full_hi")
    if f"welt/{hi_arm}" not in arm_map or hi_arm == best_arm or hi_arm in ("p6_default_hq", "p73_3A+3B", "p73_3A+3B+3C_balanced"):
        hi_arm = "p735_full_hi" if best_arm != "p735_full_hi" else "p735_bandsplit_hi"

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    def _run_spec(spec: dict[str, Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": str(spec.get("quality_tier") or "realtime"),
            "base_voice_policy": spec["policy"],
            "deep_habit": False,
            "clone_profile_id": spec["pid"],
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log(f"[P7.3.5-Preview] Synthesizing Welt & Sparkle long-form WAVs (best={best_arm}, hi={hi_arm})...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p73_balanced": _run_spec(arm_map["welt/p73_3A+3B+3C_balanced"]),
        "welt_p735_best": _run_spec(arm_map[f"welt/{best_arm}"]),
        "welt_p735_hi": _run_spec(arm_map[f"welt/{hi_arm}"]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p73_balanced": _run_spec(arm_map["sparkle/p73_3A+3B+3C_balanced"]),
        "sparkle_p735_best": _run_spec(arm_map[f"sparkle/{best_arm}"]),
        "sparkle_p735_hi": _run_spec(arm_map[f"sparkle/{hi_arm}"]),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    jm = JudgeModels(load_asr=False)
    src_embs = _build_source_base_embeddings(jm)
    centroids = {
        "welt": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["welt"]], axis=0), axis=0)),
        "sparkle": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["sparkle"]], axis=0), axis=0)),
    }

    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        sp = "welt" if k.startswith("welt_") else "sparkle"
        src_bank = MALE_V2_BANK if (sp == "welt" and "f5_ceiling" in k) else arm_map[f"{sp}/{best_arm}"]["src_bank"]
        if "f5_ceiling" in k and sp == "sparkle":
            src_bank = FEMALE_P6_BANK
        emb = jm.embed(_to_16k(arr))
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[src_bank])), 4),
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key)
        st_s = f" | {st['dur']}s | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td><td><code>{html_lib.escape(str(r.get('src_bank', '-')))}</code></td>"
            f"<td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td><td>{r.get('sim_target', '-')}</td>"
            f"<td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    ctrl_ok = (eval_doc.get("controls") or {}).get("all_ok", "-")
    ssh_ok = (eval_doc.get("base_s_sh_audit") or {}).get("all_ok", "-")

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 3.5 精调对比试听（Welt + Sparkle）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 1020px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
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
<h1>Stage P7 Phase 3.5：频带分离 + 清辅音增晰 + 局部声门规则试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | Stage B 8/8={ctrl_ok} | s-ʂ 门禁={ssh_ok} | 综合最佳：<code>{html_lib.escape(best_arm)}</code> | 高相似度：<code>{html_lib.escape(hi_arm)}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P7.3 平衡基线（p73_3A+3B+3C_balanced）", "0.0 MB Phase 3 基线", "welt_p73_balanced", "P7.3-BAL")}
  {_card(f"P7.3.5 综合最佳（{best_arm}）", "0.0 MB 频带分离+路由器+声门精调", "welt_p735_best", "P7.3.5-BEST")}
  {_card(f"P7.3.5 高相似度对照（{hi_arm}）", "0.0 MB 频带分离+路由器+声门精调", "welt_p735_hi", "P7.3.5-HI")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P7.3 平衡基线（p73_3A+3B+3C_balanced）", "0.0 MB Phase 3 基线", "sparkle_p73_balanced", "P7.3-BAL")}
  {_card(f"P7.3.5 综合最佳（{best_arm}）", "0.0 MB 频带分离+路由器+声门精调", "sparkle_p735_best", "P7.3.5-BEST")}
  {_card(f"P7.3.5 高相似度对照（{hi_arm}）", "0.0 MB 频带分离+路由器+声门精调", "sparkle_p735_hi", "P7.3.5-HI")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人全量定量结果</h2>
  <table><thead><tr><th>方案</th><th>底音色</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th><th>margin_foil</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase35_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7.3.5-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def run_phase35_benchmark(
    *,
    out_root: Path = OUT_ROOT,
    prior_path: Path = EIGEN_PRIOR_PATH,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run Phase 3.5 audit + 4-target ZH_DEV10 comparison + 8/8 Stage B controls."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    s_sh_audit, audit_info = _run_phase35_audit(prior_path)

    ctx = load_phase3_context(out_root=out_root, prior_path=prior_path, with_tracks=True)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ctx["ref_map"].items()}
    arms = build_phase35_arms(ctx)
    scored, human_sim = score_arms_with_captured_src_sim(
        ctx["eng"],
        arms,
        dev10,
        ctx["ref_map"],
        human_stats,
        skip_judge=skip_judge,
        log=log,
    )

    rankings = summarize_phase3_rankings(scored, PHASE35_ARMS)
    best_arm = rankings[0]["arm"] if rankings else "p735_full_polished"
    hi_arm = str(max(rankings, key=lambda x: x["mean_sim"])["arm"]) if rankings else "p735_full_hi"

    ctrl_arm = best_arm if best_arm.startswith("p735_") else "p735_full_polished"
    controls = run_phase35_stage_b(ctx, arm_name=ctrl_arm)
    if not controls["all_ok"]:
        raise RuntimeError(f"Phase 3.5 Stage B controls FAILED: {controls}")

    routing_summary = {
        sp: {
            "bank": v["info"]["bank_name"],
            "policy": v["info"]["base_policy"],
            "rate_comp": v["info"].get("rate_comp"),
            "presence_np": v["info"].get("presence_np"),
            "uv_crisp_np": v["info"].get("uv_crisp_np"),
        }
        for sp, v in ctx["routed_by_sp"].items()
    }

    doc = {
        "schema": "zh-nat-p7-phase35-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "audit": audit_info,
        "routing": routing_summary,
        "best_arm": best_arm,
        "highest_sim_arm": hi_arm,
        "ranking": rankings,
        "controls": controls,
        "base_s_sh_audit": s_sh_audit,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ctx["ref_map"]},
        "arms": scored,
    }
    write_json(out_root / "p7_phase35_eval.json", doc)

    ctrl_parts = ", ".join(f"{k}={v['all_ok']}" for k, v in controls.items() if isinstance(v, dict))
    md = [
        "# Stage P7 Phase 3.5 全量评测（频带分离 + 清辅音增晰 + 局部声门规则，`0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_arm}`** | 最高相似度方案：**`{hi_arm}`**",
        f"- 可控性 Stage B (`8/8`, `{ctrl_arm}`)：all_ok=`{controls['all_ok']}` ({ctrl_parts})",
        f"- 基准库 `s - ʂ` 门禁 (>= 1800 Hz)：all_ok=`{s_sh_audit['all_ok']}`",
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
        "## 分说话人明细",
        "| 目标 / 方案 | 底音色 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{r.get('src_bank', '-')}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase35_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def _voiced_band_hi_lo_db(wav: np.ndarray) -> tuple[float, float, float, float]:
    """Return `(lo_np, mid_np, hi_np, hi_minus_lo_db)` on voiced frames of `wav`."""
    arr = _rms_norm(np.asarray(wav, dtype=np.float64).ravel(), target_dbfs=-20.0)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    le, f0, v, _ = analyze_true_harmonic_env(arr, sr=SR)
    vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
    if not np.any(vm):
        vm = np.ones(len(le), dtype=bool)
    m_lo = (freqs >= 100.0) & (freqs <= 1200.0)
    m_mid = (freqs >= 1200.0) & (freqs <= 2800.0)
    m_hi = (freqs >= 2800.0) & (freqs <= 7500.0)
    lo_np = float(np.mean(le[vm][:, m_lo]))
    mid_np = float(np.mean(le[vm][:, m_mid]))
    hi_np = float(np.mean(le[vm][:, m_hi]))
    hi_lo_db = (hi_np - lo_np) * (20.0 / float(np.log(10.0)))
    return lo_np, mid_np, hi_np, float(hi_lo_db)


def _compute_loudness_realism_stats(arr: np.ndarray) -> dict[str, Any]:
    """Compute `crest_db`, `para_aw_rng_db`, `j6_aw`, `syl_aw_sd_db`, and `loudness_ok`."""
    from .zh_p7_glottal_rules import _a_weighting_sq

    n_smp = len(arr)
    peak = float(np.max(np.abs(arr))) if n_smp > 0 else 0.0
    if n_smp < 32 or peak <= 1e-12:
        return {
            "crest_db": 0.0,
            "para_aw_rng_db": 0.0,
            "j6_aw": 0,
            "syl_aw_sd_db": 0.0,
            "loudness_ok": True,
        }

    # 1. Crest factor: peak minus 20ms active speech RMS in dB (<= 16.5 dB)
    global_rms = float(np.sqrt(np.mean(arr * arr) + 1e-18))
    w20 = min(n_smp, int(round(0.020 * SR)))
    h20 = max(1, w20 // 4)
    act_mask = np.zeros(n_smp, dtype=bool)
    if w20 >= 16 and n_smp >= w20:
        n20 = 1 + (n_smp - w20) // h20
        idx20 = np.arange(n20)[:, None] * h20 + np.arange(w20)[None, :]
        wrms = np.sqrt(np.mean(arr[idx20] ** 2, axis=1) + 1e-18)
        thr20 = global_rms * (10.0 ** (-18.0 / 20.0))
        for fi in np.flatnonzero(wrms > thr20):
            s0 = int(fi * h20)
            act_mask[s0 : min(n_smp, s0 + w20)] = True
    if not np.any(act_mask):
        act_mask = np.abs(arr) > (0.02 * peak)
    act_rms = float(np.sqrt(np.mean(arr[act_mask] ** 2) + 1e-18))
    crest_db = 20.0 * float(np.log10(max(peak, 1e-12) / max(act_rms, 1e-12)))

    # 2. 50ms / 10ms A-weighted STFT windows for paragraph range & adjacent syllable jumps
    w50 = min(n_smp, int(round(0.050 * SR)))
    h10 = max(1, int(round(0.010 * SR)))
    if n_smp < w50 or w50 < 32:
        return {
            "crest_db": round(crest_db, 2),
            "para_aw_rng_db": 0.0,
            "j6_aw": 0,
            "syl_aw_sd_db": 0.0,
            "loudness_ok": bool(crest_db <= 16.5),
        }

    n_fft_aw = max(2048, 1 << int(np.ceil(np.log2(w50))))
    hann = np.hanning(w50)
    hann_norm = float(np.sum(hann * hann)) + 1e-18
    n50 = 1 + (n_smp - w50) // h10
    idx50 = np.arange(n50)[:, None] * h10 + np.arange(w50)[None, :]
    segs = arr[idx50] * hann[None, :]
    spec = np.fft.rfft(segs, n=n_fft_aw, axis=1)
    aw2 = _a_weighting_sq(np.fft.rfftfreq(n_fft_aw, 1.0 / SR))
    p_aw = np.sum((np.abs(spec) ** 2) * aw2[None, :], axis=1) / (hann_norm * n_fft_aw / 2.0 + 1e-18)
    l_aw = 10.0 * np.log10(p_aw + 1e-18)

    thr_aw = float(np.percentile(l_aw, 95)) - 26.0
    m_act = l_aw > thr_aw
    dv = np.diff(np.pad(m_act.astype(np.int8), (1, 1)))
    starts, ends = np.where(dv == 1)[0], np.where(dv == -1)[0]

    # Paragraph segmentation: bridge pauses < 320ms (32 frames), keep >= 500ms (50 frames)
    p_mask = m_act.copy()
    for eg, sg in zip(ends[:-1], starts[1:]):
        if int(sg - eg) < 32:
            p_mask[eg:sg] = True
    dp = np.diff(np.pad(p_mask.astype(np.int8), (1, 1)))
    paras = [
        10.0 * float(np.log10(np.mean(p_aw[ps:pe][m_act[ps:pe]]) + 1e-18))
        for ps, pe in zip(np.where(dp == 1)[0], np.where(dp == -1)[0])
        if int(pe - ps) >= 50 and np.any(m_act[ps:pe])
    ]
    para_aw_rng_db = float(max(paras) - min(paras)) if len(paras) >= 2 else 0.0

    # Syllable spans >= 50ms (5 frames), adjacent gap <= 300ms (30 frames)
    syls = [(int(s), int(e), float(np.median(l_aw[s:e]))) for s, e in zip(starts, ends) if int(e - s) >= 5]
    j6_aw = int(
        sum(
            1
            for (_s1, e1, l1), (s2, _e2, l2) in zip(syls[:-1], syls[1:])
            if (s2 - e1) <= 30 and abs(l2 - l1) > 6.0
        )
    )
    syl_aw_sd_db = float(np.std([lv for _, _, lv in syls])) if syls else 0.0
    loudness_ok = bool((crest_db <= 16.5) and (para_aw_rng_db <= 2.5))
    return {
        "crest_db": round(crest_db, 2),
        "para_aw_rng_db": round(para_aw_rng_db, 2),
        "j6_aw": j6_aw,
        "syl_aw_sd_db": round(syl_aw_sd_db, 2),
        "loudness_ok": loudness_ok,
    }


def audit_audio_realism(wav: np.ndarray, ref_wav: np.ndarray) -> dict[str, Any]:
    """Forensic acoustic realism gate: energy cliffs (`drop18/drop24`), spectral tilt (`hi_lo_err_db`), & loudness stability."""
    arr = _rms_norm(np.asarray(wav, dtype=np.float64).ravel(), target_dbfs=-20.0)
    n_fr = len(arr) // HOP
    if n_fr >= 3:
        rms_db = 10.0 * np.log10(np.mean(arr[: n_fr * HOP].reshape(n_fr, HOP) ** 2, axis=1) + 1e-12)
        d1 = rms_db[:-1] - rms_db[1:]
        d2 = rms_db[:-2] - rms_db[2:]
        drop18 = int(np.sum((rms_db[:-1] > -28.0) & (d1 > 18.0)))
        drop24 = int(np.sum((rms_db[:-2] > -28.0) & (d2 > 24.0)))
    else:
        drop18 = 0
        drop24 = 0

    lo_np, mid_np, hi_np, hi_lo_db = _voiced_band_hi_lo_db(arr)
    _, _, _, ref_hi_lo_db = _voiced_band_hi_lo_db(ref_wav)
    hi_lo_err_db = float(hi_lo_db - ref_hi_lo_db)
    loud_stats = _compute_loudness_realism_stats(arr)
    realism_ok = bool((drop24 <= 1) and (drop18 <= 3) and (abs(hi_lo_err_db) <= 1.5))
    return {
        "drop18": drop18,
        "drop24": drop24,
        "lo_np": round(lo_np, 3),
        "mid_np": round(mid_np, 3),
        "hi_np": round(hi_np, 3),
        "hi_lo_db": round(hi_lo_db, 2),
        "ref_hi_lo_db": round(ref_hi_lo_db, 2),
        "hi_lo_err_db": round(hi_lo_err_db, 2),
        "realism_ok": realism_ok,
        **loud_stats,
    }


def build_phase36_arms(
    ctx: dict[str, Any],
    *,
    selected_arms: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 3.6 comparison arms (`p735_default_3C`, `p736_smooth_natural`, `p736_smooth_no_subharm`)."""
    tgt_meta = ctx["tgt_meta"]
    mod_a = ctx["mod_a"]
    mod_c = ctx["mod_c"]
    arms: list[dict[str, Any]] = []

    def _want(name: str) -> bool:
        return True if selected_arms is None else (name in selected_arms)

    for sp, _tm in tgt_meta.items():
        r_entry = ctx["routed_by_sp"][sp]
        r_info = r_entry["info"]
        r_patches = r_entry["patches"]
        r_bank = str(r_info["bank_name"])
        r_policy = str(r_info["base_policy"])
        eig_r = ctx["eigen_routed_models"][sp]
        glot = ctx["glottal_by_sp"][sp]
        glot_nosub = {**glot, "subharm_strength": 0.0, "creak_prob": 0.0}

        if _want("p735_default_3C"):
            arms.append({
                "speaker": sp,
                "foil": _tm["foil"],
                "arm": "p735_default_3C",
                "mode": "s13",
                "pid": _tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="default"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.85),
                ],
            })
        if _want("p736_smooth_natural"):
            arms.append({
                "speaker": sp,
                "foil": _tm["foil"],
                "arm": "p736_smooth_natural",
                "mode": "s13",
                "pid": _tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="natural_smooth"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot, strength=0.85),
                ],
            })
        if _want("p736_smooth_no_subharm"):
            arms.append({
                "speaker": sp,
                "foil": _tm["foil"],
                "arm": "p736_smooth_no_subharm",
                "mode": "s13",
                "pid": _tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="natural_smooth"),
                    _make_glottal_patch(mod_c, tgt_glottal=glot_nosub, strength=0.85),
                ],
            })

    return arms


def run_phase36_stage_b(ctx: dict[str, Any], *, arm_name: str = "p736_smooth_natural") -> dict[str, Any]:
    """Run 8/8 Stage B controllability checks on `welt`, `ssb0073`, and `sparkle` for a Phase 3.6 arm."""
    eng = ctx["eng"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase36_arms(ctx)}
    out: dict[str, Any] = {}
    for sp in ("welt", "ssb0073", "sparkle"):
        spec = arm_map[f"{sp}/{arm_name}"]
        res = _run_stage_b_controls(eng, ctx["tgt_meta"][sp]["prof"], base_policy=spec["policy"], patches=spec["patches"])
        out[sp] = {**res, "arm_tested": f"{sp}/{arm_name}", "policy": spec["policy"], "src_bank": spec["src_bank"]}
    out["all_ok"] = bool(all(v["all_ok"] for v in out.values() if isinstance(v, dict)))
    return out


def build_p736_preview_html(
    *,
    ctx: dict[str, Any] | None = None,
    eval_doc: dict[str, Any] | None = None,
    out_root: Path = OUT_ROOT,
    log=print,
) -> tuple[Path, dict[str, Any]]:
    """Build `-20 dBFS` HTML preview (`REF / F5-335M / P7.3.5-OLD / P7.3.6-SMOOTH / P7.3.6-NOSUB`) & forensic realism stats."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase36_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if eval_doc is None:
        ep = out_root / "p7_phase36_eval.json"
        eval_doc = read_json(ep) if ep.is_file() else {}
    if ctx is None:
        ctx = load_phase3_context(out_root=out_root, with_tracks=True)

    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase36_arms(ctx)}
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)
    ref_waves = {
        "welt": sf.read(welt_ref_p, dtype="float64")[0],
        "sparkle": sf.read(sparkle_ref_p, dtype="float64")[0],
    }

    def _run_spec(spec: dict[str, Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": str(spec.get("quality_tier") or "realtime"),
            "base_voice_policy": spec["policy"],
            "deep_habit": False,
            "clone_profile_id": spec["pid"],
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log("[P7.3.6-Preview] Synthesizing Welt & Sparkle long-form WAVs...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p735_old": _run_spec(arm_map["welt/p735_default_3C"]),
        "welt_p736_smooth": _run_spec(arm_map["welt/p736_smooth_natural"]),
        "welt_p736_nosub": _run_spec(arm_map["welt/p736_smooth_no_subharm"]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p735_old": _run_spec(arm_map["sparkle/p735_default_3C"]),
        "sparkle_p736_smooth": _run_spec(arm_map["sparkle/p736_smooth_natural"]),
        "sparkle_p736_nosub": _run_spec(arm_map["sparkle/p736_smooth_no_subharm"]),
    }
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
        src_bank = MALE_V2_BANK if (sp == "welt" and "f5_ceiling" in k) else arm_map[f"{sp}/p736_smooth_natural"]["src_bank"]
        if "f5_ceiling" in k and sp == "sparkle":
            src_bank = FEMALE_P6_BANK
        emb = jm.embed(_to_16k(arr))
        real_aud = audit_audio_realism(arr, ref_waves[sp])
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[src_bank])), 4),
            **real_aud,
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key) or {}
        sim_s = f" | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if "sim_tgt" in st else ""
        real_s = f" | drop18={st['drop18']} drop24={st['drop24']} | hi-lo={st['hi_lo_db']:+.1f}dB (err={st['hi_lo_err_db']:+.1f}dB)" if "drop18" in st else ""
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
            f"<td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    ctrl_ok = (eval_doc.get("controls") or {}).get("all_ok", "-")
    ssh_ok = (eval_doc.get("base_s_sh_audit") or {}).get("all_ok", "-")
    best_arm = str(eval_doc.get("best_arm") or "p736_smooth_natural")

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 3.6 听感修复试听（去高低频打架 + 去莫名截断）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 1060px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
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
<h1>Stage P7 Phase 3.6：自然度听感修复对比试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | Stage B 8/8={ctrl_ok} | s-ʂ 门禁={ssh_ok} | 推荐方案：<code>{html_lib.escape(best_arm)}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P7.3.5 旧版（p735_default_3C）", "修复前对照", "welt_p735_old", "P7.3.5-OLD")}
  {_card("P7.3.6 平滑自然（p736_smooth_natural）", "0.0 MB 去毛刺+三段频谱平衡", "welt_p736_smooth", "P7.3.6-SMOOTH")}
  {_card("P7.3.6 无次谐波对照（p736_smooth_no_subharm）", "0.0 MB 纯声门平滑", "welt_p736_nosub", "P7.3.6-NOSUB")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P7.3.5 旧版（p735_default_3C）", "修复前对照", "sparkle_p735_old", "P7.3.5-OLD")}
  {_card("P7.3.6 平滑自然（p736_smooth_natural）", "0.0 MB 去毛刺+三段频谱平衡", "sparkle_p736_smooth", "P7.3.6-SMOOTH")}
  {_card("P7.3.6 无次谐波对照（p736_smooth_no_subharm）", "0.0 MB 纯声门平滑", "sparkle_p736_nosub", "P7.3.6-NOSUB")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人全量定量结果</h2>
  <table><thead><tr><th>方案</th><th>底音色</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th><th>margin_foil</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase36_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7.3.6-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html, meta_stats


def run_phase36_benchmark(
    *,
    out_root: Path = OUT_ROOT,
    prior_path: Path = EIGEN_PRIOR_PATH,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run Phase 3.6 audit + 4-target ZH_DEV10 comparison + 8/8 Stage B controls + forensic realism gates."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    s_sh_audit, audit_info = _run_phase35_audit(prior_path)

    ctx = load_phase3_context(out_root=out_root, prior_path=prior_path, with_tracks=True)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ctx["ref_map"].items()}
    arms = build_phase36_arms(ctx)
    scored, human_sim = score_arms_with_captured_src_sim(
        ctx["eng"],
        arms,
        dev10,
        ctx["ref_map"],
        human_stats,
        skip_judge=skip_judge,
        log=log,
    )

    rankings = summarize_phase3_rankings(scored, PHASE36_ARMS)
    best_arm = rankings[0]["arm"] if rankings else "p736_smooth_natural"
    ctrl_arm = best_arm if best_arm.startswith("p736_") else "p736_smooth_natural"
    controls = run_phase36_stage_b(ctx, arm_name=ctrl_arm)
    if not controls["all_ok"]:
        raise RuntimeError(f"Phase 3.6 Stage B controls FAILED: {controls}")

    doc: dict[str, Any] = {
        "schema": "zh-nat-p7-phase36-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "audit": audit_info,
        "best_arm": best_arm,
        "ranking": rankings,
        "controls": controls,
        "base_s_sh_audit": s_sh_audit,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ctx["ref_map"]},
        "arms": scored,
    }
    out_html, preview_realism = build_p736_preview_html(ctx=ctx, eval_doc=doc, out_root=out_root, log=log)
    doc["preview_html"] = str(out_html)
    doc["realism_audit"] = preview_realism
    write_json(out_root / "p7_phase36_eval.json", doc)

    ctrl_parts = ", ".join(f"{k}={v['all_ok']}" for k, v in controls.items() if isinstance(v, dict))
    md = [
        "# Stage P7 Phase 3.6 听感修复评测（去高低频打架 + 去莫名截断，`0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_arm}`**",
        f"- 可控性 Stage B (`8/8`, `{ctrl_arm}`)：all_ok=`{controls['all_ok']}` ({ctrl_parts})",
        f"- 基准库 `s - ʂ` 门禁 (>= 1800 Hz)：all_ok=`{s_sh_audit['all_ok']}`",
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
        "## 长句听感物理门禁（6段故事 WAV，-20 dBFS）",
        "| 样本 | `drop18` | `drop24` | `hi - lo (dB)` | `err vs ref (dB)` | `realism_ok` | `sim_tgt` |",
        "|---|---:|---:|---:|---:|:---:|---:|",
    ])
    for k, st in preview_realism.items():
        md.append(
            f"| `{k}` | {st['drop18']} | {st['drop24']} | {st['hi_lo_db']:+.2f} | {st['hi_lo_err_db']:+.2f} | "
            f"{st['realism_ok']} | {st.get('sim_tgt', '-')} |"
        )
    md.extend([
        "",
        "## 分说话人明细",
        "| 目标 / 方案 | 底音色 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{r.get('src_bank', '-')}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase36_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def build_phase37_arms(
    ctx: dict[str, Any],
    *,
    selected_arms: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 3.7 comparison arms (`p736_smooth_no_subharm`, `p737_clean_loud`, `p737_timbre_hi`)."""
    tgt_meta = ctx["tgt_meta"]
    mod_a = ctx["mod_a"]
    mod_c = ctx["mod_c"]
    arms: list[dict[str, Any]] = []

    def _want(name: str) -> bool:
        return True if selected_arms is None else (name in selected_arms)

    for sp, tm in tgt_meta.items():
        r_entry = ctx["routed_by_sp"][sp]
        r_info = r_entry["info"]
        r_patches = r_entry["patches"]
        r_bank = str(r_info["bank_name"])
        r_policy = str(r_info["base_policy"])
        eig_r = ctx["eigen_routed_models"][sp]
        glot = ctx["glottal_by_sp"][sp]
        glot_nosub = {**glot, "subharm_strength": 0.0, "creak_prob": 0.0}

        if _want("p736_smooth_no_subharm"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p736_smooth_no_subharm",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="natural_smooth"),
                    _make_glottal_patch(
                        mod_c,
                        tgt_glottal=glot_nosub,
                        strength=0.85,
                        stabilize_loudness=False,
                        limit_crest=False,
                    ),
                ],
            })
        if _want("p737_clean_loud"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p737_clean_loud",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="natural_smooth_aw"),
                    _make_glottal_patch(
                        mod_c,
                        tgt_glottal=glot_nosub,
                        strength=0.85,
                        stabilize_loudness=True,
                        limit_crest=True,
                    ),
                ],
            })
        if _want("p737_timbre_hi"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p737_timbre_hi",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.92, preset="manifold_hi"),
                    _make_glottal_patch(
                        mod_c,
                        tgt_glottal=glot_nosub,
                        strength=0.85,
                        stabilize_loudness=True,
                        limit_crest=True,
                    ),
                ],
            })

    return arms


def run_phase37_stage_b(ctx: dict[str, Any], *, arm_name: str = "p737_clean_loud") -> dict[str, Any]:
    """Run 8/8 Stage B controllability checks on `welt`, `ssb0073`, and `sparkle` for a Phase 3.7 arm."""
    eng = ctx["eng"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase37_arms(ctx)}
    out: dict[str, Any] = {}
    for sp in ("welt", "ssb0073", "sparkle"):
        spec = arm_map[f"{sp}/{arm_name}"]
        res = _run_stage_b_controls(eng, ctx["tgt_meta"][sp]["prof"], base_policy=spec["policy"], patches=spec["patches"])
        out[sp] = {**res, "arm_tested": f"{sp}/{arm_name}", "policy": spec["policy"], "src_bank": spec["src_bank"]}
    out["all_ok"] = bool(all(v["all_ok"] for v in out.values() if isinstance(v, dict)))
    return out


def build_p737_preview_html(
    *,
    ctx: dict[str, Any] | None = None,
    eval_doc: dict[str, Any] | None = None,
    out_root: Path = OUT_ROOT,
    log=print,
) -> tuple[Path, dict[str, Any]]:
    """Build `-20 dBFS` HTML preview (`REF / F5-335M / P7.3.6-OLD / P7.3.7-CLEAN / P7.3.7-TIMBRE`) & realism/loudness stats."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase37_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if eval_doc is None:
        ep = out_root / "p7_phase37_eval.json"
        eval_doc = read_json(ep) if ep.is_file() else {}
    if ctx is None:
        ctx = load_phase3_context(out_root=out_root, with_tracks=True)

    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase37_arms(ctx)}
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)
    ref_waves = {
        "welt": sf.read(welt_ref_p, dtype="float64")[0],
        "sparkle": sf.read(sparkle_ref_p, dtype="float64")[0],
    }

    def _run_spec(spec: dict[str, Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": str(spec.get("quality_tier") or "realtime"),
            "base_voice_policy": spec["policy"],
            "deep_habit": False,
            "clone_profile_id": spec["pid"],
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log("[P7.3.7-Preview] Synthesizing Welt & Sparkle long-form WAVs...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p736_nosub": _run_spec(arm_map["welt/p736_smooth_no_subharm"]),
        "welt_p737_clean": _run_spec(arm_map["welt/p737_clean_loud"]),
        "welt_p737_timbre": _run_spec(arm_map["welt/p737_timbre_hi"]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p736_nosub": _run_spec(arm_map["sparkle/p736_smooth_no_subharm"]),
        "sparkle_p737_clean": _run_spec(arm_map["sparkle/p737_clean_loud"]),
        "sparkle_p737_timbre": _run_spec(arm_map["sparkle/p737_timbre_hi"]),
    }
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
        src_bank = MALE_V2_BANK if (sp == "welt" and "f5_ceiling" in k) else arm_map[f"{sp}/p737_clean_loud"]["src_bank"]
        if "f5_ceiling" in k and sp == "sparkle":
            src_bank = FEMALE_P6_BANK
        emb = jm.embed(_to_16k(arr))
        real_aud = audit_audio_realism(arr, ref_waves[sp])
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[src_bank])), 4),
            **real_aud,
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key) or {}
        sim_s = f" | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if "sim_tgt" in st else ""
        real_s = (
            f" | crest={st['crest_db']}dB para_rng={st['para_aw_rng_db']}dB j6={st['j6_aw']}"
            f" | drop18={st['drop18']} drop24={st['drop24']} | hi-lo={st['hi_lo_db']:+.1f}dB (err={st['hi_lo_err_db']:+.1f}dB)"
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
            f"<td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    ctrl_ok = (eval_doc.get("controls") or {}).get("all_ok", "-")
    ssh_ok = (eval_doc.get("base_s_sh_audit") or {}).get("all_ok", "-")
    best_arm = str(eval_doc.get("best_arm") or "p737_clean_loud")

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 3.7 对比试听（清晰稳响度版 + 高音色流形版）</title>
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
<h1>Stage P7 Phase 3.7：清晰稳响度版 vs 高音色流形版试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | Stage B 8/8={ctrl_ok} | s-ʂ 门禁={ssh_ok} | 推荐方案：<code>{html_lib.escape(best_arm)}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P7.3.6 基线（p736_smooth_no_subharm）", "0.0 MB Phase 3.6 基线", "welt_p736_nosub", "P7.3.6-OLD")}
  {_card("P7.3.7 清晰稳响度版（p737_clean_loud）", "0.0 MB natural_smooth_aw + 3-bin 清辅音 + 响度稳定", "welt_p737_clean", "P7.3.7-CLEAN")}
  {_card("P7.3.7 高音色流形版（p737_timbre_hi）", "0.0 MB F1保护流形 + 清辅音 + 响度稳定", "welt_p737_timbre", "P7.3.7-TIMBRE")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P7.3.6 基线（p736_smooth_no_subharm）", "0.0 MB Phase 3.6 基线", "sparkle_p736_nosub", "P7.3.6-OLD")}
  {_card("P7.3.7 清晰稳响度版（p737_clean_loud）", "0.0 MB natural_smooth_aw + 3-bin 清辅音 + 响度稳定", "sparkle_p737_clean", "P7.3.7-CLEAN")}
  {_card("P7.3.7 高音色流形版（p737_timbre_hi）", "0.0 MB F1保护流形 + 清辅音 + 响度稳定", "sparkle_p737_timbre", "P7.3.7-TIMBRE")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人全量定量结果</h2>
  <table><thead><tr><th>方案</th><th>底音色</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th><th>margin_foil</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase37_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7.3.7-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html, meta_stats


def run_phase37_benchmark(
    *,
    out_root: Path = OUT_ROOT,
    prior_path: Path = EIGEN_PRIOR_PATH,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run Phase 3.7 audit + 4-target ZH_DEV10 evaluation + 8/8 Stage B controls + realism/loudness gates."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    s_sh_audit, audit_info = _run_phase35_audit(prior_path)

    ctx = load_phase3_context(out_root=out_root, prior_path=prior_path, with_tracks=True)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ctx["ref_map"].items()}
    arms = build_phase37_arms(ctx)
    scored, human_sim = score_arms_with_captured_src_sim(
        ctx["eng"],
        arms,
        dev10,
        ctx["ref_map"],
        human_stats,
        skip_judge=skip_judge,
        log=log,
    )

    rankings = summarize_phase3_rankings(scored, PHASE37_ARMS)
    best_arm = rankings[0]["arm"] if rankings else "p737_clean_loud"
    ctrl_arm = best_arm if best_arm.startswith("p737_") else "p737_clean_loud"
    controls = run_phase37_stage_b(ctx, arm_name=ctrl_arm)
    if not controls["all_ok"]:
        raise RuntimeError(f"Phase 3.7 Stage B controls FAILED: {controls}")

    doc: dict[str, Any] = {
        "schema": "zh-nat-p7-phase37-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "audit": audit_info,
        "best_arm": best_arm,
        "ranking": rankings,
        "controls": controls,
        "base_s_sh_audit": s_sh_audit,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ctx["ref_map"]},
        "arms": scored,
    }
    out_html, preview_realism = build_p737_preview_html(ctx=ctx, eval_doc=doc, out_root=out_root, log=log)
    doc["preview_html"] = str(out_html)
    doc["realism_audit"] = preview_realism
    write_json(out_root / "p7_phase37_eval.json", doc)

    ctrl_parts = ", ".join(f"{k}={v['all_ok']}" for k, v in controls.items() if isinstance(v, dict))
    md = [
        "# Stage P7 Phase 3.7 非稀释声学流形 + 清辅音匹配 + A计权响度稳定评测（`0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_arm}`**",
        f"- 可控性 Stage B (`8/8`, `{ctrl_arm}`)：all_ok=`{controls['all_ok']}` ({ctrl_parts})",
        f"- 基准库 `s - ʂ` 门禁 (>= 1800 Hz)：all_ok=`{s_sh_audit['all_ok']}`",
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
        "| 目标 / 方案 | 底音色 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{r.get('src_bank', '-')}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase37_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def build_phase38_arms(
    ctx: dict[str, Any],
    *,
    selected_arms: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 3.8 comparison arms (`p737_clean_loud`, `p738_clean_traj`, `p738_timbre_traj`)."""
    tgt_meta = ctx["tgt_meta"]
    mod_a = ctx["mod_a"]
    mod_c = ctx["mod_c"]
    arms: list[dict[str, Any]] = []

    def _want(name: str) -> bool:
        return True if selected_arms is None else (name in selected_arms)

    for sp, tm in tgt_meta.items():
        r_entry = ctx["routed_by_sp"][sp]
        r_info = r_entry["info"]
        r_patches = r_entry["patches"]
        r_bank = str(r_info["bank_name"])
        r_policy = str(r_info["base_policy"])
        eig_r = ctx["eigen_routed_models"][sp]
        glot = ctx["glottal_by_sp"][sp]
        glot_nosub = {**glot, "subharm_strength": 0.0, "creak_prob": 0.0}

        if _want("p737_clean_loud"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p737_clean_loud",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "clone_rate": False,
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="natural_smooth_aw"),
                    _make_glottal_patch(
                        mod_c,
                        tgt_glottal=glot_nosub,
                        strength=0.85,
                        stabilize_loudness=True,
                        limit_crest=True,
                    ),
                ],
            })
        if _want("p738_clean_traj"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p738_clean_traj",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "clone_rate": False,
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.90, preset="clean_traj"),
                    _make_glottal_patch(
                        mod_c,
                        tgt_glottal=glot_nosub,
                        strength=0.85,
                        stabilize_loudness=True,
                        limit_crest=True,
                    ),
                ],
            })
        if _want("p738_timbre_traj"):
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": "p738_timbre_traj",
                "mode": "s13",
                "pid": tm["pid"],
                "policy": r_policy,
                "quality_tier": "realtime",
                "clone_rate": False,
                "src_bank": r_bank,
                "patches": [
                    *r_patches,
                    _make_eigen_patch(mod_a, **eig_r, strength=0.92, preset="manifold_traj"),
                    _make_glottal_patch(
                        mod_c,
                        tgt_glottal=glot_nosub,
                        strength=0.85,
                        stabilize_loudness=True,
                        limit_crest=True,
                    ),
                ],
            })

    return arms


def run_phase38_stage_b(ctx: dict[str, Any], *, arm_name: str = "p738_clean_traj") -> dict[str, Any]:
    """Run 8/8 Stage B controllability checks on `welt`, `ssb0073`, and `sparkle` for a Phase 3.8 arm."""
    eng = ctx["eng"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase38_arms(ctx)}
    out: dict[str, Any] = {}
    for sp in ("welt", "ssb0073", "sparkle"):
        spec = arm_map[f"{sp}/{arm_name}"]
        res = _run_stage_b_controls(eng, ctx["tgt_meta"][sp]["prof"], base_policy=spec["policy"], patches=spec["patches"])
        out[sp] = {**res, "arm_tested": f"{sp}/{arm_name}", "policy": spec["policy"], "src_bank": spec["src_bank"]}
    out["all_ok"] = bool(all(v["all_ok"] for v in out.values() if isinstance(v, dict)))
    return out


def build_p738_preview_html(
    *,
    ctx: dict[str, Any] | None = None,
    eval_doc: dict[str, Any] | None = None,
    out_root: Path = OUT_ROOT,
    log=print,
) -> tuple[Path, dict[str, Any]]:
    """Build `-20 dBFS` HTML preview (`REF / F5-335M / P7.3.7-CLEAN / P7.3.8-CLEAN / P7.3.8-TIMBRE`) & realism/loudness stats."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase38_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if eval_doc is None:
        ep = out_root / "p7_phase38_eval.json"
        eval_doc = read_json(ep) if ep.is_file() else {}
    if ctx is None:
        ctx = load_phase3_context(out_root=out_root, with_tracks=True)

    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    arm_map = {f"{a['speaker']}/{a['arm']}": a for a in build_phase38_arms(ctx)}
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)
    ref_waves = {
        "welt": sf.read(welt_ref_p, dtype="float64")[0],
        "sparkle": sf.read(sparkle_ref_p, dtype="float64")[0],
    }

    def _run_spec(spec: dict[str, Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": str(spec.get("quality_tier") or "realtime"),
            "base_voice_policy": spec["policy"],
            "deep_habit": False,
            "clone_profile_id": spec["pid"],
            "clone_f0": True,
            "clone_rate": bool(spec.get("clone_rate", False)),
        }
        with ExitStack() as stack:
            for cm in spec.get("patches") or ():
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log("[P7.3.8-Preview] Synthesizing Welt & Sparkle long-form WAVs...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p737_clean": _run_spec(arm_map["welt/p737_clean_loud"]),
        "welt_p738_clean": _run_spec(arm_map["welt/p738_clean_traj"]),
        "welt_p738_timbre": _run_spec(arm_map["welt/p738_timbre_traj"]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p737_clean": _run_spec(arm_map["sparkle/p737_clean_loud"]),
        "sparkle_p738_clean": _run_spec(arm_map["sparkle/p738_clean_traj"]),
        "sparkle_p738_timbre": _run_spec(arm_map["sparkle/p738_timbre_traj"]),
    }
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
        src_bank = MALE_V2_BANK if (sp == "welt" and "f5_ceiling" in k) else arm_map[f"{sp}/p738_clean_traj"]["src_bank"]
        if "f5_ceiling" in k and sp == "sparkle":
            src_bank = FEMALE_P6_BANK
        emb = jm.embed(_to_16k(arr))
        real_aud = audit_audio_realism(arr, ref_waves[sp])
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[src_bank])), 4),
            **real_aud,
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key) or {}
        sim_s = f" | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if "sim_tgt" in st else ""
        real_s = (
            f" | crest={st['crest_db']}dB para_rng={st['para_aw_rng_db']}dB j6={st['j6_aw']}"
            f" | drop18={st['drop18']} drop24={st['drop24']} | hi-lo={st['hi_lo_db']:+.1f}dB (err={st['hi_lo_err_db']:+.1f}dB)"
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
            f"<td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    ctrl_ok = (eval_doc.get("controls") or {}).get("all_ok", "-")
    ssh_ok = (eval_doc.get("base_s_sh_audit") or {}).get("all_ok", "-")
    best_arm = str(eval_doc.get("best_arm") or "p738_clean_traj")

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 3.8 对比试听（自适应轨迹清辅音 + 动态倒谱 kontrast + 微韵律）</title>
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
<h1>Stage P7 Phase 3.8：零权重自适应轨迹 + 动态对比 + 微韵律对比试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | Stage B 8/8={ctrl_ok} | s-ʂ 门禁={ssh_ok} | 推荐方案：<code>{html_lib.escape(best_arm)}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P7.3.7 基线（p737_clean_loud）", "0.0 MB Phase 3.7C 清晰稳响度版", "welt_p737_clean", "P7.3.7-BASE")}
  {_card("P7.3.8 清晰轨迹版（p738_clean_traj）", "0.0 MB clean_traj + cep_std + bap_hi + F0音域 + 清辅音轨迹", "welt_p738_clean", "P7.3.8-CLEAN")}
  {_card("P7.3.8 高音色轨迹版（p738_timbre_traj）", "0.0 MB manifold_traj + cep_std + bap_hi + F0音域 + 清辅音轨迹", "welt_p738_timbre", "P7.3.8-TIMBRE")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P7.3.7 基线（p737_clean_loud）", "0.0 MB Phase 3.7C 清晰稳响度版", "sparkle_p737_clean", "P7.3.7-BASE")}
  {_card("P7.3.8 清晰轨迹版（p738_clean_traj）", "0.0 MB clean_traj + 自适应无回退门控", "sparkle_p738_clean", "P7.3.8-CLEAN")}
  {_card("P7.3.8 高音色轨迹版（p738_timbre_traj）", "0.0 MB manifold_traj + 自适应无回退门控", "sparkle_p738_timbre", "P7.3.8-TIMBRE")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人全量定量结果</h2>
  <table><thead><tr><th>方案</th><th>底音色</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th><th>margin_foil</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase38_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7.3.8-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html, meta_stats


def run_phase38_benchmark(
    *,
    out_root: Path = OUT_ROOT,
    prior_path: Path = EIGEN_PRIOR_PATH,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run Phase 3.8 audit + 4-target ZH_DEV10 evaluation + 8/8 Stage B controls + realism/loudness gates."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    s_sh_audit, audit_info = _run_phase35_audit(prior_path)

    ctx = load_phase3_context(out_root=out_root, prior_path=prior_path, with_tracks=True)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ctx["ref_map"].items()}
    arms = build_phase38_arms(ctx)
    scored, human_sim = score_arms_with_captured_src_sim(
        ctx["eng"],
        arms,
        dev10,
        ctx["ref_map"],
        human_stats,
        skip_judge=skip_judge,
        log=log,
    )

    rankings = summarize_phase3_rankings(scored, PHASE38_ARMS)
    best_arm = rankings[0]["arm"] if rankings else "p738_clean_traj"
    ctrl_arm = best_arm if best_arm.startswith("p738_") else "p738_clean_traj"
    controls = run_phase38_stage_b(ctx, arm_name=ctrl_arm)
    if not controls["all_ok"]:
        raise RuntimeError(f"Phase 3.8 Stage B controls FAILED: {controls}")

    doc: dict[str, Any] = {
        "schema": "zh-nat-p7-phase38-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "audit": audit_info,
        "best_arm": best_arm,
        "ranking": rankings,
        "controls": controls,
        "base_s_sh_audit": s_sh_audit,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ctx["ref_map"]},
        "arms": scored,
    }
    out_html, preview_realism = build_p738_preview_html(ctx=ctx, eval_doc=doc, out_root=out_root, log=log)
    doc["preview_html"] = str(out_html)
    doc["realism_audit"] = preview_realism
    write_json(out_root / "p7_phase38_eval.json", doc)

    ctrl_parts = ", ".join(f"{k}={v['all_ok']}" for k, v in controls.items() if isinstance(v, dict))
    md = [
        "# Stage P7 Phase 3.8 自适应零权重清辅音轨迹 + 动态倒谱对比 + 微韵律评测（`0.0 MB` 权重）",
        "",
        f"- 综合推荐最佳：**`{best_arm}`**",
        f"- 可控性 Stage B (`8/8`, `{ctrl_arm}`)：all_ok=`{controls['all_ok']}` ({ctrl_parts})",
        f"- 基准库 `s - ʂ` 门禁 (>= 1800 Hz)：all_ok=`{s_sh_audit['all_ok']}`",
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
        "| 目标 / 方案 | 底音色 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | `{r.get('src_bank', '-')}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase38_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P7 Phase 3 / 3.5 / 3.6 / 3.7 / 3.8 benchmark & HTML preview.")
    ap.add_argument("action", nargs="?", default=None, choices=("audit", "phase3", "preview-html", "all", "phase35", "preview35-html", "all35", "phase36", "preview36-html", "all36", "phase37", "preview37-html", "all37", "phase38", "preview38-html", "all38"))
    ap.add_argument("--phase37", action="store_true", help="Run full Phase 3.7 benchmark + HTML preview.")
    ap.add_argument("--phase38", action="store_true", help="Run full Phase 3.8 benchmark + HTML preview.")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--prior-path", type=Path, default=EIGEN_PRIOR_PATH)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--no-tracks", action="store_true")
    args = ap.parse_args()

    action = "all38" if args.phase38 else ("all37" if args.phase37 else args.action)
    if action is None:
        ap.error("Specify an action, --phase37, or --phase38")

    if action == "audit":
        res = {
            "s_sh": audit_all_bases_s_sh(),
            "zero_ml": audit_source_modules_zero_ml([
                REPO_ROOT / "tools" / "naturalness" / "zh_p7_eigenvtract_prior.py",
                REPO_ROOT / "tools" / "naturalness" / "zh_p7_multiprototype_router.py",
                REPO_ROOT / "tools" / "naturalness" / "zh_p7_glottal_rules.py",
            ]),
            "prior": audit_prior_zero_leakage(args.prior_path),
        }
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return

    if action in ("phase3", "all"):
        doc = run_phase3_benchmark(
            out_root=args.out_root,
            prior_path=args.prior_path,
            skip_judge=args.skip_judge,
            with_tracks=not args.no_tracks,
        )
        print((args.out_root / "p7_phase3_eval.md").read_text(encoding="utf-8"), flush=True)
        if action == "all" and not args.no_tracks:
            build_p73_preview_html(eval_doc=doc, out_root=args.out_root)
    elif action == "preview-html":
        build_p73_preview_html(out_root=args.out_root)
    elif action in ("phase35", "all35"):
        doc35 = run_phase35_benchmark(
            out_root=args.out_root,
            prior_path=args.prior_path,
            skip_judge=args.skip_judge,
        )
        print((args.out_root / "p7_phase35_eval.md").read_text(encoding="utf-8"), flush=True)
        if action == "all35":
            build_p735_preview_html(eval_doc=doc35, out_root=args.out_root)
    elif action == "preview35-html":
        build_p735_preview_html(out_root=args.out_root)
    elif action in ("phase36", "all36"):
        run_phase36_benchmark(
            out_root=args.out_root,
            prior_path=args.prior_path,
            skip_judge=args.skip_judge,
        )
        print((args.out_root / "p7_phase36_eval.md").read_text(encoding="utf-8"), flush=True)
    elif action == "preview36-html":
        build_p736_preview_html(out_root=args.out_root)
    elif action in ("phase37", "all37"):
        run_phase37_benchmark(
            out_root=args.out_root,
            prior_path=args.prior_path,
            skip_judge=args.skip_judge,
        )
        print((args.out_root / "p7_phase37_eval.md").read_text(encoding="utf-8"), flush=True)
    elif action == "preview37-html":
        build_p737_preview_html(out_root=args.out_root)
    elif action in ("phase38", "all38"):
        run_phase38_benchmark(
            out_root=args.out_root,
            prior_path=args.prior_path,
            skip_judge=args.skip_judge,
        )
        print((args.out_root / "p7_phase38_eval.md").read_text(encoding="utf-8"), flush=True)
    elif action == "preview38-html":
        build_p738_preview_html(out_root=args.out_root)


if __name__ == "__main__":
    main()
