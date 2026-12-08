"""Stage P6 Zero-Accent Pure-Studio Single-Speaker Mandarin Male 0.0 MB Bank (`studio_zh_male_500`).

Replaces accented F5-TTS male reference (`SSB01390003`) with 500 phoneme-balanced,
zero-leakage utterances from local broadcast-grade studio male `zh_male_neuvillette`,
enforcing a hard acoustic `s` vs `ʂ` (`sh`) spectral-centroid gate (`>= +1,800 Hz`) and
evaluating on `ZH_DEV10` + `8/8` Stage B controls with zero edits to production code.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import html as html_lib
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from numpy.fft import rfftfreq
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_CEP, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.xling_profile import XlingCloneConfig
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import _stratify_and_select_tokens
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import (
    _extract_tokens_from_warped_rec,
    _pack_zhen_kb,
    _raw_rec_to_analyzed,
    _worker_init_threads,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_v11_align_gmm.gmm_hmm_aligner import _train_and_align_gmm
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _synth_paras
from .en_nat_step2_clone_ab import _band_stats_wav
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    _DISALLOWED_ZH_TEXT_RE,
    OUT_ROOT,
    _audio_data_uri,
    _bank_patches,
    _build_p6_source_profile,
    _human_ref_acoustic_stats,
    _materialize_baseline_refs,
    _read_24k_pcm,
    _run_stage_b_controls,
    _safe_analyze_zh_utt_task,
    _score_zh_arms,
    _xling_override_patch,
    collect_p6_zh_excluded_texts,
    load_p6_zh_eval_texts,
    normalize_zh_cjk,
)
from .zh_nat_p6_male_diag import _ceiling_override_patch, _skip_refine_hq_patch, _stage1_clone_patch

BANK_NAME = "studio_zh_male_500"
NEUVILLETTE_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_neuvillette" / "manifest_neuvillette.json"


def _pinyin_tokens(row: dict[str, Any], norm: str) -> set[str]:
    feats: set[str] = set()
    for p in row.get("pinyin") or ():
        ps = "".join(ch for ch in str(p).lower() if ch.isalpha())
        if not ps:
            continue
        feats.add(ps)
        if ps.startswith(("zh", "ch", "sh")):
            feats.add(f"ini:{ps[:2]}")
            feats.add(f"fin:{ps[2:] or '_'}")
        elif ps[0] in "zcrsnlbpmfdtgkjqx":
            feats.add(f"ini:{ps[0]}")
            feats.add(f"fin:{ps[1:] or '_'}")
    if not feats:
        feats.update(norm)
    return feats


def select_studio_male_utts(
    *,
    n_utts: int = 500,
    manifest_path: Path = NEUVILLETTE_MANIFEST,
    excluded: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select `n_utts` zero-leakage, rate-clean, phoneme-diverse Mandarin utterances."""
    m = read_json(manifest_path)
    excl = collect_p6_zh_excluded_texts() if excluded is None else excluded

    def _collect(rate_lo: float, rate_hi: float) -> tuple[list[dict[str, Any]], int]:
        pool: list[dict[str, Any]] = []
        seen: set[str] = set()
        n_overlap = 0
        for row in m.get("utterances", []):
            wp = Path(str(row.get("path") or ""))
            if not wp.is_file():
                continue
            txt = str(row.get("punct_text") or row.get("text") or "").strip()
            if not txt or _DISALLOWED_ZH_TEXT_RE.search(txt):
                continue
            norm = normalize_zh_cjk(txt)
            if not (6 <= len(norm) <= 40) or norm in seen:
                continue
            if norm in excl:
                n_overlap += 1
                continue
            dur_s = float(row.get("dur_s") or row.get("duration_s") or 0.0)
            if not (1.4 <= dur_s <= 8.5):
                continue
            sps = float(row.get("sec_per_syl") or (dur_s / max(1, len(norm))))
            if not (rate_lo <= sps <= rate_hi):
                continue
            seen.add(norm)
            pool.append(
                {
                    "id": str(row.get("id") or wp.stem),
                    "text": txt,
                    "norm": norm,
                    "path": wp,
                    "dur_s": dur_s,
                    "sec_per_syl": sps,
                    "feats": _pinyin_tokens(row, norm),
                }
            )
        return pool, n_overlap

    cands, n_ov = _collect(0.11, 0.28)
    rate_bounds = (0.11, 0.28)
    if len(cands) < n_utts:
        cands, n_ov = _collect(0.09, 0.34)
        rate_bounds = (0.09, 0.34)
    if len(cands) < n_utts:
        raise RuntimeError(f"Expected >= {n_utts} clean studio utterances in {manifest_path}, got {len(cands)}")

    # Greedy coverage prioritizing rare Mandarin initials (s/sh/z/zh/c/ch/r) & syllables
    counts: Counter[str] = Counter()
    remaining = list(cands)
    picked: list[dict[str, Any]] = []
    rare_bonus = {"ini:s": 2.0, "ini:sh": 2.0, "ini:z": 1.6, "ini:zh": 1.6, "ini:c": 1.8, "ini:ch": 1.8, "ini:r": 1.6}
    while len(picked) < n_utts and remaining:
        best_idx = 0
        best_score = -1.0
        for idx, item in enumerate(remaining):
            gains = sum(rare_bonus.get(ft, 1.0) / (1.0 + counts[ft]) for ft in item["feats"])
            len_pen = 1.0 + 0.02 * abs(len(item["norm"]) - 18.0)
            sc = gains / len_pen
            if sc > best_score:
                best_score = sc
                best_idx = idx
        chosen = remaining.pop(best_idx)
        picked.append(chosen)
        counts.update(chosen["feats"])

    picked_norms = {x["norm"] for x in picked}
    zero_overlap_ok = not bool(picked_norms & excl)
    if not zero_overlap_ok:
        raise RuntimeError("Leakage check failed in select_studio_male_utts")

    audit = {
        "schema": "zh-nat-p6-studio-male-split-v1",
        "source_manifest": str(manifest_path),
        "n_eligible": len(cands),
        "n_selected": len(picked),
        "n_overlaps_skipped": int(n_ov),
        "rate_bounds_sec_per_syl": list(rate_bounds),
        "n_unique_features_covered": len(counts),
        "ini_s_count": int(counts.get("ini:s", 0)),
        "ini_sh_count": int(counts.get("ini:sh", 0)),
        "zero_overlap_verified": True,
        "selected_ids": [x["id"] for x in picked],
    }
    return picked, audit


def audit_s_sh_separation(
    kb_path: Path | str,
    *,
    min_delta_hz: float = 1800.0,
) -> dict[str, Any]:
    """Verify clear `s` vs `ʂ` (`sh`) spectral-centroid separation inside a Mandarin KB."""
    kb = MultilingualIPAKnowledge.load(kb_path)
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    m_hi = (freqs >= 1000.0) & (freqs <= 10000.0)
    m_4k5 = freqs >= 4500.0

    phones: dict[str, dict[str, Any]] = {}
    for ipa in ("s", "ʂ", "ts", "ʈʂ", "tsʰ", "ʈʂʰ"):
        mg = kb.ctx_base.get(f"zh:{ipa}") or kb.ipa_shared.get(ipa)
        arr = getattr(mg, "cep", None) if mg is not None else None
        if arr is None and mg is not None:
            arr = getattr(mg, "ceps", None)
        if arr is None or len(arr) == 0:
            phones[ipa] = {"k": 0, "centroid_med_hz": 0.0, "hi_4k5_ratio": 0.0}
            continue
        cents, p4k = [], []
        for cep_m in arr:
            env = cep_to_log_env(np.asarray(cep_m, dtype=np.float64), n_bins=N_BINS)
            pw = np.exp(2.0 * env)
            mid = pw[len(pw) // 2]
            denom = max(1e-18, float(np.sum(mid[m_hi])))
            cents.append(float(np.sum(freqs[m_hi] * mid[m_hi]) / denom))
            p4k.append(float(np.sum(mid[m_4k5]) / denom))
        phones[ipa] = {
            "k": int(len(arr)),
            "centroid_med_hz": round(float(np.median(cents)), 1),
            "hi_4k5_ratio": round(float(np.median(p4k)), 3),
        }

    s_hz = float(phones["s"]["centroid_med_hz"])
    sh_hz = float(phones["ʂ"]["centroid_med_hz"])
    delta_hz = round(s_hz - sh_hz, 1)
    passed = bool(phones["s"]["k"] > 0 and phones["ʂ"]["k"] > 0 and delta_hz >= float(min_delta_hz))
    return {
        "kb_path": str(kb_path),
        "min_delta_hz": float(min_delta_hz),
        "s_centroid_hz": s_hz,
        "sh_centroid_hz": sh_hz,
        "delta_s_minus_sh_hz": delta_hz,
        "passed": passed,
        "phones": phones,
    }


def build_studio_male_bank(
    *,
    n_utts: int = 500,
    manifest_path: Path = NEUVILLETTE_MANIFEST,
    out_root: Path = OUT_ROOT,
    workers: int = 6,
    min_delta_hz: float = 1800.0,
    log=print,
) -> dict[str, Any]:
    """Build zero-accent `studio_zh_male_500` (`0.0 MB` ML weights) & verify `s` vs `ʂ` gate."""
    t0 = time.perf_counter()
    bank_dir = out_root / BANK_NAME
    bank_dir.mkdir(parents=True, exist_ok=True)
    picked, split_audit = select_studio_male_utts(n_utts=n_utts, manifest_path=manifest_path)
    write_json(bank_dir / "split_audit.json", split_audit)

    ana_tasks: list[tuple[str, str, str, float, str, np.ndarray, None]] = []
    for item in picked:
        arr24, _ = _read_24k_pcm(Path(item["path"]))
        if not check_wav_sanity(arr24, SR)["ok"]:
            continue
        ana_tasks.append((item["id"], "Neuvillette", "zh", 125.0, item["text"], arr24.astype(np.float32), None))

    log(f"[P6-Studio-Male] Analyzing {len(ana_tasks)} clean studio utterances (workers={workers})...", flush=True)
    if int(workers) > 1 and len(ana_tasks) >= 8:
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
            raw_recs = [r for r in ex.map(_safe_analyze_zh_utt_task, ana_tasks, chunksize=12) if r is not None]
    else:
        raw_recs = [r for r in (_safe_analyze_zh_utt_task(t) for t in ana_tasks) if r is not None]

    recs = [_raw_rec_to_analyzed(r) for r in raw_recs]
    if len(recs) < 100:
        raise RuntimeError(f"Too few analyzed utterances for {BANK_NAME}: {len(recs)}")

    ixs = np.linspace(0, len(recs) - 1, min(24, len(recs)), dtype=int)
    dry_waves = [_rms_norm(recs[int(ix)]["wav"].astype(np.float64), target_dbfs=-20.0) for ix in ixs]
    dry_prof = extract_clone_profile(
        dry_waves, name="P6_STUDIO_ZH_MALE_500_DRY", profile_id="p6_studio_zh_male_500_dry", orig_sr_hint=SR, include_codebook=False
    )
    dry_prof_p = bank_dir / f"{BANK_NAME}_dry_profile.json"
    dry_prof_p.write_text(dry_prof.to_json() + "\n", encoding="utf-8")

    f0_vals, amp_vals = [], []
    for rec in recs:
        fe = rec["feats"]
        vm = fe.voiced & (fe.f0_hz > 50.0)
        if np.any(vm):
            f0_vals.append(float(np.median(fe.f0_hz[vm])))
            amp_vals.append(float(np.median(np.mean(fe.log_env[vm, 1:257], axis=1))))
    spk_f0 = float(np.median(f0_vals)) if f0_vals else float(dry_prof.f0_median_hz)
    ref_amp = float(np.median(amp_vals)) if amp_vals else -4.6

    warped_recs = [
        {
            "id": str(rec["id"]),
            "raw_id": str(rec["id"]),
            "speaker": str(rec["speaker"]),
            "wav": rec["wav"],
            "feats": rec["feats"],
            "bap6": rec["bap6"],
            "ipas": rec["ipas"],
            "plan_phones": rec["plan_phones"],
        }
        for rec in recs
    ]
    gmm, bounds_map = _train_and_align_gmm(warped_recs, n_em=4, sr=SR, hop=HOP)
    del gmm
    raw_tokens: list[dict[str, Any]] = []
    for wrec in warped_recs:
        bnds = bounds_map.get(wrec["id"])
        if bnds:
            raw_tokens.extend(_extract_tokens_from_warped_rec(wrec, "zh", bnds))

    picked_toks = _stratify_and_select_tokens(raw_tokens, lang="zh", max_total_tokens=22000, max_per_ctx=48)
    sil_cep64 = np.zeros(N_CEP, dtype=np.float32)
    sil_cep64[0] = float((-16.0 - ref_amp) * math.sqrt(N_BINS))
    sil_bap6 = np.full(N_BAP, 0.99, dtype=np.float32)

    kb_path = bank_dir / f"knowledge_{BANK_NAME}.npz"
    pack_info = _pack_zhen_kb(
        out_path=kb_path,
        tokens_by_lang={"zh": picked_toks, "en": []},
        sil_cep64=sil_cep64,
        sil_bap6=sil_bap6,
        speaker_f0_med_hz=spk_f0,
        ref_log_amp=ref_amp,
        n_train_utts=len(recs),
        k_max=6,
    )
    prof_texts = [recs[int(ix)]["text"] for ix in ixs]
    src_info = _build_p6_source_profile(bank_name=BANK_NAME, kb_path=kb_path, dry_prof=dry_prof, texts=prof_texts, out_dir=bank_dir)

    s_sh_audit = audit_s_sh_separation(kb_path, min_delta_hz=min_delta_hz)
    if not s_sh_audit["passed"]:
        raise RuntimeError(f"s vs sh gate FAILED for {BANK_NAME}: {s_sh_audit}")

    summary = {
        "schema": "zh-nat-p6-build-v1",
        "bank": BANK_NAME,
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "warped_to_other_speaker": False,
        "n_utts_used": len(recs),
        "n_raw_tokens": len(raw_tokens),
        "speaker_f0_med_hz": round(spk_f0, 2),
        "ref_log_amp": round(ref_amp, 4),
        "kb_path": str(kb_path),
        "dry_profile_path": str(dry_prof_p),
        "s_sh_audit": s_sh_audit,
        **pack_info,
        "source_profile": src_info,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    write_json(bank_dir / "build_summary.json", summary)
    log(
        f"[P6-Studio-Male-Done] utts={len(recs)} tokens={pack_info['n_tokens']} f0={spk_f0:.1f}Hz "
        f"s={s_sh_audit['s_centroid_hz']}Hz sh={s_sh_audit['sh_centroid_hz']}Hz (delta=+{s_sh_audit['delta_s_minus_sh_hz']}Hz) "
        f"size={pack_info['npz_size_mb']}MB time={summary['build_time_s']}s",
        flush=True,
    )
    return summary


def _studio_arm_patches(out_root: Path, arm_name: str) -> tuple[str, list[Any]]:
    st_patches = _bank_patches(out_root, BANK_NAME, "male")
    cfg_no_coral = XlingCloneConfig(mel_coral_ot=False)
    if arm_name == "studio_default_hq":
        return "hq", st_patches
    if arm_name == "studio_coral_med_hq":
        return "hq", [
            *st_patches,
            _ceiling_override_patch({"coral_lsf_xfer": 0.45, "coral_res_weight": 0.35, "coral_gap_sharpen": 0.70, "coral_cep_contrast_w": 0.35}),
            _stage1_clone_patch(apply_husky_bap=True),
        ]
    if arm_name == "studio_coral_hi_lowres":
        return "hq", [
            *st_patches,
            _ceiling_override_patch({"coral_lsf_xfer": 0.65, "coral_res_weight": 0.18, "coral_gap_sharpen": 0.90, "coral_cep_contrast_w": 0.35}),
            _stage1_clone_patch(apply_husky_bap=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    if arm_name == "studio_coral_hi_no_refine":
        return "hq", [
            *st_patches,
            _ceiling_override_patch({"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60, "coral_gap_sharpen": 1.10, "coral_cep_contrast_w": 0.50}),
            _stage1_clone_patch(apply_husky_bap=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    if arm_name == "studio_v5_medoid_no_coral":
        return "hq", [
            *st_patches,
            _stage1_clone_patch(bypass_coral_vit=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    raise ValueError(f"Unknown studio male arm: {arm_name!r}")


def eval_studio_male_bank(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Evaluate `studio_zh_male_500` on `ZH_DEV10` + `8/8` Stage B controls + `s/sh` audit."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_baseline_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]

    st_patches = _bank_patches(out_root, BANK_NAME, "male")
    paired_arms = ("studio_default_hq", "studio_coral_med_hq", "studio_coral_hi_lowres", "studio_coral_hi_no_refine")

    arms: list[dict[str, Any]] = [
        {"speaker": "ssb0073", "foil": "welt", "arm": "bare_studio_zh_male_500", "mode": "s13", "pid": None, "policy": "male_s16", "quality_tier": "realtime", "deep_habit": False, "patches": st_patches},
        {"speaker": "welt", "foil": "ssb0073", "arm": "prod_s13_male_s16", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "hq", "deep_habit": False},
    ]
    for an in (*paired_arms, "studio_v5_medoid_no_coral"):
        qt, ps = _studio_arm_patches(out_root, an)
        arms.append({"speaker": "welt", "foil": "ssb0073", "arm": an, "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": qt, "deep_habit": False, "patches": ps})
    for an in paired_arms:
        qt, ps = _studio_arm_patches(out_root, an)
        arms.append({"speaker": "ssb0073", "foil": "welt", "arm": an, "mode": "s13", "pid": "p6_eval_ssb0073", "policy": "male_s16", "quality_tier": qt, "deep_habit": False, "patches": ps})

    scored_arms, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)
    controls = _run_stage_b_controls(eng, welt_prof, base_policy="male_s16", patches=st_patches)
    if not controls["all_ok"]:
        raise RuntimeError(f"Stage B controls FAILED for {BANK_NAME}: {controls}")

    s_sh_audit = audit_s_sh_separation(out_root / BANK_NAME / f"knowledge_{BANK_NAME}.npz", min_delta_hz=1800.0)
    f5_kb = out_root / "f5_zh_male_500" / "knowledge_f5_zh_male_500.npz"
    f5_audit = audit_s_sh_separation(f5_kb, min_delta_hz=1800.0) if f5_kb.is_file() else None

    joint_rank: list[dict[str, Any]] = []
    for an in paired_arms:
        rw, rs = scored_arms[f"welt/{an}"], scored_arms[f"ssb0073/{an}"]
        if "sim_target" not in rw or "sim_target" not in rs:
            continue
        m_sim = 0.5 * (float(rw["sim_target"]) + float(rs["sim_target"]))
        m_mar = 0.5 * (float(rw["margin"]) + float(rs["margin"]))
        m_cer = 0.5 * (float(rw["cer"]) + float(rs["cer"]))
        m_c17 = 0.5 * (float(rw["c1_7"]["temporal_std_db"]) + float(rs["c1_7"]["temporal_std_db"]))
        sc = m_sim + 0.35 * m_mar - 0.80 * m_cer + 0.04 * m_c17
        joint_rank.append({"arm": an, "score": round(sc, 4), "mean_sim": round(m_sim, 4), "mean_margin": round(m_mar, 4), "mean_cer": round(m_cer, 4), "mean_c1_7_std": round(m_c17, 3)})
    joint_rank.sort(key=lambda x: x["score"], reverse=True)
    best_arm = joint_rank[0]["arm"] if joint_rank else "studio_coral_med_hq"
    non_def = [r["arm"] for r in joint_rank if r["arm"] != "studio_default_hq"]
    best_non_default = non_def[0] if non_def else "studio_coral_med_hq"

    doc = {
        "schema": "zh-nat-p6-studio-male-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "s_sh_audit": s_sh_audit,
        "old_f5_s_sh_audit": f5_audit,
        "controls": controls,
        "best_arm": best_arm,
        "best_non_default_arm": best_non_default,
        "joint_ranking": joint_rank,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored_arms,
    }
    write_json(out_root / "studio_male_eval.json", doc)

    md = [
        f"# Stage P6 无口音纯真声男声基座评测（`{BANK_NAME}` · `0.0 MB` 权重）",
        "",
        f"- 平翘舌质心门禁（`s − ʂ >= +1,800 Hz`）：**{s_sh_audit['passed']}**（`s={s_sh_audit['s_centroid_hz']} Hz`, `ʂ={s_sh_audit['sh_centroid_hz']} Hz`, 差值 **`+{s_sh_audit['delta_s_minus_sh_hz']} Hz`**；对比旧 F5 带口音男声：`{f5_audit['delta_s_minus_sh_hz'] if f5_audit else '-'} Hz`）",
        f"- 可控性 Stage B (`8/8`)：**{controls['all_ok']}**",
        f"- 联合排名推荐：`best={best_arm}`（非默认最佳：`{best_non_default}`）",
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
    (out_root / "studio_male_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def build_studio_male_preview_html(
    *,
    out_root: Path = OUT_ROOT,
    best_arm: str | None = None,
    log=print,
) -> Path:
    """Generate 5-way Welt preview HTML comparing old accented F5 vs zero-accent `studio_zh_male_500`."""
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "studio_male_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    eval_p = out_root / "studio_male_eval.json"
    eval_doc = read_json(eval_p) if eval_p.is_file() else {}
    if not best_arm:
        best_arm = str(eval_doc.get("best_non_default_arm") or "studio_coral_med_hq")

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

    f5_patches = _bank_patches(out_root, "f5_zh_male_500", "male") if (out_root / "f5_zh_male_500").is_dir() else []
    st_def_qt, st_def_ps = _studio_arm_patches(out_root, "studio_default_hq")
    st_best_qt, st_best_ps = _studio_arm_patches(out_root, best_arm)

    log(f"[P6-Studio-Preview] Synthesizing 5-way Welt preview (best={best_arm})...", flush=True)
    raw_waves: dict[str, np.ndarray] = {
        "welt_prod": _run_welt("hq", []),
        "welt_studio_def": _run_welt(st_def_qt, st_def_ps),
        "welt_studio_best": _run_welt(st_best_qt, st_best_ps),
    }
    if f5_patches:
        raw_waves["welt_old_f5_accent"] = _run_welt("hq", f5_patches)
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
        if key not in uris:
            return ""
        st = meta_stats.get(key)
        st_s = f" | {st['duration_s']}s | c1..7 std/flux={st['c1_7_std']}/{st['c1_7_flux']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    sa = eval_doc.get("s_sh_audit") or {}
    fa = eval_doc.get("old_f5_s_sh_audit") or {}
    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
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
<title>Stage P6 无口音纯真声男声试听对比（Welt · 《看不见的女朋友》前6段）</title>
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
<h1>Stage P6 无口音纯真声男声（{BANK_NAME}）5路试听对比</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 0.0 MB 权重 | 非默认最佳：<code>{html_lib.escape(best_arm)}</code></p>

<div class="panel">
  <h2>一、平翘舌 (`s` vs `ʂ`) 频谱质心对照</h2>
  <ul>
    <li>旧 F5 带口音男声：<code>s={fa.get('s_centroid_hz', '-')} Hz</code> vs <code>ʂ={fa.get('sh_centroid_hz', '-')} Hz</code>（差值：<b>{fa.get('delta_s_minus_sh_hz', '-')} Hz</b>）</li>
    <li>新真声无口音男声（<code>{BANK_NAME}</code>）：<code>s={sa.get('s_centroid_hz', '-')} Hz</code> vs <code>ʂ={sa.get('sh_centroid_hz', '-')} Hz</code>（差值：<b>+{sa.get('delta_s_minus_sh_hz', '-')} Hz</b>，门禁：{sa.get('passed', '-')}）</li>
  </ul>
</div>

<div class="panel">
  <h2>二、瓦尔特·杨（Welt / hsr_welt_zh）5路试听</h2>
  {_card("真人原声参考（Welt 干声）", f"{ref_dur}s", "welt_ref", "REF")}
  {_card("现役生产基线（male_s16 HQ）", "旧多说话人基座", "welt_prod", "PROD")}
  {_card("上一版带口音 F5 男声（f5_zh_male_500）", "对照平翘舌修复前", "welt_old_f5_accent", "OLD-F5")}
  {_card(f"新纯真声无口音男声（{BANK_NAME} 默认 HQ）", "zero accent", "welt_studio_def", "STUDIO-DEF")}
  {_card(f"新纯真声无口音男声（调参：{best_arm}）", f"quality_tier={st_best_qt}", "welt_studio_best", "STUDIO-BEST")}
</div>

<div class="panel">
  <h2>三、ZH_DEV10 客观评测表</h2>
  <table>
    <thead><tr><th>方案</th><th>F0 (Δst)</th><th>c1..7 std/flux</th><th>CER_norm (ed)</th><th>sim_target</th><th>margin</th></tr></thead>
    <tbody>{''.join(ev_rows)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>四、试听文本（前 6 段）</h2>
  <ol>{paras_html}</ol>
</div>
</body>
</html>
"""
    out_html = out_root / "p6_studio_male_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P6-Studio-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P6 zero-accent pure-studio Mandarin male bank builder & evaluator.")
    ap.add_argument("action", choices=("build", "eval", "preview-html", "all"))
    ap.add_argument("--n-utts", type=int, default=500)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--best-arm", type=str, default=None)
    args = ap.parse_args()

    if args.action in ("build", "all"):
        build_studio_male_bank(n_utts=args.n_utts, out_root=args.out_root, workers=args.workers)
    if args.action in ("eval", "all"):
        eval_studio_male_bank(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "studio_male_eval.md").read_text(encoding="utf-8"), flush=True)
    if args.action in ("preview-html", "all"):
        build_studio_male_preview_html(out_root=args.out_root, best_arm=args.best_arm)


if __name__ == "__main__":
    main()
