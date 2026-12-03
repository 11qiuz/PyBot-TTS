#!/usr/bin/env python3
"""Zero-leakage non-locked M5 Dev ablation benchmark (`samples/m5_dev/`).

Reuses the exact unlocked Dev speakers/texts from `probe_p3_dev.py`
(`ASCEND spk_1/15/24`, `slt`, `ssb0073`, `JSUT BASIC5000_4801..4806`) and
runs isolated offline judge scoring via `tools/judge/judge_cli.py`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace as dc_replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone.gmm_ot import GMMOTConfig  # noqa: E402
from exp_20_pybot_larynx.clone.probe_p3_dev import (  # noqa: E402
    DEFAULT_DEV_ROOT as P3_DEV_ROOT,
    EVAL_PYTHON_ENV,
    _decode_audio_24k,
    _forensic_metrics,
    _prepare_dataset,
    _seed_for,
    _write_wav_24k,
)
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.xling_profile import (  # noqa: E402
    DEFAULT_XLING_CLONE_CONFIG,
    M5_GMM_OT_CANDIDATE_CONFIG,
    XlingCloneConfig,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    SF_NATIVE_JA_KB_PATH,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

M5_DEV_ROOT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m5_dev"


def build_presets() -> dict[str, XlingCloneConfig]:
    """Return named Dev ablation configurations."""
    return {
        "p3c_base": DEFAULT_XLING_CLONE_CONFIG,
        "m5_gmm_ot": M5_GMM_OT_CANDIDATE_CONFIG,
        "m5_gmm_ot_hiatus": dc_replace(M5_GMM_OT_CANDIDATE_CONFIG, protect_vowel_hiatus=True),
        # Targeted sweep 1: legacy source anchor vs synth source anchor (with hiatus)
        "m5_gmm_ot_legacy_src_hiatus": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=True,
        ),
        # Targeted sweep 2: stronger Mel[8..23] identity core + tighter Mel[1..7] clarity cap + hiatus
        "m5_gmm_ot_tight_core": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=True,
            gmm_ot_cfg=GMMOTConfig(
                alpha_lo_vowel=0.16,
                alpha_lo_glide=0.12,
                alpha_lo_nasal=0.08,
                alpha_lo_obstruent=0.06,
                cap_lo_l2_vowel=0.40,
                cap_lo_l2_glide=0.28,
                cap_lo_l2_nasal=0.18,
                cap_lo_l2_obstruent=0.14,
                alpha_mid=0.95,
                alpha_hi=0.42,
                reg_rel_mid=0.26,
            ),
        ),
        # Targeted sweep 3: gentler Mel[8..23] + moderate Mel[1..7] + hiatus
        "m5_gmm_ot_gentle_hiatus": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            protect_vowel_hiatus=True,
            gmm_ot_cfg=GMMOTConfig(
                alpha_lo_vowel=0.18,
                cap_lo_l2_vowel=0.42,
                alpha_mid=0.78,
                alpha_hi=0.35,
            ),
        ),
        # Targeted sweep 4: P3c-anchored state-conditioned CORAL-OT + 15% state-mean blend (Mel[1..3] protected)
        "m5_cov_p3c_hybrid": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=True,
            gmm_ot_cfg=GMMOTConfig(
                lo_start=4,
                alpha_lo_vowel=0.12,
                alpha_lo_glide=0.08,
                alpha_lo_nasal=0.06,
                alpha_lo_obstruent=0.05,
                alpha_lo_unknown=0.06,
                cap_lo_l2_vowel=0.25,
                cap_lo_l2_glide=0.18,
                cap_lo_l2_nasal=0.12,
                cap_lo_l2_obstruent=0.10,
                cap_lo_l2_unknown=0.15,
                state_mean_alpha=0.15,
                state_shrink_c=120.0,
                reg_rel_mid=0.42,
                reg_rel_hi=0.55,
                alpha_mid=0.82,
                alpha_hi=0.38,
            ),
        ),
        # Targeted sweep 6: Mel[1..3] protected + tight Mel[4..7] cap + full Mel[8..23] + damped Mel[24..42]
        "m5_pareto": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=True,
            gmm_ot_cfg=GMMOTConfig(
                lo_start=4,
                alpha_lo_vowel=0.08,
                alpha_lo_glide=0.06,
                alpha_lo_nasal=0.04,
                alpha_lo_obstruent=0.04,
                alpha_lo_unknown=0.05,
                cap_lo_l2_vowel=0.18,
                cap_lo_l2_glide=0.14,
                cap_lo_l2_nasal=0.10,
                cap_lo_l2_obstruent=0.08,
                cap_lo_l2_unknown=0.12,
                state_mean_alpha=0.55,
                state_shrink_c=64.0,
                reg_rel_mid=0.30,
                reg_rel_hi=0.40,
                alpha_mid=0.90,
                alpha_hi=0.60,
            ),
        ),
        # Targeted sweep 7: Manner-gated consonant protection across Mel[8..42] + vowel speaker identity core
        "m5_manner_gated": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=True,
            gmm_ot_cfg=GMMOTConfig(
                lo_start=4,
                alpha_lo_vowel=0.08,
                alpha_lo_glide=0.04,
                alpha_lo_nasal=0.03,
                alpha_lo_obstruent=0.02,
                alpha_lo_unknown=0.04,
                cap_lo_l2_vowel=0.18,
                cap_lo_l2_glide=0.12,
                cap_lo_l2_nasal=0.08,
                cap_lo_l2_obstruent=0.05,
                cap_lo_l2_unknown=0.10,
                state_mean_alpha=0.75,
                state_shrink_c=64.0,
                reg_rel_mid=0.28,
                reg_rel_hi=0.38,
                alpha_mid=0.95,
                alpha_hi=0.58,
                manner_mid_scale_glide=0.70,
                manner_mid_scale_nasal=0.50,
                manner_mid_scale_obstruent=0.20,
            ),
        ),
        # Targeted sweep 8: P3c baseline + generalized vowel hiatus protection only
        "p3c_hiatus_only": dc_replace(
            DEFAULT_XLING_CLONE_CONFIG,
            protect_vowel_hiatus=True,
        ),
        # Targeted sweep 9: ArticulatoryGMMOT touching ONLY Mel[8..42] (Mel[1..7] 100% untouched)
        "m5_gmm_ot_d8_cov": dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=False,
            gmm_ot_cfg=GMMOTConfig(
                lo_start=8,
                alpha_lo_vowel=0.0,
                alpha_lo_glide=0.0,
                alpha_lo_nasal=0.0,
                alpha_lo_obstruent=0.0,
                alpha_lo_unknown=0.0,
                state_mean_alpha=0.0,
                alpha_mid=0.80,
                alpha_hi=0.60,
            ),
        ),
    }


def run_dev_eval(
    tag: str,
    xling_cfg: XlingCloneConfig,
    *,
    p3_dev_root: Path = P3_DEV_ROOT,
    out_root: Path = M5_DEV_ROOT,
    no_asr: bool = False,
) -> dict[str, Any]:
    """Synthesize unlocked Dev dataset for `tag` and score via offline judge."""
    register_default_frontends()
    kb = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
    assert kb is not None

    ds_dir = p3_dev_root / "dataset"
    ds_path = _prepare_dataset(ds_dir)
    ds = json.loads(ds_path.read_text(encoding="utf-8"))

    run_dir = out_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = run_dir / "wavs"

    enrolled: dict[str, tuple[Any, str]] = {}
    for spk, sinfo in ds["speakers"].items():
        ewavs = [_decode_audio_24k(path=Path(p)) for p in sinfo["enroll_wavs"]]
        prof = extract_clone_profile(ewavs, name=f"dev_{spk}", profile_id=f"dev_{spk}", orig_sr_hint=SR)
        enrolled[spk] = (prof, str(sinfo["enroll_lang"]))

    synth_items: list[dict[str, Any]] = []
    all_forensics: list[dict[str, float]] = []
    rtfs: list[float] = []

    t_all = time.perf_counter()
    for spk, sinfo in ds["speakers"].items():
        tgt_prof, enroll_lang = enrolled[spk]
        for idx, it in enumerate(sinfo["eval_items"]):
            lang_k = it["lang"]
            txt = it["text"]
            render_txt = f"[ja]{txt}[/ja]" if lang_k == "ja" else txt
            t_s = time.perf_counter()
            wav, ctrl, _ = synthesize_multilingual_native(
                render_txt,
                knowledge=kb,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=tgt_prof,
                clone_strength=0.90,
                xling_clone=True,
                target_enroll_lang=enroll_lang,
                xling_cfg=xling_cfg,
                seed=_seed_for(f"p3dev:{spk}:{lang_k}:{it['id']}") + idx,
                rms_target_db=-19.5,
            )
            dt_s = time.perf_counter() - t_s
            dur_s = max(1e-4, len(wav) / float(SR))
            rtfs.append(dt_s / dur_s)

            wp = _write_wav_24k(wav_dir / spk / f"{it['id']}.wav", wav)
            fm = _forensic_metrics(wav, ctrl, tgt_prof)
            all_forensics.append(fm)
            synth_items.append(
                {
                    "id": f"m5_{tag}_{it['id']}",
                    "wav": wp,
                    "lang": lang_k,
                    "text": txt,
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": "s13_m5_dev",
                }
            )

    baseline_judge_path = p3_dev_root / "baseline" / "judge.json"
    fast_reuse = baseline_judge_path.is_file()
    if fast_reuse:
        manifest_items = synth_items
    else:
        manifest_items = ds["base_items"] + ds["c0_items"] + synth_items

    man_path = run_dir / "manifest.json"
    man_path.write_text(
        json.dumps({"schema": 1, "references": ds["references"], "items": manifest_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    judge_out = run_dir / "judge.json"
    env = os.environ.copy()
    env.update(EVAL_PYTHON_ENV)
    cmd = [
        sys.executable,
        "-B",
        str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
        "--manifest",
        str(man_path),
        "--out",
        str(judge_out),
    ]
    if no_asr:
        cmd.append("--no-asr")
    subprocess.check_call(cmd, cwd=str(REPO_ROOT), env=env)

    jdoc = json.loads(judge_out.read_text(encoding="utf-8"))
    synth_aggs = [a for a in jdoc["aggregates"] if a["pipeline"] == "s13_m5_dev"]
    if fast_reuse:
        base_j = json.loads(baseline_judge_path.read_text(encoding="utf-8"))
        base_lu = {
            (a["pipeline"], a["speaker"], a["lang"]): float(a["spk_sim_mean"])
            for a in base_j["aggregates"]
            if a.get("spk_sim_mean") is not None
        }
        for a in synth_aggs:
            sb = base_lu.get(("s13_native", a["speaker"], a["lang"]))
            sc = base_lu.get(("c0", a["speaker"], a["lang"]))
            if sb is not None and sc is not None and abs(sc - sb) > 1e-6 and a.get("spk_sim_mean") is not None:
                a["gap_closure"] = round((float(a["spk_sim_mean"]) - sb) / (sc - sb), 6)

    gcs = [float(a["gap_closure"]) for a in synth_aggs if a.get("gap_closure") is not None]
    sims = [float(a["spk_sim_mean"]) for a in synth_aggs if a.get("spk_sim_mean") is not None]
    xling_errs = [
        float(a["asr_error_mean"])
        for a in synth_aggs
        if a.get("asr_error_mean") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] != a["lang"]
    ]
    same_errs = [
        float(a["asr_error_mean"])
        for a in synth_aggs
        if a.get("asr_error_mean") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] == a["lang"]
    ]
    xling_gcs = [
        float(a["gap_closure"])
        for a in synth_aggs
        if a.get("gap_closure") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] != a["lang"]
    ]
    same_gcs = [
        float(a["gap_closure"])
        for a in synth_aggs
        if a.get("gap_closure") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] == a["lang"]
    ]

    dir_stats: dict[str, dict[str, Any]] = {}
    for a in synth_aggs:
        spk = a["speaker"]
        elang = ds["speakers"][spk]["enroll_lang"]
        direction = f"{elang}->{a['lang']}"
        bucket = dir_stats.setdefault(direction, {"sims": [], "gcs": [], "errs": []})
        if a.get("spk_sim_mean") is not None:
            bucket["sims"].append(float(a["spk_sim_mean"]))
        if a.get("gap_closure") is not None:
            bucket["gcs"].append(float(a["gap_closure"]))
        if a.get("asr_error_mean") is not None:
            bucket["errs"].append(float(a["asr_error_mean"]))

    summary = {
        "tag": tag,
        "xling_cfg": asdict(xling_cfg),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "macro": {
            "spk_sim_mean": round(float(np.mean(sims)), 4) if sims else None,
            "gap_closure_mean": round(float(np.mean(gcs)), 4) if gcs else None,
            "xling_gap_closure_mean": round(float(np.mean(xling_gcs)), 4) if xling_gcs else None,
            "same_gap_closure_mean": round(float(np.mean(same_gcs)), 4) if same_gcs else None,
            "xling_asr_err": round(float(np.mean(xling_errs)), 4) if xling_errs else None,
            "same_asr_err": round(float(np.mean(same_errs)), 4) if same_errs else None,
            "kurt_2.5_5k": round(float(np.mean([f["kurt_2.5_5k"] for f in all_forensics])), 4),
            "med_rtf": round(float(np.median(rtfs)), 4) if rtfs else None,
            "max_df0_st": round(float(np.mean([f["max_df0_st"] for f in all_forensics])), 4),
        },
        "directions": {
            d: {
                "spk_sim": round(float(np.mean(v["sims"])), 4) if v["sims"] else None,
                "gap_closure": round(float(np.mean(v["gcs"])), 4) if v["gcs"] else None,
                "asr_err": round(float(np.mean(v["errs"])), 4) if v["errs"] else None,
            }
            for d, v in sorted(dir_stats.items())
        },
        "aggregates": synth_aggs,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    m = summary["macro"]
    print(
        f"[m5_dev:{tag}] ECAPA_sim={m['spk_sim_mean']}  gap_closure={m['gap_closure_mean']} "
        f"(xling={m['xling_gap_closure_mean']}, same={m['same_gap_closure_mean']})  "
        f"xling_asr_err={m['xling_asr_err']}  same_asr_err={m['same_asr_err']}  "
        f"kurt_2.5_5k={m['kurt_2.5_5k']}  med_rtf={m['med_rtf']} ({summary['elapsed_s']}s)"
    )
    for d, dv in summary["directions"].items():
        print(f"  {d:8s}: sim={dv['spk_sim']}  gc={dv['gap_closure']}  err={dv['asr_err']}")
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    presets = build_presets()
    ap = argparse.ArgumentParser(description="Non-locked M5 Dev ablation probe")
    ap.add_argument("--preset", type=str, nargs="+", default=["p3c_base", "m5_gmm_ot", "m5_gmm_ot_hiatus"])
    ap.add_argument("--all", action="store_true", help="Run all registered M5 dev presets")
    ap.add_argument("--no-asr", action="store_true")
    args = ap.parse_args()

    selected = list(presets.keys()) if args.all else list(args.preset)
    rows: list[dict[str, Any]] = []
    for name in selected:
        if name not in presets:
            raise KeyError(f"Unknown preset {name!r}; available={list(presets.keys())}")
        rows.append(run_dev_eval(name, presets[name], no_asr=args.no_asr))

    print("\n| tag | ECAPA sim | gap_closure | xling_asr_err | same_asr_err | kurt_2.5_5k | med_rtf |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for s in rows:
        m = s["macro"]
        print(
            f"| {s['tag']} | {m['spk_sim_mean']} | {m['gap_closure_mean']} | "
            f"{m['xling_asr_err']} | {m['same_asr_err']} | {m['kurt_2.5_5k']} | {m['med_rtf']} |"
        )


if __name__ == "__main__":
    main()
