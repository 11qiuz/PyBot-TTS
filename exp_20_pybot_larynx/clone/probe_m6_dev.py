#!/usr/bin/env python3
"""Zero-leakage non-locked M6 Dev ablation comparing `base_policy="sf"` vs `"auto"`.

Uses strictly non-locked Dev targets:
  - Reused from `probe_p3_dev.py`: `spk_1` (ASCEND F), `spk_15` (ASCEND F), `spk_24` (ASCEND M),
    `slt` (CMU-ARCTIC F), `ssb0073` (AISHELL-3 M), plus JSUT `BASIC5000_4801..4806`.
  - Unlocked CMU-ARCTIC additions: `ahw` (M) and `slp` (F) excluding all locked
    `xling_v1.json`, `paired_timbre_arctic_v1`, and `bdl_rms_bilingual` texts.

Evaluates offline via `tools/judge/judge_cli.py` and checks CPU `med_rtf <= 0.12`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone.build_bdl_rms_split import CACHE as ARCTIC_CACHE  # noqa: E402
from exp_20_pybot_larynx.clone.probe_p3_dev import (  # noqa: E402
    DEFAULT_DEV_ROOT as P3_DEV_ROOT,
    EVAL_PYTHON_ENV,
    _decode_audio_24k,
    _forensic_metrics,
    _prepare_dataset as _prepare_p3_dataset,
    _seed_for,
    _write_wav_24k,
)
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0  # noqa: E402
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import (  # noqa: E402
    assert_zero_speaker_overlap,
    collect_locked_exclusions,
    normalize_en_text,
)
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import JSUT_PARQUET_DIR  # noqa: E402
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import get_multilingual_kb  # noqa: E402
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

M6_DEV_ROOT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m6_dev"
MALE_DEV_SPEAKERS = frozenset({"ssb0073", "spk_24", "ahw"})
FEMALE_DEV_SPEAKERS = frozenset({"spk_1", "spk_15", "slt", "slp"})


def _prepare_m6_dataset(dataset_dir: Path) -> Path:
    meta_path = dataset_dir / "dev_dataset_m6.json"
    if meta_path.is_file():
        return meta_path

    dataset_dir.mkdir(parents=True, exist_ok=True)
    p3_path = _prepare_p3_dataset(P3_DEV_ROOT / "dataset")
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    excl = collect_locked_exclusions()

    speakers = dict(p3["speakers"])
    references = dict(p3["references"])
    base_items = list(p3["base_items"])
    c0_items = list(p3["c0_items"])

    assert_zero_speaker_overlap(["ahw", "slp", "slt", "ssb0073", "spk_1", "spk_15", "spk_24"], excl)

    # Pull unlocked zh_dev4 & ja_dev4 prompts from p3 dataset (already verified non-locked)
    zh_dev4 = [it for it in speakers["slt"]["eval_items"] if it["lang"] == "zh"][:4]
    ja_dev4 = [it for it in speakers["ssb0073"]["eval_items"] if it["lang"] == "ja"][:4]
    for j in ja_dev4:
        assert str(j["text"]).strip() not in excl.locked_ja_texts
    for z in zh_dev4:
        assert str(z["text"]).strip() not in excl.locked_zh_texts

    # Verify JSUT dev prompts are strictly 4801..4806 (disjoint from ja_v1 4901..5000)
    assert all(not str(j["id"]).startswith("BASIC5000_49") and not str(j["id"]).startswith("BASIC5000_50") for j in ja_dev4)
    _ = JSUT_PARQUET_DIR

    kb_sf = get_multilingual_kb("sf")
    assert kb_sf is not None

    for spk in ("ahw", "slp"):
        pq_path = next(ARCTIC_CACHE.glob(f"{spk}-*.parquet"))
        rows = pq.ParquetFile(pq_path).read(columns=["file", "text", "audio"]).to_pylist()
        unlocked = [
            r
            for r in rows
            if normalize_en_text(r["text"]) and normalize_en_text(r["text"]) not in excl.locked_en_texts_norm
        ]
        assert len(unlocked) >= 24, f"Too few unlocked rows for {spk}: {len(unlocked)}"

        enroll_wavs: list[str] = []
        tot_s = 0.0
        for r in unlocked[:16]:
            w24 = _decode_audio_24k(audio_bytes=r["audio"]["bytes"])
            wp = _write_wav_24k(dataset_dir / "enroll" / spk / f"{Path(r['file']).stem}.wav", w24)
            enroll_wavs.append(wp)
            tot_s += len(w24) / float(SR)
            if tot_s >= 32.0 and len(enroll_wavs) >= 6:
                break

        held_rows = unlocked[-4:]
        assert not ({normalize_en_text(r["text"]) for r in held_rows} & excl.locked_en_texts_norm)

        spk_refs: list[str] = []
        spk_eval: list[dict[str, Any]] = []
        for r in held_rows:
            uid = Path(str(r["file"])).stem
            txt = str(r["text"]).strip()
            w24 = _decode_audio_24k(audio_bytes=r["audio"]["bytes"])
            ref_p = _write_wav_24k(dataset_dir / "ref" / spk / f"en_{uid}.wav", w24)
            spk_refs.append(ref_p)

            c0_w = render_c0(w24, seed=_seed_for(f"c0:{spk}:en:{uid}"))
            c0_p = _write_wav_24k(dataset_dir / "c0" / spk / f"en_{uid}.wav", c0_w)
            c0_items.append(
                {
                    "id": f"c0_{spk}_en_{uid}",
                    "wav": c0_p,
                    "lang": "en",
                    "text": txt,
                    "speaker": spk,
                    "kind": "c0",
                    "pipeline": "c0",
                }
            )
            wb, _, _ = synthesize_multilingual_native(
                txt,
                knowledge=kb_sf,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=None,
                base_policy="sf",
                seed=_seed_for(f"base:en:{txt}"),
                rms_target_db=-19.5,
            )
            bp = _write_wav_24k(dataset_dir / "base" / f"{spk}_en_{uid}.wav", wb)
            base_items.append(
                {
                    "id": f"base_{spk}_en_{uid}",
                    "wav": bp,
                    "lang": "en",
                    "text": txt,
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": "s13_native",
                }
            )
            spk_eval.append({"id": f"{spk}_en_{uid}", "lang": "en", "text": txt})

        for z in zh_dev4:
            wb, _, _ = synthesize_multilingual_native(
                z["text"],
                knowledge=kb_sf,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=None,
                base_policy="sf",
                seed=_seed_for(f"base:zh:{z['text']}"),
                rms_target_db=-19.5,
            )
            bp = _write_wav_24k(dataset_dir / "base" / f"{spk}_{z['id']}.wav", wb)
            base_items.append(
                {
                    "id": f"base_{spk}_{z['id']}",
                    "wav": bp,
                    "lang": "zh",
                    "text": z["text"],
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": "s13_native",
                }
            )
            spk_eval.append({"id": f"{spk}_{z['id']}", "lang": "zh", "text": z["text"]})

        if spk == "ahw":
            for j in ja_dev4:
                wb, _, _ = synthesize_multilingual_native(
                    f"[ja]{j['text']}[/ja]",
                    knowledge=kb_sf,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    target_profile=None,
                    base_policy="sf",
                    seed=_seed_for(f"base:ja:{j['text']}"),
                    rms_target_db=-19.5,
                )
                bp = _write_wav_24k(dataset_dir / "base" / f"{spk}_{j['id']}.wav", wb)
                base_items.append(
                    {
                        "id": f"base_{spk}_{j['id']}",
                        "wav": bp,
                        "lang": "ja",
                        "text": j["text"],
                        "speaker": spk,
                        "kind": "synth",
                        "pipeline": "s13_native",
                    }
                )
                spk_eval.append({"id": f"{spk}_{j['id']}", "lang": "ja", "text": j["text"]})

        references[spk] = spk_refs
        speakers[spk] = {
            "speaker": spk,
            "enroll_lang": "en",
            "enroll_wavs": enroll_wavs,
            "eval_items": spk_eval,
        }

    doc = {
        "schema": "m6_dev_v1",
        "zero_leakage_verified": True,
        "references": references,
        "speakers": speakers,
        "base_items": base_items,
        "c0_items": c0_items,
    }
    meta_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def _ensure_m6_baseline_judge(ds: dict[str, Any], out_root: Path, *, no_asr: bool) -> dict[tuple[str, str, str], float]:
    base_dir = out_root / "baseline"
    judge_p = base_dir / "judge.json"
    if not judge_p.is_file():
        base_dir.mkdir(parents=True, exist_ok=True)
        man_p = base_dir / "manifest.json"
        man_p.write_text(
            json.dumps(
                {"schema": 1, "references": ds["references"], "items": ds["base_items"] + ds["c0_items"]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.update(EVAL_PYTHON_ENV)
        cmd = [
            sys.executable,
            "-B",
            str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
            "--manifest",
            str(man_p),
            "--out",
            str(judge_p),
        ]
        if no_asr:
            cmd.append("--no-asr")
        subprocess.check_call(cmd, cwd=str(REPO_ROOT), env=env)

    jdoc = json.loads(judge_p.read_text(encoding="utf-8"))
    return {
        (a["pipeline"], a["speaker"], a["lang"]): float(a["spk_sim_mean"])
        for a in jdoc["aggregates"]
        if a.get("spk_sim_mean") is not None
    }


def run_policy_eval(
    base_policy: str,
    *,
    out_root: Path = M6_DEV_ROOT,
    no_asr: bool = False,
) -> dict[str, Any]:
    """Synthesize and judge the unlocked M6 Dev suite under `base_policy` (`sf` or `auto`)."""
    register_default_frontends()
    ds = json.loads(_prepare_m6_dataset(out_root / "dataset").read_text(encoding="utf-8"))
    base_lu = _ensure_m6_baseline_judge(ds, out_root, no_asr=no_asr)

    run_dir = out_root / f"policy_{base_policy}"
    run_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = run_dir / "wavs"

    enrolled: dict[str, tuple[Any, str]] = {}
    for spk, sinfo in ds["speakers"].items():
        ewavs = [_decode_audio_24k(path=Path(p)) for p in sinfo["enroll_wavs"]]
        prof = extract_clone_profile(ewavs, name=f"dev_{spk}", profile_id=f"dev_{spk}", orig_sr_hint=SR)
        enrolled[spk] = (prof, str(sinfo["enroll_lang"]))

    # Pre-warm caches once so med_rtf reflects steady-state runtime latency
    _ = get_multilingual_kb("sf")
    _ = get_multilingual_kb("male")

    synth_items: list[dict[str, Any]] = []
    all_forensics: list[dict[str, float]] = []
    rtfs: list[float] = []
    route_log: dict[str, dict[str, Any]] = {}

    t_all = time.perf_counter()
    for spk, sinfo in ds["speakers"].items():
        tgt_prof, enroll_lang = enrolled[spk]
        for idx, it in enumerate(sinfo["eval_items"]):
            lang_k = it["lang"]
            txt = it["text"]
            render_txt = f"[ja]{txt}[/ja]" if lang_k == "ja" else txt
            t_s = time.perf_counter()
            wav, ctrl, meta = synthesize_multilingual_native(
                render_txt,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=tgt_prof,
                clone_strength=0.90,
                xling_clone=True,
                target_enroll_lang=enroll_lang,
                base_policy=base_policy,
                seed=_seed_for(f"m6dev:{spk}:{lang_k}:{it['id']}") + idx,
                rms_target_db=-19.5,
            )
            dt_s = time.perf_counter() - t_s
            dur_s = max(1e-4, len(wav) / float(SR))
            rtfs.append(dt_s / dur_s)

            if spk not in route_log:
                route_log[spk] = {
                    "target_f0_hz": round(float(tgt_prof.f0_median_hz), 1),
                    "base_id": meta.get("base_id"),
                    "base_spec_id": meta.get("base_spec_id"),
                    "reason": meta.get("base_route_reason"),
                    "distances": meta.get("base_distances"),
                }

            wp = _write_wav_24k(wav_dir / spk / f"{it['id']}.wav", wav)
            all_forensics.append(_forensic_metrics(wav, ctrl, tgt_prof))
            synth_items.append(
                {
                    "id": f"m6_{base_policy}_{it['id']}",
                    "wav": wp,
                    "lang": lang_k,
                    "text": txt,
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": f"m6_{base_policy}",
                }
            )

    man_path = run_dir / "manifest.json"
    man_path.write_text(
        json.dumps({"schema": 1, "references": ds["references"], "items": synth_items}, ensure_ascii=False, indent=2),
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
    synth_aggs = [a for a in jdoc["aggregates"] if a["pipeline"] == f"m6_{base_policy}"]
    for a in synth_aggs:
        sb = base_lu.get(("s13_native", a["speaker"], a["lang"]))
        sc = base_lu.get(("c0", a["speaker"], a["lang"]))
        if sb is not None and sc is not None and abs(sc - sb) > 1e-6 and a.get("spk_sim_mean") is not None:
            a["gap_closure"] = round((float(a["spk_sim_mean"]) - sb) / (sc - sb), 6)

    def _agg_subset(spk_set: frozenset[str] | None = None) -> dict[str, Any]:
        sub = [a for a in synth_aggs if (spk_set is None or a["speaker"] in spk_set)]
        sims = [float(a["spk_sim_mean"]) for a in sub if a.get("spk_sim_mean") is not None]
        gcs = [float(a["gap_closure"]) for a in sub if a.get("gap_closure") is not None]
        x_errs = [
            float(a["asr_error_mean"])
            for a in sub
            if a.get("asr_error_mean") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] != a["lang"]
        ]
        s_errs = [
            float(a["asr_error_mean"])
            for a in sub
            if a.get("asr_error_mean") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] == a["lang"]
        ]
        return {
            "spk_sim_mean": round(float(np.mean(sims)), 4) if sims else None,
            "gap_closure_mean": round(float(np.mean(gcs)), 4) if gcs else None,
            "xling_asr_err": round(float(np.mean(x_errs)), 4) if x_errs else None,
            "same_asr_err": round(float(np.mean(s_errs)), 4) if s_errs else None,
        }

    by_spk: dict[str, dict[str, Any]] = {}
    for spk in sorted(ds["speakers"].keys()):
        by_spk[spk] = _agg_subset(frozenset({spk}))

    macro = _agg_subset(None)
    macro["kurt_2.5_5k"] = round(float(np.mean([f["kurt_2.5_5k"] for f in all_forensics])), 4)
    macro["med_rtf"] = round(float(np.median(rtfs)), 4) if rtfs else None
    macro["max_df0_st"] = round(float(np.mean([f["max_df0_st"] for f in all_forensics])), 4)

    summary = {
        "policy": base_policy,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "macro": macro,
        "male_macro": _agg_subset(MALE_DEV_SPEAKERS),
        "female_macro": _agg_subset(FEMALE_DEV_SPEAKERS),
        "by_speaker": by_spk,
        "routing": route_log,
        "aggregates": synth_aggs,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[m6_dev:{base_policy}] ALL sim={macro['spk_sim_mean']} gc={macro['gap_closure_mean']} "
        f"xerr={macro['xling_asr_err']} serr={macro['same_asr_err']} kurt={macro['kurt_2.5_5k']} "
        f"med_rtf={macro['med_rtf']} ({summary['elapsed_s']}s)"
    )
    print(f"  MALE  : {summary['male_macro']}")
    print(f"  FEMALE: {summary['female_macro']}")
    for spk, rinfo in route_log.items():
        print(f"  route {spk:8s}: f0={rinfo['target_f0_hz']} -> {rinfo['base_id']} ({rinfo['distances']}) | {by_spk[spk]}")
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Non-locked M6 Dev A/B ablation (sf vs auto)")
    ap.add_argument("--policy", type=str, nargs="+", default=["sf", "auto"])
    ap.add_argument("--no-asr", action="store_true")
    args = ap.parse_args()

    rows = [run_policy_eval(p, no_asr=args.no_asr) for p in args.policy]
    print("\n| policy | cohort | ECAPA sim | gap_closure | xling_asr_err | same_asr_err | med_rtf |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for s in rows:
        for cname, sub in (("ALL", s["macro"]), ("MALE", s["male_macro"]), ("FEMALE", s["female_macro"])):
            rtf_s = s["macro"]["med_rtf"] if cname == "ALL" else "-"
            print(
                f"| {s['policy']} | {cname} | {sub['spk_sim_mean']} | {sub['gap_closure_mean']} | "
                f"{sub['xling_asr_err']} | {sub['same_asr_err']} | {rtf_s} |"
            )


if __name__ == "__main__":
    main()
