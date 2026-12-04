#!/usr/bin/env python3
"""Zero-leakage non-locked M7 Dev sweep of `habit_strength` on top of `base_policy="auto"`.

Evaluates:
  1. Unlocked M6/P3 Dev cohort (`ahw`, `slp`, `spk_1/15/24`, `ssb0073`, `slt`, JSUT `4801..4806`)
     via offline `tools/judge/judge_cli.py` -> `ECAPA_sim`, `gap_closure`, `xling_asr_err`,
     `same_asr_err`, `med_rtf`.
  2. `paired_timbre` Dev split (`ahw`, `slp`, 8 Dev utterances, 12 enrollment WAVs)
     via DTW Mel-LSD + `tools/judge/score_paired_timbre.py` -> `Mel-LSD`, `target_sim`, `margin`.
"""
from __future__ import annotations

import argparse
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
from exp_20_pybot_larynx.clone.bilingual_id_common import active_region  # noqa: E402
from exp_20_pybot_larynx.clone.paired_timbre_data import build_split, materialize  # noqa: E402
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score as score_mel_lsd  # noqa: E402
from exp_20_pybot_larynx.clone.probe_m6_dev import (  # noqa: E402
    FEMALE_DEV_SPEAKERS,
    MALE_DEV_SPEAKERS,
    _ensure_m6_baseline_judge,
    _prepare_m6_dataset,
)
from exp_20_pybot_larynx.clone.probe_p3_dev import (  # noqa: E402
    EVAL_PYTHON_ENV,
    _decode_audio_24k,
    _seed_for,
    _write_wav_24k,
)
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm  # noqa: E402
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import get_multilingual_kb  # noqa: E402
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

M7_DEV_ROOT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m7_dev"
M6_DEV_DATASET_ROOT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m6_dev"
PAIRED_TIMBRE_OUT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre"


def _visible_wave(x: np.ndarray) -> np.ndarray:
    return _rms_norm(active_region(x), target_dbfs=-20.0)


def _enroll_dev_cohort(ds: dict[str, Any]) -> dict[str, tuple[Any, str]]:
    enrolled: dict[str, tuple[Any, str]] = {}
    for spk, sinfo in ds["speakers"].items():
        t0 = time.perf_counter()
        ewavs = [_decode_audio_24k(path=Path(p)) for p in sinfo["enroll_wavs"]]
        prof = extract_clone_profile(ewavs, name=f"m7dev_{spk}", profile_id=f"m7dev_{spk}", orig_sr_hint=SR)
        enrolled[spk] = (prof, str(sinfo["enroll_lang"]))
        print(f"[m7_dev] enrolled {spk} ({len(ewavs)} clips) in {time.perf_counter() - t0:.1f}s", flush=True)
    return enrolled


def run_dev_cohort_sweep(
    strengths: list[float],
    *,
    out_root: Path = M7_DEV_ROOT,
    no_asr: bool = False,
    reuse_cohort_manifest: bool = False,
) -> list[dict[str, Any]]:
    """Synthesize all `strengths` and judge in one offline `judge_cli.py` pass (`n=89` per strength)."""
    register_default_frontends()
    ds = json.loads(_prepare_m6_dataset(M6_DEV_DATASET_ROOT / "dataset").read_text(encoding="utf-8"))
    base_lu = _ensure_m6_baseline_judge(ds, M6_DEV_DATASET_ROOT, no_asr=no_asr)

    out_root.mkdir(parents=True, exist_ok=True)
    man_path = out_root / "cohort_manifest.json"
    all_items: list[dict[str, Any]] = []
    rtfs_by_tag: dict[str, list[float]] = {}
    elapsed_by_tag: dict[str, float] = {}

    if reuse_cohort_manifest and man_path.is_file():
        existing_man = json.loads(man_path.read_text(encoding="utf-8"))
        all_items = list(existing_man.get("items") or [])
        print(f"[m7_dev] reusing existing {man_path} ({len(all_items)} items)", flush=True)
        for hs in strengths:
            tag = f"hs_{hs:.2f}".replace(".", "p")
            m_p = out_root / tag / "metrics.json"
            prev_m = json.loads(m_p.read_text(encoding="utf-8")) if m_p.is_file() else {}
            prev_rtf = prev_m.get("macro", {}).get("med_rtf")
            rtfs_by_tag[tag] = [float(prev_rtf)] if prev_rtf is not None else []
            elapsed_by_tag[tag] = float(prev_m.get("elapsed_s", 0.0))
    else:
        enrolled = _enroll_dev_cohort(ds)
        _ = get_multilingual_kb("sf")
        _ = get_multilingual_kb("male")

        for hs in strengths:
            tag = f"hs_{hs:.2f}".replace(".", "p")
            wav_dir = out_root / tag / "wavs"
            rtfs: list[float] = []
            t0 = time.perf_counter()
            print(f"[m7_dev] synthesizing cohort hs={hs:.2f}...", flush=True)
            for spk, sinfo in ds["speakers"].items():
                tgt_prof, enroll_lang = enrolled[spk]
                for idx, it in enumerate(sinfo["eval_items"]):
                    lang_k = it["lang"]
                    txt = it["text"]
                    render_txt = f"[ja]{txt}[/ja]" if lang_k == "ja" else txt
                    t_s = time.perf_counter()
                    wav, _, _ = synthesize_multilingual_native(
                        render_txt,
                        seam_params=DEFAULT_SEAM_PARAMS,
                        target_profile=tgt_prof,
                        clone_strength=0.90,
                        xling_clone=True,
                        target_enroll_lang=enroll_lang,
                        base_policy="auto",
                        habit_strength=float(hs),
                        seed=_seed_for(f"m6dev:{spk}:{lang_k}:{it['id']}") + idx,
                        rms_target_db=-19.5,
                    )
                    rtfs.append((time.perf_counter() - t_s) / max(1e-4, len(wav) / float(SR)))
                    wp = _write_wav_24k(wav_dir / spk / f"{it['id']}.wav", wav)
                    all_items.append(
                        {
                            "id": f"m7_{tag}_{it['id']}",
                            "wav": wp,
                            "lang": lang_k,
                            "text": txt,
                            "speaker": spk,
                            "kind": "synth",
                            "pipeline": f"m7_{tag}",
                        }
                    )
            rtfs_by_tag[tag] = rtfs
            elapsed_by_tag[tag] = round(time.perf_counter() - t0, 2)
            print(f"[m7_dev] synthesized {len(rtfs)} items for {tag} in {elapsed_by_tag[tag]}s (med_rtf={np.median(rtfs):.4f})", flush=True)

        man_path.write_text(
            json.dumps({"schema": 1, "references": ds["references"], "items": all_items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    judge_out = out_root / "cohort_judge.json"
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
    print(f"[m7_dev] running judge_cli.py on {len(all_items)} items...", flush=True)
    subprocess.check_call(cmd, cwd=str(REPO_ROOT), env=env)

    jdoc = json.loads(judge_out.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for hs in strengths:
        tag = f"hs_{hs:.2f}".replace(".", "p")
        pipe = f"m7_{tag}"
        synth_aggs = [a for a in jdoc["aggregates"] if a["pipeline"] == pipe]
        for a in synth_aggs:
            sb = base_lu.get(("s13_native", a["speaker"], a["lang"]))
            sc = base_lu.get(("c0", a["speaker"], a["lang"]))
            if sb is not None and sc is not None and abs(sc - sb) > 1e-6 and a.get("spk_sim_mean") is not None:
                a["gap_closure"] = round((float(a["spk_sim_mean"]) - sb) / (sc - sb), 6)

        def _agg(spk_set: frozenset[str] | None = None) -> dict[str, Any]:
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

        macro = _agg(None)
        macro["med_rtf"] = round(float(np.median(rtfs_by_tag[tag])), 4) if rtfs_by_tag[tag] else None
        out = {
            "habit_strength": float(hs),
            "elapsed_s": elapsed_by_tag[tag],
            "macro": macro,
            "male_macro": _agg(MALE_DEV_SPEAKERS),
            "female_macro": _agg(FEMALE_DEV_SPEAKERS),
        }
        (out_root / tag / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(out)
    return rows


def run_paired_timbre_dev_sweep(
    strengths: list[float],
    *,
    out_root: Path = M7_DEV_ROOT,
) -> dict[str, Any]:
    """Evaluate `habit_strength` sweep on `paired_timbre` dev split (`ahw`, `slp`, 8 dev utts)."""
    proto_p = PAIRED_TIMBRE_OUT / "protocol.json"
    split = json.loads(proto_p.read_text(encoding="utf-8")) if proto_p.is_file() else build_split()
    wav_root = PAIRED_TIMBRE_OUT / "data" / "wav"
    if not wav_root.is_dir():
        materialize(split, wav_root)

    pt_dir = out_root / "paired_timbre_dev"
    pt_dir.mkdir(parents=True, exist_ok=True)
    enroll_ids = list(split["ids"]["dev_enroll"])
    dev_ids = list(split["ids"]["dev"])
    speakers = list(split["speakers"]["dev"])  # ["ahw", "slp"]

    profiles: dict[str, Any] = {}
    for spk in speakers:
        t0 = time.perf_counter()
        ewavs = [_decode_audio_24k(path=wav_root / spk / f"{uid}.wav") for uid in enroll_ids]
        profiles[spk] = extract_clone_profile(ewavs, name=f"pt_{spk}", profile_id=f"pt_{spk}", orig_sr_hint=SR)
        print(f"[m7_dev] PT enrolled {spk} ({len(ewavs)} clips) in {time.perf_counter() - t0:.1f}s", flush=True)

    manifest = {
        "baseline": "hs_0p00" if 0.0 in strengths else f"hs_{strengths[0]:.2f}".replace(".", "p"),
        "enrollment_ids": enroll_ids,
        "enrollment_texts": [split["texts"][u] for u in enroll_ids],
        "references": {
            spk: [{"uid": u, "text": split["texts"][u], "wav": str(wav_root / spk / f"{u}.wav")} for u in split["ids"]["judge"]]
            for spk in speakers
        },
        "items": [],
    }
    mel_scores: dict[str, list[float]] = {}

    for spk in speakers:
        for idx, uid in enumerate(dev_ids):
            txt = split["texts"][uid]
            real = _decode_audio_24k(path=wav_root / spk / f"{uid}.wav")
            ref_mel = mel_frames(_visible_wave(real), SR)
            for hs in strengths:
                vtag = f"hs_{hs:.2f}".replace(".", "p")
                wav, _, _ = synthesize_multilingual_native(
                    txt,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    target_profile=profiles[spk],
                    clone_strength=0.90,
                    xling_clone=True,
                    target_enroll_lang="en",
                    base_policy="auto",
                    habit_strength=float(hs),
                    seed=_seed_for(f"ptdev:{spk}:{uid}") + idx,
                    rms_target_db=-19.5,
                )
                wp = _write_wav_24k(pt_dir / "wavs" / vtag / spk / f"{uid}.wav", wav)
                mel_scores.setdefault(vtag, []).append(float(score_mel_lsd(ref_mel, _visible_wave(wav))))
                manifest["items"].append({"uid": uid, "speaker": spk, "text": txt, "variant": vtag, "wav": wp})

    man_p = pt_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    id_p = pt_dir / "identity.json"
    env = {**os.environ, **EVAL_PYTHON_ENV}
    print(f"[m7_dev] scoring paired_timbre_dev ({len(manifest['items'])} items)...", flush=True)
    subprocess.check_call(
        [sys.executable, "-B", "-m", "tools.judge.score_paired_timbre", str(man_p), "--out", str(id_p)],
        cwd=str(REPO_ROOT),
        env=env,
    )
    id_doc = json.loads(id_p.read_text(encoding="utf-8"))["variants"]
    res = {
        vtag: {
            "mel_lsd_db": round(float(np.mean(mel_scores[vtag])), 4),
            "target_sim": round(float(id_doc[vtag]["target_sim"]["mean"]), 4),
            "margin": round(float(id_doc[vtag]["margin"]["mean"]), 4),
        }
        for vtag in mel_scores
    }
    (pt_dir / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Non-locked M7 Dev habit_strength sweep on top of base_policy=auto")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.35, 0.65])
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--reuse-cohort-manifest", action="store_true")
    args = ap.parse_args()

    cohort_rows = run_dev_cohort_sweep(
        args.strengths, no_asr=args.no_asr, reuse_cohort_manifest=bool(args.reuse_cohort_manifest)
    )
    pt_rows = run_paired_timbre_dev_sweep(args.strengths)

    summary = {"cohort": cohort_rows, "paired_timbre_dev": pt_rows}
    (M7_DEV_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| habit_strength | ALL sim | gap_closure | xling_asr_err | same_asr_err | med_rtf | PT Mel-LSD | PT sim | PT margin |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in cohort_rows:
        hs = row["habit_strength"]
        vtag = f"hs_{hs:.2f}".replace(".", "p")
        m = row["macro"]
        pt = pt_rows[vtag]
        print(
            f"| {hs:.2f} | {m['spk_sim_mean']} | {m['gap_closure_mean']} | {m['xling_asr_err']} | "
            f"{m['same_asr_err']} | {m['med_rtf']} | {pt['mel_lsd_db']} | {pt['target_sim']} | {pt['margin']} |"
        )


if __name__ == "__main__":
    main()
