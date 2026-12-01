#!/usr/bin/env python3
"""M2 locked evaluation probe on `eval_sets/ja_v1.json` (zero-leakage Japanese P2a vs P2b)."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, SR  # noqa: E402
from exp_20_pybot_larynx.clone import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    SF_NATIVE_JA_KB_PATH,
    SF_NATIVE_KB_PATH,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    register_default_frontends,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity  # noqa: E402
from tools.judge.seam_metrics import seam_metrics  # noqa: E402

JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
DEFAULT_OUT_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p2_ja"

EVAL_PYTHON_ENV = {
    "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site",
    "PYTHONNOUSERSITE": "1",
    "HF_HOME": r"D:\ZaWu\PyBotTTS\.cache\hf",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}


def _resolve(p: str) -> Path:
    cand = Path(p)
    return cand if cand.is_absolute() else (REPO_ROOT / cand)


def _read_wav_24k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float64")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != SR:
        frac = Fraction(SR, int(sr)).limit_denominator(100)
        x = resample_poly(x, frac.numerator, frac.denominator)
    return x


def _write_wav_24k(path: Path, x: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), SR, subtype="PCM_16")
    return str(path)


def _mean_ja_fallback(meta: dict[str, Any]) -> float:
    rates = [float(d["ja_fallback_rate"]) for d in meta.get("dp_stats", []) if "ja_fallback_rate" in d]
    return float(np.mean(rates)) if rates else 0.0


def _paired_bootstrap_diff_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Bootstrap 95% CI of mean(a - b) and mean(b) vs mean(a)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(diff)),
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_diff_b_minus_a": round(float(np.mean(diff)), 6),
        "ci95_diff": [round(float(lo), 6), round(float(hi), 6)],
        "significant_improvement": bool(hi < 0.0),
    }


def _extract_switch_times_s(events: list[Any]) -> list[float]:
    times: list[float] = []
    prev_ev = None
    for ev in events:
        if getattr(ev, "is_pause", False):
            continue
        if prev_ev is not None and getattr(ev, "lang", "") != getattr(prev_ev, "lang", ""):
            t_fr = 0.5 * (float(prev_ev.end_fr) + float(ev.start_fr))
            times.append(t_fr * float(HOP) / float(SR))
        prev_ev = ev
    return times


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=Path, default=JA_EVAL_JSON)
    ap.add_argument("--xling-json", type=Path, default=XLING_EVAL_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    register_default_frontends()
    ja_eval = json.loads(args.eval_json.read_text(encoding="utf-8"))
    xling_eval = json.loads(args.xling_json.read_text(encoding="utf-8"))

    kb13 = get_sf_native_multilingual_kb(SF_NATIVE_KB_PATH)
    kb14 = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
    assert kb13 is not None and kb14 is not None

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_items: list[dict[str, Any]] = []
    references: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # 1. JSUT held-out (n=50): P2a vs P2b
    # ------------------------------------------------------------------
    print("[probe_p2_ja] 1/5 Synthesizing jsut_heldout (n=50) P2a vs P2b...", flush=True)
    p2a_fb, p2b_fb = [], []
    p2a_ok, p2b_ok = 0, 0
    for idx, item in enumerate(ja_eval["jsut_heldout"]):
        uid = item["id"]
        txt = item["text"]
        tagged = f"[ja]{txt}[/ja]"

        y_a, _ca, ma = synthesize_multilingual_native(tagged, knowledge=kb13, seed=2026 + idx)
        w_a = _write_wav_24k(out_dir / "jsut_p2a" / f"{uid}.wav", y_a)
        p2a_fb.append(_mean_ja_fallback(ma))
        if check_wav_sanity(y_a, SR, expected_sr=SR)["ok"]:
            p2a_ok += 1

        y_b, _cb, mb = synthesize_multilingual_native(tagged, knowledge=kb14, seed=2026 + idx)
        w_b = _write_wav_24k(out_dir / "jsut_p2b" / f"{uid}.wav", y_b)
        p2b_fb.append(_mean_ja_fallback(mb))
        if check_wav_sanity(y_b, SR, expected_sr=SR)["ok"]:
            p2b_ok += 1

        manifest_items.append({"pipeline": "p2a_s13", "speaker": "jsut_sf", "lang": "ja", "kind": "synth", "id": uid, "text": txt, "wav": w_a})
        manifest_items.append({"pipeline": "p2b_s14", "speaker": "jsut_sf", "lang": "ja", "kind": "synth", "id": uid, "text": txt, "wav": w_b})
        manifest_items.append({"pipeline": "jsut_gt", "speaker": "jsut_gt", "lang": "ja", "kind": "c0", "id": uid, "text": txt, "wav": str(_resolve(item["ref_wav"]))})

    # ------------------------------------------------------------------
    # 2. Multi-speaker JA clones (4 speakers x 15 held-out sentences)
    # ------------------------------------------------------------------
    print("[probe_p2_ja] 2/5 Synthesizing multi_ja_targets (F1, F2, M1, M2 x 15)...", flush=True)
    # Pre-synthesize shared Stage 14 base references once
    first_spk = next(iter(ja_eval["multi_ja_targets"].values()))
    base_ja15_wavs: list[tuple[str, str, str]] = []
    for idx, s in enumerate(first_spk["test_sentences"]):
        y_base, _c, _m = synthesize_multilingual_native(f"[ja]{s['text']}[/ja]", knowledge=kb14, seed=2100 + idx)
        wb = _write_wav_24k(out_dir / "multi_ja_base" / f"{s['id']}.wav", y_base)
        base_ja15_wavs.append((s["id"], s["text"], wb))

    multi_sanity = {"c0_legacy": 0, "p2b_xling": 0, "total": 0}
    for spk, info in ja_eval["multi_ja_targets"].items():
        ref_paths = [str(_resolve(r["wav"])) for r in info["ref_test_wavs"]]
        references[spk] = ref_paths
        for r in info["ref_test_wavs"]:
            manifest_items.append({"pipeline": "c0_oracle", "speaker": spk, "lang": "ja", "kind": "c0", "id": r["id"], "text": "", "wav": str(_resolve(r["wav"]))})

        enroll_wavs = [_read_wav_24k(_resolve(r["wav"])) for r in info["enroll_wavs"]]
        spk_prof = extract_clone_profile(enroll_wavs, name=f"jvnv_{spk}", profile_id=spk)

        for idx, (sid, stxt, wb) in enumerate(base_ja15_wavs):
            manifest_items.append({"pipeline": "base_s14", "speaker": spk, "lang": "ja", "kind": "base", "id": sid, "text": stxt, "wav": wb})

            y_leg, _cl, _ml = synthesize_multilingual_native(
                f"[ja]{stxt}[/ja]", knowledge=kb14, target_profile=spk_prof, xling_clone=False, seed=2100 + idx
            )
            wl = _write_wav_24k(out_dir / "multi_ja_c0_legacy" / spk / f"{sid}.wav", y_leg)
            if check_wav_sanity(y_leg, SR, expected_sr=SR)["ok"]:
                multi_sanity["c0_legacy"] += 1
            manifest_items.append({"pipeline": "clone_c0_legacy", "speaker": spk, "lang": "ja", "kind": "synth", "id": sid, "text": stxt, "wav": wl})

            y_xl, _cx, _mx = synthesize_multilingual_native(
                f"[ja]{stxt}[/ja]", knowledge=kb14, target_profile=spk_prof, xling_clone=True, target_enroll_lang="ja", seed=2100 + idx
            )
            wx = _write_wav_24k(out_dir / "multi_ja_p2b_xling" / spk / f"{sid}.wav", y_xl)
            if check_wav_sanity(y_xl, SR, expected_sr=SR)["ok"]:
                multi_sanity["p2b_xling"] += 1
            multi_sanity["total"] += 1
            manifest_items.append({"pipeline": "clone_p2b_xling", "speaker": spk, "lang": "ja", "kind": "synth", "id": sid, "text": stxt, "wav": wx})

    # ------------------------------------------------------------------
    # 3. Cross-lingual ZH -> JA (sparkle x 15 sentences)
    # ------------------------------------------------------------------
    print("[probe_p2_ja] 3/5 Synthesizing xling_zh_to_ja (sparkle x 15)...", flush=True)
    xja = ja_eval["xling_zh_to_ja"]
    spk_refs = [str(_resolve(r["wav"])) for r in xja["enroll_wavs"]]
    references["sparkle"] = spk_refs
    for r in xja["enroll_wavs"]:
        manifest_items.append({"pipeline": "c0_oracle", "speaker": "sparkle", "lang": "ja", "kind": "c0", "id": r["id"], "text": "", "wav": str(_resolve(r["wav"]))})
    sparkle_prof = extract_clone_profile([_read_wav_24k(Path(p)) for p in spk_refs], name="sparkle", profile_id="sparkle")

    xling_sanity = {"c0_legacy": 0, "p2b_xling": 0, "total": len(xja["texts_ja"])}
    for idx, txt in enumerate(xja["texts_ja"]):
        sid = f"xja_{idx:02d}"
        y_b, _cb, _mb = synthesize_multilingual_native(f"[ja]{txt}[/ja]", knowledge=kb14, seed=2200 + idx)
        wb = _write_wav_24k(out_dir / "sparkle_base" / f"{sid}.wav", y_b)
        manifest_items.append({"pipeline": "base_s14", "speaker": "sparkle", "lang": "ja", "kind": "base", "id": sid, "text": txt, "wav": wb})

        y_l, _cl, _ml = synthesize_multilingual_native(
            f"[ja]{txt}[/ja]", knowledge=kb14, target_profile=sparkle_prof, xling_clone=False, seed=2200 + idx
        )
        wl = _write_wav_24k(out_dir / "sparkle_c0_legacy" / f"{sid}.wav", y_l)
        if check_wav_sanity(y_l, SR, expected_sr=SR)["ok"]:
            xling_sanity["c0_legacy"] += 1
        manifest_items.append({"pipeline": "clone_c0_legacy", "speaker": "sparkle", "lang": "ja", "kind": "synth", "id": sid, "text": txt, "wav": wl})

        y_x, _cx, _mx = synthesize_multilingual_native(
            f"[ja]{txt}[/ja]", knowledge=kb14, target_profile=sparkle_prof, xling_clone=True, target_enroll_lang="zh", seed=2200 + idx
        )
        wx = _write_wav_24k(out_dir / "sparkle_p2b_xling" / f"{sid}.wav", y_x)
        if check_wav_sanity(y_x, SR, expected_sr=SR)["ok"]:
            xling_sanity["p2b_xling"] += 1
        manifest_items.append({"pipeline": "clone_p2b_xling", "speaker": "sparkle", "lang": "ja", "kind": "synth", "id": sid, "text": txt, "wav": wx})

    # ------------------------------------------------------------------
    # 4. Mixed ZH + JA seams (n=15): P2a vs P2b pure-DSP seam jumps
    # ------------------------------------------------------------------
    print("[probe_p2_ja] 4/5 Evaluating sf_ja_seam (n=15) P2a vs P2b...", flush=True)
    seam_rows: dict[str, dict[str, list[float]]] = {
        "p2a_s13": {"level_p90": [], "f0_p90": [], "mcd_p90": [], "ok": [], "n_switches": []},
        "p2b_s14": {"level_p90": [], "f0_p90": [], "mcd_p90": [], "ok": [], "n_switches": []},
    }
    for idx, txt in enumerate(ja_eval["sf_ja_seam"]["texts_zh_ja"]):
        for tag, kb in (("p2a_s13", kb13), ("p2b_s14", kb14)):
            y_s, _cs, ms = synthesize_multilingual_native(txt, knowledge=kb, return_events=True, seed=2300 + idx)
            _write_wav_24k(out_dir / f"seam_{tag}" / f"seam_{idx:02d}.wav", y_s)
            seam_rows[tag]["ok"].append(1.0 if check_wav_sanity(y_s, SR, expected_sr=SR)["ok"] else 0.0)
            sw_times = _extract_switch_times_s(ms.get("events", []))
            sm = seam_metrics(y_s, SR, sw_times)
            seam_rows[tag]["n_switches"].append(float(sm["n_switches"]))
            if sm["seam_level_db_p90"] is not None:
                seam_rows[tag]["level_p90"].append(float(sm["seam_level_db_p90"]))
            if sm["seam_f0_st_p90"] is not None:
                seam_rows[tag]["f0_p90"].append(float(sm["seam_f0_st_p90"]))
            if sm["seam_mcd_p90"] is not None:
                seam_rows[tag]["mcd_p90"].append(float(sm["seam_mcd_p90"]))

    # ------------------------------------------------------------------
    # 5. ZH + EN zero-regression check (n=20 fixed texts from xling_v1)
    # ------------------------------------------------------------------
    print("[probe_p2_ja] 5/5 Checking ZH+EN zero regression (n=20) Stage 14 vs Stage 13...", flush=True)
    zh_lsds, en_lsds, wav_diffs = [], [], []
    sf_zh_refs: list[str] = []
    for lang_key, text_list, bucket in (
        ("zh", xling_eval["fixed_texts_zh"], zh_lsds),
        ("en", xling_eval["fixed_texts_en"], en_lsds),
    ):
        for idx, txt in enumerate(text_list):
            y13, c13, _ = synthesize_multilingual_native(txt, knowledge=kb13, seed=2400 + idx)
            y14, c14, _ = synthesize_multilingual_native(txt, knowledge=kb14, seed=2400 + idx)
            if len(y13) != len(y14) or c13.log_env.shape != c14.log_env.shape:
                raise AssertionError(f"Length mismatch between Stage 13 and Stage 14 on {lang_key}: {txt}")
            lsd_db = float(np.mean(np.sqrt(np.mean((8.685889638065035 * (c13.log_env - c14.log_env)) ** 2, axis=1))))
            bucket.append(lsd_db)
            wav_diffs.append(float(np.max(np.abs(y13 - y14))))
            if lang_key == "zh":
                sf_zh_refs.append(_write_wav_24k(out_dir / "sf_zh_refs" / f"zh_{idx:02d}.wav", y13))
    references["jsut_sf"] = sf_zh_refs

    manifest = {
        "schema": 1,
        "references": references,
        "base_pipeline_map": {
            "clone_c0_legacy": "base_s14",
            "clone_p2b_xling": "base_s14",
        },
        "items": manifest_items,
    }
    manifest_path = out_dir / "manifest.json"
    judge_path = out_dir / "judge.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.skip_judge:
        env = dict(os.environ)
        env.update(EVAL_PYTHON_ENV)
        print(f"[probe_p2_ja] Running offline judge_cli.py on {len(manifest_items)} items...", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"), "--manifest", str(manifest_path), "--out", str(judge_path)],
            env=env,
            check=True,
        )

    judge = json.loads(judge_path.read_text(encoding="utf-8"))

    # Compute paired bootstrap 95% CI on JSUT held-out CER
    p2a_errs: dict[str, float] = {}
    p2b_errs: dict[str, float] = {}
    for row in judge["items"]:
        if row.get("speaker") == "jsut_sf" and row.get("asr_error") is not None:
            if row["pipeline"] == "p2a_s13":
                p2a_errs[str(row["id"])] = float(row["asr_error"])
            elif row["pipeline"] == "p2b_s14":
                p2b_errs[str(row["id"])] = float(row["asr_error"])
    common_ids = sorted(set(p2a_errs) & set(p2b_errs))
    jsut_cer_boot = _paired_bootstrap_diff_ci([p2a_errs[k] for k in common_ids], [p2b_errs[k] for k in common_ids])

    agg_idx = {(a["pipeline"], a["speaker"], a["lang"], a["kind"]): a for a in judge["aggregates"]}

    multi_summary: dict[str, Any] = {}
    for spk in ja_eval["multi_ja_targets"]:
        multi_summary[spk] = {
            pipe: agg_idx.get((pipe, spk, "ja", "synth" if pipe.startswith("clone") else ("base" if pipe == "base_s14" else "c0")))
            for pipe in ("c0_oracle", "base_s14", "clone_c0_legacy", "clone_p2b_xling")
        }

    # Overall across all 4 JA speakers (n=60)
    multi_overall: dict[str, Any] = {}
    for pipe in ("base_s14", "clone_c0_legacy", "clone_p2b_xling"):
        rows = [
            r for r in judge["items"]
            if r.get("speaker") in ja_eval["multi_ja_targets"] and r.get("pipeline") == pipe
        ]
        sims = [float(r["spk_sim"]) for r in rows if r.get("spk_sim") is not None]
        errs = [float(r["asr_error"]) for r in rows if r.get("asr_error") is not None]
        multi_overall[pipe] = {
            "n": len(rows),
            "spk_sim_mean": round(float(np.mean(sims)), 6) if sims else None,
            "asr_cer_mean": round(float(np.mean(errs)), 6) if errs else None,
        }

    sparkle_summary = {
        pipe: agg_idx.get((pipe, "sparkle", "ja", "synth" if pipe.startswith("clone") else ("base" if pipe == "base_s14" else "c0")))
        for pipe in ("c0_oracle", "base_s14", "clone_c0_legacy", "clone_p2b_xling")
    }

    metrics = {
        "eval_set": str(args.eval_json),
        "kb_p2a": str(SF_NATIVE_KB_PATH),
        "kb_p2b": str(SF_NATIVE_JA_KB_PATH),
        "jsut_heldout": {
            "n": 50,
            "p2a_sanity_ok": p2a_ok,
            "p2b_sanity_ok": p2b_ok,
            "p2a_fallback_mean": round(float(np.mean(p2a_fb)), 6),
            "p2b_fallback_mean": round(float(np.mean(p2b_fb)), 6),
            "p2a_agg": agg_idx.get(("p2a_s13", "jsut_sf", "ja", "synth")),
            "p2b_agg": agg_idx.get(("p2b_s14", "jsut_sf", "ja", "synth")),
            "gt_agg": agg_idx.get(("jsut_gt", "jsut_gt", "ja", "c0")),
            "paired_cer_p2b_minus_p2a": jsut_cer_boot,
        },
        "multi_ja_targets": {
            "sanity": multi_sanity,
            "overall": multi_overall,
            "by_speaker": multi_summary,
        },
        "xling_zh_to_ja_sparkle": {
            "sanity": xling_sanity,
            "summary": sparkle_summary,
        },
        "sf_ja_seam": {
            tag: {
                "n": len(ja_eval["sf_ja_seam"]["texts_zh_ja"]),
                "sanity_ok": int(sum(vals["ok"])),
                "total_switches": int(sum(vals["n_switches"])),
                "seam_level_db_p90_mean": round(float(np.mean(vals["level_p90"])), 4) if vals["level_p90"] else None,
                "seam_f0_st_p90_mean": round(float(np.mean(vals["f0_p90"])), 4) if vals["f0_p90"] else None,
                "seam_mcd_p90_mean": round(float(np.mean(vals["mcd_p90"])), 4) if vals["mcd_p90"] else None,
            }
            for tag, vals in seam_rows.items()
        },
        "zh_en_zero_regression": {
            "n_zh": len(zh_lsds),
            "n_en": len(en_lsds),
            "zh_mel_lsd_max_db": round(float(max(zh_lsds)), 6),
            "en_mel_lsd_max_db": round(float(max(en_lsds)), 6),
            "wav_max_abs_diff": round(float(max(wav_diffs)), 8),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[probe_p2_ja] Saved {metrics_path} in {metrics['elapsed_s']}s")
    print(json.dumps({
        "jsut_cer_p2a": metrics["jsut_heldout"]["paired_cer_p2b_minus_p2a"]["mean_a"],
        "jsut_cer_p2b": metrics["jsut_heldout"]["paired_cer_p2b_minus_p2a"]["mean_b"],
        "jsut_cer_diff_ci95": metrics["jsut_heldout"]["paired_cer_p2b_minus_p2a"]["ci95_diff"],
        "p2b_fallback": metrics["jsut_heldout"]["p2b_fallback_mean"],
        "multi_ja_overall": multi_overall,
        "sparkle_zh_to_ja_p2b": sparkle_summary["clone_p2b_xling"],
        "sf_ja_seam": metrics["sf_ja_seam"],
        "zh_en_zero_regression": metrics["zh_en_zero_regression"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
