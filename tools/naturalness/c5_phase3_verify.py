"""C5 Phase 3 Closed-Loop Offline Whisper + ECAPA + SeamMetrics Verification.

Part A: `sf_seam` embedded English stressed voiceless stops (`/p, t, k/` VOT
aspiration duration + release burst spectrum), verified via local Whisper +
ECAPA + `seam_metrics` paired gate inside `tempfile.TemporaryDirectory()`.

Part B: Offline strictly paired same-seed Whisper + ECAPA ablation on
`xling_120` EN (`70` items: `ascend_17` 20 + `sparkle` 10 + `ascend_2` 20 +
`bdl` 10 + `rms` 10) across pre-committed arms.

Run (with `pybot-eval-site` for Whisper/SpeechBrain):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.c5_phase3_verify --part a
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone import xling_profile as xp
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.multilingual.ja_frontend import is_ja_frontend_ready
from exp_20_pybot_larynx.multilingual.ko_frontend import is_ko_frontend_ready
from exp_20_pybot_larynx.multilingual.renderer import DEFAULT_SEAM_PARAMS, synthesize_multilingual_native
from tools.judge.seam_metrics import seam_metrics

from .m15_lj_data import write_json
from .ruler_r1_data import SAMPLES

OUT = SAMPLES / "c5_phase3"
PHASE2_RESULT_PATH = SAMPLES / "c5_phase2" / "result.json"
PHASE2_SUMMARY_PATH = PHASE2_RESULT_PATH  # Backward-compatible alias
FIXED_SEAM_MANIFEST = EXP_DIR / "samples/m13_locked/fixed_seam/manifest.json"
FIXED_SEAM_JUDGE = EXP_DIR / "samples/m13_locked/fixed_seam/judge.json"
XLING_V1_PATH = EXP_DIR / "eval_sets/xling_v1.json"
_XLING_SPEAKERS = ("ascend_17", "sparkle", "ascend_2", "bdl", "rms")
_FREQS_B = np.fft.rfftfreq(N_FFT, 1.0 / float(SR))
_M_ANCHOR_B = (_FREQS_B >= 300.0) & (_FREQS_B <= 2500.0)
_W_HF_GUARD_B = 0.55 * np.clip((_FREQS_B - 3000.0) / 2500.0, 0.0, 1.0)

PART_A_GATE = {
    "sf_seam_cer_simp_lt": 0.1275,
    "sf_seam_en_recall_hits_ge": 29,
    "sf_seam_level_db_p90_le": 13.8,
    "fixed_en_wer_le": 0.0091,
    "monolingual_bit_diff_eq": 0.0,
}

PART_B_GATE = {
    "overall_en_wer_drop_ge": 0.015,
    "ascend_17_wer_drop_ge": 0.025,
    "spk_sim_delta_ge": -0.004,
    "same_lang_bit_diff_eq": 0.0,
}


def _apply_xling_en_hf_bap_guard(out_ctrl: Any, src_ctrl: Any, clone_meta: dict[str, Any]) -> Any:
    """Offline Arm 1/2 post-clone guard: restore >3 kHz damped HF energy & cap voiced BAP on xling EN."""
    if not bool(clone_meta.get("is_cross_lingual", False)):
        return out_ctrl
    if str(clone_meta.get("run_lang", "")).lower() != "en":
        return out_ctrl
    vm = (
        np.asarray(out_ctrl.voiced, dtype=bool)
        & np.asarray(src_ctrl.voiced, dtype=bool)
        & (np.asarray(out_ctrl.f0_hz, dtype=np.float64) > 40.0)
    )
    if not np.any(vm):
        return out_ctrl
    out = out_ctrl.copy()
    src_v = np.asarray(src_ctrl.log_env[vm], dtype=np.float64)
    out_v = np.asarray(out.log_env[vm], dtype=np.float64)
    src_rel = src_v - np.mean(src_v[:, _M_ANCHOR_B], axis=1, keepdims=True)
    out_rel = out_v - np.mean(out_v[:, _M_ANCHOR_B], axis=1, keepdims=True)
    hf_deficit = np.maximum(0.0, src_rel - out_rel)
    out.log_env[vm] = np.clip(out_v + _W_HF_GUARD_B[None, :] * hf_deficit, -16.0, 5.0)
    out.bap[vm] = np.minimum(out.bap[vm], np.asarray(src_ctrl.bap[vm], dtype=np.float64) + 0.03)
    return out


def run_part_b(tmpdir: Path, *, log=print) -> dict[str, Any]:
    """Strictly paired same-seed Whisper + ECAPA ablation on xling_120 EN (70 items x 3 arms)."""
    from tools.judge.judge_cli import run_judge

    xv1 = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))
    profiles: dict[str, Any] = {}
    ref_map: dict[str, list[str]] = {}
    prompt_bank: list[tuple[str, str, str, str, int]] = []

    for spk in _XLING_SPEAKERS:
        tinfo = xv1["targets"][spk]
        enroll_lang = str(tinfo.get("enroll_lang", "zh")).strip().lower()
        raw_refs = tinfo.get("enroll_zh") or tinfo.get("enroll_en") or tinfo.get("refs_zh") or []
        ref_paths = [Path(r["wav"]) if Path(r["wav"]).is_file() else (REPO_ROOT / r["wav"]) for r in raw_refs]
        profiles[spk] = extract_clone_profile_from_wavs(ref_paths, name=spk, profile_id=f"c5_p3_{spk}")
        ref_map[spk] = [str(p) for p in ref_paths]
        for idx, pt in enumerate(tinfo.get("synth_texts_en", [])):
            prompt_bank.append((spk, enroll_lang, str(pt["id"]), str(pt["text"]), 2026 + idx))

    wav_dir = tmpdir / "part_b_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    arm_names = ("baseline_m12_hq", "xling_en_hf_bap_guard", "xling_en_uv_source_guard")
    all_items: list[dict[str, Any]] = []
    arm0_wavs: dict[tuple[str, str], np.ndarray] = {}
    same_lang_bit_diffs: dict[str, dict[str, float]] = {a: {} for a in arm_names[1:]}
    xling_max_diffs: dict[str, float] = {a: 0.0 for a in arm_names[1:]}

    real_apply = xp.apply_xling_clone_to_control
    real_adapt = xp.build_xling_adapted_target

    for arm in arm_names:
        log(f"[C5-Phase3-PartB] Synthesizing {len(prompt_bank)} items for arm={arm}...", flush=True)
        with ExitStack() as st:
            if arm in ("xling_en_hf_bap_guard", "xling_en_uv_source_guard"):
                def _wrapped_apply(ctrl_in, events_in, tgt_prof_in, *a, **kw):
                    out_c, ph, c_meta = real_apply(ctrl_in, events_in, tgt_prof_in, *a, **kw)
                    return _apply_xling_en_hf_bap_guard(out_c, ctrl_in, c_meta), ph, c_meta

                st.enter_context(patch.object(xp, "apply_xling_clone_to_control", _wrapped_apply))
            if arm == "xling_en_uv_source_guard":
                def _wrapped_adapt(src_p, tgt_p, *, is_cross_lingual, cfg=xp.DEFAULT_XLING_CLONE_CONFIG):
                    eff = dc_replace(cfg, uv_blend=0.65) if is_cross_lingual else cfg
                    return real_adapt(src_p, tgt_p, is_cross_lingual=is_cross_lingual, cfg=eff)

                st.enter_context(patch.object(xp, "build_xling_adapted_target", _wrapped_adapt))

            for spk, enroll_lang, pid, text, seed in prompt_bank:
                wav, _, _ = synthesize_multilingual_native(
                    text,
                    target_profile=profiles[spk],
                    target_enroll_lang=enroll_lang,
                    xling_clone=True,
                    quality_tier="hq",
                    base_policy="auto",
                    seam_params=DEFAULT_SEAM_PARAMS,
                    deep_habit=False,
                    habit_strength=0.35,
                    clone_strength=0.90,
                    seed=seed,
                    rms_target_db=-19.5,
                )
                key = (spk, pid)
                if arm == "baseline_m12_hq":
                    arm0_wavs[key] = wav
                else:
                    diff = float(np.max(np.abs(wav - arm0_wavs[key])))
                    if spk in ("bdl", "rms"):
                        prev = same_lang_bit_diffs[arm].get(spk, 0.0)
                        same_lang_bit_diffs[arm][spk] = max(prev, diff)
                    elif spk == "ascend_17":
                        xling_max_diffs[arm] = max(xling_max_diffs[arm], diff)

                wp = wav_dir / f"{arm}__{spk}__{pid}.wav"
                sf.write(str(wp), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
                all_items.append({
                    "id": f"{arm}__{spk}__{pid}",
                    "wav": str(wp),
                    "lang": "en",
                    "text": text,
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": arm,
                })

        if arm != "baseline_m12_hq" and xling_max_diffs[arm] <= 0.0:
            raise RuntimeError(f"Arm {arm} had 0.0 diff on ascend_17; monkeypatch failed to engage!")

    mf_path = tmpdir / "part_b_manifest.json"
    out_path = tmpdir / "part_b_judge.json"
    mf_path.write_text(
        json.dumps({"schema": 1, "references": ref_map, "items": all_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[C5-Phase3-PartB] Running JudgeModels on {len(all_items)} paired items...", flush=True)
    scored = run_judge(mf_path, out_path)

    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        rows = [r for r in scored["items"] if r["pipeline"] == arm]
        by_spk: dict[str, Any] = {}
        for spk in _XLING_SPEAKERS:
            s_rows = [r for r in rows if r["speaker"] == spk]
            by_spk[spk] = {
                "n": len(s_rows),
                "wer": float(np.mean([r["asr_error"] for r in s_rows])),
                "spk_sim": float(np.mean([r["spk_sim"] for r in s_rows if r.get("spk_sim") is not None])),
            }
        xling_rows = [r for r in rows if r["speaker"] in ("ascend_17", "sparkle", "ascend_2")]
        arms_summary[arm] = {
            "n": len(rows),
            "overall_en_wer": float(np.mean([r["asr_error"] for r in rows])),
            "xling_en_wer": float(np.mean([r["asr_error"] for r in xling_rows])),
            "overall_spk_sim": float(np.mean([r["spk_sim"] for r in rows if r.get("spk_sim") is not None])),
            "xling_spk_sim": float(np.mean([r["spk_sim"] for r in xling_rows if r.get("spk_sim") is not None])),
            "by_speaker": by_spk,
        }

    base = arms_summary["baseline_m12_hq"]
    gate_evals: dict[str, Any] = {}
    for arm in arm_names[1:]:
        cand = arms_summary[arm]
        wer_drop = float(base["overall_en_wer"] - cand["overall_en_wer"])
        a17_drop = float(base["by_speaker"]["ascend_17"]["wer"] - cand["by_speaker"]["ascend_17"]["wer"])
        sim_delta = float(cand["overall_spk_sim"] - base["overall_spk_sim"])
        max_same_diff = max(same_lang_bit_diffs[arm].values()) if same_lang_bit_diffs[arm] else float("inf")
        checks = {
            "overall_en_wer_drop_ge_0.015": wer_drop >= PART_B_GATE["overall_en_wer_drop_ge"],
            "ascend_17_wer_drop_ge_0.025": a17_drop >= PART_B_GATE["ascend_17_wer_drop_ge"],
            "spk_sim_delta_ge_-0.004": sim_delta >= PART_B_GATE["spk_sim_delta_ge"],
            "same_lang_bit_diff_eq_0": max_same_diff == 0.0,
        }
        gate_evals[arm] = {
            "overall_en_wer_drop": round(wer_drop, 6),
            "ascend_17_wer_drop": round(a17_drop, 6),
            "spk_sim_delta": round(sim_delta, 6),
            "ascend_17_max_abs_diff": round(xling_max_diffs[arm], 6),
            "same_lang_max_abs_diff": same_lang_bit_diffs[arm],
            "checks": checks,
            "passed": all(checks.values()),
        }

    passing = [a for a, g in gate_evals.items() if g["passed"]]
    winner = None
    if passing:
        winner = max(passing, key=lambda a: (gate_evals[a]["overall_en_wer_drop"], gate_evals[a]["spk_sim_delta"]))

    return {
        "schema": "c5-phase3-part-b-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_prompts": len(prompt_bank),
        "arms": arms_summary,
        "gate_thresholds": PART_B_GATE,
        "gate_evals": gate_evals,
        "promoted_winner": winner,
    }


def whole_word_en_recall(
    rows: list[dict[str, Any]], *, text_key: str = "text", hyp_key: str = "asr_text"
) -> dict[str, Any]:
    """Compute ASCII word-boundary recall of English words in mixed ASR hypotheses."""
    hits = 0
    total = 0
    missed: list[str] = []
    for r in rows:
        hyp = str(r.get(hyp_key) or "")
        for w in re.findall(r"[A-Za-z]+", str(r.get(text_key, ""))):
            total += 1
            if re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", hyp, re.IGNORECASE):
                hits += 1
            else:
                missed.append(f"{w} ({str(r.get('id', ''))[-2:]})")
    return {
        "hits": hits,
        "total": total,
        "recall": float(hits) / max(1, total),
        "missed": missed,
        "mode": "whole_word_ascii",
    }


def _substring_en_recall(
    rows: list[dict[str, Any]], *, text_key: str = "text", hyp_key: str = "asr_text"
) -> dict[str, Any]:
    hits = 0
    total = 0
    missed: list[str] = []
    for r in rows:
        hyp_low = str(r.get(hyp_key) or "").lower()
        for w in re.findall(r"[A-Za-z]+", str(r.get(text_key, ""))):
            total += 1
            if w.lower() in hyp_low:
                hits += 1
            else:
                missed.append(f"{w} ({str(r.get('id', ''))[-2:]})")
    return {
        "hits": hits,
        "total": total,
        "recall": float(hits) / max(1, total),
        "missed": missed,
        "mode": "substring",
    }


def backfill_part_a_phase2_comparison(
    part_a_path: Path = OUT / "part_a.json",
    phase2_result_path: Path = PHASE2_RESULT_PATH,
    out_regression_path: Path = OUT / "fix2_regression.json",
) -> dict[str, Any]:
    """Populate Phase 2 fields in `part_a.json` from `result.json` and save before/after regression."""
    if not phase2_result_path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 result file: {phase2_result_path}")
    if not part_a_path.is_file():
        raise FileNotFoundError(f"Missing Phase 3 Part A file: {part_a_path}")

    p2_ref = json.loads(phase2_result_path.read_text(encoding="utf-8"))
    part_a = json.loads(part_a_path.read_text(encoding="utf-8"))
    p2_fs = p2_ref.get("fixed_seam", {})

    old_sf = part_a["subsets"]["m12_hq_sf_seam"]
    old_diffs = old_sf["item_diffs"]
    before_null_phase2_hyp = sum(1 for x in old_diffs if x.get("phase2_hyp") is None)
    before_null_phase2_cer = sum(1 for x in old_diffs if x.get("phase2_cer_simp") is None)
    before_p3_sub = _substring_en_recall(old_diffs, hyp_key="phase3_hyp")

    for sub in ("m12_hq_sf_seam", "m12_hq_fixed_en", "m12_hq_fixed_zh"):
        sub_d = part_a["subsets"][sub]
        p2_sub = p2_fs.get(sub, {})
        sub_d["phase2_asr_error_raw"] = p2_sub.get("after_asr_error_raw")
        sub_d["phase2_asr_error_simp"] = p2_sub.get("after_asr_error_simp")

    p2_sf = p2_fs.get("m12_hq_sf_seam", {})
    p2_by_id = {x["id"]: x for x in p2_sf.get("item_diffs", [])}
    for row in old_diffs:
        p2_item = p2_by_id.get(row["id"])
        if p2_item is None:
            raise KeyError(f"Missing Phase 2 item_diffs entry for {row['id']}")
        row["phase2_hyp"] = p2_item.get("after_hyp")
        row["phase2_cer_simp"] = p2_item.get("after_cer_simp")

    after_m12_word = whole_word_en_recall(old_diffs, hyp_key="m12_hyp")
    after_p2_word = whole_word_en_recall(old_diffs, hyp_key="phase2_hyp")
    after_p3_word = whole_word_en_recall(old_diffs, hyp_key="phase3_hyp")
    old_sf["phase2_en_recall"] = after_p2_word
    old_sf["phase3_en_recall"] = after_p3_word
    part_a["phase2_result_source"] = phase2_result_path.relative_to(EXP_DIR.parent).as_posix()

    after_null_phase2_hyp = sum(1 for x in old_diffs if x.get("phase2_hyp") is None)
    after_null_phase2_cer = sum(1 for x in old_diffs if x.get("phase2_cer_simp") is None)

    reg = {
        "schema": "c5-fix2-regression-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase2_result_path": str(phase2_result_path),
        "part_a_path": str(part_a_path),
        "n_sf_seam_items": len(old_diffs),
        "before_fix": {
            "source_path_bug": "exp_20_pybot_larynx/samples/c5_phase2/summary.json (missing)",
            "null_phase2_hyp_count": before_null_phase2_hyp,
            "null_phase2_cer_simp_count": before_null_phase2_cer,
            "phase2_sf_seam_cer_simp_in_part_a": None,
            "phase3_en_recall_substring": before_p3_sub,
        },
        "after_fix": {
            "source_path_fixed": "exp_20_pybot_larynx/samples/c5_phase2/result.json",
            "null_phase2_hyp_count": after_null_phase2_hyp,
            "null_phase2_cer_simp_count": after_null_phase2_cer,
            "phase2_sf_seam_cer_simp_in_part_a": old_sf["phase2_asr_error_simp"],
            "phase2_sf_seam_cer_raw_in_part_a": old_sf["phase2_asr_error_raw"],
            "m12_en_recall_whole_word": after_m12_word,
            "phase2_en_recall_whole_word": after_p2_word,
            "phase3_en_recall_whole_word": after_p3_word,
        },
    }
    write_json(part_a_path, part_a)
    write_json(out_regression_path, reg)
    return reg


def run_part_a(tmpdir: Path, *, log=print) -> dict[str, Any]:
    from tools.judge.judge_cli import compute_asr_error_simp, run_judge
    from .c5_phase2_verify import _switch_times_seconds

    mf = json.loads(FIXED_SEAM_MANIFEST.read_text(encoding="utf-8"))
    old_j = json.loads(FIXED_SEAM_JUDGE.read_text(encoding="utf-8"))
    m12_items = [it for it in mf["items"] if str(it["id"]).startswith("m12_hq_")]
    old_by_id = {r["id"]: r for r in old_j["items"] if str(r["id"]).startswith("m12_hq_")}

    if not PHASE2_RESULT_PATH.is_file():
        raise FileNotFoundError(f"Expected Phase 2 reference file: {PHASE2_RESULT_PATH}")
    p2_ref = json.loads(PHASE2_RESULT_PATH.read_text(encoding="utf-8"))

    wav_dir = tmpdir / "part_a_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    sub_idx: dict[str, int] = {"m12_hq_sf_seam": 0, "m12_hq_fixed_en": 0, "m12_hq_fixed_zh": 0}
    new_items: list[dict[str, Any]] = []
    p3_lvl_p90: list[float] = []
    p3_f0_p90: list[float] = []

    for it in m12_items:
        txt = str(it["text"])
        uid = str(it["id"])
        sub_key = next(k for k in sub_idx if uid.startswith(k))
        local_idx = sub_idx[sub_key]
        sub_idx[sub_key] += 1
        seed = 2026 + local_idx

        wav, _, meta = synthesize_multilingual_native(
            txt,
            quality_tier="hq",
            base_policy="auto",
            seam_params=DEFAULT_SEAM_PARAMS,
            deep_habit=False,
            return_events=True,
            seed=seed,
            rms_target_db=-19.5,
        )
        wp = wav_dir / f"{uid}.wav"
        sf.write(str(wp), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
        new_items.append({
            "id": uid,
            "wav": str(wp),
            "lang": it["lang"],
            "text": txt,
            "speaker": it["speaker"],
            "kind": it["kind"],
            "pipeline": it["pipeline"],
        })
        if sub_key == "m12_hq_sf_seam":
            sw = _switch_times_seconds(meta["events"])
            if sw:
                sm = seam_metrics(wav, SR, sw)
                if sm.get("seam_level_db_p90") is not None:
                    p3_lvl_p90.append(float(sm["seam_level_db_p90"]))
                if sm.get("seam_f0_st_p90") is not None:
                    p3_f0_p90.append(float(sm["seam_f0_st_p90"]))

    # Monolingual bit-identity checks: DEFAULT_SEAM_PARAMS vs seam_params=None
    bit_checks: list[tuple[str, str]] = [
        ("fixed_en_00", next(it["text"] for it in m12_items if it["id"].startswith("m12_hq_fixed_en"))),
        ("fixed_zh_00", next(it["text"] for it in m12_items if it["id"].startswith("m12_hq_fixed_zh"))),
    ]
    if is_ja_frontend_ready():
        bit_checks.append(("ja_mono", "[lang:ja]今日はいい天気ですね。[/lang]"))
    if is_ko_frontend_ready():
        bit_checks.append(("ko_mono", "[lang:ko]오늘 날씨가 정말 좋네요.[/lang]"))

    invariance: dict[str, float] = {}
    for tag, txt in bit_checks:
        w1, _, _ = synthesize_multilingual_native(
            txt, quality_tier="hq", base_policy="auto", seam_params=DEFAULT_SEAM_PARAMS,
            deep_habit=False, seed=2026, rms_target_db=-19.5,
        )
        w0, _, _ = synthesize_multilingual_native(
            txt, quality_tier="hq", base_policy="auto", seam_params=None,
            deep_habit=False, seed=2026, rms_target_db=-19.5,
        )
        invariance[tag] = float(np.max(np.abs(w1 - w0)))

    mf_path = tmpdir / "part_a_manifest.json"
    out_path = tmpdir / "part_a_judge.json"
    mf_path.write_text(
        json.dumps({"schema": 1, "references": mf["references"], "items": new_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[C5-Phase3-PartA] Running JudgeModels on {len(new_items)} fixed_seam items...", flush=True)
    scored = run_judge(mf_path, out_path)

    subsets: dict[str, Any] = {}
    p2_fs = p2_ref.get("fixed_seam", {})
    for sub in ("m12_hq_sf_seam", "m12_hq_fixed_en", "m12_hq_fixed_zh"):
        new_rows = [r for r in scored["items"] if str(r["id"]).startswith(sub)]
        old_rows = [old_by_id[r["id"]] for r in new_rows]
        sub_d: dict[str, Any] = {
            "n": len(new_rows),
            "m12_asr_error_raw": float(np.mean([r["asr_error"] for r in old_rows])),
            "m12_asr_error_simp": float(np.mean([compute_asr_error_simp(r["text"], r["asr_text"], r["lang"])[1] for r in old_rows])),
            "phase2_asr_error_raw": p2_fs.get(sub, {}).get("after_asr_error_raw"),
            "phase2_asr_error_simp": p2_fs.get(sub, {}).get("after_asr_error_simp"),
            "phase3_asr_error_raw": float(np.mean([r["asr_error"] for r in new_rows])),
            "phase3_asr_error_simp": float(np.mean([r["asr_error_simp"] for r in new_rows])),
            "phase3_spk_sim": float(np.mean([r["spk_sim"] for r in new_rows if r.get("spk_sim") is not None])),
        }
        if sub == "m12_hq_sf_seam":
            sub_d["phase3_en_recall"] = whole_word_en_recall(new_rows)
            p2_items_by_id = {
                x["id"]: x for x in p2_fs.get(sub, {}).get("item_diffs", [])
            }
            sub_d["item_diffs"] = []
            for nr in new_rows:
                short_id = nr["id"].replace("m12_hq_", "")
                p2_item = p2_items_by_id.get(short_id, {})
                sub_d["item_diffs"].append({
                    "id": short_id,
                    "text": nr["text"],
                    "m12_hyp": old_by_id[nr["id"]]["asr_text"],
                    "phase2_hyp": p2_item.get("after_hyp"),
                    "phase3_hyp": nr["asr_text"],
                    "phase2_cer_simp": p2_item.get("after_cer_simp"),
                    "phase3_cer_simp": nr["asr_error_simp"],
                })
        subsets[sub] = sub_d

    sf_s = subsets["m12_hq_sf_seam"]
    fe_s = subsets["m12_hq_fixed_en"]
    lvl_p90 = float(np.mean(p3_lvl_p90)) if p3_lvl_p90 else float("inf")
    f0_p90 = float(np.mean(p3_f0_p90)) if p3_f0_p90 else None
    max_bit = max(invariance.values()) if invariance else float("inf")

    checks = {
        "cer_simp_lt_0.1275": sf_s["phase3_asr_error_simp"] < PART_A_GATE["sf_seam_cer_simp_lt"],
        "en_recall_ge_29_42": sf_s["phase3_en_recall"]["hits"] >= PART_A_GATE["sf_seam_en_recall_hits_ge"],
        "seam_level_db_p90_le_13.8": lvl_p90 <= PART_A_GATE["sf_seam_level_db_p90_le"],
        "fixed_en_wer_le_0.0091": fe_s["phase3_asr_error_raw"] <= PART_A_GATE["fixed_en_wer_le"] + 1e-12,
        "monolingual_bit_diff_eq_0": max_bit == 0.0,
    }
    return {
        "schema": "c5-phase3-part-a-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seam_metrics_sf_seam": {
            "n_scored": len(p3_lvl_p90),
            "phase3_seam_level_db_p90": lvl_p90,
            "phase3_seam_f0_st_p90": f0_p90,
        },
        "subsets": subsets,
        "monolingual_bit_identity_max_abs_diff": invariance,
        "gate_thresholds": PART_A_GATE,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="C5 Phase 3 offline Whisper + ECAPA + SeamMetrics verification.")
    ap.add_argument("--part", choices=("a", "b", "all"), default="all")
    ap.add_argument("--backfill-part-a", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.backfill_part_a:
        reg = backfill_part_a_phase2_comparison(
            part_a_path=args.out_dir / "part_a.json",
            phase2_result_path=PHASE2_RESULT_PATH,
            out_regression_path=args.out_dir / "fix2_regression.json",
        )
        print(
            f"[Fix2-Backfill] before_nulls={reg['before_fix']['null_phase2_hyp_count']}/{reg['n_sf_seam_items']} "
            f"after_nulls={reg['after_fix']['null_phase2_hyp_count']}/{reg['n_sf_seam_items']} "
            f"p2_cer_simp={reg['after_fix']['phase2_sf_seam_cer_simp_in_part_a']:.4f} "
            f"recalls(m12/p2/p3)={reg['after_fix']['m12_en_recall_whole_word']['hits']}/"
            f"{reg['after_fix']['phase2_en_recall_whole_word']['hits']}/"
            f"{reg['after_fix']['phase3_en_recall_whole_word']['hits']}",
            flush=True,
        )
        return

    if args.part in ("a", "all"):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="pybot_c5_p3_a_") as td:
            part_a = run_part_a(Path(td))
        part_a["elapsed_s"] = round(time.perf_counter() - t0, 2)
        write_json(args.out_dir / "part_a.json", part_a)
        sf_s = part_a["subsets"]["m12_hq_sf_seam"]
        fe_s = part_a["subsets"]["m12_hq_fixed_en"]
        fz_s = part_a["subsets"]["m12_hq_fixed_zh"]
        print(
            f"[PartA] gate_passed={part_a['gate_passed']} checks={part_a['gate_checks']} "
            f"sf_seam_cer_simp={sf_s['phase3_asr_error_simp']:.4f} "
            f"sf_seam_cer_raw={sf_s['phase3_asr_error_raw']:.4f} "
            f"en_recall={sf_s['phase3_en_recall']['hits']}/{sf_s['phase3_en_recall']['total']} "
            f"seam_lvl_p90={part_a['seam_metrics_sf_seam']['phase3_seam_level_db_p90']:.3f} "
            f"fixed_en={fe_s['phase3_asr_error_raw']:.4f} fixed_zh={fz_s['phase3_asr_error_raw']:.4f} "
            f"bit_diff={part_a['monolingual_bit_identity_max_abs_diff']} ({part_a['elapsed_s']}s)",
            flush=True,
        )

    if args.part in ("b", "all"):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="pybot_c5_p3_b_") as td:
            part_b = run_part_b(Path(td))
        part_b["elapsed_s"] = round(time.perf_counter() - t0, 2)
        write_json(args.out_dir / "part_b.json", part_b)
        arms_compact = {
            k: {
                "wer": round(v["overall_en_wer"], 4),
                "a17": round(v["by_speaker"]["ascend_17"]["wer"], 4),
                "sim": round(v["overall_spk_sim"], 4),
            }
            for k, v in part_b["arms"].items()
        }
        print(
            f"[PartB] winner={part_b['promoted_winner']} arms={arms_compact} "
            f"gate_evals={part_b['gate_evals']} ({part_b['elapsed_s']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
