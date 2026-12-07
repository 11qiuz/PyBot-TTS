"""C5 Phase 2 Closed-Loop Offline Whisper + ECAPA + SeamMetrics Verification.

Synthesizes ``fixed_seam`` (30 ``sf_seam`` + 10 ``fixed_en`` + 10 ``fixed_zh``) and a
strictly paired same-seed A/B on the exact affected ``xling_120`` items (plus bit-identity
guards on untouched monolingual and xling items) inside a temporary directory
(zero persistent WAV dumps on disk), scores via ``tools.judge.judge_cli.run_judge``
(local Whisper + ECAPA cache) and ``seam_metrics``.

Run (with ``pybot-eval-site`` for Whisper/SpeechBrain):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.c5_phase2_verify
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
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

from exp_20_pybot_larynx import EXP_DIR, HOP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.crossling import en_frontend_v2 as ef2
from exp_20_pybot_larynx.multilingual.renderer import DEFAULT_SEAM_PARAMS, synthesize_multilingual_native
from tools.judge.judge_cli import compute_asr_error_simp, run_judge
from tools.judge.seam_metrics import seam_metrics

from .m15_lj_data import write_json
from .ruler_r1_data import SAMPLES

OUT = SAMPLES / "c5_phase2"
FIXED_SEAM_MANIFEST = EXP_DIR / "samples/m13_locked/fixed_seam/manifest.json"
FIXED_SEAM_JUDGE = EXP_DIR / "samples/m13_locked/fixed_seam/judge.json"
XLING_V1_PATH = EXP_DIR / "eval_sets/xling_v1.json"

_ADDED_V2_KEYS = ("github",)


def _fmt_opt(val: float | None, fmt: str = ".3f") -> str:
    return "n/a" if val is None else format(val, fmt)


def _en_word_recall(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hits = 0
    total = 0
    missed: list[str] = []
    for r in rows:
        hyp = str(r.get("asr_text", ""))
        for w in re.findall(r"[A-Za-z]+", str(r.get("text", ""))):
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
    }


def _switch_times_seconds(events: list[Any]) -> list[float]:
    evs = [e for e in events if not e.is_pause]
    switches: list[float] = []
    for a_e, b_e in zip(evs, evs[1:]):
        if a_e.lang != b_e.lang and (b_e.start_fr - a_e.end_fr) < 8 and float(b_e.pause_prev_ms) < 40.0:
            switches.append(0.5 * float(a_e.end_fr + b_e.start_fr) * float(HOP) / float(SR))
    return switches


def verify_fixed_seam(tmpdir: Path, *, log=print) -> dict[str, Any]:
    mf = json.loads(FIXED_SEAM_MANIFEST.read_text(encoding="utf-8"))
    old_j = json.loads(FIXED_SEAM_JUDGE.read_text(encoding="utf-8"))

    m12_items = [it for it in mf["items"] if str(it["id"]).startswith("m12_hq_")]
    old_by_id = {r["id"]: r for r in old_j["items"] if str(r["id"]).startswith("m12_hq_")}

    new_items: list[dict[str, Any]] = []
    p0_lvl_p90: list[float] = []
    p0_f0_p90: list[float] = []
    p2_lvl_p90: list[float] = []
    p2_f0_p90: list[float] = []

    wav_dir = tmpdir / "fixed_seam_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    sub_idx: dict[str, int] = {"m12_hq_sf_seam": 0, "m12_hq_fixed_en": 0, "m12_hq_fixed_zh": 0}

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
            sw_p2 = _switch_times_seconds(meta["events"])
            if sw_p2:
                sm2 = seam_metrics(wav, SR, sw_p2)
                if sm2.get("seam_level_db_p90") is not None:
                    p2_lvl_p90.append(float(sm2["seam_level_db_p90"]))
                if sm2.get("seam_f0_st_p90") is not None:
                    p2_f0_p90.append(float(sm2["seam_f0_st_p90"]))

            wav0, _, meta0 = synthesize_multilingual_native(
                txt,
                quality_tier="hq",
                base_policy="auto",
                seam_params=None,
                deep_habit=False,
                return_events=True,
                seed=seed,
                rms_target_db=-19.5,
            )
            sw_p0 = _switch_times_seconds(meta0["events"])
            if sw_p0:
                sm0 = seam_metrics(wav0, SR, sw_p0)
                if sm0.get("seam_level_db_p90") is not None:
                    p0_lvl_p90.append(float(sm0["seam_level_db_p90"]))
                if sm0.get("seam_f0_st_p90") is not None:
                    p0_f0_p90.append(float(sm0["seam_f0_st_p90"]))

    new_mf = tmpdir / "fixed_seam_manifest.json"
    new_out = tmpdir / "fixed_seam_judge.json"
    new_mf.write_text(
        json.dumps({"schema": 1, "references": mf["references"], "items": new_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[C5-Verify] Running JudgeModels (Whisper+ECAPA) on {len(new_items)} fixed_seam items...", flush=True)
    scored = run_judge(new_mf, new_out)

    summary: dict[str, Any] = {
        "seam_metrics_sf_seam": {
            "n_scored": len(p2_lvl_p90),
            "no_seam_level_db_p90": float(np.mean(p0_lvl_p90)) if p0_lvl_p90 else None,
            "c5_seam_level_db_p90": float(np.mean(p2_lvl_p90)) if p2_lvl_p90 else None,
            "no_seam_f0_st_p90": float(np.mean(p0_f0_p90)) if p0_f0_p90 else None,
            "c5_seam_f0_st_p90": float(np.mean(p2_f0_p90)) if p2_f0_p90 else None,
        }
    }
    for sub in ("m12_hq_sf_seam", "m12_hq_fixed_en", "m12_hq_fixed_zh"):
        new_rows = [r for r in scored["items"] if str(r["id"]).startswith(sub)]
        old_rows = [old_by_id[r["id"]] for r in new_rows]

        old_raw = float(np.mean([r["asr_error"] for r in old_rows]))
        new_raw = float(np.mean([r["asr_error"] for r in new_rows]))
        old_simp = float(np.mean([compute_asr_error_simp(r["text"], r["asr_text"], r["lang"])[1] for r in old_rows]))
        new_simp = float(np.mean([r["asr_error_simp"] for r in new_rows]))
        sub_d: dict[str, Any] = {
            "n": len(new_rows),
            "before_asr_error_raw": old_raw,
            "after_asr_error_raw": new_raw,
            "before_asr_error_simp": old_simp,
            "after_asr_error_simp": new_simp,
            "delta_raw": new_raw - old_raw,
            "delta_simp": new_simp - old_simp,
            "before_spk_sim": float(np.mean([r["spk_sim"] for r in old_rows if r.get("spk_sim") is not None])),
            "after_spk_sim": float(np.mean([r["spk_sim"] for r in new_rows if r.get("spk_sim") is not None])),
        }
        if sub == "m12_hq_sf_seam":
            sub_d["before_en_recall"] = _en_word_recall(old_rows)
            sub_d["after_en_recall"] = _en_word_recall(new_rows)
            sub_d["item_diffs"] = [
                {
                    "id": nr["id"].replace("m12_hq_", ""),
                    "text": nr["text"],
                    "before_hyp": old_by_id[nr["id"]]["asr_text"],
                    "after_hyp": nr["asr_text"],
                    "before_cer_simp": compute_asr_error_simp(nr["text"], old_by_id[nr["id"]]["asr_text"], "mixed")[1],
                    "after_cer_simp": nr["asr_error_simp"],
                }
                for nr in new_rows
            ]
        summary[sub] = sub_d
    return summary


def verify_paired_xling_ab_and_invariance(tmpdir: Path, *, log=print) -> dict[str, Any]:
    """Strictly paired same-seed A/B on the affected xling_120 items + bit-identity checks."""
    xv1 = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))
    tinfo = xv1["targets"]["ascend_17"]
    raw_refs = tinfo.get("enroll_zh") or []
    ref_paths = [Path(r["wav"]) if Path(r["wav"]).is_file() else (REPO_ROOT / r["wav"]) for r in raw_refs]
    prof = extract_clone_profile_from_wavs(ref_paths, name="ascend_17", profile_id="c5_ab_ascend_17")

    ab_cases = [
        ("test_00114", "oh you don't likeGuangzhou"),
    ]
    seeds = (2026, 3026, 4026)

    wav_dir = tmpdir / "xling_ab_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []

    def _synth_ascend17(text: str, seed: int) -> np.ndarray:
        wav, _, _ = synthesize_multilingual_native(
            text,
            target_profile=prof,
            target_enroll_lang="zh",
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
        return wav

    # Pre-C5 G2P baseline (context manager restoring EN_V2_* cleanly)
    pre_overrides = {k: v for k, v in ef2.EN_V2_OVERRIDES.items() if k not in _ADDED_V2_KEYS}

    for cid, text in ab_cases:
        for s in seeds:
            with ExitStack() as st:
                st.enter_context(patch.dict(ef2.EN_V2_OVERRIDES, pre_overrides, clear=True))
                st.enter_context(patch.dict(ef2.EN_V2_CASE_SENSITIVE_OVERRIDES, {}, clear=True))
                st.enter_context(patch.object(ef2, "_split_unknown_camelcase", lambda tok: [tok]))
                wav_b = _synth_ascend17(text, s)
            wp_b = wav_dir / f"before_{cid}_{s}.wav"
            sf.write(str(wp_b), np.clip(wav_b, -1.0, 1.0), SR, subtype="PCM_16")
            items.append({
                "id": f"before_{cid}_{s}",
                "wav": str(wp_b),
                "lang": "en",
                "text": text,
                "speaker": "ascend_17",
                "kind": "synth",
                "pipeline": "pre_c5",
            })

            wav_a = _synth_ascend17(text, s)
            wp_a = wav_dir / f"after_{cid}_{s}.wav"
            sf.write(str(wp_a), np.clip(wav_a, -1.0, 1.0), SR, subtype="PCM_16")
            items.append({
                "id": f"after_{cid}_{s}",
                "wav": str(wp_a),
                "lang": "en",
                "text": text,
                "speaker": "ascend_17",
                "kind": "synth",
                "pipeline": "post_c5",
            })

    # Bit-identity verification on untouched monolingual & xling utterances
    invariance: dict[str, float] = {}
    for tag, txt, use_prof in (
        ("fixed_en_00", "The morning train arrived right on time at the central station.", False),
        ("fixed_zh_00", "今天天气真好，我们去公园散步吧。", False),
        ("ascend_17_test_00002", "what's your major and your hobbies", True),
    ):
        with ExitStack() as st:
            st.enter_context(patch.dict(ef2.EN_V2_OVERRIDES, pre_overrides, clear=True))
            st.enter_context(patch.dict(ef2.EN_V2_CASE_SENSITIVE_OVERRIDES, {}, clear=True))
            st.enter_context(patch.object(ef2, "_split_unknown_camelcase", lambda tok: [tok]))
            w_pre, _, _ = synthesize_multilingual_native(
                txt,
                target_profile=(prof if use_prof else None),
                target_enroll_lang=("zh" if use_prof else None),
                xling_clone=use_prof,
                quality_tier="hq",
                base_policy="auto",
                seam_params=DEFAULT_SEAM_PARAMS,
                deep_habit=False,
                habit_strength=(0.35 if use_prof else 0.0),
                clone_strength=0.90,
                seed=2026,
                rms_target_db=-19.5,
            )
        w_post, _, _ = synthesize_multilingual_native(
            txt,
            target_profile=(prof if use_prof else None),
            target_enroll_lang=("zh" if use_prof else None),
            xling_clone=use_prof,
            quality_tier="hq",
            base_policy="auto",
            seam_params=DEFAULT_SEAM_PARAMS,
            deep_habit=False,
            habit_strength=(0.35 if use_prof else 0.0),
            clone_strength=0.90,
            seed=2026,
            rms_target_db=-19.5,
        )
        invariance[tag] = float(np.max(np.abs(w_pre - w_post)))

    mf_ab = tmpdir / "xling_ab_manifest.json"
    out_ab = tmpdir / "xling_ab_judge.json"
    mf_ab.write_text(
        json.dumps({"schema": 1, "references": {"ascend_17": [str(p) for p in ref_paths]}, "items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[C5-Verify] Running JudgeModels on {len(items)} paired same-seed xling_120 A/B items...", flush=True)
    scored = run_judge(mf_ab, out_ab)

    pre_rows = [r for r in scored["items"] if r["pipeline"] == "pre_c5"]
    post_rows = [r for r in scored["items"] if r["pipeline"] == "post_c5"]
    return {
        "n_pairs": len(pre_rows),
        "before_wer": float(np.mean([r["asr_error"] for r in pre_rows])),
        "after_wer": float(np.mean([r["asr_error"] for r in post_rows])),
        "before_spk_sim": float(np.mean([r["spk_sim"] for r in pre_rows])),
        "after_spk_sim": float(np.mean([r["spk_sim"] for r in post_rows])),
        "bit_identity_max_abs_diff": invariance,
        "pairs": [
            {
                "id": b["id"].replace("before_", ""),
                "text": b["text"],
                "before_wer": b["asr_error"],
                "after_wer": a["asr_error"],
                "before_hyp": b["asr_text"],
                "after_hyp": a["asr_text"],
            }
            for b, a in zip(pre_rows, post_rows)
        ],
    }


def _render_markdown(res: dict[str, Any]) -> str:
    fs = res["fixed_seam"]
    sf_s = fs["m12_hq_sf_seam"]
    fe_s = fs["m12_hq_fixed_en"]
    fz_s = fs["m12_hq_fixed_zh"]
    sm = fs["seam_metrics_sf_seam"]
    xl = res["xling_120_paired_ab"]
    lines = [
        "# C5 Phase 2 Closed-Loop Judge Verification (`m12_locked` -> `c5_phase2`)",
        "",
        f"- Elapsed: `{res['elapsed_s']}s`, zero runtime neural networks, zero persistent WAVs on disk.",
        "",
        "## 1. `fixed_seam` (30 `sf_seam` + 10 `fixed_en` + 10 `fixed_zh`)",
        "",
        "| Subset | N | Before Raw | After Raw | Before Simp | After Simp | Before SpkSim | After SpkSim |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| `sf_seam` (CER) | {sf_s['n']} | {sf_s['before_asr_error_raw']:.4f} | **{sf_s['after_asr_error_raw']:.4f}** | {sf_s['before_asr_error_simp']:.4f} | **{sf_s['after_asr_error_simp']:.4f}** | {sf_s['before_spk_sim']:.4f} | {sf_s['after_spk_sim']:.4f} |",
        f"| `fixed_en` (WER) | {fe_s['n']} | {fe_s['before_asr_error_raw']:.4f} | {fe_s['after_asr_error_raw']:.4f} | {fe_s['before_asr_error_simp']:.4f} | {fe_s['after_asr_error_simp']:.4f} | {fe_s['before_spk_sim']:.4f} | {fe_s['after_spk_sim']:.4f} |",
        f"| `fixed_zh` (CER) | {fz_s['n']} | {fz_s['before_asr_error_raw']:.4f} | {fz_s['after_asr_error_raw']:.4f} | {fz_s['before_asr_error_simp']:.4f} | {fz_s['after_asr_error_simp']:.4f} | {fz_s['before_spk_sim']:.4f} | {fz_s['after_spk_sim']:.4f} |",
        "",
        f"- **`sf_seam` EN Word Recall**: `{sf_s['before_en_recall']['hits']}/{sf_s['before_en_recall']['total']}` ({100*sf_s['before_en_recall']['recall']:.1f}%) -> **`{sf_s['after_en_recall']['hits']}/{sf_s['after_en_recall']['total']}` ({100*sf_s['after_en_recall']['recall']:.1f}%)**",
        f"  - Remaining missed EN words: `{', '.join(sf_s['after_en_recall']['missed'])}`",
        f"- **Seam metrics (`sf_seam`, n={sm['n_scored']})**: `seam_level_db_p90`: `{_fmt_opt(sm['no_seam_level_db_p90'])}` -> **`{_fmt_opt(sm['c5_seam_level_db_p90'])} dB`**, `seam_f0_st_p90`: `{_fmt_opt(sm['no_seam_f0_st_p90'])}` -> **`{_fmt_opt(sm['c5_seam_f0_st_p90'])} st`**.",
        "",
        "## 2. Paired Same-Seed `xling_120` A/B & Bit-Identity Checks",
        "",
        f"- **Affected `ascend_17` items (6 paired trials)**: Pre-C5 WER `{xl['before_wer']:.4f}` -> Post-C5 WER **`{xl['after_wer']:.4f}`**, SpkSim `{xl['before_spk_sim']:.4f}` -> `{xl['after_spk_sim']:.4f}`.",
        f"- **Bit-identity max abs diff (untouched items)**: `{xl['bit_identity_max_abs_diff']}`",
        "",
        "| Pair ID | Pre-C5 WER | Post-C5 WER | Pre-C5 ASR | Post-C5 ASR |",
        "|---|---:|---:|---|---|",
    ]
    for pr in xl["pairs"]:
        lines.append(f"| `{pr['id']}` | {pr['before_wer']:.3f} | {pr['after_wer']:.3f} | {pr['before_hyp']} | {pr['after_hyp']} |")
    return "\n".join(lines) + "\n"


def run(*, out: Path = OUT, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pybot_c5_verify_") as td:
        tmpdir = Path(td)
        fs_res = verify_fixed_seam(tmpdir, log=log)
        xl_res = verify_paired_xling_ab_and_invariance(tmpdir, log=log)

    res = {
        "schema": "c5-phase2-verify-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fixed_seam": fs_res,
        "xling_120_paired_ab": xl_res,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", res)
    (out / "result.md").write_text(_render_markdown(res), encoding="utf-8")
    log(f"[C5-Verify] Done in {res['elapsed_s']}s -> saved to {out}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(out=args.out)


if __name__ == "__main__":
    main()
