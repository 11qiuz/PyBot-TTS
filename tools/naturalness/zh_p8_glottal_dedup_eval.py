"""Phase B Step 1 Offline Verification: Bug A (`glot_nosub` + `s_glot`) & Single-Pass Glottal Audit.

Compares 3 focused production arms across 4 Mandarin speakers (`welt`, `ssb0073`, `sparkle`,
`ssb0005`) and 6-paragraph stories (`welt`, `sparkle`) WITHOUT modifying production files:
  1. `p7_clean_traj`         : current default (`clone_preset="clean_traj"`)
  2. `p8_v4_nosub`           : `p8_full` with `glot_nosub = {**tgt_glottal, "subharm_strength": 0.0, "creak_prob": 0.0}`
                               and `strength=s_glot` (`s * 0.85 / 0.90`) in Track 3C (Bug A fix)
  3. `p8_v4_nosub_singlepass`: `p8_v4_nosub` + `smooth_boundaries=False, stabilize_loudness=False` in
                               Track 3C + median-preserving `rd` alignment in Track 8C

Also captures true `rd_std` and `rd_p90_p10` from `renderer.synthesize_larynx_v2` calls.
Outputs JSON & Markdown to `exp_20_pybot_larynx/samples/zh_nat_p8/p8_v4_glottal_audit_eval.{json,md}`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import math
import os
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import zh_p8_glottal as _z8g
from exp_20_pybot_larynx.clone import zh_p8_runtime as _z8r
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_v5_eval.metrics import check_wav_sanity
from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono
from tools.naturalness.en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _concat_with_pauses
from tools.naturalness.en_nat_step1 import STUDIO_SEED
from tools.naturalness.en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from tools.naturalness.invisible_gf_zh_demo import _build_sparkle_ref_preview
from tools.naturalness.m14_probe import equalized_wavs
from tools.naturalness.m15_lj_data import write_json
from tools.naturalness.zh_nat_p6_bank import (
    _human_ref_acoustic_stats,
    load_p6_zh_eval_texts,
    normalize_zh_cer_text,
)
from tools.naturalness.zh_p7_phase3_eval import (
    TARGET_SPECS,
    _build_source_base_embeddings,
    audit_audio_realism,
    summarize_phase3_rankings,
)
from tools.naturalness.zh_p8_diag import P8_OUT_ROOT, compute_4band_residuals, compute_4band_spectral_stats
from tools.naturalness.zh_p8_eval import load_phase8_context

AUDIT_ARMS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("p7_clean_traj", "clean_traj", {}),
    ("p8_v4_nosub", "p8_full", {"nosub": True, "singlepass": False}),
    ("p8_v4_nosub_singlepass", "p8_full", {"nosub": True, "singlepass": True}),
)


def _median_preserving_zh_p8_glottal(
    ctrl: LarynxControl,
    events: Any,
    tgt_glottal: dict[str, Any] | None,
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    base_synth_kw: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[LarynxControl, dict[str, float]]:
    """Run Track 8C without Pass-3 flattening of dynamic `rd` deviations around median."""
    out_ctrl, synth_kw = _z8g.apply_zh_p8_glottal_to_control(
        ctrl,
        events,
        tgt_glottal,
        strength=strength,
        clone_f0=clone_f0,
        match_rd=False,
        base_synth_kw=base_synth_kw,
        **{k: v for k, v in kwargs.items() if k != "match_rd"},
    )
    s = float(np.clip(strength, 0.0, 1.0))
    if s > 1e-4 and tgt_glottal and out_ctrl.rd is not None:
        v_mask = np.asarray(out_ctrl.voiced, dtype=bool) & (np.asarray(out_ctrl.f0_hz, dtype=np.float64) > 40.0)
        if np.any(v_mask):
            cur_rd = np.asarray(ctrl.rd if ctrl.rd is not None else out_ctrl.rd, dtype=np.float64)
            cur_med = float(np.median(cur_rd[v_mask]))
            rd_med = float(np.clip(tgt_glottal.get("rd_med", cur_med), 0.72, 1.85))
            w_rd = 0.55 * s
            new_med = (1.0 - w_rd) * cur_med + w_rd * rd_med
            out_ctrl.rd[v_mask] = np.clip(new_med + (cur_rd[v_mask] - cur_med), 0.72, 2.20)
    return out_ctrl, synth_kw


@contextmanager
def _arm_patches(opts: dict[str, Any]) -> Iterator[None]:
    if not opts:
        yield
        return

    with ExitStack() as stack:
        if opts.get("nosub"):
            orig_3c = _z8r.apply_glottal_dynamics_to_ctrl
            singlepass = bool(opts.get("singlepass", False))

            def _patched_3c(ctrl, events, tgt_glottal, **kw):
                g_in = {**(tgt_glottal or {}), "subharm_strength": 0.0, "creak_prob": 0.0}
                s_in = float(kw.get("strength", 0.90))
                s_glot = float(np.clip(s_in * (0.85 / 0.90), 0.0, 1.0))
                kw2 = {**kw, "strength": s_glot}
                if singlepass:
                    kw2["smooth_boundaries"] = False
                    kw2["stabilize_loudness"] = False
                return orig_3c(ctrl, events, g_in, **kw2)

            stack.enter_context(patch.object(_z8r, "apply_glottal_dynamics_to_ctrl", _patched_3c))
            if singlepass:
                stack.enter_context(patch.object(_z8r, "apply_zh_p8_glottal_to_control", _median_preserving_zh_p8_glottal))

        yield


def run_glottal_audit(*, out_root: Path = P8_OUT_ROOT, log=print) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p8_v4_glottal_audit_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]

    ctx = load_phase8_context(out_root=out_root)
    eng = ctx["eng"]
    ref_map = ctx["ref_map"]
    ref_wavs = ctx["ref_wavs"]
    profs = ctx["profs"]
    human_spec_stats = {sp: compute_4band_spectral_stats(ref_wavs[sp]) for sp in TARGET_SPECS}
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    ctrl_capture: list[LarynxControl] = []
    real_synth_v2 = _mr.synthesize_larynx_v2

    def _spy_synth_v2(control: LarynxControl, *args: Any, **kwargs: Any) -> np.ndarray:
        ctrl_capture.append(control)
        return real_synth_v2(control, *args, **kwargs)

    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    arm_dyn: dict[str, dict[str, Any]] = {}
    arm_wavs: dict[str, list[np.ndarray]] = {}
    story_raw: dict[str, np.ndarray] = {}
    story_banks: dict[str, str] = {}

    with patch.object(_mr, "synthesize_larynx_v2", _spy_synth_v2):
        for arm_name, clone_preset, opts in AUDIT_ARMS:
            log(f"[P8-Audit] Running arm={arm_name} (preset={clone_preset}, opts={opts})...", flush=True)
            with _arm_patches(opts):
                for sp, ts in TARGET_SPECS.items():
                    prof = profs[sp]
                    key = f"{sp}/{arm_name}"
                    wavs_out: list[np.ndarray] = []
                    banks_used: set[str] = set()
                    f0s: list[float] = []
                    dyns: list[dict[str, Any]] = []
                    rd_stds: list[float] = []
                    rd_iqrs: list[float] = []

                    for uid, txt in dev10:
                        ctrl_capture.clear()
                        rec = eng.synthesize_segment(
                            txt,
                            {
                                "engine_mode": "multilingual_s13",
                                "quality_tier": "realtime",
                                "base_voice_policy": ts["policy"],
                                "clone_profile_id": prof.profile_id,
                                "imitation_strength": 0.90,
                                "habit_imitation_strength": 0.0,
                                "deep_habit": False,
                                "clone_f0": True,
                                "clone_rate": False,
                                "clone_preset": clone_preset,
                                "seed": STUDIO_SEED,
                            },
                        )
                        if not check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"]:
                            raise RuntimeError(f"WAV sanity failed for {key}/{uid}")
                        if rec.clone_bank:
                            banks_used.add(str(rec.clone_bank))
                        if float(rec.f0_median_hz) > 40.0:
                            f0s.append(float(rec.f0_median_hz))
                        if ctrl_capture and ctrl_capture[-1].rd is not None:
                            c = ctrl_capture[-1]
                            vm = np.asarray(c.voiced, dtype=bool) & (np.asarray(c.f0_hz, dtype=np.float64) > 40.0)
                            if int(np.count_nonzero(vm)) >= 4:
                                rd_v = np.asarray(c.rd[vm], dtype=np.float64)
                                rd_stds.append(float(np.std(rd_v)))
                                rd_iqrs.append(float(np.percentile(rd_v, 90.0) - np.percentile(rd_v, 10.0)))
                        arr = np.asarray(rec.samples, dtype=np.float64)
                        wavs_out.append(arr)
                        dyns.append(_band_stats_wav(arr))
                        judge_jobs.append((key, uid, txt, _to_16k(arr)))

                    syn_f0 = float(np.median(f0s)) if f0s else 0.0
                    tgt_f0 = float(human_stats[sp]["f0_med_hz"])
                    df0 = round(12.0 * math.log2(syn_f0 / tgt_f0), 2) if (syn_f0 > 40.0 and tgt_f0 > 40.0) else 0.0
                    src_bank = sorted(banks_used)[0] if banks_used else ts["default_bank"]
                    arm_wavs[key] = wavs_out
                    arm_dyn[key] = {
                        "speaker": sp,
                        "foil": ts["foil"],
                        "arm": arm_name,
                        "src_bank": src_bank,
                        "f0_med_hz": round(syn_f0, 2),
                        "delta_f0_st": df0,
                        "rd_std": round(float(np.mean(rd_stds)) if rd_stds else 0.0, 4),
                        "rd_p90_p10": round(float(np.mean(rd_iqrs)) if rd_iqrs else 0.0, 4),
                        "c1_7": {
                            k: round(float(np.mean([d["c1_7"][k] for d in dyns])), 3)
                            for k in ("temporal_std_db", "frame_flux_db")
                        },
                    }

                for sp in ("welt", "sparkle"):
                    ts = TARGET_SPECS[sp]
                    prof = profs[sp]
                    st_waves: list[np.ndarray] = []
                    st_banks: list[str] = []
                    for idx, txt in enumerate(zh_ex):
                        rec = eng.synthesize_segment(
                            txt,
                            {
                                "engine_mode": "multilingual_s13",
                                "quality_tier": "realtime",
                                "base_voice_policy": ts["policy"],
                                "clone_profile_id": prof.profile_id,
                                "imitation_strength": 0.90,
                                "habit_imitation_strength": 0.0,
                                "deep_habit": False,
                                "clone_f0": True,
                                "clone_rate": False,
                                "clone_preset": clone_preset,
                                "seed": STUDIO_SEED + idx,
                            },
                        )
                        if rec.clone_bank:
                            st_banks.append(str(rec.clone_bank))
                        st_waves.append(np.asarray(rec.samples, dtype=np.float64))
                    sk = f"{sp}_{arm_name}"
                    story_raw[sk] = _concat_with_pauses(st_waves, pause_s=0.45)
                    story_banks[sk] = st_banks[0] if st_banks else ts["default_bank"]

    equalized_wavs(wav_dir, story_raw, target_db=-20.0)
    welt_ref_p = wav_dir / "welt_ref.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref.wav"
    _build_welt_ref_preview(welt_ref_p)
    _build_sparkle_ref_preview(sparkle_ref_p)
    story_refs = {
        "welt": sf.read(welt_ref_p, dtype="float64")[0],
        "sparkle": sf.read(sparkle_ref_p, dtype="float64")[0],
    }

    log(f"[P8-Audit] Scoring {len(judge_jobs)} Mandarin utterances + 6 stories with Judge...", flush=True)
    jm = JudgeModels(load_asr=True)
    src_embs = _build_source_base_embeddings(jm)
    centroids = {
        sp: _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ps], axis=0), axis=0))
        for sp, ps in ref_map.items()
    }
    embs = {(k, uid): jm.embed(w16) for k, uid, _, w16 in judge_jobs}
    with ThreadPoolExecutor(max_workers=6) as pool:
        asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "zh")), judge_jobs))

    scored: dict[str, dict[str, Any]] = {}
    for key, meta in arm_dyn.items():
        sp = meta["speaker"]
        foil = meta["foil"]
        src_bank = meta["src_bank"]
        tot_ed, tot_ref = 0, 0
        s_tgt, s_fl, s_src = [], [], []
        for jk, uid, ref_txt, _ in judge_jobs:
            if jk != key:
                continue
            r_seq = normalize_zh_cer_text(ref_txt)
            h_seq = normalize_zh_cer_text(asrs[(jk, uid)])
            tot_ed += _edit_distance(r_seq, h_seq)
            tot_ref += len(r_seq)
            s_tgt.append(float(np.dot(embs[(jk, uid)], centroids[sp])))
            s_fl.append(float(np.dot(embs[(jk, uid)], centroids[foil])))
            s_src.append(float(np.dot(embs[(jk, uid)], src_embs[src_bank])))
        mt, mf, ms = float(np.mean(s_tgt)), float(np.mean(s_fl)), float(np.mean(s_src))
        syn_spec = compute_4band_spectral_stats(arm_wavs[key])
        scored[key] = {
            **meta,
            "cer": round(float(tot_ed / max(1, tot_ref)), 4),
            "total_edits": int(tot_ed),
            "sim_target": round(mt, 4),
            "sim_src_base": round(ms, 4),
            "margin_src": round(mt - ms, 4),
            "sim_foil": round(mf, 4),
            "margin_foil": round(mt - mf, 4),
            "residuals_vs_human": compute_4band_residuals(syn_spec, human_spec_stats[sp]),
        }

    story_stats: dict[str, dict[str, Any]] = {}
    for sk in story_raw:
        p = wav_dir / f"{sk}.wav"
        arr, _ = sf.read(p, dtype="float64")
        sp = "welt" if sk.startswith("welt_") else "sparkle"
        emb = jm.embed(_to_16k(arr))
        real_aud = audit_audio_realism(arr, story_refs[sp])
        story_stats[sk] = {
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, src_embs[story_banks[sk]])), 4),
            **real_aud,
        }

    arm_names = tuple(a[0] for a in AUDIT_ARMS)
    rankings = summarize_phase3_rankings(scored, arm_names)
    for rk in rankings:
        a = rk["arm"]
        rk["mean_rd_std"] = round(float(np.mean([scored[f"{sp}/{a}"]["rd_std"] for sp in TARGET_SPECS])), 4)
        rk["mean_rd_p90_p10"] = round(float(np.mean([scored[f"{sp}/{a}"]["rd_p90_p10"] for sp in TARGET_SPECS])), 4)
        rk["welt_sim"] = scored[f"welt/{a}"]["sim_target"]
        rk["ssb0073_sim"] = scored[f"ssb0073/{a}"]["sim_target"]
        rk["sparkle_sim"] = scored[f"sparkle/{a}"]["sim_target"]
        rk["ssb0005_sim"] = scored[f"ssb0005/{a}"]["sim_target"]
        rk["welt_story_sim"] = story_stats[f"welt_{a}"]["sim_tgt"]
        rk["sparkle_story_sim"] = story_stats[f"sparkle_{a}"]["sim_tgt"]
        rk["welt_drop18"] = story_stats[f"welt_{a}"]["drop18"]
        rk["sparkle_drop18"] = story_stats[f"sparkle_{a}"]["drop18"]

    doc = {
        "schema": "zh-nat-p8-v4-glottal-audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rankings": rankings,
        "arms": scored,
        "stories": story_stats,
    }
    write_json(out_root / "p8_v4_glottal_audit_eval.json", doc)

    md = [
        "# Stage P8 Bug A（Track 3C `glot_nosub` + `s_glot`）与单通声门去重 3 方案审计",
        "",
        "## 3 方案 4 说话人均值与故事门禁总表",
        "| 方案 | 综合分 | `mean_sim` | `mean_margin` | `mean_cer` | `rd_std` | `rd_p90_p10` | `welt` | `ssb0073` | `sparkle` | `ssb0005` | `welt_story(drop18)` | `sparkle_story(drop18)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rk in rankings:
        a = rk["arm"]
        md.append(
            f"| `{a}` | {rk['score']} | {rk['mean_sim']} | {rk['mean_margin_src']:+.4f} | {rk['mean_cer']} | "
            f"{rk['mean_rd_std']} | {rk['mean_rd_p90_p10']} | {rk['welt_sim']} | {rk['ssb0073_sim']} | "
            f"{rk['sparkle_sim']} | {rk['ssb0005_sim']} | {rk['welt_story_sim']}({rk['welt_drop18']}) | "
            f"{rk['sparkle_story_sim']}({rk['sparkle_drop18']}) |"
        )
    md.extend([
        "",
        "## 故事长句物理听感细节",
        "| 样本 | `crest_db` | `para_aw_rng` | `j6_aw` | `syl_aw_sd` | `drop18` | `drop24` | `realism_ok` | `loudness_ok` | `sim_tgt` |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|",
    ])
    for sk, st in story_stats.items():
        md.append(
            f"| `{sk}` | {st['crest_db']} | {st['para_aw_rng_db']} | {st['j6_aw']} | {st['syl_aw_sd_db']} | "
            f"{st['drop18']} | {st['drop24']} | {st['realism_ok']} | {st['loudness_ok']} | {st['sim_tgt']} |"
        )
    out_md = out_root / "p8_v4_glottal_audit_eval.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"[P8-Audit] Wrote {out_md}", flush=True)
    return doc


if __name__ == "__main__":
    run_glottal_audit()
