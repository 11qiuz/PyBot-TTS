"""Stage P9 Phase 2: K=75 Multi-Anchor Coupled-Mel64 Index Builder & Route-B Scaling Gate.

Strictly under `tools/naturalness/` (zero edits to runtime `exp_20_pybot_larynx/`).
Subcommands:
  - `build-anchors`: Build 7-bin coupled Mel64 caches (`*_coupled_n150.npz`),
    clone profiles (`*_clone_profile.json`), and compact speaker fingerprint
    index for all 75 zero-leakage AISHELL-3 F5 anchors (pure CPU, resumable).
  - `eval-scaling`: Run the Route-B scaling & residual-strength gate across all
    10 P9 targets (`5 dev + 5 heldout`), comparing `L6_p8_full` against
    `K = 15 -> 30 -> 75` and residual conversion strengths `0.90 / 0.70 / 0.55 / 0.40`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx import N_BAP, N_BINS, SR
from exp_20_pybot_larynx.clone.adapter import apply_clone_to_control
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import _worker_init_threads
from exp_20_pybot_larynx.clone.zh_p7_runtime import _FREQS
from exp_20_pybot_larynx.clone.zh_p8_runtime import apply_zh_p8_full_pipeline
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

from .en_nat_step1 import STUDIO_SEED
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import _read_24k_pcm, load_p6_zh_eval_texts
from .zh_p9_ceiling_ladder import _ScoringRig, _write_pcm24
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT
from .zh_p9_p3b_coupled import (
    CoupledBank,
    GATE_DIR,
    N_MEL_DIM,
    P3A_WAV_DIR,
    P3B_WAV_DIR,
    build_coupled_cache_for_target,
    build_coupled_control,
)
from .zh_p9_p3b_route_b_loo import (
    COUPLED_MODE,
    SpeakerFingerprint,
    _query_voiced_knn,
    _smooth_voiced_delta,
    blend_fingerprints,
    build_subspace_src_stats,
    extract_anchor_fingerprint,
    extract_target_fingerprint,
    make_subspace_bank,
    solve_anchor_weights_v3,
)

DEFAULT_ANCHORS_RAW_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\cloud_out\p9_phase1_anchors")
P3B_ANCHORS75_DIR = OUT_ROOT / "p3b_cache_anchors75"
P2_WAV_DIR = OUT_ROOT / "p2_anchors75_wavs"

DEFAULT_SCALING_ARMS: tuple[str, ...] = (
    "L6_p8_full",
    "S0_K75_donor_raw",
    "S1_K15_r10_s90",
    "S2_K30_r10_s90",
    "S3_K75_r10_s90",
    "S4_K75_r10_s70",
    "S5_K75_r10_s55",
    "S6_K75_r10_s40",
    "S7_K75_sub_s60",
    "Y3b_oracle_bank",
    "B0_L3_base",
)


def _save_anchor_profile(prof: VoiceCloneProfile, path: Path) -> None:
    write_json(path, prof.to_dict())


def _load_anchor_profile(path: Path) -> VoiceCloneProfile:
    return VoiceCloneProfile.from_dict(read_json(path))


def _fp_to_dict(fp: SpeakerFingerprint, gender: str) -> dict[str, Any]:
    return {
        "name": fp.name,
        "gender": gender,
        "f0_med_hz": float(fp.f0_med_hz),
        "f0_mean_st": float(fp.f0_mean_st),
        "f0_std_st": float(fp.f0_std_st),
        "ref_log_amp": float(fp.ref_log_amp),
        "f1_med_hz": float(fp.f1_med_hz),
        "f2_med_hz": float(fp.f2_med_hz),
        "f3_med_hz": float(fp.f3_med_hz),
        "mel_mean": [float(x) for x in fp.mel_mean],
        "mel_std": [float(x) for x in fp.mel_std],
        "mel_anc12_res": [[float(v) for v in row] for row in fp.mel_anc12_res],
        "bap_mean": [float(x) for x in fp.bap_mean],
        "uv_mel_mean": [float(x) for x in fp.uv_mel_mean],
    }


def _fp_from_dict(doc: dict[str, Any]) -> SpeakerFingerprint:
    return SpeakerFingerprint(
        name=str(doc["name"]),
        f0_med_hz=float(doc["f0_med_hz"]),
        f0_mean_st=float(doc["f0_mean_st"]),
        f0_std_st=float(doc["f0_std_st"]),
        ref_log_amp=float(doc["ref_log_amp"]),
        f1_med_hz=float(doc["f1_med_hz"]),
        f2_med_hz=float(doc["f2_med_hz"]),
        f3_med_hz=float(doc["f3_med_hz"]),
        mel_mean=np.asarray(doc["mel_mean"], dtype=np.float64),
        mel_std=np.asarray(doc["mel_std"], dtype=np.float64),
        mel_anc12_res=np.asarray(doc["mel_anc12_res"], dtype=np.float64),
        bap_mean=np.asarray(doc["bap_mean"], dtype=np.float64),
        uv_mel_mean=np.asarray(doc["uv_mel_mean"], dtype=np.float64),
    )


def _build_one_anchor_task(
    task: tuple[str, dict[str, Any], list[dict[str, Any]], str, str, bool],
) -> tuple[str, dict[str, Any], int, bool, float]:
    """Worker-safe single-anchor builder (coupled cache + FLAC clone profile + fingerprint)."""
    anc, spec, anc_recs, raw_dir_s, out_dir_s, force = task
    raw_dir = Path(raw_dir_s)
    out_dir = Path(out_dir_s)
    f0_hint = float(spec.get("f0_med_hz", 140.0 if spec.get("gender") == "male" else 220.0))
    npz_p = out_dir / f"{anc}_coupled_n150.npz"
    meta_p = out_dir / f"{anc}_coupled_n150.json"
    prof_p = out_dir / f"{anc}_clone_profile.json"
    existed = npz_p.is_file() and meta_p.is_file()

    t0 = time.perf_counter()
    build_coupled_cache_for_target(
        anc,
        anc_recs,
        f5_dir=raw_dir,
        f0_hint=f0_hint,
        out_dir=out_dir,
        max_utts=150,
        workers=1,
        force=force,
        log=lambda *a, **kw: None,
    )
    if force or not prof_p.is_file():
        wav_paths = [raw_dir / str(r["wav"]) for r in anc_recs if (raw_dir / str(r["wav"])).is_file()]
        pick = [wav_paths[int(j)] for j in np.linspace(0, len(wav_paths) - 1, min(12, len(wav_paths)), dtype=int)]
        waves = [_read_24k_pcm(p)[0] for p in pick]
        prof = extract_clone_profile(waves, name=f"anc75_{anc}", profile_id=f"anc75_{anc}", orig_sr_hint=SR)
        _save_anchor_profile(prof, prof_p)

    bk = CoupledBank(npz_p)
    fp = extract_anchor_fingerprint(anc, bk)
    return anc, _fp_to_dict(fp, str(spec["gender"])), int(len(bk.mel64)), (existed and not force), time.perf_counter() - t0


def build_anchors75_cache(
    *,
    raw_dir: Path = DEFAULT_ANCHORS_RAW_DIR,
    out_dir: Path = P3B_ANCHORS75_DIR,
    workers: int = 16,
    force: bool = False,
    limit: int | None = None,
    log=print,
) -> dict[str, Any]:
    """Build 7-bin coupled Mel64 caches, clone profiles, and speaker index for all 75 anchors."""
    mf = read_json(raw_dir / "manifest.json")
    anchors_meta: dict[str, Any] = mf["anchors"]
    recs_by_anc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mf["records"]:
        recs_by_anc[str(r["anchor"])].append(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    anc_names = list(anchors_meta.keys())
    if limit is not None:
        anc_names = anc_names[: int(limit)]

    tasks = [
        (anc, anchors_meta[anc], recs_by_anc[anc], str(raw_dir), str(out_dir), bool(force))
        for anc in anc_names
    ]

    t_all = time.perf_counter()
    index_docs: dict[str, dict[str, Any]] = {}
    built_now = 0
    reused = 0
    n_tot = len(tasks)
    log(f"[P9-P2-Build] Starting {n_tot} anchors with {workers} parallel anchor workers...", flush=True)

    if int(workers) > 1 and n_tot > 1:
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
            futs = [ex.submit(_build_one_anchor_task, t) for t in tasks]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                anc, fp_doc, n_tok, was_reused, dt = fut.result()
                index_docs[anc] = fp_doc
                if was_reused:
                    reused += 1
                else:
                    built_now += 1
                if (done_i % 5 == 0) or done_i == 1 or done_i == n_tot:
                    elapsed = time.perf_counter() - t_all
                    eta_s = (n_tot - done_i) * (elapsed / max(1, done_i))
                    log(
                        f"[P9-P2-Build {done_i}/{n_tot} {anc} ({fp_doc['gender']})] "
                        f"f0={fp_doc['f0_med_hz']:.1f}Hz tok={n_tok} wall={dt:.1f}s "
                        f"elapsed={elapsed/60:.1f}m eta={eta_s/60:.1f}m",
                        flush=True,
                    )
    else:
        for done_i, t in enumerate(tasks, start=1):
            anc, fp_doc, n_tok, was_reused, dt = _build_one_anchor_task(t)
            index_docs[anc] = fp_doc
            if was_reused:
                reused += 1
            else:
                built_now += 1
            log(
                f"[P9-P2-Build {done_i}/{n_tot} {anc} ({fp_doc['gender']})] "
                f"f0={fp_doc['f0_med_hz']:.1f}Hz tok={n_tok} wall={dt:.1f}s",
                flush=True,
            )

    # Preserve canonical anchor order in saved index
    ordered_docs = {nm: index_docs[nm] for nm in anc_names if nm in index_docs}
    summary = {
        "schema": "pybot-p9-anchors75-index-v1",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "n_anchors": len(ordered_docs),
        "n_male": sum(1 for d in ordered_docs.values() if d["gender"] == "male"),
        "n_female": sum(1 for d in ordered_docs.values() if d["gender"] == "female"),
        "built_now": built_now,
        "reused": reused,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "anchors": ordered_docs,
    }
    write_json(out_dir / "anchors75_index.json", summary)
    log(
        f"[P9-P2-Build-Done] n_anchors={summary['n_anchors']} "
        f"(male={summary['n_male']}, female={summary['n_female']}) "
        f"built={built_now} reused={reused} wall={summary['wall_s']:.1f}s",
        flush=True,
    )
    return summary


def _select_balanced_subset(
    index_docs: dict[str, dict[str, Any]],
    k_total: int,
) -> list[str]:
    """Deterministically pick K anchors evenly stratified across male & female F0 quartiles."""
    if k_total >= len(index_docs):
        return list(index_docs.keys())
    males = sorted((nm for nm, d in index_docs.items() if d["gender"] == "male"), key=lambda x: index_docs[x]["f0_med_hz"])
    fems = sorted((nm for nm, d in index_docs.items() if d["gender"] == "female"), key=lambda x: index_docs[x]["f0_med_hz"])
    k_m = min(len(males), (k_total + 1) // 2)
    k_f = min(len(fems), k_total - k_m)
    m_pick = [males[int(j)] for j in np.linspace(0, len(males) - 1, k_m, dtype=int)] if k_m > 0 else []
    f_pick = [fems[int(j)] for j in np.linspace(0, len(fems) - 1, k_f, dtype=int)] if k_f > 0 else []
    return m_pick + f_pick


def _anchor_src_stats(anc: str, bk: CoupledBank, fp: SpeakerFingerprint, prof: VoiceCloneProfile) -> dict[str, Any]:
    return build_subspace_src_stats(bk, fp, {"prof": prof}, f"anc75_{anc}")


def _run_p8_plus_mel64knn(
    bank: CoupledBank,
    txt: str,
    src_stats: dict[str, Any],
    tgt_fp: SpeakerFingerprint,
    base_phasor: np.ndarray | None,
    base_id: str,
    seed: int,
    *,
    strength: float = 0.90,
    knn_scale: float = 1.0,
) -> tuple[LarynxControl, np.ndarray | None, dict[str, float]]:
    assert tgt_fp.tgt_prof is not None
    raw, laid, _, _, _ = build_coupled_control(bank, txt, mode=COUPLED_MODE, seed=seed)
    cloned, eff_ph, _ = apply_clone_to_control(
        raw,
        src_stats["prof"],
        tgt_fp.tgt_prof,
        strength=float(strength),
        clone_f0=True,
        clone_glottal=True,
        base_coherent_phasor=base_phasor,
    )
    ctrl_p8, phasor_p8, _, synth_kw = apply_zh_p8_full_pipeline(
        raw,
        cloned,
        laid,
        src_stats,
        tgt_fp.p7_data or {},
        tgt_fp.tgt_prof,
        eff_ph,
        strength=float(strength),
        clone_f0=True,
        clone_rate=False,
        base_id=base_id,
    )
    if knn_scale <= 0.0:
        return ctrl_p8, phasor_p8, synth_kw

    vm = np.asarray(ctrl_p8.voiced, dtype=bool) & (np.asarray(ctrl_p8.f0_hz, dtype=np.float64) > 45.0)
    log_env_out = np.asarray(ctrl_p8.log_env, dtype=np.float64).copy()
    bap_out = np.asarray(ctrl_p8.bap, dtype=np.float64).copy()
    if np.any(vm) and tgt_fp.voiced_mel64 is not None and len(tgt_fp.voiced_mel64) > 0:
        utt_ref = float(np.median(np.mean(log_env_out[vm, 1:257], axis=1)))
        mel_v = log_env_to_mel_dct(log_env_out[vm] - utt_ref, n_dim=N_MEL_DIM, sr=SR)
        m_knn, b_knn = _query_voiced_knn(mel_v, tgt_fp)
        sc = float(knn_scale)
        d_mel = np.zeros_like(mel_v)
        d_mel[:, 1:12] = (0.15 * sc) * (m_knn[:, 1:12] - mel_v[:, 1:12])
        d_mel[:, 12:48] = (0.50 * sc) * (m_knn[:, 12:48] - mel_v[:, 12:48])
        d_mel[:, 48:56] = (0.35 * sc) * (m_knn[:, 48:56] - mel_v[:, 48:56])
        d_mel_sm = _smooth_voiced_delta(d_mel, vm)
        log_env_out[vm] = np.clip(
            log_env_out[vm] + mel_dct_to_log_env(d_mel_sm, n_bins=N_BINS, sr=SR), -16.0, 6.0
        )
        b_mix = min(0.35, 0.30 * sc)
        bap_out[vm] = np.clip((1.0 - b_mix) * bap_out[vm] + b_mix * b_knn, 0.004, 0.995)
    ctrl_out = LarynxControl(f0_hz=ctrl_p8.f0_hz, voiced=ctrl_p8.voiced, log_env=log_env_out, bap=bap_out)
    return ctrl_out, phasor_p8, synth_kw


def run_scaling_eval(
    *,
    targets: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
    manifest_path: Path = MANIFEST_PATH,
    anchors_dir: Path = P3B_ANCHORS75_DIR,
    out_tag: str = "p9_phase2_scaling_fast",
    skip_asr: bool = False,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    """Evaluate K=15/30/75 anchor scaling & residual strength sweep across all 10 P9 targets."""
    mf = read_json(manifest_path)
    all_targets = mf["targets"]
    sel_targets = list(targets) if targets else list(all_targets.keys())
    sel_arms = list(arms) if arms else list(DEFAULT_SCALING_ARMS)
    dev10, _ = load_p6_zh_eval_texts()

    idx_doc = read_json(anchors_dir / "anchors75_index.json")
    anc_docs: dict[str, dict[str, Any]] = idx_doc["anchors"]
    anc_fps_all: dict[str, SpeakerFingerprint] = {nm: _fp_from_dict(d) for nm, d in anc_docs.items()}

    # Zero-leakage assertion against all 10 P9 targets
    overlap = set(anc_fps_all.keys()) & set(all_targets.keys())
    assert not overlap, f"Anchor leakage detected: {overlap}"

    pool_by_k = {
        15: _select_balanced_subset(anc_docs, 15),
        30: _select_balanced_subset(anc_docs, 30),
        75: list(anc_docs.keys()),
    }

    bank_cache: dict[str, CoupledBank] = {}
    prof_cache: dict[str, VoiceCloneProfile] = {}

    def _get_bank(nm: str) -> CoupledBank:
        if nm not in bank_cache:
            bank_cache[nm] = CoupledBank(anchors_dir / f"{nm}_coupled_n150.npz")
        return bank_cache[nm]

    def _get_prof(nm: str) -> VoiceCloneProfile:
        if nm not in prof_cache:
            prof_cache[nm] = _load_anchor_profile(anchors_dir / f"{nm}_clone_profile.json")
        return prof_cache[nm]

    rig = _ScoringRig(load_asr=not skip_asr, asr_cache_path=OUT_ROOT / "ladder_asr_cache.json")
    per_target: dict[str, dict[str, Any]] = {}
    selection_log: dict[str, dict[str, Any]] = {}

    for tgt_name in sel_targets:
        td = all_targets[tgt_name]
        ref_ps = [Path(c["wav"]) for c in td["ref_tiers"]["30s"]["clips"]]
        tgt_fp = extract_target_fingerprint(tgt_name, ref_ps, need_p7=True)

        sel_info: dict[str, Any] = {"tgt_f0_hz": round(tgt_fp.f0_med_hz, 1)}
        chosen_by_k: dict[int, tuple[str, np.ndarray, list[str]]] = {}
        for k_val, pool_names in pool_by_k.items():
            pool_fps = [anc_fps_all[nm] for nm in pool_names]
            w_v3, nn1_i, sub_i = solve_anchor_weights_v3(tgt_fp, pool_fps)
            nn1_nm = pool_names[nn1_i]
            chosen_by_k[k_val] = (nn1_nm, w_v3, pool_names)
            order = np.argsort(-w_v3)[:3]
            top3 = [(pool_names[int(j)], round(float(w_v3[int(j)]), 3)) for j in order if float(w_v3[int(j)]) > 1e-4]
            sel_info[f"K{k_val}_nn1"] = f"{nn1_nm} ({anc_fps_all[nn1_nm].f0_med_hz:.1f}Hz)"
            if k_val == 75:
                sel_info["K75_top3"] = top3
                sel_info["K75_sub_base"] = pool_names[sub_i]
        selection_log[tgt_name] = sel_info
        log(
            f"[P9-P2] {tgt_name} (f0={tgt_fp.f0_med_hz:.1f}Hz): "
            f"K15->{sel_info['K15_nn1']} | K30->{sel_info['K30_nn1']} | "
            f"K75->{sel_info['K75_nn1']} | top3={sel_info.get('K75_top3')}",
            flush=True,
        )

        # Build subspace bank for K=75 top-3 blend if requested
        sub75_assets: tuple[CoupledBank, dict[str, Any], np.ndarray | None] | None = None
        if "S7_K75_sub_s60" in sel_arms:
            _, w75, names75 = chosen_by_k[75]
            top_idx = [int(j) for j in np.argsort(-w75)[:3] if float(w75[int(j)]) > 1e-4]
            top_names = [names75[j] for j in top_idx]
            w_top = np.asarray([float(w75[j]) for j in top_idx], dtype=np.float64)
            w_top /= max(1e-12, float(np.sum(w_top)))
            top_bks = [_get_bank(nm) for nm in top_names]
            top_fps = [anc_fps_all[nm] for nm in top_names]
            sub_fp = blend_fingerprints(top_fps, w_top)
            bk_sub = make_subspace_bank(top_bks[0], top_bks, w_top, sub_fp)
            base_prof = _get_prof(top_names[0])
            src_sub = build_subspace_src_stats(bk_sub, sub_fp, {"prof": base_prof}, f"sub75_{tgt_name}")
            sub75_assets = (bk_sub, src_sub, base_prof.reconstruct_coherent_phasor())

        arm_metrics: dict[str, dict[str, Any]] = {}
        for arm in sel_arms:
            items_arm: list[dict[str, Any]] = []
            if arm == "L6_p8_full":
                for uid, txt in dev10:
                    wp = OUT_ROOT / "ladder_wavs" / "L6" / "p8_full" / tgt_name / "30s" / f"{uid}.wav"
                    items_arm.append({"id": uid, "text": txt, "wav": str(wp)})
            elif arm == "Y3b_oracle_bank":
                for uid, txt in dev10:
                    wp = P3B_WAV_DIR / "Y3b_f0_hybrid70_varnorm" / tgt_name / f"{uid}.wav"
                    items_arm.append({"id": uid, "text": txt, "wav": str(wp)})
            elif arm == "B0_L3_base":
                for uid, txt in dev10:
                    wp = P3A_WAV_DIR / "B0_L3_base" / tgt_name / f"{uid}.wav"
                    if not wp.is_file():
                        wp = OUT_ROOT / "ladder_wavs" / "L3" / tgt_name / f"{uid}.wav"
                    items_arm.append({"id": uid, "text": txt, "wav": str(wp)})
            else:
                wav_dir = P2_WAV_DIR / tgt_name / arm
                wav_dir.mkdir(parents=True, exist_ok=True)
                for u_idx, (uid, txt) in enumerate(dev10):
                    wp = wav_dir / f"{uid}.wav"
                    if force or not wp.is_file():
                        seed = int(STUDIO_SEED) + u_idx
                        if arm == "S0_K75_donor_raw":
                            anc_nm = chosen_by_k[75][0]
                            bk = _get_bank(anc_nm)
                            prof = _get_prof(anc_nm)
                            ctrl, _, _, _, _ = build_coupled_control(bk, txt, mode=COUPLED_MODE, seed=seed)
                            pcm = synthesize_larynx_v2(
                                ctrl,
                                glottal_mode="dynamic_coherent",
                                coherent_phasor=prof.reconstruct_coherent_phasor(),
                                uv_level_boost_db=0.0,
                                seed=seed,
                            )
                        elif arm == "S7_K75_sub_s60":
                            assert sub75_assets is not None
                            bk_s, src_s, ph_s = sub75_assets
                            ctrl, ph_out, skw = _run_p8_plus_mel64knn(
                                bk_s, txt, src_s, tgt_fp, ph_s, str(td["policy"]), seed, strength=0.60, knn_scale=0.80
                            )
                            pcm = synthesize_larynx_v2(
                                ctrl,
                                glottal_mode="dynamic_coherent",
                                coherent_phasor=ph_out if ph_out is not None else tgt_fp.tgt_phasor,
                                uv_level_boost_db=0.35,
                                seed=seed,
                                **(skw or {}),
                            )
                        else:
                            cfg_map = {
                                "S1_K15_r10_s90": (15, 0.90, 1.00),
                                "S2_K30_r10_s90": (30, 0.90, 1.00),
                                "S3_K75_r10_s90": (75, 0.90, 1.00),
                                "S4_K75_r10_s70": (75, 0.70, 0.85),
                                "S5_K75_r10_s55": (75, 0.55, 0.70),
                                "S6_K75_r10_s40": (75, 0.40, 0.55),
                            }
                            k_val, st_val, knn_sc = cfg_map[arm]
                            anc_nm = chosen_by_k[k_val][0]
                            bk = _get_bank(anc_nm)
                            prof = _get_prof(anc_nm)
                            src_st = _anchor_src_stats(anc_nm, bk, anc_fps_all[anc_nm], prof)
                            ctrl, ph_out, skw = _run_p8_plus_mel64knn(
                                bk,
                                txt,
                                src_st,
                                tgt_fp,
                                prof.reconstruct_coherent_phasor(),
                                str(td["policy"]),
                                seed,
                                strength=st_val,
                                knn_scale=knn_sc,
                            )
                            pcm = synthesize_larynx_v2(
                                ctrl,
                                glottal_mode="dynamic_coherent",
                                coherent_phasor=ph_out if ph_out is not None else tgt_fp.tgt_phasor,
                                uv_level_boost_db=0.35,
                                seed=seed,
                                **(skw or {}),
                            )
                        _write_pcm24(wp, pcm)
                    items_arm.append({"id": uid, "text": txt, "wav": str(wp)})

            sc = rig.score_group(items=items_arm, ref_paths=ref_ps, run_asr=(not skip_asr))
            arm_metrics[arm] = {
                "ecapa": float(sc["ecapa_mean"]),
                "campp": float(sc["campplus_mean"]),
                "cer": float(sc["cer"]) if sc.get("cer") is not None else None,
            }

        per_target[tgt_name] = {"split": str(td["split"]), "arms": arm_metrics}
        s3 = arm_metrics.get("S3_K75_r10_s90", {})
        s4 = arm_metrics.get("S4_K75_r10_s70", {})
        s5 = arm_metrics.get("S5_K75_r10_s55", {})
        l6 = arm_metrics.get("L6_p8_full", {})
        log(
            f"  -> {tgt_name}: L6={l6.get('ecapa', 0):.4f}/{l6.get('campp', 0):.4f} | "
            f"K75_s90={s3.get('ecapa', 0):.4f}/{s3.get('campp', 0):.4f} | "
            f"K75_s70={s4.get('ecapa', 0):.4f}/{s4.get('campp', 0):.4f} | "
            f"K75_s55={s5.get('ecapa', 0):.4f}/{s5.get('campp', 0):.4f}",
            flush=True,
        )

    def _agg(arm_name: str, split_filter: str | None = None) -> dict[str, float | None]:
        rows = [
            v["arms"][arm_name]
            for v in per_target.values()
            if (split_filter is None or v["split"] == split_filter) and arm_name in v["arms"]
        ]
        if not rows:
            return {"ecapa": None, "campp": None, "cer": None}
        cers = [r["cer"] for r in rows if r.get("cer") is not None]
        return {
            "ecapa": float(np.mean([r["ecapa"] for r in rows])),
            "campp": float(np.mean([r["campp"] for r in rows])),
            "cer": float(np.mean(cers)) if cers else None,
        }

    summary = {
        "schema": "pybot-p9-phase2-scaling-v1",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "out_tag": out_tag,
        "skip_asr": bool(skip_asr),
        "targets": sel_targets,
        "arms": sel_arms,
        "selection_log": selection_log,
        "overall": {a: _agg(a, None) for a in sel_arms},
        "dev": {a: _agg(a, "dev") for a in sel_arms},
        "heldout": {a: _agg(a, "heldout") for a in sel_arms},
        "per_target": per_target,
    }

    GATE_DIR.mkdir(parents=True, exist_ok=True)
    json_out = GATE_DIR / f"{out_tag}.json"
    md_out = GATE_DIR / f"{out_tag}.md"
    write_json(json_out, summary)

    lines = [
        f"# Stage P9 Phase 2 — K=75 Multi-Anchor Route-B Scaling Gate (`{out_tag}`)",
        "",
        f"- Generated UTC: `{summary['built_utc']}`",
        f"- Zero-leakage pool: **75 AISHELL-3 F5 anchors** (`39 male + 36 female`, 0 overlap with all 10 P9 targets)",
        f"- ASR CER evaluated: `{not skip_asr}`",
        "",
        "## 1. Overall & Split Summary (10 P9 Targets: 5 dev + 5 heldout)",
        "",
        "| Arm | All ECAPA | All CAM++ | All CER | Dev ECAPA | Heldout ECAPA | Heldout CAM++ | Heldout CER |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in sel_arms:
        oa, da, ha = summary["overall"][a], summary["dev"][a], summary["heldout"][a]
        fmt = lambda v: f"{v:.4f}" if v is not None else "-"
        lines.append(
            f"| `{a}` | {fmt(oa['ecapa'])} | {fmt(oa['campp'])} | {fmt(oa['cer'])} | "
            f"{fmt(da['ecapa'])} | {fmt(ha['ecapa'])} | {fmt(ha['campp'])} | {fmt(ha['cer'])} |"
        )

    lines += ["", "## 2. Selected Anchors per Target (v3 Tilt-Invariant Descriptor)", ""]
    lines.append("| Target | Split | Target F0 | K=15 NN1 | K=30 NN1 | K=75 NN1 | K=75 Top-3 Weights |")
    lines.append("| --- | --- | ---: | --- | --- | --- | --- |")
    for t in sel_targets:
        sl = selection_log[t]
        lines.append(
            f"| `{t}` | {per_target[t]['split']} | {sl['tgt_f0_hz']:.1f} Hz | {sl['K15_nn1']} | "
            f"{sl['K30_nn1']} | {sl['K75_nn1']} | `{sl.get('K75_top3')}` |"
        )

    lines += ["", "## 3. Per-Target ECAPA / CAM++ Breakdown (Key Arms)", ""]
    key_arms = [a for a in ("L6_p8_full", "S0_K75_donor_raw", "S1_K15_r10_s90", "S2_K30_r10_s90", "S3_K75_r10_s90", "S4_K75_r10_s70", "S5_K75_r10_s55", "S7_K75_sub_s60") if a in sel_arms]
    lines.append("| Target | " + " | ".join(f"`{a}`" for a in key_arms) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in key_arms) + " |")
    for t in sel_targets:
        cells = []
        for a in key_arms:
            m = per_target[t]["arms"][a]
            c_str = f"{m['ecapa']:.4f}/{m['campp']:.4f}"
            if m.get("cer") is not None:
                c_str += f" ({m['cer']:.3f})"
            cells.append(c_str)
        lines.append(f"| `{t}` | " + " | ".join(cells) + " |")

    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[P9-P2-Done] Wrote {md_out} and {json_out}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 Phase 2: K=75 Anchor Builder & Scaling Gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-anchors")
    pb.add_argument("--raw-dir", type=Path, default=DEFAULT_ANCHORS_RAW_DIR)
    pb.add_argument("--out-dir", type=Path, default=P3B_ANCHORS75_DIR)
    pb.add_argument("--workers", type=int, default=16)
    pb.add_argument("--limit", type=int, default=None)
    pb.add_argument("--force", action="store_true")

    pe = sub.add_parser("eval-scaling")
    pe.add_argument("--targets", type=str, default=None)
    pe.add_argument("--arms", type=str, default=None)
    pe.add_argument("--anchors-dir", type=Path, default=P3B_ANCHORS75_DIR)
    pe.add_argument("--out-tag", type=str, default="p9_phase2_scaling_fast")
    pe.add_argument("--skip-asr", action="store_true")
    pe.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "build-anchors":
        build_anchors75_cache(
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            workers=args.workers,
            force=args.force,
            limit=args.limit,
        )
    else:
        tgts = [x.strip() for x in args.targets.split(",") if x.strip()] if args.targets else None
        arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
        run_scaling_eval(
            targets=tgts,
            arms=arms,
            anchors_dir=args.anchors_dir,
            out_tag=args.out_tag,
            skip_asr=args.skip_asr,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
