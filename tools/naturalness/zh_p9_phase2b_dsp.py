"""Stage P9 Phase 2B: Fix Anchor Synthesis-Domain `voiced_pool` + Pure 0.0 MB DSP Selector v4.

Strictly under `tools/naturalness/` (zero edits to runtime `exp_20_pybot_larynx/`).
Subcommands:
  - `build-src-pools`: Build synthesis-domain `{anc}_zh_profile.json` + `{anc}_zh_pool.npz`
    (fixing the `voiced_pool=None` / raw-domain `src_prof` bug) AND extract same-domain
    pure 0.0 MB DSP supervector features (`anchors75_dsp_v4.npz`) for all 75 anchors.
  - `bench-selectors`: Zero-leakage offline selector benchmark comparing pure 0.0 MB DSP
    selectors (whitened GMM-UBM / Mel64+delta supervector computed strictly on the 75-anchor
    population) against `v3` and `Oracle-Top1` on all 10 P9 targets.
  - `eval-p2b`: Full 10-target Phase 2B gate (ECAPA + CAM++ + CUDA Whisper CER) isolating
    (1) `voiced_pool` fix, (2) 0.0 MB DSP `v4` selector, and (3) `K=75` Oracle upper bound.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from numpy.fft import rfftfreq
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _dequantize_cep_int8,
    _populate_source_trueharm_fields,
    compute_canonical_voiced_coords,
    extract_clone_profile,
    extract_trueharm_f14_hz,
    load_voiced_pool,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
    save_voiced_pool,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.clone.zh_p7_runtime import _FREQS
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import _worker_init_threads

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
    build_coupled_control,
)
from .zh_p9_p3b_route_b_loo import (
    COUPLED_MODE,
    SpeakerFingerprint,
    extract_target_fingerprint,
    solve_anchor_weights_v3,
)
from .zh_p9_phase2_anchors import (
    DEFAULT_ANCHORS_RAW_DIR,
    P3B_ANCHORS75_DIR,
    _fp_from_dict,
    _load_anchor_profile,
    _run_p8_plus_mel64knn,
)

P2B_WAV_DIR = OUT_ROOT / "p2b_fixed_v4_wavs"
DSP_V4_NPZ = P3B_ANCHORS75_DIR / "anchors75_dsp_v4.npz"
DSP_V4_META = P3B_ANCHORS75_DIR / "anchors75_dsp_v4_meta.json"
ORACLE_EMB_CACHE = P3B_ANCHORS75_DIR / "anchors75_oracle_embs.npz"


def _rms_norm(w: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    arr = np.asarray(w, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    if rms < 1e-7:
        return arr
    target_rms = 10.0 ** (float(target_dbfs) / 20.0)
    out = arr * (target_rms / rms)
    pk = float(np.max(np.abs(out)))
    if pk > 0.98:
        out = out * (0.98 / pk)
    return out


def extract_dsp_v4_from_waves(waves: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
    """Extract same-domain 0.0 MB pure DSP speaker supervector from 24 kHz mono waveforms."""
    mel_v_list: list[np.ndarray] = []
    dmel_v_list: list[np.ndarray] = []
    bap_v_list: list[np.ndarray] = []
    f0_v_list: list[np.ndarray] = []
    mel_uv_list: list[np.ndarray] = []
    tot_frames = 0
    voiced_frames = 0

    for w in waves:
        arr = np.asarray(w, dtype=np.float64)
        if len(arr) < int(0.30 * SR):
            continue
        log_env, f0_hz, voi, bap = analyze_true_harmonic_env(arr, sr=SR, hop=HOP, n_fft=N_FFT)
        tot_frames += len(f0_hz)
        vm = np.asarray(voi, dtype=bool) & (np.asarray(f0_hz, dtype=np.float64) > 45.0)
        um = ~vm
        if np.any(vm):
            voiced_frames += int(np.sum(vm))
            env_v = np.asarray(log_env[vm], dtype=np.float64)
            ref_a = float(np.median(np.mean(env_v[:, 1:257], axis=1)))
            mel_v = log_env_to_mel_dct(env_v - ref_a, n_dim=N_MEL_DIM, sr=SR)
            mel_v_list.append(mel_v)
            if len(mel_v) >= 3:
                v_idx = np.flatnonzero(vm)
                contig = (v_idx[1:] == v_idx[:-1] + 1)
                if np.any(contig):
                    dmel_v_list.append((mel_v[1:] - mel_v[:-1])[contig, :32])
            bap_v_list.append(np.asarray(bap[vm], dtype=np.float64))
            f0_v_list.append(np.asarray(f0_hz[vm], dtype=np.float64))
        if np.any(um):
            env_u = np.asarray(log_env[um], dtype=np.float64)
            # Keep active unvoiced consonants (exclude near-silence)
            eng_u = np.mean(env_u[:, 1:257], axis=1)
            thr = float(np.percentile(eng_u, 55.0))
            act_u = eng_u >= thr
            if np.any(act_u):
                ref_u = float(np.median(eng_u[act_u]))
                mel_uv_list.append(log_env_to_mel_dct(env_u[act_u] - ref_u, n_dim=32, sr=SR))

    mel_v_all = np.concatenate(mel_v_list, axis=0) if mel_v_list else np.zeros((16, N_MEL_DIM), dtype=np.float64)
    dmel_all = np.concatenate(dmel_v_list, axis=0) if dmel_v_list else np.zeros((8, 32), dtype=np.float64)
    bap_v_all = np.concatenate(bap_v_list, axis=0) if bap_v_list else np.full((16, N_BAP), 0.15, dtype=np.float64)
    f0_v_all = np.concatenate(f0_v_list, axis=0) if f0_v_list else np.full(16, 150.0, dtype=np.float64)
    mel_uv_all = np.concatenate(mel_uv_list, axis=0) if mel_uv_list else np.zeros((8, 32), dtype=np.float64)

    f0_med_hz = float(np.median(f0_v_all))
    f0_st = 12.0 * np.log2(np.maximum(f0_v_all, 45.0) / max(f0_med_hz, 45.0))
    f0_std_st = float(np.std(f0_st))
    vfr = float(voiced_frames) / float(max(1, tot_frames))

    mel_mean = np.mean(mel_v_all, axis=0)
    mel_std = np.maximum(np.std(mel_v_all, axis=0), 0.05)
    mel_q25 = np.percentile(mel_v_all, 25.0, axis=0)
    mel_q75 = np.percentile(mel_v_all, 75.0, axis=0)
    dmel_std = np.maximum(np.std(dmel_all, axis=0), 0.02)
    bap_mean = np.median(bap_v_all, axis=0)
    bap_std = np.std(bap_v_all, axis=0)
    uv_mel_mean = np.median(mel_uv_all, axis=0)

    # Canonical 12-anchor UBM supervector + F1-F4 formants
    n_sub = min(len(mel_v_all), 2000)
    sub_idx = np.linspace(0, len(mel_v_all) - 1, n_sub, dtype=np.int32)
    m_sub = mel_v_all[sub_idx]
    env_sub = mel_dct_to_log_env(m_sub, n_bins=N_BINS, sr=SR)
    f14 = extract_trueharm_f14_hz(env_sub, f0_med_hz)
    f1 = float(f14[0]) if len(f14) >= 1 else 480.0
    f2 = float(f14[1]) if len(f14) >= 2 else 1850.0
    f3 = float(f14[2]) if len(f14) >= 3 else 2900.0
    f4 = float(f14[3]) if len(f14) >= 4 else 3800.0

    env_norm = normalize_env_shared_band(env_sub, _FREQS)
    z_raw = compute_canonical_voiced_coords(env_norm, _FREQS, f1, f2, f3)
    z = (z_raw - np.mean(z_raw, axis=0, keepdims=True)) / np.maximum(np.std(z_raw, axis=0, keepdims=True), 1e-4)
    w12 = voiced_anchor_weights(z, tau=1.15)
    mel_anc12 = np.zeros((12, 32), dtype=np.float64)
    for a_i in range(12):
        ws = float(np.sum(w12[:, a_i]))
        mel_anc12[a_i] = (w12[:, a_i] @ m_sub[:, :32]) / ws if ws >= 5.0 else mel_mean[:32]
    mel_anc12_res = mel_anc12 - mel_mean[None, :32]

    # Normalized spectral envelope (band-normalized log_env -> mel48) — eliminates mic tilt!
    mel_norm48 = log_env_to_mel_dct(env_norm, n_dim=48, sr=SR)
    mel_norm_mean = np.mean(mel_norm48, axis=0)
    mel_norm_std = np.maximum(np.std(mel_norm48, axis=0), 0.05)
    mel_norm_anc12 = np.zeros((12, 32), dtype=np.float64)
    for a_i in range(12):
        ws = float(np.sum(w12[:, a_i]))
        mel_norm_anc12[a_i] = (w12[:, a_i] @ mel_norm48[:, :32]) / ws if ws >= 5.0 else mel_norm_mean[:32]

    return {
        "scalars": np.array([f0_med_hz, f0_std_st, f1, f2, f3, f4, vfr], dtype=np.float64),
        "mel_mean": mel_mean.astype(np.float64),
        "mel_std": mel_std.astype(np.float64),
        "mel_q25": mel_q25.astype(np.float64),
        "mel_q75": mel_q75.astype(np.float64),
        "dmel_std": dmel_std.astype(np.float64),
        "bap_mean": bap_mean.astype(np.float64),
        "bap_std": bap_std.astype(np.float64),
        "uv_mel_mean": uv_mel_mean.astype(np.float64),
        "mel_anc12": mel_anc12.astype(np.float64),
        "mel_anc12_res": mel_anc12_res.astype(np.float64),
        "mel_norm_mean": mel_norm_mean.astype(np.float64),
        "mel_norm_std": mel_norm_std.astype(np.float64),
        "mel_norm_anc12": mel_norm_anc12.astype(np.float64),
    }


def _build_src_pool_and_dsp_task(
    task: tuple[str, list[str], list[str], str, str, bool],
) -> tuple[str, dict[str, np.ndarray], int, float]:
    """Worker task: build synthesis-domain `_zh_profile.json` + `_zh_pool.npz` AND DSP v4 features."""
    anc, cal_texts, flac_paths_s, anchors_dir_s, raw_dir_s, force = task
    anchors_dir = Path(anchors_dir_s)
    prof_p = anchors_dir / f"{anc}_zh_profile.json"
    pool_p = anchors_dir / f"{anc}_zh_pool.npz"
    dsp_p = anchors_dir / f"{anc}_dsp_v4.npz"

    t0 = time.perf_counter()
    pool_frames = 0
    if force or not prof_p.is_file() or not pool_p.is_file():
        bk = CoupledBank(anchors_dir / f"{anc}_coupled_n150.npz")
        dry_prof = _load_anchor_profile(anchors_dir / f"{anc}_clone_profile.json")
        coh = dry_prof.reconstruct_coherent_phasor()
        freqs = rfftfreq(N_FFT, 1.0 / SR)
        waves, ctrl_envs, ctrl_baps, ctrl_f0s, ctrl_vidxs = [], [], [], [], []
        for idx_u, raw_txt in enumerate(cal_texts):
            seed = 9600 + idx_u
            ctrl, _, _, _, _ = build_coupled_control(bk, raw_txt, mode=COUPLED_MODE, seed=seed)
            vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
            if np.any(vm):
                ctrl_envs.append(normalize_env_shared_band(np.asarray(ctrl.log_env[vm], dtype=np.float64), freqs))
                ctrl_baps.append(np.clip(np.asarray(ctrl.bap[vm], dtype=np.float64), 0.004, 0.985))
                ctrl_f0s.append(np.asarray(ctrl.f0_hz[vm], dtype=np.float64))
                ctrl_vidxs.append(np.flatnonzero(vm).astype(np.int32))
            wav = synthesize_larynx_v2(
                ctrl,
                glottal_mode="dynamic_coherent",
                coherent_phasor=coh,
                uv_level_boost_db=0.35,
                seed=seed,
            )
            waves.append(_rms_norm(wav, target_dbfs=-20.0))

        prof = extract_clone_profile(
            waves,
            name=f"P9_ANC75_{anc.upper()}_ZH_SOURCE",
            profile_id=f"p9_anc75_{anc}_zh",
            orig_sr_hint=SR,
            include_codebook=False,
        )
        prof = _populate_source_trueharm_fields(
            prof, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=32, ctrl_v_indices=ctrl_vidxs
        )
        prof = dc_replace(
            prof,
            glottal_phase_re=list(dry_prof.glottal_phase_re),
            glottal_phase_im=list(dry_prof.glottal_phase_im),
            glottal_phase_frames=int(dry_prof.glottal_phase_frames),
        )
        if prof.voiced_pool is None:
            raise RuntimeError(f"Failed to construct synthesis-domain voiced_pool for {anc}")
        prof_p.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        save_voiced_pool(pool_p, prof.voiced_pool)
        pool_frames = int(len(prof.voiced_pool["next_idx"]))
    else:
        pl = load_voiced_pool(pool_p)
        pool_frames = int(len(pl["next_idx"])) if pl is not None else 0

    if force or not dsp_p.is_file():
        raw_waves = [_read_24k_pcm(Path(p))[0] for p in flac_paths_s]
        dsp_dict = extract_dsp_v4_from_waves(raw_waves)
        np.savez_compressed(dsp_p, **dsp_dict)
    else:
        with np.load(dsp_p, allow_pickle=False) as z:
            dsp_dict = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    return anc, dsp_dict, pool_frames, time.perf_counter() - t0


def build_all_src_pools_and_dsp(
    *,
    raw_dir: Path = DEFAULT_ANCHORS_RAW_DIR,
    anchors_dir: Path = P3B_ANCHORS75_DIR,
    workers: int = 16,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    """Build synthesis-domain `*_zh_profile.json` + `*_zh_pool.npz` and DSP v4 features for all 75 anchors."""
    mf = read_json(raw_dir / "manifest.json")
    anc_names = list(mf["anchors"].keys())
    recs_by_anc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mf["records"]:
        recs_by_anc[str(r["anchor"])].append(r)

    # Pick 12 diverse calibration texts from bank150 (ZERO overlap with dev10!)
    dev10, _ = load_p6_zh_eval_texts()
    dev_texts = {txt.strip() for _, txt in dev10}
    first_recs = recs_by_anc[anc_names[0]]
    cand_texts = [str(r["text"]).strip() for r in first_recs if str(r["text"]).strip() not in dev_texts]
    cal_idx = np.linspace(0, len(cand_texts) - 1, 12, dtype=int)
    cal_texts = [cand_texts[int(j)] for j in cal_idx]

    tasks = []
    for anc in anc_names:
        wav_ps = [str(raw_dir / str(r["wav"])) for r in recs_by_anc[anc] if (raw_dir / str(r["wav"])).is_file()]
        pick_idx = np.linspace(0, len(wav_ps) - 1, min(12, len(wav_ps)), dtype=int)
        pick_ps = [wav_ps[int(j)] for j in pick_idx]
        tasks.append((anc, cal_texts, pick_ps, str(anchors_dir), str(raw_dir), bool(force)))

    t_all = time.perf_counter()
    dsp_by_anc: dict[str, dict[str, np.ndarray]] = {}
    pool_counts: dict[str, int] = {}
    log(f"[P2B-PoolBuild] Building synthesis-domain voiced_pools + DSP v4 for {len(tasks)} anchors ({workers} workers)...", flush=True)

    with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
        futs = [ex.submit(_build_src_pool_and_dsp_task, t) for t in tasks]
        for done_i, fut in enumerate(as_completed(futs), start=1):
            anc, dsp_d, pf, dt = fut.result()
            dsp_by_anc[anc] = dsp_d
            pool_counts[anc] = pf
            if (done_i % 10 == 0) or done_i == 1 or done_i == len(tasks):
                elapsed = time.perf_counter() - t_all
                eta = (len(tasks) - done_i) * (elapsed / max(1, done_i))
                log(
                    f"[P2B-PoolBuild {done_i}/{len(tasks)} {anc}] pool_frames={pf} "
                    f"f0={dsp_d['scalars'][0]:.1f}Hz wall={dt:.1f}s elapsed={elapsed:.0f}s eta={eta:.0f}s",
                    flush=True,
                )

    # Save stacked population arrays strictly in canonical anchor order
    arrays_out: dict[str, np.ndarray] = {}
    sample_keys = list(dsp_by_anc[anc_names[0]].keys())
    for k in sample_keys:
        arrays_out[k] = np.stack([dsp_by_anc[nm][k] for nm in anc_names], axis=0)
    np.savez_compressed(DSP_V4_NPZ, **arrays_out)
    meta = {
        "schema": "pybot-p9-p2b-dsp-v4-v1",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "anchors": anc_names,
        "genders": {nm: str(mf["anchors"][nm]["gender"]) for nm in anc_names},
        "pool_frames_min": int(min(pool_counts.values())),
        "pool_frames_median": int(np.median(list(pool_counts.values()))),
        "wall_s": round(time.perf_counter() - t_all, 2),
    }
    write_json(DSP_V4_META, meta)
    log(
        f"[P2B-PoolBuild-Done] {len(anc_names)} pools (min_frames={meta['pool_frames_min']}, "
        f"med={meta['pool_frames_median']}) + DSP v4 saved in {meta['wall_s']:.1f}s",
        flush=True,
    )
    return meta


def _load_fixed_anchor_src_stats(anchors_dir: Path, anc: str) -> tuple[dict[str, Any], VoiceCloneProfile]:
    """Load synthesis-domain `{anc}_zh_profile.json` + `{anc}_zh_pool.npz` matching `zh_p9_ceiling_ladder`."""
    prof_p = anchors_dir / f"{anc}_zh_profile.json"
    pool_p = anchors_dir / f"{anc}_zh_pool.npz"
    src_prof = VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
    pool = load_voiced_pool(pool_p)
    assert pool is not None, f"Missing voiced_pool for {anc} at {pool_p}"
    src_prof.voiced_pool = pool
    mel48 = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
    env = normalize_env_shared_band(mel_dct_to_log_env(mel48, n_bins=N_BINS, sr=SR), _FREQS)
    src_stats = {
        "bank_name": f"anc75_{anc}",
        "env": env,
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }
    return src_stats, src_prof


def _dsp_supervector(feat: dict[str, np.ndarray], mode: str) -> np.ndarray:
    """Build pure 0.0 MB DSP speaker vector (zero neural weights)."""
    sc = feat["scalars"]  # [f0_med, f0_std, f1, f2, f3, f4, vfr]
    pitch_f = np.array([
        math.log2(max(float(sc[0]), 45.0) / 160.0),
        float(sc[1]) / 3.0,
        math.log2(max(float(sc[2]), 200.0) / 500.0),
        math.log2(max(float(sc[3]), 800.0) / 1800.0),
        math.log2(max(float(sc[4]), 1600.0) / 2800.0),
        math.log2(max(float(sc[5]), 2400.0) / 3800.0),
        float(sc[6]),
    ], dtype=np.float64)

    if mode == "v4a_norm_mel_stat":
        # Tilt-invariant band-normalized Mel48 mean + std + F0/F1-4 + BAP + delta-Mel std
        return np.concatenate([
            2.5 * pitch_f,
            feat["mel_norm_mean"][1:40],
            0.8 * feat["mel_norm_std"][1:40],
            0.6 * feat["dmel_std"][1:24],
            1.5 * feat["bap_mean"][:6],
            0.8 * feat["bap_std"][:6],
            0.35 * feat["uv_mel_mean"][1:20],
        ])
    if mode == "v4b_norm_ubm12":
        # Full 12-anchor band-normalized UBM supervector + global stats
        return np.concatenate([
            3.0 * pitch_f,
            1.5 * feat["mel_norm_mean"][1:40],
            1.0 * feat["mel_norm_std"][1:40],
            0.5 * feat["mel_norm_anc12"][:, 1:24].ravel(),
            0.7 * feat["dmel_std"][1:24],
            1.5 * feat["bap_mean"][:6],
            0.3 * feat["uv_mel_mean"][1:20],
        ])
    if mode == "v4c_raw_mel_ubm12":
        # High-cepstral (c2..c48) raw Mel + 12-anchor residuals + F0/F1-4 + BAP + delta
        return np.concatenate([
            3.0 * pitch_f,
            1.2 * feat["mel_mean"][2:48],
            1.0 * feat["mel_std"][2:48],
            0.45 * feat["mel_anc12_res"][:, 2:24].ravel(),
            0.7 * feat["dmel_std"][2:24],
            1.5 * feat["bap_mean"][:6],
            0.3 * feat["uv_mel_mean"][2:20],
        ])
    if mode == "v4d_hybrid_highcep":
        # Combine band-normalized global + high-quefrency vocal-tract detail (c3..c48) + UBM12
        return np.concatenate([
            3.5 * pitch_f,
            1.4 * feat["mel_norm_mean"][1:44],
            1.0 * feat["mel_norm_std"][1:44],
            0.8 * feat["mel_mean"][4:48],
            0.7 * feat["mel_std"][4:48],
            0.45 * feat["mel_norm_anc12"][:, 2:20].ravel(),
            0.8 * feat["dmel_std"][2:24],
            1.8 * feat["bap_mean"][:6],
            0.9 * feat["bap_std"][:6],
            0.35 * feat["uv_mel_mean"][2:20],
        ])
    raise ValueError(f"Unknown DSP v4 mode: {mode}")


def select_anchor_dsp_v4(
    tgt_feat: dict[str, np.ndarray],
    anc_names: Sequence[str],
    anc_feats: Sequence[dict[str, np.ndarray]],
    *,
    mode: str = "v4d_hybrid_highcep",
    whiten_reg: float = 0.35,
    f0_window_st: float = 6.0,
) -> tuple[int, np.ndarray]:
    """Pure 0.0 MB population-whitened cosine anchor selector (zero target leakage)."""
    tgt_f0 = float(tgt_feat["scalars"][0])
    tgt_is_fem = tgt_f0 >= 175.0
    same_side = [i for i, af in enumerate(anc_feats) if (float(af["scalars"][0]) >= 175.0) == tgt_is_fem]
    st_diffs = [abs(12.0 * math.log2(max(float(af["scalars"][0]), 45.0) / max(tgt_f0, 45.0))) for af in anc_feats]
    pool_idx = [i for i in same_side if st_diffs[i] <= f0_window_st]
    if len(pool_idx) < 4:
        pool_idx = same_side if same_side else list(range(len(anc_feats)))

    # Population Z-score + regularized PCA whitening STRICTLY over the 75-anchor pool (or same-gender pool)
    X_all = np.stack([_dsp_supervector(af, mode) for af in anc_feats], axis=0)
    mu = np.mean(X_all, axis=0)
    sd = np.maximum(np.std(X_all, axis=0), 1e-4)
    Z_all = (X_all - mu) / sd
    z_t = (_dsp_supervector(tgt_feat, mode) - mu) / sd

    if whiten_reg > 0.0:
        # Regularized SVD whitening: W = V diag(1 / sqrt(s^2/N + reg))
        u, s, vt = np.linalg.svd(Z_all, full_matrices=False)
        lam = (s * s) / float(max(1, len(Z_all) - 1))
        inv_sqrt = 1.0 / np.sqrt(lam + float(whiten_reg))
        Z_w = (Z_all @ vt.T) * inv_sqrt[None, :]
        zt_w = (z_t @ vt.T) * inv_sqrt
    else:
        Z_w = Z_all
        zt_w = z_t

    Z_w = Z_w / np.maximum(np.linalg.norm(Z_w, axis=1, keepdims=True), 1e-8)
    zt_w = zt_w / max(float(np.linalg.norm(zt_w)), 1e-8)

    sims = Z_w @ zt_w
    # Mild F0 proximity tie-breaker inside same-gender pool
    scores = np.full(len(anc_names), -1e9, dtype=np.float64)
    for i in pool_idx:
        scores[i] = float(sims[i]) - 0.015 * float(st_diffs[i])
    best_i = int(np.argmax(scores))
    return best_i, scores


def _load_or_build_oracle_embs(raw_dir: Path, anchors_dir: Path, log=print) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Cache ECAPA + CAM++ embeddings of all 75 anchors + 10 targets for fast offline selector benchmarks."""
    meta = read_json(DSP_V4_META)
    anc_names = list(meta["anchors"])
    mf = read_json(MANIFEST_PATH)["targets"]
    tgt_names = list(mf.keys())

    if ORACLE_EMB_CACHE.is_file():
        with np.load(ORACLE_EMB_CACHE, allow_pickle=False) as z:
            anc_e = np.asarray(z["anc_e"], dtype=np.float64)
            anc_c = np.asarray(z["anc_c"], dtype=np.float64)
            tgt_map = {t: (np.asarray(z[f"te_{t}"], dtype=np.float64), np.asarray(z[f"tc_{t}"], dtype=np.float64)) for t in tgt_names}
            return anc_names, anc_e, anc_c, tgt_map

    from tools.judge.judge_cli import JudgeModels

    log("[P2B-Bench] Computing & caching 75-anchor + 10-target ECAPA/CAM++ embeddings once...", flush=True)
    jm = JudgeModels(load_asr=False, sv2="campplus")

    def _emb_paths(paths: Sequence[Path]) -> tuple[np.ndarray, np.ndarray]:
        es, cs = [], []
        for p in paths:
            x, sr = sf.read(str(p), dtype="float32")
            if x.ndim == 2:
                x = x.mean(axis=1)
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype("float32")
            es.append(jm.embed(x))
            cs.append(jm.embed_sv2(x))
        e = np.mean(es, axis=0)
        e /= np.linalg.norm(e)
        c = np.mean(cs, axis=0)
        c /= np.linalg.norm(c)
        return e, c

    anc_e_l, anc_c_l = [], []
    for nm in anc_names:
        flacs = sorted((raw_dir / nm / "bank150").glob("*.flac"))[:6]
        e, c = _emb_paths(flacs)
        anc_e_l.append(e)
        anc_c_l.append(c)
    anc_e = np.stack(anc_e_l, axis=0)
    anc_c = np.stack(anc_c_l, axis=0)

    save_d: dict[str, np.ndarray] = {"anc_e": anc_e, "anc_c": anc_c}
    tgt_map = {}
    for t, td in mf.items():
        ref_ps = [Path(c["wav"]) for c in td["ref_tiers"]["30s"]["clips"]]
        te, tc = _emb_paths(ref_ps)
        save_d[f"te_{t}"] = te
        save_d[f"tc_{t}"] = tc
        tgt_map[t] = (te, tc)
    np.savez_compressed(ORACLE_EMB_CACHE, **save_d)
    return anc_names, anc_e, anc_c, tgt_map


def _load_anchor_dsp_v4_list() -> tuple[list[str], list[dict[str, np.ndarray]]]:
    meta = read_json(DSP_V4_META)
    anc_names = list(meta["anchors"])
    with np.load(DSP_V4_NPZ, allow_pickle=False) as z:
        keys = list(z.files)
        stacked = {k: np.asarray(z[k], dtype=np.float64) for k in keys}
    feats = [{k: stacked[k][i] for k in keys} for i in range(len(anc_names))]
    return anc_names, feats


def bench_selectors(raw_dir: Path = DEFAULT_ANCHORS_RAW_DIR, anchors_dir: Path = P3B_ANCHORS75_DIR, log=print) -> dict[str, Any]:
    """Compare pure 0.0 MB DSP v4 selectors against v3 and Oracle-Top1 across all 10 P9 targets."""
    anc_names, anc_e, anc_c, tgt_embs = _load_or_build_oracle_embs(raw_dir, anchors_dir, log=log)
    _, anc_feats = _load_anchor_dsp_v4_list()
    idx_doc = read_json(anchors_dir / "anchors75_index.json")["anchors"]
    anc_fps_v3 = [_fp_from_dict(idx_doc[nm]) for nm in anc_names]

    mf = read_json(MANIFEST_PATH)["targets"]
    tgt_names = list(mf.keys())
    tgt_dsp_feats: dict[str, dict[str, np.ndarray]] = {}
    tgt_fps_v3: dict[str, SpeakerFingerprint] = {}
    for t, td in mf.items():
        ref_ps = [Path(c["wav"]) for c in td["ref_tiers"]["30s"]["clips"]]
        tgt_dsp_feats[t] = extract_dsp_v4_from_waves([_read_24k_pcm(p)[0] for p in ref_ps])
        tgt_fps_v3[t] = extract_target_fingerprint(t, ref_ps, need_p7=False)

    configs: list[tuple[str, str, float]] = [
        ("v4a_zcos", "v4a_norm_mel_stat", 0.0),
        ("v4a_whiten035", "v4a_norm_mel_stat", 0.35),
        ("v4a_whiten100", "v4a_norm_mel_stat", 1.00),
        ("v4b_ubm12_zcos", "v4b_norm_ubm12", 0.0),
        ("v4b_ubm12_w050", "v4b_norm_ubm12", 0.50),
        ("v4c_raw_zcos", "v4c_raw_mel_ubm12", 0.0),
        ("v4c_raw_w050", "v4c_raw_mel_ubm12", 0.50),
        ("v4d_hyb_zcos", "v4d_hybrid_highcep", 0.0),
        ("v4d_hyb_w035", "v4d_hybrid_highcep", 0.35),
        ("v4d_hyb_w100", "v4d_hybrid_highcep", 1.00),
    ]

    # Baseline v3 & Oracle
    v3_picks, opt_picks = {}, {}
    v3_e, v3_c, opt_e, opt_c = [], [], [], []
    for t in tgt_names:
        te, tc = tgt_embs[t]
        _, vi, _ = solve_anchor_weights_v3(tgt_fps_v3[t], anc_fps_v3)
        v3_picks[t] = anc_names[vi]
        v3_e.append(float(te @ anc_e[vi]))
        v3_c.append(float(tc @ anc_c[vi]))
        oi = int(np.argmax(anc_e @ te))
        opt_picks[t] = anc_names[oi]
        opt_e.append(float(te @ anc_e[oi]))
        opt_c.append(float(tc @ anc_c[oi]))

    log(f"\n{'Selector':18s} | {'All E':6s} {'All C':6s} | {'7Real E':7s} {'7Real C':7s} | {'RegretE':7s}", flush=True)
    log("-" * 68, flush=True)
    real7 = [i for i, t in enumerate(tgt_names) if t not in ("welt", "sparkle", "neuvillette")]
    log(
        f"{'v3_handcrafted':18s} | {np.mean(v3_e):.4f} {np.mean(v3_c):.4f} | "
        f"{np.mean([v3_e[i] for i in real7]):.4f}  {np.mean([v3_c[i] for i in real7]):.4f}  | "
        f"{np.mean(opt_e) - np.mean(v3_e):+.4f}",
        flush=True,
    )

    best_cfg = None
    best_score = -1e9
    results: dict[str, Any] = {}
    for label, mode, reg in configs:
        es, cs, picks = [], [], {}
        for t in tgt_names:
            te, tc = tgt_embs[t]
            bi, _ = select_anchor_dsp_v4(tgt_dsp_feats[t], anc_names, anc_feats, mode=mode, whiten_reg=reg)
            picks[t] = anc_names[bi]
            es.append(float(te @ anc_e[bi]))
            cs.append(float(tc @ anc_c[bi]))
        me, mc = float(np.mean(es)), float(np.mean(cs))
        r7e, r7c = float(np.mean([es[i] for i in real7])), float(np.mean([cs[i] for i in real7]))
        log(f"{label:18s} | {me:.4f} {mc:.4f} | {r7e:.4f}  {r7c:.4f}  | {np.mean(opt_e) - me:+.4f}", flush=True)
        results[label] = {"mode": mode, "whiten_reg": reg, "ecapa": me, "campp": mc, "real7_ecapa": r7e, "picks": picks}
        comb = me + 0.5 * mc
        if comb > best_score:
            best_score = comb
            best_cfg = (label, mode, reg, picks)

    log(
        f"{'Oracle_Top1_K75':18s} | {np.mean(opt_e):.4f} {np.mean(opt_c):.4f} | "
        f"{np.mean([opt_e[i] for i in real7]):.4f}  {np.mean([opt_c[i] for i in real7]):.4f}  | +0.0000",
        flush=True,
    )
    assert best_cfg is not None
    log(f"\n[Best 0.0 MB DSP v4] {best_cfg[0]} (mode={best_cfg[1]}, reg={best_cfg[2]}):", flush=True)
    for t in tgt_names:
        te, tc = tgt_embs[t]
        p_nm = best_cfg[3][t]
        p_i = anc_names.index(p_nm)
        o_nm = opt_picks[t]
        o_i = anc_names.index(o_nm)
        log(
            f"  {t:13s}: v4->{p_nm} ({te @ anc_e[p_i]:.3f}/{tc @ anc_c[p_i]:.3f}) | "
            f"oracle->{o_nm} ({te @ anc_e[o_i]:.3f}/{tc @ anc_c[o_i]:.3f})",
            flush=True,
        )
    return {"best": best_cfg[0], "results": results, "oracle_picks": opt_picks}


def run_p2b_eval(
    *,
    v4_mode: str = "v4d_hybrid_highcep",
    v4_reg: float = 0.35,
    raw_dir: Path = DEFAULT_ANCHORS_RAW_DIR,
    anchors_dir: Path = P3B_ANCHORS75_DIR,
    out_tag: str = "p9_phase2b_fixed_pool_v4",
    skip_asr: bool = False,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run full 10-target Phase 2B gate isolating fixed voiced_pool, DSP v4 selector, and Oracle K=75."""
    mf = read_json(MANIFEST_PATH)["targets"]
    sel_targets = list(mf.keys())
    dev10, _ = load_p6_zh_eval_texts()

    anc_names, anc_e, anc_c, tgt_embs = _load_or_build_oracle_embs(raw_dir, anchors_dir, log=log)
    _, anc_feats = _load_anchor_dsp_v4_list()
    idx_doc = read_json(anchors_dir / "anchors75_index.json")["anchors"]
    anc_fps_v3 = [_fp_from_dict(idx_doc[nm]) for nm in anc_names]

    arms = [
        "L6_p8_full",
        "P2B_v3_fixpool_s90",
        "P2B_v3_fixpool_s70",
        "P2B_v4_dsp0mb_s90",
        "P2B_v4_dsp0mb_s70",
        "P2B_v4_dsp0mb_s55",
        "P2B_oracle_k75_s90",
        "P2B_oracle_k75_s70",
        "Y3b_oracle_bank",
        "B0_L3_base",
    ]

    bank_cache: dict[str, CoupledBank] = {}
    src_cache: dict[str, tuple[dict[str, Any], VoiceCloneProfile]] = {}

    def _get_bank(nm: str) -> CoupledBank:
        if nm not in bank_cache:
            bank_cache[nm] = CoupledBank(anchors_dir / f"{nm}_coupled_n150.npz")
        return bank_cache[nm]

    def _get_src(nm: str) -> tuple[dict[str, Any], VoiceCloneProfile]:
        if nm not in src_cache:
            src_cache[nm] = _load_fixed_anchor_src_stats(anchors_dir, nm)
        return src_cache[nm]

    rig = _ScoringRig(load_asr=not skip_asr, asr_cache_path=OUT_ROOT / "ladder_asr_cache.json")
    per_target: dict[str, dict[str, Any]] = {}
    picks_log: dict[str, dict[str, str]] = {}

    for tgt_name in sel_targets:
        td = mf[tgt_name]
        ref_ps = [Path(c["wav"]) for c in td["ref_tiers"]["30s"]["clips"]]
        tgt_fp = extract_target_fingerprint(tgt_name, ref_ps, need_p7=True)
        tgt_dsp = extract_dsp_v4_from_waves([_read_24k_pcm(p)[0] for p in ref_ps])

        _, v3_i, _ = solve_anchor_weights_v3(tgt_fp, anc_fps_v3)
        v4_i, _ = select_anchor_dsp_v4(tgt_dsp, anc_names, anc_feats, mode=v4_mode, whiten_reg=v4_reg)
        te, _ = tgt_embs[tgt_name]
        opt_i = int(np.argmax(anc_e @ te))

        picks = {"v3": anc_names[v3_i], "v4": anc_names[v4_i], "oracle": anc_names[opt_i]}
        picks_log[tgt_name] = picks
        log(f"[P2B] {tgt_name}: v3->{picks['v3']} | v4->{picks['v4']} | oracle->{picks['oracle']}", flush=True)

        arm_metrics: dict[str, dict[str, Any]] = {}
        for arm in arms:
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
                cfg_map = {
                    "P2B_v3_fixpool_s90": ("v3", 0.90, 1.00),
                    "P2B_v3_fixpool_s70": ("v3", 0.70, 0.85),
                    "P2B_v4_dsp0mb_s90": ("v4", 0.90, 1.00),
                    "P2B_v4_dsp0mb_s70": ("v4", 0.70, 0.85),
                    "P2B_v4_dsp0mb_s55": ("v4", 0.55, 0.70),
                    "P2B_oracle_k75_s90": ("oracle", 0.90, 1.00),
                    "P2B_oracle_k75_s70": ("oracle", 0.70, 0.85),
                }
                pk_key, st_val, knn_sc = cfg_map[arm]
                anc_nm = picks[pk_key]
                bk = _get_bank(anc_nm)
                src_st, src_prof = _get_src(anc_nm)
                base_ph = src_prof.reconstruct_coherent_phasor()
                wav_dir = P2B_WAV_DIR / tgt_name / arm
                wav_dir.mkdir(parents=True, exist_ok=True)
                for u_idx, (uid, txt) in enumerate(dev10):
                    wp = wav_dir / f"{uid}.wav"
                    if force or not wp.is_file():
                        seed = int(STUDIO_SEED) + u_idx
                        ctrl, ph_out, skw = _run_p8_plus_mel64knn(
                            bk,
                            txt,
                            src_st,
                            tgt_fp,
                            base_ph,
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
        l6 = arm_metrics["L6_p8_full"]
        v3f = arm_metrics["P2B_v3_fixpool_s90"]
        v4_90 = arm_metrics["P2B_v4_dsp0mb_s90"]
        opt_90 = arm_metrics["P2B_oracle_k75_s90"]
        log(
            f"  -> {tgt_name}: L6={l6['ecapa']:.4f}/{l6['campp']:.4f} | "
            f"v3_fix={v3f['ecapa']:.4f}/{v3f['campp']:.4f} | "
            f"v4_0mb={v4_90['ecapa']:.4f}/{v4_90['campp']:.4f} | "
            f"oracle={opt_90['ecapa']:.4f}/{opt_90['campp']:.4f}",
            flush=True,
        )

    def _agg(arm_name: str, subset: Sequence[str] | None = None) -> dict[str, float | None]:
        rows = [
            per_target[t]["arms"][arm_name]
            for t in (subset if subset is not None else sel_targets)
            if arm_name in per_target[t]["arms"]
        ]
        cers = [r["cer"] for r in rows if r.get("cer") is not None]
        return {
            "ecapa": float(np.mean([r["ecapa"] for r in rows])),
            "campp": float(np.mean([r["campp"] for r in rows])),
            "cer": float(np.mean(cers)) if cers else None,
        }

    held_names = [t for t in sel_targets if per_target[t]["split"] == "heldout"]
    real7_names = [t for t in sel_targets if t not in ("welt", "sparkle", "neuvillette")]
    summary = {
        "schema": "pybot-p9-phase2b-v1",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "v4_mode": v4_mode,
        "v4_reg": v4_reg,
        "picks": picks_log,
        "overall": {a: _agg(a) for a in arms},
        "heldout": {a: _agg(a, held_names) for a in arms},
        "real7": {a: _agg(a, real7_names) for a in arms},
        "per_target": per_target,
    }
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(GATE_DIR / f"{out_tag}.json", summary)

    lines = [
        f"# Stage P9 Phase 2B — Fixed Synthesis-Domain `voiced_pool` + Pure 0.0 MB DSP Selector v4 (`{out_tag}`)",
        "",
        f"- Generated UTC: `{summary['built_utc']}`",
        f"- DSP v4 config: `mode={v4_mode}`, `whiten_reg={v4_reg}` (strictly 0.0 MB neural weights, zero target leakage)",
        "",
        "## 1. Overall, Heldout, and 7-Real-Speaker Summary",
        "",
        "| Arm | All ECAPA | All CAM++ | All CER | Heldout ECAPA | Heldout CAM++ | Heldout CER | 7-Real ECAPA | 7-Real CER |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    fmt = lambda v: f"{v:.4f}" if v is not None else "-"
    for a in arms:
        oa, ha, ra = summary["overall"][a], summary["heldout"][a], summary["real7"][a]
        lines.append(
            f"| `{a}` | {fmt(oa['ecapa'])} | {fmt(oa['campp'])} | {fmt(oa['cer'])} | "
            f"{fmt(ha['ecapa'])} | {fmt(ha['campp'])} | {fmt(ha['cer'])} | "
            f"{fmt(ra['ecapa'])} | {fmt(ra['cer'])} |"
        )

    lines += ["", "## 2. Per-Target Breakdown (ECAPA/CAM++ (CER))", ""]
    key_arms = ["L6_p8_full", "P2B_v3_fixpool_s90", "P2B_v4_dsp0mb_s90", "P2B_v4_dsp0mb_s70", "P2B_oracle_k75_s90", "P2B_oracle_k75_s70"]
    lines.append("| Target | v3 / v4 / Oracle | " + " | ".join(f"`{a}`" for a in key_arms) + " |")
    lines.append("| --- | --- | " + " | ".join("---:" for _ in key_arms) + " |")
    for t in sel_targets:
        pk = picks_log[t]
        cells = []
        for a in key_arms:
            m = per_target[t]["arms"][a]
            s = f"{m['ecapa']:.4f}/{m['campp']:.4f}"
            if m.get("cer") is not None:
                s += f" ({m['cer']:.3f})"
            cells.append(s)
        lines.append(f"| `{t}` | `{pk['v3']}` / `{pk['v4']}` / `{pk['oracle']}` | " + " | ".join(cells) + " |")

    md_p = GATE_DIR / f"{out_tag}.md"
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[P2B-Done] Wrote {md_p}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 Phase 2B: Fixed voiced_pool + 0.0 MB DSP v4")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-src-pools")
    pb.add_argument("--workers", type=int, default=16)
    pb.add_argument("--force", action="store_true")

    sub.add_parser("bench-selectors")

    pe = sub.add_parser("eval-p2b")
    pe.add_argument("--v4-mode", type=str, default="v4d_hybrid_highcep")
    pe.add_argument("--v4-reg", type=float, default=0.35)
    pe.add_argument("--out-tag", type=str, default="p9_phase2b_fixed_pool_v4")
    pe.add_argument("--skip-asr", action="store_true")
    pe.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "build-src-pools":
        build_all_src_pools_and_dsp(workers=args.workers, force=args.force)
    elif args.cmd == "bench-selectors":
        bench_selectors()
    else:
        run_p2b_eval(
            v4_mode=args.v4_mode,
            v4_reg=args.v4_reg,
            out_tag=args.out_tag,
            skip_asr=args.skip_asr,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
