"""Build Unified Stage 16 Male Native 4-Language (`zh` + `en` + `ja` + `ko`) KB & Source Profiles.

Zero neural networks (0.0 MB ML weights). Strictly zero-leakage:
  - Anchor speaker: AISHELL-3 Northern baritone `SSB1863` (~141 Hz).
  - `zh`: AISHELL-3 `zh_male_broadcast` (6 spks, excl. `held30_ids`) + `zh_male_ssb0073` +
    `zh_male_ssb0139` (excl. `excluded_from_training`), 4F-PCHIP + LTAS aligned to `SSB1863`.
  - `en`: CMU-ARCTIC non-locked males (`aew`, `jmk`, `ksp`), hard-asserting exclusion of
    `bdl`, `rms`, and all `xling_v1.json` + `paired_timbre_arctic_v1` texts, GMM-HMM forced
    aligned and 4F-PCHIP + LTAS aligned to `SSB1863`.
  - `ja` / `ko`: Stage 1 male-register transition from `ja_jsut_train_tokens.pkl` and
    `ko_kss_train_tokens.pkl` (hard-asserting zero overlap with `ja_v1.json` / `ko_v1.json`
    heldout IDs; never touching JVNV M1/M2 or Zeroth test), tract+glottal aligned to
    `SSB1863` (~141 Hz male register).
  - Synthesis-domain source profiles & voiced pools: `male_s16_{zh,en,ja,ko}_profile.json`
    + `male_s16_{zh,en,ja,ko}_pool.npz` with `SSB1863` coherent phasor.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace as dc_replace
import io
import json
import math
from pathlib import Path
import pickle
import re
import sys
import time
from typing import Any

import numpy as np
from scipy.fft import rfftfreq
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge, _pack_protos, _pack_weights  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage7_male_broadcast import (  # noqa: E402
    ANCHOR_SPEAKER,
    BROADCAST_SPEAKERS,
    MANIFEST_PATH as BROADCAST_MANIFEST_PATH,
    _BROADCAST_STUDIO_EQ,
)
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of  # noqa: E402
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB  # noqa: E402
from exp_20_pybot_larynx.clone.adapter import _warp_log_env_3formant, apply_clone_to_control  # noqa: E402
from exp_20_pybot_larynx.clone.build_bdl_rms_split import CACHE as ARCTIC_CACHE  # noqa: E402
from exp_20_pybot_larynx.clone.paired_timbre_data import build_split as build_paired_timbre_split  # noqa: E402
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    VoiceCloneProfile,
    _populate_source_trueharm_fields,
    extract_clone_profile,
    normalize_env_shared_band,
    save_voiced_pool,
)
from exp_20_pybot_larynx.crossling.build_knowledge_en_stage10 import _build_medoid_table_en10, _filter_strict_indices  # noqa: E402
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2  # noqa: E402
from exp_20_pybot_larynx.multilingual.base_selector import (  # noqa: E402
    MALE_NATIVE_KB_PATH,
    MALE_NATIVE_SUMMARY_PATH,
    MULTILINGUAL_DIR,
    clear_base_router_cache,
)
from exp_20_pybot_larynx.multilingual.build_sf_native_multilingual_kb import (  # noqa: E402
    JA_SOURCE_PROFILE_PATH,
    JA_TRAIN_TOKENS_PATH,
    KO_SOURCE_PROFILE_PATH,
    KO_TRAIN_TOKENS_PATH,
    _bin_segment,
    _sanitize_bap_bins,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    D_ACOUSTIC_FEAT_M,
    MultilingualIPAKnowledge,
    N_BINS_M,
    N_COARSE_CEP_M,
    clear_sf_native_multilingual_cache,
    extract_multilingual_acoustic_features,
)
from exp_20_pybot_larynx.multilingual.schema import (  # noqa: E402
    classify_universal_art_class,
    lookup_ipa_info,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_v5_arch import crossling_frontend as cf  # noqa: E402
from exp_v8_clarity import en_utau_bank as v8_en  # noqa: E402
from exp_v10_g2p_and_align.landmark_aligner import score_token_purity  # noqa: E402
from exp_v11_align_gmm.gmm_hmm_aligner import (  # noqa: E402
    _align_with_trained_gmm,
    _train_and_align_gmm,
    _trim_utterance_active,
)
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm  # noqa: E402
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k  # noqa: E402

ARCTIC_MALE_SPEAKERS: tuple[str, ...] = ("aew", "jmk", "ksp")
EXTRA_ZH_MALE_DIRS: tuple[tuple[str, str], ...] = (
    ("SSB0073", "zh_male_ssb0073"),
    ("SSB0139", "zh_male_ssb0139"),
)
LOCKED_SPEAKERS_BASE: frozenset[str] = frozenset({
    "ascend_17",
    "ascend_2",
    "bdl",
    "rms",
    "sparkle",
    "f1",
    "f2",
    "m1",
    "m2",
    "121",
    "147",
    "104",
    "118",
    "ssb0502",
})
_GLIDES_ZH = frozenset({"j", "w", "ɥ"})
_NASALS_ZH = frozenset({"n", "ŋ"})

EVAL_XLING_PATH = EXP_DIR / "eval_sets" / "xling_v1.json"
EVAL_JA_PATH = EXP_DIR / "eval_sets" / "ja_v1.json"
EVAL_KO_PATH = EXP_DIR / "eval_sets" / "ko_v1.json"
PAIRED_TIMBRE_SPLIT_PATH = EXP_DIR / "samples" / "paired_timbre" / "data" / "split.json"
BDL_RMS_SPLIT_PATH = EXP_DIR / "samples" / "bdl_rms_bilingual" / "split.json"
JSUT_PARQUET_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora\jsut_parquet")
KSS_PARQUET_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora\kss_parquet")


def _worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def normalize_en_text(text: str) -> str:
    """Canonical lowercase alphanumeric normalization matching `paired_timbre_data._norm`."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").casefold()))


@dataclass(frozen=True)
class LockedExclusions:
    """All locked speakers, utterance IDs, and texts excluded from training."""

    locked_speakers: frozenset[str]
    locked_en_texts_norm: frozenset[str]
    locked_zh_texts: frozenset[str]
    locked_ja_ids: frozenset[str]
    locked_ja_texts: frozenset[str]
    locked_ko_ids: frozenset[str]
    locked_ko_texts: frozenset[str]


def collect_locked_exclusions() -> LockedExclusions:
    """Load all locked speakers, IDs, and texts from frozen eval sets & paired_timbre."""
    speakers: set[str] = set(LOCKED_SPEAKERS_BASE)
    en_texts: set[str] = set()
    zh_texts: set[str] = set()
    ja_ids: set[str] = {f"BASIC5000_{i:04d}" for i in range(4901, 5001)}
    ja_texts: set[str] = set()
    ko_ids: set[str] = set()
    ko_texts: set[str] = set()

    if EVAL_XLING_PATH.is_file():
        xdoc = json.loads(EVAL_XLING_PATH.read_text(encoding="utf-8"))
        for t in xdoc.get("fixed_texts_zh", []):
            zh_texts.add(str(t).strip())
        for t in xdoc.get("fixed_texts_en", []):
            en_texts.add(normalize_en_text(t))
        for item in xdoc.get("sf_seam", {}).get("texts", []):
            txt = str(item.get("text") if isinstance(item, dict) else item).strip()
            if txt:
                zh_texts.add(txt)
                en_t = normalize_en_text(txt)
                if en_t:
                    en_texts.add(en_t)
        for spk, sdoc in xdoc.get("targets", {}).items():
            speakers.add(str(spk).strip().lower())
            if sdoc.get("speaker_id"):
                speakers.add(str(sdoc["speaker_id"]).strip().lower())
            for k in ("enroll_en", "heldout_real_en", "synth_texts_en"):
                for it in sdoc.get(k, []):
                    if isinstance(it, dict) and it.get("text"):
                        en_texts.add(normalize_en_text(it["text"]))
            for k in ("enroll_zh", "heldout_real_zh", "synth_texts_zh"):
                for it in sdoc.get(k, []):
                    if isinstance(it, dict) and it.get("text"):
                        zh_texts.add(str(it["text"]).strip())

    if PAIRED_TIMBRE_SPLIT_PATH.is_file():
        pt = json.loads(PAIRED_TIMBRE_SPLIT_PATH.read_text(encoding="utf-8"))
        for t in pt.get("texts", {}).values():
            en_texts.add(normalize_en_text(t))
    elif ARCTIC_CACHE.is_dir():
        pt = build_paired_timbre_split(ARCTIC_CACHE)
        for t in pt.get("texts", {}).values():
            en_texts.add(normalize_en_text(t))

    if BDL_RMS_SPLIT_PATH.is_file():
        br = json.loads(BDL_RMS_SPLIT_PATH.read_text(encoding="utf-8"))
        for k in ("enroll_texts", "test_texts"):
            for t in br.get(k, {}).values():
                en_texts.add(normalize_en_text(t))

    if EVAL_JA_PATH.is_file():
        jdoc = json.loads(EVAL_JA_PATH.read_text(encoding="utf-8"))
        ja_ids.update(str(x) for x in jdoc.get("excluded_train_ids", []))
        for u in jdoc.get("jsut_heldout", []):
            if u.get("id"):
                ja_ids.add(str(u["id"]))
            if u.get("text"):
                ja_texts.add(str(u["text"]).strip())
        for t in jdoc.get("xling_zh_to_ja", {}).get("texts_ja", []):
            ja_texts.add(str(t).strip())
        for t in jdoc.get("sf_ja_seam", {}).get("texts_zh_ja", []):
            ja_texts.add(str(t).strip())
        for k, mdoc in jdoc.get("multi_ja_targets", {}).items():
            speakers.add(str(k).strip().lower())
            if mdoc.get("speaker_id"):
                speakers.add(str(mdoc["speaker_id"]).strip().lower())
            for it in mdoc.get("test_sentences", []):
                if isinstance(it, dict) and it.get("text"):
                    ja_texts.add(str(it["text"]).strip())
            for t in mdoc.get("texts_ja", []):
                ja_texts.add(str(t).strip())

    if EVAL_KO_PATH.is_file():
        kdoc = json.loads(EVAL_KO_PATH.read_text(encoding="utf-8"))
        ko_ids.update(str(x) for x in kdoc.get("excluded_train_ids", []))
        for u in kdoc.get("kss_heldout", []):
            if u.get("id"):
                ko_ids.add(str(u["id"]))
            for tk in ("text", "expanded_text"):
                if u.get(tk):
                    ko_texts.add(str(u[tk]).strip())
        for t in kdoc.get("xling_zh_to_ko", {}).get("texts_ko", []):
            ko_texts.add(str(t).strip())
        for t in kdoc.get("sf_ko_seam", {}).get("texts_zh_ko", []):
            ko_texts.add(str(t).strip())
        for k, mdoc in kdoc.get("multi_ko_targets", {}).items():
            speakers.add(str(k).strip().lower())
            if mdoc.get("speaker_id"):
                speakers.add(str(mdoc["speaker_id"]).strip().lower())
            for it in mdoc.get("test_sentences", []):
                if isinstance(it, dict) and it.get("text"):
                    ko_texts.add(str(it["text"]).strip())
            for t in mdoc.get("texts_ko", []):
                ko_texts.add(str(t).strip())

    en_texts.discard("")
    zh_texts.discard("")
    ja_texts.discard("")
    ko_texts.discard("")
    return LockedExclusions(
        locked_speakers=frozenset(speakers),
        locked_en_texts_norm=frozenset(en_texts),
        locked_zh_texts=frozenset(zh_texts),
        locked_ja_ids=frozenset(ja_ids),
        locked_ja_texts=frozenset(ja_texts),
        locked_ko_ids=frozenset(ko_ids),
        locked_ko_texts=frozenset(ko_texts),
    )


def assert_zero_speaker_overlap(speakers: list[str] | tuple[str, ...], excl: LockedExclusions) -> None:
    """Hard-assert zero overlap between training speakers and locked speakers."""
    norm = {str(s).strip().lower() for s in speakers}
    overlap = norm & excl.locked_speakers
    if overlap:
        raise AssertionError(f"Zero-leakage violation: locked speakers present in training set: {sorted(overlap)}")


def _split_zh_final_frames(f_ipas: tuple[str, ...], n_fi: int) -> list[int]:
    """Allocate frame counts across 1, 2, or 3 IPA segments inside one Mandarin final."""
    if len(f_ipas) <= 1 or n_fi <= len(f_ipas):
        out = [1] * max(1, len(f_ipas))
        diff = n_fi - sum(out)
        if out:
            out[0] = max(1, out[0] + diff)
        return out
    if len(f_ipas) == 2:
        p0, p1 = f_ipas
        if p0 in _GLIDES_ZH:
            g = max(2, min(n_fi - 2, int(round(0.24 * n_fi))))
            return [g, max(1, n_fi - g)]
        if p1 in _NASALS_ZH:
            c = max(2, min(n_fi - 2, int(round(0.38 * n_fi))))
            return [max(1, n_fi - c), c]
        off = max(2, min(n_fi - 2, int(round(0.42 * n_fi))))
        return [max(1, n_fi - off), off]
    g = max(1, int(round(0.20 * n_fi)))
    c = max(1, int(round(0.32 * n_fi)))
    while g + c > n_fi - 2 and (g > 1 or c > 1):
        if c > g and c > 1:
            c -= 1
        elif g > 1:
            g -= 1
        else:
            break
    return [g, max(1, n_fi - g - c), c]


def _extract_speaker_sample_stats_worker(args: tuple[str, list[np.ndarray], bool]) -> tuple[str, list[float], np.ndarray, float]:
    _worker_init()
    spk, waves_24k, apply_eq = args
    return (spk, *_extract_speaker_sample_stats(spk, waves_24k, apply_studio_eq=apply_eq))


def _extract_speaker_sample_stats(
    spk: str,
    waves_24k: list[np.ndarray],
    *,
    apply_studio_eq: bool = False,
) -> tuple[list[float], np.ndarray, float]:
    """Compute F1-4, voiced log_env matrix (with optional broadcast studio EQ), and median F0."""
    v_envs: list[np.ndarray] = []
    f0s: list[np.ndarray] = []
    for xa in waves_24k:
        log_env, f0_hz, voiced, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
        vm = voiced & (f0_hz > 45.0)
        if np.any(vm):
            env_v = log_env[vm]
            if apply_studio_eq:
                env_v = env_v + _BROADCAST_STUDIO_EQ[None, :]
            v_envs.append(env_v)
            f0s.append(f0_hz[vm])
    prof = extract_clone_profile(waves_24k, name=spk, profile_id=spk, orig_sr_hint=SR, include_codebook=False)
    envs_cat = np.concatenate(v_envs, axis=0)
    f0_med = float(np.median(np.concatenate(f0s))) if f0s else float(prof.f0_median_hz)
    return list(prof.true_f14_hz), envs_cat, f0_med


def _compute_alignment_to_anchor(
    anchor_stats: tuple[list[float], np.ndarray, float],
    twin_stats: dict[str, tuple[list[float], np.ndarray, float]],
    *,
    ratio_bounds: tuple[float, float] = (0.88, 1.12),
    eq_clip: tuple[float, float] = (-0.65, 0.65),
    restore_hf_above_7400: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray] | None], dict[str, np.ndarray | None], dict[str, Any]]:
    """Compute 4-formant PCHIP warp knots & smooth cepstral LTAS residual aligning each speaker -> Anchor."""
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    norm_band = (freqs >= 250.0) & (freqs <= 7200.0)
    ltas_band = (freqs >= 150.0) & (freqs <= 7200.0)

    anchor_f14, anchor_envs, anchor_f0 = anchor_stats
    anchor_norm_mean = np.mean(anchor_envs - np.mean(anchor_envs[:, norm_band], axis=1, keepdims=True), axis=0)

    warp_map: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    eq_map: dict[str, np.ndarray | None] = {}
    diag: dict[str, Any] = {}

    r_lo, r_hi = float(ratio_bounds[0]), float(ratio_bounds[1])
    for spk, (twin_f14, twin_envs, twin_f0) in sorted(twin_stats.items()):
        if len(anchor_f14) == 4 and len(twin_f14) == 4:
            src_f = np.array(twin_f14, dtype=np.float64)
            ratios = np.clip(np.asarray(anchor_f14, dtype=np.float64) / np.maximum(src_f, 100.0), r_lo, r_hi)
            dst_f = src_f * ratios
            src_knots = np.array([0.0, src_f[0], src_f[1], src_f[2], src_f[3], 7500.0, 12000.0], dtype=np.float64)
            out_knots = np.array([0.0, dst_f[0], dst_f[1], dst_f[2], dst_f[3], 7500.0, 12000.0], dtype=np.float64)
            if np.all(np.diff(src_knots) > 25.0) and np.all(np.diff(out_knots) > 25.0):
                warp_map[spk] = (out_knots, src_knots)
                warped_envs = _warp_log_env_3formant(twin_envs, out_knots, src_knots, sr=SR, n_fft=N_FFT)
            else:
                warp_map[spk] = None
                warped_envs = twin_envs
        else:
            warp_map[spk] = None
            warped_envs = twin_envs

        twin_norm_mean = np.mean(warped_envs - np.mean(warped_envs[:, norm_band], axis=1, keepdims=True), axis=0)
        raw_delta = (anchor_norm_mean - np.mean(anchor_norm_mean[ltas_band])) - (
            twin_norm_mean - np.mean(twin_norm_mean[ltas_band])
        )
        cep18 = log_env_to_cep(raw_delta[None, :], n_cep=18)
        sm = cep_to_log_env(cep18, n_bins=N_BINS)[0]
        taper_lo = np.clip((freqs - 80.0) / 80.0, 0.0, 1.0)
        if restore_hf_above_7400:
            # 16 kHz -> 24 kHz sources drop steeply above 7.5 kHz; gently match anchor HF slope
            hi_sm = cep_to_log_env(log_env_to_cep(raw_delta[None, :], n_cep=10), n_bins=N_BINS)[0]
            u_hf = np.clip((freqs - 7200.0) / 1400.0, 0.0, 1.0)
            w_hf = 0.5 * (1.0 - np.cos(math.pi * u_hf))
            lo_part = np.clip(sm, eq_clip[0], eq_clip[1])
            hi_part = np.clip(hi_sm, -0.85, 3.60)
            eq_delta = ((1.0 - w_hf) * lo_part + w_hf * hi_part) * taper_lo
        else:
            taper_hi = np.where(freqs > 8500.0, np.clip(1.0 - (freqs - 8500.0) / 2000.0, 0.0, 1.0), 1.0)
            eq_delta = np.clip(sm, eq_clip[0], eq_clip[1]) * taper_lo * taper_hi

        eq_map[spk] = eq_delta
        diag[spk] = {
            "f0_med_hz": round(twin_f0, 2),
            "f14_hz": [round(float(x), 1) for x in twin_f14],
            "eq_rms_np": round(float(np.sqrt(np.mean(eq_delta[ltas_band] ** 2))), 4),
        }

    return warp_map, eq_map, diag


def _worker_extract_zh_male_utt(task: tuple[Any, ...]) -> dict[str, Any]:
    """Extract 5-bin TrueHarmEnv IPA phone tokens for one male ZH utterance."""
    _worker_init()
    uid, spk, wav_path_str, trim_s, trim_e, syls, warp_knots, eq_delta, apply_bcast_eq = task
    x24_full = read_bznsyp_wav_24k(Path(wav_path_str))
    xa_raw = x24_full[trim_s:trim_e] if trim_e > trim_s + 240 else x24_full
    xa = _rms_norm(xa_raw, target_dbfs=-20.0)

    log_env, f0_hz, voiced, bap6 = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    n_fr = len(f0_hz)
    v_mask = voiced & (f0_hz > 50.0)
    if warp_knots is not None and np.any(v_mask):
        out_k, src_k = warp_knots
        log_env[v_mask] = _warp_log_env_3formant(log_env[v_mask], out_k, src_k, sr=SR, n_fft=N_FFT)
    if eq_delta is not None:
        if np.any(v_mask):
            log_env[v_mask] = log_env[v_mask] + eq_delta[None, :]
        if np.any(~v_mask):
            log_env[~v_mask] = log_env[~v_mask] + (0.5 * eq_delta)[None, :]
    if apply_bcast_eq:
        if np.any(v_mask):
            log_env[v_mask] = log_env[v_mask] + _BROADCAST_STUDIO_EQ[None, :]
        if np.any(~v_mask):
            log_env[~v_mask] = log_env[~v_mask] + (0.5 * _BROADCAST_STUDIO_EQ)[None, :]

    utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1))) if np.any(v_mask) else -4.6
    utt_f0_med = float(np.median(f0_hz[v_mask])) if np.any(v_mask) else 141.0
    cep64 = log_env_to_cep(log_env - utt_log_ref, n_cep=N_CEP)

    phones: list[dict[str, Any]] = []
    p_global = 0
    for si, (raw_o, raw_f, tone, start_fr, f_split, end_fr, pause_ms) in enumerate(syls):
        o, f = normalize_of(str(raw_o), str(raw_f))
        t_val = int(tone)
        t_val = t_val if 1 <= t_val <= 5 else 1
        a = max(0, min(n_fr - 1, int(start_fr)))
        b = max(a + 1, min(n_fr, int(end_fr)))
        o_ipas = cf.PINYIN_ONSET_TO_IPA.get(o, ()) if o else ()
        f_ipas = cf.PINYIN_FINAL_TO_IPA.get(f, ("ə",))

        syl_spans: list[tuple[str, int, int, bool]] = []
        if o_ipas and int(f_split) > 0 and (b - a) >= 2:
            sp = max(a + 1, min(b - 1, a + int(f_split)))
            syl_spans.append((o_ipas[0], a, sp, False))
            f_a = sp
        else:
            f_a = a

        n_fi = max(1, b - f_a)
        fi_alloc = _split_zh_final_frames(f_ipas, n_fi)
        cur = f_a
        for k_fi, (f_ipa, f_len) in enumerate(zip(f_ipas, fi_alloc)):
            if k_fi == len(f_ipas) - 1:
                fe = b
            else:
                fe = min(b, cur + max(1, int(f_len)))
            fs = min(cur, max(f_a, fe - 1))
            cur = fe
            if fe <= fs:
                fs = max(f_a, min(b - 1, fs))
                fe = min(b, fs + 1)
            is_v = f_ipa not in _GLIDES_ZH and f_ipa not in _NASALS_ZH
            syl_spans.append((f_ipa, fs, fe, is_v))

        n_sp = len(syl_spans)
        for p_k, (ipa_s, ps, pe, is_v) in enumerate(syl_spans):
            dur_ms = float(max(1, pe - ps) * 5.0)
            seg_w = xa[ps * HOP : min(len(xa), pe * HOP)]
            purity_ok, _reason, _pmet = score_token_purity(
                ipa_s, log_env[ps:pe], voiced[ps:pe], seg_w, sr=SR, hop=HOP
            )
            f0_seg = f0_hz[ps:pe]
            vm_seg = voiced[ps:pe] & (f0_seg > 45.0)
            if np.any(vm_seg):
                st_raw = 12.0 * np.log2(np.where(vm_seg, f0_seg, utt_f0_med) / utt_f0_med)
                if not np.all(vm_seg):
                    iv = np.where(vm_seg)[0]
                    st_raw = np.interp(np.arange(len(f0_seg)), iv, st_raw[iv])
                f0_st_5 = _bin_segment(st_raw, N_BINS_M).astype(np.float32)
                f0_med_st = float(np.median(12.0 * np.log2(f0_seg[vm_seg] / utt_f0_med)))
            else:
                f0_st_5 = np.zeros(N_BINS_M, dtype=np.float32)
                f0_med_st = 0.0

            p_after = float(pause_ms) if p_k == n_sp - 1 else 0.0
            phones.append({
                "utt_id": uid,
                "speaker": spk,
                "lang": "zh",
                "phone_idx": p_global,
                "ipa": ipa_s,
                "allophone": ipa_s,
                "stress": t_val,
                "is_func": False,
                "is_vowel": is_v,
                "word_idx": si,
                "word_n_phones": n_sp,
                "is_word_initial": (p_k == 0),
                "is_word_final": (p_k == n_sp - 1),
                "pause_after_ms": p_after,
                "same_word_prev": p_k > 0,
                "same_word_next": p_k + 1 < n_sp,
                "dur_ms": dur_ms,
                "f0_med_st": f0_med_st,
                "f0_st_5": f0_st_5,
                "purity_ok": bool(purity_ok),
                "cep_5": _bin_segment(cep64[ps:pe], N_BINS_M).astype(np.float16),
                "bap_5": _bin_segment(bap6[ps:pe], N_BINS_M).astype(np.float16),
                "vp_5": _bin_segment(voiced[ps:pe].astype(np.float64), N_BINS_M).astype(np.float16),
            })
            p_global += 1

    return {
        "uid": uid,
        "speaker": spk,
        "utt_log_ref": utt_log_ref,
        "utt_f0_med": utt_f0_med,
        "phones": phones,
    }


def _worker_analyze_arctic_utt(task: tuple[str, str, str, bytes]) -> dict[str, Any]:
    """Decode 16k->24k CMU-ARCTIC WAV, analyze TrueHarmEnv, and plan EN IPA phones."""
    _worker_init()
    uid, spk, text, wav_bytes = task
    x_raw, file_sr = sf.read(io.BytesIO(wav_bytes), dtype="float64")
    if x_raw.ndim > 1:
        x_raw = np.mean(x_raw, axis=1)
    if int(file_sr) != SR:
        if int(file_sr) == 16000:
            x_raw = resample_poly(x_raw, 3, 2)
        else:
            from fractions import Fraction
            fr = Fraction(SR, int(file_sr)).limit_denominator(100)
            x_raw = resample_poly(x_raw, fr.numerator, fr.denominator)
    x = _rms_norm(x_raw, target_dbfs=-20.0)
    s0, s1 = v8_en._trim_active_span(x, sr=SR)
    xa = x[s0:s1]

    log_env_full, f0_full, voiced_full, bap6_full = analyze_true_harmonic_env(
        xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
    )
    from exp_v6_vocoder import vocoder as v6_voc
    feats_pre = v6_voc.VocoderFeatures(
        f0_hz=f0_full,
        voiced=voiced_full,
        log_env=log_env_full,
        bap=bap6_full[:, :5],
        sr=SR,
        hop_samples=HOP,
        n_samples=len(xa),
        n_fft=N_FFT,
    )
    cs, ce, cf0, cf1 = _trim_utterance_active(xa, feats_pre, sr=SR, hop=HOP)
    xa_t = xa[cs:ce]
    log_env = log_env_full[cf0:cf1]
    f0_hz = f0_full[cf0:cf1]
    voiced = voiced_full[cf0:cf1]
    bap6 = bap6_full[cf0:cf1]
    feats = v6_voc.VocoderFeatures(
        f0_hz=f0_hz,
        voiced=voiced,
        log_env=log_env,
        bap=bap6[:, :5],
        sr=SR,
        hop_samples=HOP,
        n_samples=len(xa_t),
        n_fft=N_FFT,
    )
    plan = plan_en_v2(text)
    phones_plan = list(plan.get("phones") or [])
    ipas = [str(p["ipa"]) for p in phones_plan]
    return {
        "id": uid,
        "speaker": spk,
        "text": text,
        "wav": xa_t.astype(np.float32),
        "feats": feats,
        "bap6": bap6.astype(np.float16),
        "ipas": ipas,
        "plan_phones": phones_plan,
    }


def _align_and_extract_en_speaker(
    args: tuple[
        str,
        list[dict[str, Any]],
        tuple[np.ndarray, np.ndarray] | None,
        np.ndarray | None,
    ],
) -> list[list[dict[str, Any]]]:
    """Train 4-EM GMM-HMM strictly per EN speaker, warp->SSB1863, and extract EN phone tokens."""
    _worker_init()
    spk, recs, warp_knots, eq_delta = args
    gmm, bounds_map = _train_and_align_gmm(recs, n_em=4, sr=SR, hop=HOP)
    del gmm

    utt_tokens_list: list[list[dict[str, Any]]] = []
    for rec in recs:
        uid = rec["id"]
        wav = rec["wav"].astype(np.float64)
        feats = rec["feats"]
        log_env = feats.log_env.copy()
        f0_hz = feats.f0_hz
        voiced = feats.voiced
        bap6 = rec["bap6"].astype(np.float64)
        n_fr = len(log_env)
        v_mask = voiced & (f0_hz > 45.0)

        if warp_knots is not None and np.any(v_mask):
            out_k, src_k = warp_knots
            log_env[v_mask] = _warp_log_env_3formant(log_env[v_mask], out_k, src_k, sr=SR, n_fft=N_FFT)
        if eq_delta is not None:
            if np.any(v_mask):
                log_env[v_mask] = log_env[v_mask] + eq_delta[None, :]
            if np.any(~v_mask):
                log_env[~v_mask] = log_env[~v_mask] + (0.5 * eq_delta)[None, :]

        utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1))) if np.any(v_mask) else -4.6
        utt_f0_med = max(50.0, float(np.median(f0_hz[v_mask]))) if np.any(v_mask) else 115.0
        cep64 = log_env_to_cep(log_env - utt_log_ref, n_cep=N_CEP)

        phones_plan = rec["plan_phones"]
        bounds = bounds_map[uid]
        n_p = len(phones_plan)
        if len(bounds) != n_p:
            continue

        toks: list[dict[str, Any]] = []
        for i, (ph, (ps, _pm, pe)) in enumerate(zip(phones_plan, bounds)):
            ps_i = max(0, min(n_fr - 1, int(ps)))
            pe_i = max(ps_i + 1, min(n_fr, int(pe)))
            ipa = str(ph["ipa"])
            allo = str(ph["allophone"])
            seg_w = wav[ps_i * HOP : min(len(wav), pe_i * HOP)]
            dur_ms = float((pe_i - ps_i) * HOP * 1000.0 / SR)
            purity_ok, _reason, _pmet = score_token_purity(
                ipa, log_env[ps_i:pe_i], voiced[ps_i:pe_i], seg_w, sr=SR, hop=HOP
            )

            prev_ph = phones_plan[i - 1] if i > 0 else None
            next_ph = phones_plan[i + 1] if i + 1 < n_p else None
            p_prev = float(prev_ph["pause_after_ms"]) if prev_ph is not None else 999.0
            p_after = 999.0 if next_ph is None else float(ph["pause_after_ms"])
            prev_pk = "sil" if (prev_ph is None or p_prev >= 25.0) else f"en:{prev_ph.get('allophone') or prev_ph.get('ipa')}"
            next_pk = "sil" if (next_ph is None or p_after >= 25.0) else f"en:{next_ph.get('allophone') or next_ph.get('ipa')}"
            prev_c = classify_universal_art_class(prev_pk)
            next_c = classify_universal_art_class(next_pk)

            f0_seg = f0_hz[ps_i:pe_i]
            vm_seg = voiced[ps_i:pe_i] & (f0_seg > 45.0)
            if np.any(vm_seg):
                st_raw = 12.0 * np.log2(np.where(vm_seg, f0_seg, utt_f0_med) / utt_f0_med)
                if not np.all(vm_seg):
                    iv = np.where(vm_seg)[0]
                    st_raw = np.interp(np.arange(len(f0_seg)), iv, st_raw[iv])
                f0_st_5 = _bin_segment(st_raw, N_BINS_M).astype(np.float32)
                f0_med_st = float(np.median(12.0 * np.log2(f0_seg[vm_seg] / utt_f0_med)))
            else:
                f0_st_5 = np.zeros(N_BINS_M, dtype=np.float32)
                f0_med_st = 0.0

            bap5 = _sanitize_bap_bins(ipa, _bin_segment(bap6[ps_i:pe_i], N_BINS_M), _bin_segment(voiced[ps_i:pe_i].astype(np.float64), N_BINS_M))
            toks.append({
                "utt_id": uid,
                "speaker": spk,
                "lang": "en",
                "phone_idx": int(ph["phone_idx"]),
                "ipa": ipa,
                "allophone": allo,
                "stress": ph["stress"],
                "is_func": bool(ph["is_func"]),
                "is_vowel": bool(ph["is_vowel"]),
                "word_idx": int(ph["word_idx"]),
                "word_n_phones": int(ph["word_n_phones"]),
                "is_word_initial": bool(ph["is_word_initial"]),
                "is_word_final": bool(ph["is_word_final"]),
                "pause_after_ms": p_after,
                "same_word_prev": bool(prev_ph is not None and p_prev < 20.0 and prev_ph["word_idx"] == ph["word_idx"]),
                "same_word_next": bool(next_ph is not None and p_after < 20.0 and next_ph["word_idx"] == ph["word_idx"]),
                "_prebuilt_prev_pk": prev_pk,
                "_prebuilt_next_pk": next_pk,
                "_prebuilt_pause_prev_ms": p_prev,
                "_prebuilt_pause_after_ms": p_after,
                "_prebuilt_prev_cls": prev_c,
                "_prebuilt_next_cls": next_c,
                "_prebuilt_pos_id": 0 if prev_c == 0 else (2 if next_c == 0 else 1),
                "dur_ms": dur_ms,
                "f0_med_st": f0_med_st,
                "f0_st_5": f0_st_5,
                "purity_ok": bool(purity_ok),
                "cep_5": _bin_segment(cep64[ps_i:pe_i], N_BINS_M).astype(np.float16),
                "bap_5": bap5.astype(np.float16),
                "vp_5": _bin_segment(voiced[ps_i:pe_i].astype(np.float64), N_BINS_M).astype(np.float16),
            })
        if toks:
            utt_tokens_list.append(toks)
    return utt_tokens_list


def _stratify_and_select_tokens(
    annotated: list[dict[str, Any]],
    *,
    lang: str,
    max_total_tokens: int,
    max_per_ctx: int,
) -> list[dict[str, Any]]:
    """Two-pass stratified selection (pure tokens first, then rescue rare triphone contexts)."""
    picked: list[dict[str, Any]] = []
    ctx_picked: Counter[str] = Counter()
    for purity_req in (True, False):
        for raw_t in annotated:
            if purity_req and not bool(raw_t.get("purity_ok", True)):
                continue
            base = str(raw_t.get("ipa", "")).strip()
            raw_allo = str(raw_t.get("allophone") or base).strip()
            allo_clean = strip_allophone_suffix(raw_allo)
            phone_str = f"{allo_clean}_coda" if raw_allo.endswith("_coda") else allo_clean
            pk = f"{lang}:{phone_str}"
            prev_c = int(raw_t["_prebuilt_prev_cls"])
            next_c = int(raw_t["_prebuilt_next_cls"])
            ptag = normalize_prosody_tag(lang, raw_t.get("stress"), base)
            ctx_k = f"{prev_c}|{pk}|{next_c}|{ptag}"

            cap_ctx = max_per_ctx if purity_req else 3
            if ctx_picked[ctx_k] >= cap_ctx:
                continue
            if len(picked) >= max_total_tokens:
                break
            ctx_picked[ctx_k] += 1
            picked.append(raw_t)
        if len(picked) >= max_total_tokens:
            break
    return picked


def _warp_female_tokens_to_male_register(
    *,
    lang: str,
    tokens_pkl_path: Path,
    src_profile_path: Path,
    male_target_prof: VoiceCloneProfile,
    male_ref_log_amp: float,
    target_zh_voiced_c0: float,
    excluded_utt_ids: frozenset[str],
    max_total_tokens: int,
    max_per_ctx: int,
) -> tuple[list[dict[str, Any]], float]:
    """Warp existing female-source JA/KO train tokens into male SSB1863 tract+glottal register."""
    if not tokens_pkl_path.is_file():
        raise FileNotFoundError(f"Missing {lang.upper()} train tokens: {tokens_pkl_path}")
    if not src_profile_path.is_file():
        raise FileNotFoundError(f"Missing {lang.upper()} source profile: {src_profile_path}")

    src_prof = VoiceCloneProfile.from_json(src_profile_path.read_text(encoding="utf-8"))
    with open(tokens_pkl_path, "rb") as f:
        tok_data = pickle.load(f)
    src_ref_amp = float(tok_data.get("ref_log_amp", -5.5))
    src_f0 = float(tok_data.get("speaker_f0_med_hz", src_prof.f0_median_hz or 220.0))

    by_utt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw_t in tok_data.get("tokens", []):
        uid = str(raw_t.get("utt_id", ""))
        if uid in excluded_utt_ids or (lang == "ja" and re.match(r"BASIC5000_(49(?:0[1-9]|[1-9]\d)|5000)$", uid)):
            raise AssertionError(f"Zero-leakage violation: heldout {lang.upper()} ID {uid} found in {tokens_pkl_path}")
        by_utt[uid].append(raw_t)

    annotated: list[dict[str, Any]] = []
    for _uid, utoks in by_utt.items():
        utoks.sort(key=lambda t: int(t.get("phone_idx", 0)))
        n_u = len(utoks)
        for idx_u, t in enumerate(utoks):
            base = str(t.get("ipa", "")).strip()
            if not base:
                continue
            prev_t = utoks[idx_u - 1] if idx_u > 0 else None
            next_t = utoks[idx_u + 1] if idx_u + 1 < n_u else None
            p_prev = max(
                float(t.get("pause_prev_ms", 0.0)),
                999.0 if prev_t is None else float(prev_t.get("pause_after_ms", 0.0)),
            )
            p_after = 999.0 if next_t is None else float(t.get("pause_after_ms", 0.0))

            prev_pk = "sil" if (prev_t is None or p_prev >= 25.0) else f"{lang}:{str(prev_t.get('allophone') or prev_t.get('ipa') or 'sil').strip()}"
            next_pk = "sil" if (next_t is None or p_after >= 25.0) else f"{lang}:{str(next_t.get('allophone') or next_t.get('ipa') or 'sil').strip()}"
            prev_c = classify_universal_art_class(prev_pk)
            next_c = classify_universal_art_class(next_pk)

            t_ann = dict(t)
            t_ann["lang"] = lang
            t_ann["_prebuilt_prev_pk"] = prev_pk
            t_ann["_prebuilt_next_pk"] = next_pk
            t_ann["_prebuilt_pause_prev_ms"] = p_prev
            t_ann["_prebuilt_pause_after_ms"] = p_after
            t_ann["_prebuilt_prev_cls"] = prev_c
            t_ann["_prebuilt_next_cls"] = next_c
            t_ann["_prebuilt_pos_id"] = 0 if prev_c == 0 else (2 if next_c == 0 else 1)
            t_ann["same_word_prev"] = bool(prev_t is not None and p_prev < 20.0 and prev_t.get("word_idx") == t.get("word_idx"))
            t_ann["same_word_next"] = bool(next_t is not None and p_after < 20.0 and next_t.get("word_idx") == t.get("word_idx"))
            annotated.append(t_ann)

    picked = _stratify_and_select_tokens(
        annotated, lang=lang, max_total_tokens=max_total_tokens, max_per_ctx=max_per_ctx
    )
    if not picked:
        return [], 0.0

    n_tok = len(picked)
    ceps = np.stack([np.asarray(t["cep_5"], dtype=np.float64) for t in picked], axis=0)
    baps = np.stack([np.asarray(t["bap_5"], dtype=np.float64) for t in picked], axis=0)
    vps = np.stack([np.asarray(t["vp_5"], dtype=np.float64) for t in picked], axis=0)
    ceps_flat = ceps.reshape(-1, N_CEP)
    flat_log_env = cep_to_log_env(ceps_flat, n_bins=N_BINS) + src_ref_amp
    flat_vp = vps.reshape(-1) >= 0.45
    flat_f0 = np.where(flat_vp, src_f0, 0.0)

    ctrl = LarynxControl(
        f0_hz=flat_f0,
        voiced=flat_vp,
        log_env=flat_log_env,
        bap=np.clip(baps.reshape(-1, N_BAP), 0.004, 0.995),
        glottal_tilt_db_per_oct=np.zeros(n_tok * N_BINS_M, dtype=np.float64),
        jitter_frac=np.full(n_tok * N_BINS_M, 0.0055, dtype=np.float64),
        shimmer_frac=np.full(n_tok * N_BINS_M, 0.025, dtype=np.float64),
        n_samples=n_tok * N_BINS_M * HOP,
        rd=np.ones(n_tok * N_BINS_M, dtype=np.float64),
    )
    # Use ceiling="baseline" with clone_f0=True so V3 3-formant PCHIP + 8-band chest +
    # OPE H1-H2 glottal shelf + 12-anchor manifold + BAP/HNR transfer map cleanly to SSB1863
    warped_ctrl, _, _ = apply_clone_to_control(
        ctrl,
        src_prof,
        male_target_prof,
        strength=0.92,
        clone_f0=True,
        clone_glottal=False,
        ceiling="baseline",
    )
    warped_flat = log_env_to_cep(warped_ctrl.log_env - male_ref_log_amp, n_cep=N_CEP)

    # Guard q8_24 spectral formant contrast
    orig_q = np.sqrt(np.sum(ceps_flat[:, 8:24] ** 2, axis=1) + 1e-12)
    warp_q = np.sqrt(np.sum(warped_flat[:, 8:24] ** 2, axis=1) + 1e-12)
    scale_q = np.where(flat_vp, np.clip(orig_q / warp_q, 0.96, 1.07), 1.0)
    warped_flat[:, 8:24] *= scale_q[:, None]

    # Align voiced vowel c0 level to male ZH voiced vowel median c0
    c0_shift = 0.0
    if np.any(flat_vp):
        v_vowel_mask = np.zeros(n_tok * N_BINS_M, dtype=bool)
        for k, tok in enumerate(picked):
            info = lookup_ipa_info(str(tok.get("ipa", "ə")))
            if info.manner in ("vowel", "diphthong"):
                v_vowel_mask[k * N_BINS_M : (k + 1) * N_BINS_M] = vps[k] >= 0.45
        ref_mask = v_vowel_mask if np.any(v_vowel_mask) else flat_vp
        cur_v_c0 = float(np.median(warped_flat[ref_mask, 0]))
        c0_shift = float(np.clip(float(target_zh_voiced_c0) - cur_v_c0, -12.0, 12.0))
        warped_flat[:, 0] += c0_shift

    warped_cep = warped_flat.reshape(n_tok, N_BINS_M, N_CEP)
    warped_bap = warped_ctrl.bap.reshape(n_tok, N_BINS_M, N_BAP)
    for k, tok in enumerate(picked):
        clean_bap = _sanitize_bap_bins(str(tok.get("ipa", "ə")), warped_bap[k], vps[k])
        tok["cep_5"] = warped_cep[k].astype(np.float16)
        tok["bap_5"] = clean_bap.astype(np.float16)
        tok["speaker"] = f"male_{lang}_warped"
    return picked, c0_shift


def _load_arctic_male_tasks(excl: LockedExclusions) -> tuple[dict[str, list[tuple[str, str, str, bytes]]], dict[str, list[str]]]:
    """Load non-locked CMU-ARCTIC male (`aew`, `jmk`, `ksp`) utterances with hard zero-leakage assertions."""
    import pyarrow.parquet as pq

    assert_zero_speaker_overlap(ARCTIC_MALE_SPEAKERS, excl)
    tasks_by_spk: dict[str, list[tuple[str, str, str, bytes]]] = {}
    texts_by_spk: dict[str, list[str]] = {}
    seen_texts_norm: set[str] = set()

    for spk in ARCTIC_MALE_SPEAKERS:
        assert spk not in ("bdl", "rms") and spk.lower() not in excl.locked_speakers
        pq_path = next(ARCTIC_CACHE.glob(f"{spk}-*.parquet"))
        rows = pq.ParquetFile(pq_path).read(columns=["file", "text", "audio"]).to_pylist()
        spk_tasks: list[tuple[str, str, str, bytes]] = []
        spk_texts: list[str] = []
        for r in rows:
            txt = str(r["text"]).strip()
            t_norm = normalize_en_text(txt)
            if not t_norm or t_norm in excl.locked_en_texts_norm:
                continue
            uid = Path(str(r["file"])).stem
            spk_tasks.append((uid, spk, txt, r["audio"]["bytes"]))
            if t_norm not in seen_texts_norm:
                spk_texts.append(txt)
                seen_texts_norm.add(t_norm)
        # Hard assertion: zero overlap with locked EN texts
        assert not ({normalize_en_text(t[2]) for t in spk_tasks} & excl.locked_en_texts_norm)
        tasks_by_spk[spk] = spk_tasks
        texts_by_spk[spk] = spk_texts
    return tasks_by_spk, texts_by_spk


def _load_male_profile_texts(
    excl: LockedExclusions,
    zh_train_utts: list[dict[str, Any]],
    en_texts: list[str],
    n_utts: int = 24,
) -> dict[str, list[str]]:
    """Collect 24 clean zero-leakage calibration texts per language for male_s16 source profiles."""
    import pyarrow.parquet as pq

    # ZH: from Anchor SSB1863 train utts
    zh_cands = [
        str(u.get("punct_text") or u.get("text") or "").strip()
        for u in zh_train_utts
        if u["speaker"] == ANCHOR_SPEAKER
        and str(u.get("text") or "").strip() not in excl.locked_zh_texts
        and len(str(u.get("text") or "").strip()) >= 8
    ]
    zh_step = max(1, len(zh_cands) // max(1, n_utts))
    zh_picked = zh_cands[::zh_step][:n_utts]

    # EN: from kept CMU-ARCTIC pool
    en_cands = [t for t in en_texts if len(t) >= 20 and normalize_en_text(t) not in excl.locked_en_texts_norm]
    en_step = max(1, len(en_cands) // max(1, n_utts))
    en_picked = en_cands[::en_step][:n_utts]

    # JA: strictly JSUT BASIC5000_0001..4800
    ja_cands: list[str] = []
    for shard in sorted(JSUT_PARQUET_DIR.glob("*.parquet")):
        tbl = pq.read_table(shard, columns=["audio", "transcription"])
        for a, raw_t in zip(tbl["audio"].to_pylist(), tbl["transcription"].to_pylist()):
            uid = Path(str((a or {}).get("path") or "")).stem
            if not uid or uid in excl.locked_ja_ids:
                continue
            if uid.startswith("BASIC5000_"):
                try:
                    if int(uid.split("_", 1)[1]) > 4800:
                        continue
                except ValueError:
                    continue
            txt = str(raw_t or "").strip()
            if len(txt) >= 8 and txt not in excl.locked_ja_texts:
                ja_cands.append(txt)
    ja_step = max(1, len(ja_cands) // max(1, n_utts))
    ja_picked = ja_cands[::ja_step][:n_utts]

    # KO: strictly KSS train excluding excluded_train_ids
    ko_cands: list[str] = []
    for shard in sorted(KSS_PARQUET_DIR.glob("*.parquet"))[:2]:
        m = re.search(r"(\d+)$", shard.stem)
        tag = m.group(1) if m else shard.stem
        tbl = pq.read_table(shard, columns=["original_script", "expanded_script"])
        for row_idx, (orig_t, exp_t) in enumerate(zip(tbl["original_script"].to_pylist(), tbl["expanded_script"].to_pylist())):
            uid = f"KSS_{tag}_{row_idx:04d}"
            if uid in excl.locked_ko_ids:
                continue
            txt = str(exp_t or orig_t or "").strip()
            if len(txt) >= 10 and re.search(r"[\uac00-\ud7af]", txt) and txt not in excl.locked_ko_texts:
                ko_cands.append(txt)
    ko_step = max(1, len(ko_cands) // max(1, n_utts))
    ko_picked = ko_cands[::ko_step][:n_utts]

    for k, lst in (("zh", zh_picked), ("en", en_picked), ("ja", ja_picked), ("ko", ko_picked)):
        if len(lst) < n_utts:
            raise RuntimeError(f"Insufficient {k} texts for male_s16 profile: {len(lst)} < {n_utts}")
    return {"zh": zh_picked, "en": en_picked, "ja": ja_picked, "ko": ko_picked}


def build_male_s16_source_profiles(
    *,
    kb_path: Path = MALE_NATIVE_KB_PATH,
    dry_prof: VoiceCloneProfile,
    texts_by_lang: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    """Build synthesis-domain `male_s16_{zh,en,ja,ko}_profile.json` + `_pool.npz` with coherent phasor."""
    from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance

    kb = MultilingualIPAKnowledge.load(kb_path)
    coh_male = dry_prof.reconstruct_coherent_phasor()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    report: dict[str, dict[str, Any]] = {}

    for lang_idx, lang in enumerate(("zh", "en", "ja", "ko")):
        waves: list[np.ndarray] = []
        ctrl_envs: list[np.ndarray] = []
        ctrl_baps: list[np.ndarray] = []
        ctrl_f0s: list[np.ndarray] = []
        ctrl_vidxs: list[np.ndarray] = []

        for idx_u, raw_txt in enumerate(texts_by_lang[lang]):
            tagged = f"[{lang}]{raw_txt}[/{lang}]" if lang in ("ja", "ko") else raw_txt
            seed = 9100 + lang_idx * 100 + idx_u
            ctrl, _ = build_multilingual_native_utterance(
                tagged,
                knowledge=kb,
                seam_params=None,
                seed=seed,
            )
            vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
            if np.any(vm):
                ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
                ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
                ctrl_f0s.append(ctrl.f0_hz[vm])
                ctrl_vidxs.append(np.flatnonzero(vm).astype(np.int32))
            wav = synthesize_larynx_v2(
                ctrl,
                glottal_mode="dynamic_coherent",
                coherent_phasor=coh_male,
                uv_level_boost_db=0.35,
                seed=seed,
            )
            waves.append(_rms_norm(wav, target_dbfs=-20.0))

        prof = extract_clone_profile(
            waves,
            name=f"MALE_S16_{lang.upper()}_SOURCE",
            profile_id=f"male_s16_{lang}",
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
            raise RuntimeError(f"Failed to construct voiced_pool for male_s16_{lang}")

        prof_p = MULTILINGUAL_DIR / f"male_s16_{lang}_profile.json"
        pool_p = MULTILINGUAL_DIR / f"male_s16_{lang}_pool.npz"
        prof_tmp = prof_p.with_suffix(".json.tmp")
        prof_tmp.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(prof_tmp, prof_p)
        save_voiced_pool(pool_p, prof.voiced_pool)

        report[lang] = {
            "profile_path": str(prof_p),
            "pool_path": str(pool_p),
            "f0_median_hz": prof.f0_median_hz,
            "true_f14_hz": prof.true_f14_hz,
            "glottal_phase_frames": prof.glottal_phase_frames,
            "pool_frames": int(len(prof.voiced_pool["next_idx"])),
        }
        print(
            f"[male_s16_{lang}] f0={prof.f0_median_hz:.2f}Hz, f14={prof.true_f14_hz}, "
            f"pool={len(prof.voiced_pool['next_idx'])}, phase_frames={prof.glottal_phase_frames}",
            flush=True,
        )
    return report


def build_male_multilingual_kb(
    *,
    out_path: Path | str = MALE_NATIVE_KB_PATH,
    summary_path: Path | str = MALE_NATIVE_SUMMARY_PATH,
    workers: int = 12,
    c_dim: int = N_COARSE_CEP_M,
    k_max: int = 6,
    max_en_tokens: int = 44000,
    max_ja_tokens: int = 42000,
    max_ko_tokens: int = 42000,
    include_extra_zh: bool = True,
    stage_cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build Stage 16 Male Native 4-Language (`zh` + `en` + `ja` + `ko`) KB + source profiles."""
    t0 = time.perf_counter()
    excl = collect_locked_exclusions()
    cache_root = Path(stage_cache_dir) if stage_cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    # 1. Load ZH broadcast manifest & optional SSB0073/SSB0139
    bcast_doc = json.loads(BROADCAST_MANIFEST_PATH.read_text(encoding="utf-8"))
    held30_set = set(str(x) for x in bcast_doc["held30_ids"])
    zh_speakers = list(BROADCAST_SPEAKERS)
    zh_train_utts: list[dict[str, Any]] = []
    for u in bcast_doc["utterances"]:
        if str(u["id"]) in held30_set:
            continue
        if str(u.get("text", "")).strip() in excl.locked_zh_texts:
            continue
        zh_train_utts.append(u)

    extra_zh_utts: list[dict[str, Any]] = []
    if include_extra_zh:
        for spk_id, folder in EXTRA_ZH_MALE_DIRS:
            d_dir = EXP_DIR / "crossling_data" / folder
            tag = folder.split("_")[-1]
            m_p = d_dir / f"manifest_{tag}.json"
            a_p = d_dir / f"alignments_{tag}.json"
            if not (m_p.is_file() and a_p.is_file()):
                continue
            zh_speakers.append(spk_id)
            m_doc = json.loads(m_p.read_text(encoding="utf-8"))
            a_doc = json.loads(a_p.read_text(encoding="utf-8"))
            excl_ids = set(str(x) for x in a_doc.get("excluded_from_training", []))
            wav_by_id = {str(u["id"]): str(u["path"]) for u in m_doc.get("utterances", [])}
            for uid, al_u in a_doc.get("zh_train", {}).items():
                if uid in excl_ids or uid in held30_set:
                    continue
                txt = str(al_u.get("text", "")).strip()
                if txt in excl.locked_zh_texts or uid not in wav_by_id:
                    continue
                extra_zh_utts.append({
                    "id": uid,
                    "speaker": spk_id,
                    "text": txt,
                    "path": wav_by_id[uid],
                    "trim_start_sample": int(al_u["trim_start_sample"]),
                    "trim_stop_sample": int(al_u["trim_stop_sample"]),
                    "syllables": al_u["syllables"],
                })

    assert_zero_speaker_overlap(zh_speakers, excl)
    all_zh_utts = zh_train_utts + extra_zh_utts
    assert not ({str(u["id"]) for u in all_zh_utts} & held30_set)
    assert not ({str(u.get("text", "")).strip() for u in all_zh_utts} & excl.locked_zh_texts)

    zh_cache_path = (cache_root / "zh_stage.pkl") if cache_root is not None else None
    if zh_cache_path is not None and zh_cache_path.is_file():
        with open(zh_cache_path, "rb") as f:
            zc = pickle.load(f)
        dry_prof = VoiceCloneProfile.from_dict(zc["dry_prof_dict"])
        anchor_stats = zc["anchor_stats"]
        zh_align_diag = zc["zh_align_diag"]
        zh_utt_lists = zc["zh_utt_lists"]
        speaker_f0_med_hz = float(zc["speaker_f0_med_hz"])
        ref_log_amp = float(zc["ref_log_amp"])
        target_zh_voiced_c0 = float(zc["target_zh_voiced_c0"])
        print(
            f"[Male-Stage16] Loaded cached ZH stage ({len(zh_utt_lists)} utts, f0={speaker_f0_med_hz:.2f} Hz)",
            flush=True,
        )
    else:
        # 2. Extract Anchor SSB1863 dry & target profiles
        anchor_utts = [u for u in zh_train_utts if u["speaker"] == ANCHOR_SPEAKER]
        pick_ix = np.linspace(0, len(anchor_utts) - 1, min(30, len(anchor_utts)), dtype=int)
        anchor_dry_waves: list[np.ndarray] = []
        for ix in pick_ix:
            u = anchor_utts[int(ix)]
            x_full = read_bznsyp_wav_24k(Path(u["path"]))
            ts, te = int(u["trim_start_sample"]), int(u["trim_stop_sample"])
            anchor_dry_waves.append(_rms_norm(x_full[ts:te] if te > ts + 240 else x_full, target_dbfs=-20.0))

        dry_prof = extract_clone_profile(
            anchor_dry_waves,
            name=f"{ANCHOR_SPEAKER}-Dry",
            profile_id=f"zh_male_{ANCHOR_SPEAKER.lower()}_dry",
            orig_sr_hint=SR,
            include_codebook=True,
        )
        anchor_stats = _extract_speaker_sample_stats(ANCHOR_SPEAKER, anchor_dry_waves, apply_studio_eq=True)
        print(
            f"[Male-Stage16] Anchor {ANCHOR_SPEAKER}: dry_f0={dry_prof.f0_median_hz:.2f} Hz, "
            f"studio_f0={anchor_stats[2]:.2f} Hz, f14={[round(x, 1) for x in anchor_stats[0]]}",
            flush=True,
        )

        # 3. Compute 4F-PCHIP + LTAS alignment for ZH twins -> Anchor SSB1863 (in parallel)
        zh_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for u in all_zh_utts:
            zh_by_spk[u["speaker"]].append(u)
        zh_stat_tasks: list[tuple[str, list[np.ndarray], bool]] = []
        for spk in sorted(zh_by_spk.keys()):
            if spk == ANCHOR_SPEAKER:
                continue
            u_list = zh_by_spk[spk]
            ixs = np.linspace(0, len(u_list) - 1, min(24, len(u_list)), dtype=int)
            waves = []
            for ix in ixs:
                u = u_list[int(ix)]
                x_full = read_bznsyp_wav_24k(Path(u["path"]))
                ts, te = int(u["trim_start_sample"]), int(u["trim_stop_sample"])
                waves.append(_rms_norm(x_full[ts:te] if te > ts + 240 else x_full, target_dbfs=-20.0))
            zh_stat_tasks.append((spk, waves, spk in BROADCAST_SPEAKERS))

        zh_twin_stats: dict[str, tuple[list[float], np.ndarray, float]] = {}
        with ProcessPoolExecutor(max_workers=min(len(zh_stat_tasks), workers), initializer=_worker_init) as ex:
            for spk_n, f14, envs_c, f0_m in ex.map(_extract_speaker_sample_stats_worker, zh_stat_tasks):
                zh_twin_stats[spk_n] = (f14, envs_c, f0_m)

        zh_warp_map, zh_eq_map, zh_align_diag = _compute_alignment_to_anchor(
            anchor_stats, zh_twin_stats, ratio_bounds=(0.88, 1.12), eq_clip=(-0.55, 0.55)
        )
        zh_warp_map[ANCHOR_SPEAKER] = None
        zh_eq_map[ANCHOR_SPEAKER] = None
        print(f"[Male-Stage16] ZH alignment diagnostics ({len(zh_by_spk)} spks): {json.dumps(zh_align_diag)}", flush=True)

        # 4. Extract ZH male IPA tokens in parallel
        zh_tasks = []
        for u in all_zh_utts:
            spk = u["speaker"]
            syls = [
                (
                    str(s["onset"]),
                    str(s["final"]),
                    int(s["tone"]),
                    int(s["syl_start"]),
                    int(s["f_split"]),
                    int(s["syl_end"]),
                    float(s.get("pause_after_ms", 0.0)),
                )
                for s in u["syllables"]
            ]
            if syls:
                zh_tasks.append((
                    str(u["id"]),
                    spk,
                    str(u["path"]),
                    int(u["trim_start_sample"]),
                    int(u["trim_stop_sample"]),
                    syls,
                    zh_warp_map.get(spk),
                    zh_eq_map.get(spk),
                    spk in BROADCAST_SPEAKERS,
                ))

        print(f"[Male-Stage16] Extracting ZH tokens across {len(zh_tasks)} train utts (workers={workers})...", flush=True)
        zh_utt_lists: list[list[dict[str, Any]]] = []
        anchor_log_refs: list[float] = []
        anchor_f0_meds: list[float] = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            for i, res in enumerate(ex.map(_worker_extract_zh_male_utt, zh_tasks, chunksize=24), 1):
                zh_utt_lists.append(res["phones"])
                if res["speaker"] == ANCHOR_SPEAKER:
                    anchor_log_refs.append(res["utt_log_ref"])
                    anchor_f0_meds.append(res["utt_f0_med"])
                if i % 800 == 0 or i == len(zh_tasks):
                    print(f"[Male-Stage16]   ZH {i}/{len(zh_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        speaker_f0_med_hz = float(np.median(anchor_f0_meds))
        ref_log_amp = float(np.median(anchor_log_refs))

        # Compute male ZH voiced vowel median c0 for cross-lingual loudness parity
        zh_v_c0: list[float] = []
        for plist in zh_utt_lists:
            for ph in plist:
                if ph["is_vowel"] and np.any(np.asarray(ph["vp_5"], dtype=np.float64) >= 0.45):
                    zh_v_c0.extend(np.asarray(ph["cep_5"], dtype=np.float64)[:, 0].tolist())
        target_zh_voiced_c0 = float(np.median(zh_v_c0)) if zh_v_c0 else 0.0
        print(f"[Male-Stage16] ZH anchor f0={speaker_f0_med_hz:.2f} Hz, ref_log_amp={ref_log_amp:.4f}, vowel_c0={target_zh_voiced_c0:.3f}", flush=True)
        if zh_cache_path is not None:
            tmp_zc = zh_cache_path.with_suffix(".pkl.tmp")
            with open(tmp_zc, "wb") as f:
                pickle.dump(
                    {
                        "dry_prof_dict": dry_prof.to_dict(),
                        "anchor_stats": anchor_stats,
                        "zh_align_diag": zh_align_diag,
                        "zh_utt_lists": zh_utt_lists,
                        "speaker_f0_med_hz": speaker_f0_med_hz,
                        "ref_log_amp": ref_log_amp,
                        "target_zh_voiced_c0": target_zh_voiced_c0,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp_zc, zh_cache_path)

    # 5. Load, align, and warp EN CMU-ARCTIC non-locked males (`aew`, `jmk`, `ksp`) -> SSB1863
    en_tasks_by_spk, en_texts_by_spk = _load_arctic_male_tasks(excl)
    en_cache_path = (cache_root / "en_stage.pkl") if cache_root is not None else None
    if en_cache_path is not None and en_cache_path.is_file():
        with open(en_cache_path, "rb") as f:
            ec = pickle.load(f)
        en_align_diag = ec["en_align_diag"]
        en_annotated = ec["en_annotated"]
        print(f"[Male-Stage16] Loaded cached EN stage ({len(en_annotated)} tokens)", flush=True)
    else:
        all_en_tasks = [it for spk in ARCTIC_MALE_SPEAKERS for it in en_tasks_by_spk[spk]]
        print(f"[Male-Stage16] Analyzing {len(all_en_tasks)} CMU-ARCTIC male EN utts ({ARCTIC_MALE_SPEAKERS})...", flush=True)

        en_recs_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            for i, rec in enumerate(ex.map(_worker_analyze_arctic_utt, all_en_tasks, chunksize=24), 1):
                en_recs_by_spk[rec["speaker"]].append(rec)
                if i % 800 == 0 or i == len(all_en_tasks):
                    print(f"[Male-Stage16]   EN analyzed {i}/{len(all_en_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        en_twin_stats: dict[str, tuple[list[float], np.ndarray, float]] = {}
        for spk in ARCTIC_MALE_SPEAKERS:
            recs = en_recs_by_spk[spk]
            ixs = np.linspace(0, len(recs) - 1, min(28, len(recs)), dtype=int)
            sample_waves = [recs[int(ix)]["wav"].astype(np.float64) for ix in ixs]
            en_twin_stats[spk] = _extract_speaker_sample_stats(spk, sample_waves, apply_studio_eq=False)

        en_warp_map, en_eq_map, en_align_diag = _compute_alignment_to_anchor(
            anchor_stats,
            en_twin_stats,
            ratio_bounds=(0.84, 1.18),
            eq_clip=(-0.80, 0.80),
            restore_hf_above_7400=True,
        )
        print(f"[Male-Stage16] EN->SSB1863 tract alignment: {json.dumps(en_align_diag)}", flush=True)

        en_annotated = []
        for spk in ARCTIC_MALE_SPEAKERS:
            recs_spk = en_recs_by_spk.pop(spk)
            print(f"[Male-Stage16]   GMM-HMM aligning EN speaker {spk} ({len(recs_spk)} utts)...", flush=True)
            spk_utts = _align_and_extract_en_speaker((spk, recs_spk, en_warp_map.get(spk), en_eq_map.get(spk)))
            for utoks in spk_utts:
                en_annotated.extend(utoks)
            print(f"[Male-Stage16]   EN {spk} done ({len(en_annotated)} cumulative tokens, {time.perf_counter() - t0:.1f}s)", flush=True)
        del en_recs_by_spk
        if en_cache_path is not None:
            tmp_ec = en_cache_path.with_suffix(".pkl.tmp")
            with open(tmp_ec, "wb") as f:
                pickle.dump(
                    {
                        "en_align_diag": en_align_diag,
                        "en_annotated": en_annotated,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp_ec, en_cache_path)

    en_picked = _stratify_and_select_tokens(
        en_annotated, lang="en", max_total_tokens=max_en_tokens, max_per_ctx=45
    )
    # Match EN voiced vowel c0 level to male ZH voiced vowel c0
    en_v_c0: list[float] = []
    for tok in en_picked:
        if tok["is_vowel"] and np.any(np.asarray(tok["vp_5"], dtype=np.float64) >= 0.45):
            en_v_c0.extend(np.asarray(tok["cep_5"], dtype=np.float64)[:, 0].tolist())
    en_c0_shift = 0.0
    if en_v_c0:
        en_c0_shift = float(np.clip(target_zh_voiced_c0 - float(np.median(en_v_c0)), -8.0, 8.0))
        for tok in en_picked:
            c5 = np.asarray(tok["cep_5"], dtype=np.float64).copy()
            c5[:, 0] += en_c0_shift
            tok["cep_5"] = c5.astype(np.float16)
    print(f"[Male-Stage16] EN picked {len(en_picked)} tokens (c0_shift={en_c0_shift:+.3f})", flush=True)

    # 6. Stage 1 male-register transition for JA (JSUT) & KO (KSS) -> SSB1863
    ja_picked, ja_c0_shift = _warp_female_tokens_to_male_register(
        lang="ja",
        tokens_pkl_path=JA_TRAIN_TOKENS_PATH,
        src_profile_path=JA_SOURCE_PROFILE_PATH,
        male_target_prof=dry_prof,
        male_ref_log_amp=ref_log_amp,
        target_zh_voiced_c0=target_zh_voiced_c0,
        excluded_utt_ids=excl.locked_ja_ids,
        max_total_tokens=max_ja_tokens,
        max_per_ctx=42,
    )
    print(f"[Male-Stage16] JA->SSB1863 warped {len(ja_picked)} tokens (c0_shift={ja_c0_shift:+.3f})", flush=True)

    ko_picked, ko_c0_shift = _warp_female_tokens_to_male_register(
        lang="ko",
        tokens_pkl_path=KO_TRAIN_TOKENS_PATH,
        src_profile_path=KO_SOURCE_PROFILE_PATH,
        male_target_prof=dry_prof,
        male_ref_log_amp=ref_log_amp,
        target_zh_voiced_c0=target_zh_voiced_c0,
        excluded_utt_ids=excl.locked_ko_ids,
        max_total_tokens=max_ko_tokens,
        max_per_ctx=45,
    )
    print(f"[Male-Stage16] KO->SSB1863 warped {len(ko_picked)} tokens (c0_shift={ko_c0_shift:+.3f})", flush=True)

    # 7. Assemble unified 4-language MultilingualIPAKnowledge tables
    all_lists = (
        zh_utt_lists
        + [[t] for t in en_picked]
        + [[t] for t in ja_picked]
        + [[t] for t in ko_picked]
    )
    sil_cep64 = np.zeros(N_CEP, dtype=np.float32)
    sil_cep64[0] = float((-16.0 - ref_log_amp) * math.sqrt(N_BINS))
    sil_bap6 = np.full(N_BAP, 0.99, dtype=np.float32)

    cep_l, bap_l, vp_l = [], [], []
    prev_cls_l, next_cls_l, pos_l, dur_l, f0_l, purity_l = [], [], [], [], [], []
    pns_idx: dict[str, list[int]] = defaultdict(list)
    pn_idx: dict[str, list[int]] = defaultdict(list)
    ps_idx: dict[str, list[int]] = defaultdict(list)
    p_idx: dict[str, list[int]] = defaultdict(list)
    base_idx: dict[str, list[int]] = defaultdict(list)
    shared_idx: dict[str, list[int]] = defaultdict(list)
    p_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    p_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    flat_tokens: list[dict[str, Any]] = []
    lang_counts: Counter[str] = Counter()

    for toks in all_lists:
        n_t = len(toks)
        for i, tok in enumerate(toks):
            cep = tok.get("cep_5")
            bap = tok.get("bap_5")
            vp = tok.get("vp_5")
            if cep is None or bap is None or vp is None:
                continue
            cep_a = np.asarray(cep, dtype=np.float16)
            bap_a = np.asarray(bap, dtype=np.float16)
            vp_a = np.asarray(vp, dtype=np.float16)
            if cep_a.shape != (N_BINS_M, N_CEP) or not np.all(np.isfinite(cep_a)):
                continue

            lang = str(tok.get("lang", "zh"))
            base_ipa = str(tok.get("ipa", "ə")).strip()
            raw_allo = str(tok.get("allophone") or base_ipa).strip()
            is_coda = bool(tok.get("is_coda", False) or raw_allo.endswith("_coda"))
            allo_clean = strip_allophone_suffix(raw_allo)
            phone_str = f"{allo_clean}_coda" if raw_allo.endswith("_coda") else allo_clean
            phone_key = f"{lang}:{phone_str}"
            lang_base_key = f"{lang}:{base_ipa}"
            ptag = normalize_prosody_tag(lang, tok.get("stress"), base_ipa)

            if "_prebuilt_prev_pk" in tok:
                prev_pk = str(tok["_prebuilt_prev_pk"])
                next_pk = str(tok["_prebuilt_next_pk"])
                pause_prev = float(tok["_prebuilt_pause_prev_ms"])
                pause_after = float(tok["_prebuilt_pause_after_ms"])
                prev_c = int(tok["_prebuilt_prev_cls"])
                next_c = int(tok["_prebuilt_next_cls"])
                pos_id = int(tok.get("_prebuilt_pos_id", 0 if prev_c == 0 else (2 if next_c == 0 else 1)))
            else:
                prev_tok = toks[i - 1] if i > 0 else None
                next_tok = toks[i + 1] if i + 1 < n_t else None
                pause_prev = float(prev_tok.get("pause_after_ms", 0.0)) if prev_tok is not None else 999.0
                pause_after = float(tok.get("pause_after_ms", 999.0 if i == n_t - 1 else 0.0))
                if i == n_t - 1:
                    pause_after = max(pause_after, 999.0)

                def _pk(t_obj: dict[str, Any] | None) -> str:
                    if t_obj is None:
                        return "sil"
                    tl = str(t_obj.get("lang", "zh"))
                    ta = str(t_obj.get("allophone") or t_obj.get("ipa") or "sil")
                    return f"{tl}:{ta}"

                prev_pk = "sil" if (prev_tok is None or pause_prev >= 25.0) else _pk(prev_tok)
                next_pk = "sil" if (next_tok is None or pause_after >= 25.0) else _pk(next_tok)
                prev_c = classify_universal_art_class(prev_pk)
                next_c = classify_universal_art_class(next_pk)
                pos_id = int(tok.get("pos_id", 0 if prev_c == 0 else (2 if next_c == 0 else 1)))

            n_w_ph = int(tok.get("word_n_phones", 1))
            if n_w_ph <= 1:
                word_pos = 0
            elif tok.get("is_word_initial", False):
                word_pos = 1
            elif tok.get("is_word_final", False):
                word_pos = 3
            else:
                word_pos = 2

            dur_ms = float(tok.get("dur_ms", 65.0))
            f0_st = float(tok.get("f0_med_st", 0.0))
            f0_5 = tok.get("f0_st_5")
            f3_st = (
                (float(f0_5[0]), float(f0_5[2]), float(f0_5[4]))
                if (f0_5 is not None and len(f0_5) >= 5)
                else (f0_st, f0_st, f0_st)
            )
            is_pure = bool(tok.get("purity_ok", True))

            ti = len(cep_l)
            cep_l.append(cep_a)
            bap_l.append(bap_a)
            vp_l.append(vp_a)
            prev_cls_l.append(prev_c)
            next_cls_l.append(next_c)
            pos_l.append(pos_id)
            dur_l.append(dur_ms)
            f0_l.append(f0_st)
            purity_l.append(is_pure)
            lang_counts[lang] += 1

            pns_idx[f"{prev_c}|{phone_key}|{next_c}|{ptag}"].append(ti)
            pn_idx[f"{phone_key}|{next_c}|{ptag}"].append(ti)
            ps_idx[f"{phone_key}|{ptag}"].append(ti)
            p_idx[phone_key].append(ti)
            base_idx[lang_base_key].append(ti)
            shared_idx[base_ipa].append(ti)

            if is_pure:
                p_start_acc[phone_key].append(cep_a[0, 1:9].astype(np.float64))
                p_end_acc[phone_key].append(cep_a[-1, 1:9].astype(np.float64))
                p_start_acc[base_ipa].append(cep_a[0, 1:9].astype(np.float64))
                p_end_acc[base_ipa].append(cep_a[-1, 1:9].astype(np.float64))

            flat_tokens.append({
                "base_ipa": base_ipa,
                "lang_base_key": lang_base_key,
                "phone_key": phone_key,
                "ptag": ptag,
                "prev_cls": prev_c,
                "next_cls": next_c,
                "pos_id": pos_id,
                "word_pos": word_pos,
                "is_func_word": bool(tok.get("is_func", False)),
                "is_coda": is_coda,
                "same_word_prev": bool(tok.get("same_word_prev", False)),
                "same_word_next": bool(tok.get("same_word_next", False)),
                "dur_ms": dur_ms,
                "f3_st": f3_st,
                "pause_prev_ms": pause_prev,
                "pause_after_ms": pause_after,
                "prev_pk": prev_pk,
                "next_pk": next_pk,
            })

    n_tok = len(cep_l)
    cep_arr = np.stack(cep_l, axis=0).astype(np.float16)
    bap_arr = np.stack(bap_l, axis=0).astype(np.float16)
    vp_arr = np.stack(vp_l, axis=0).astype(np.float16)
    prev_arr = np.array(prev_cls_l, dtype=np.int8)
    next_arr = np.array(next_cls_l, dtype=np.int8)
    pos_arr = np.array(pos_l, dtype=np.int8)
    dur_arr = np.array(dur_l, dtype=np.float32)
    f0_arr = np.array(f0_l, dtype=np.float32)
    purity_arr = np.array(purity_l, dtype=bool)

    pns_clean = _filter_strict_indices(pns_idx, purity_arr, min_strict=3)
    pn_clean = _filter_strict_indices(pn_idx, purity_arr, min_strict=3)
    ps_clean = _filter_strict_indices(ps_idx, purity_arr, min_strict=3)
    p_clean = _filter_strict_indices(p_idx, purity_arr, min_strict=3)
    base_clean = _filter_strict_indices(base_idx, purity_arr, min_strict=3)
    shared_clean = _filter_strict_indices(shared_idx, purity_arr, min_strict=3)

    for k, idxs in p_idx.items():
        if k not in p_start_acc:
            p_start_acc[k] = [cep_arr[i, 0, 1:9].astype(np.float64) for i in idxs]
            p_end_acc[k] = [cep_arr[i, -1, 1:9].astype(np.float64) for i in idxs]
    p_start_proto = {k: np.mean(v, axis=0) for k, v in p_start_acc.items()}
    p_end_proto = {k: np.mean(v, axis=0) for k, v in p_end_acc.items()}

    payload: dict[str, np.ndarray] = {}
    t_pns, n_pns = _build_medoid_table_en10("ctx_pns", pns_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_pn, n_pn = _build_medoid_table_en10("ctx_pn", pn_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_ps, n_ps = _build_medoid_table_en10("ctx_ps", ps_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, compute_gv=True)
    t_p, n_p = _build_medoid_table_en10("ctx_p", p_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_base, n_base = _build_medoid_table_en10("ctx_base", base_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_shared, n_shared = _build_medoid_table_en10("ipa_shared", shared_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)

    X = np.empty((n_tok, D_ACOUSTIC_FEAT_M), dtype=np.float32)
    for ti, ft in enumerate(flat_tokens):
        X[ti] = extract_multilingual_acoustic_features(
            prev_cls=ft["prev_cls"],
            next_cls=ft["next_cls"],
            prosody_tag=ft["ptag"],
            pos_id=ft["pos_id"],
            word_pos=ft["word_pos"],
            is_func_word=ft["is_func_word"],
            is_coda=ft["is_coda"],
            same_word_prev=ft["same_word_prev"],
            same_word_next=ft["same_word_next"],
            dur_ms=ft["dur_ms"],
            f3_st=ft["f3_st"],
            pause_prev_ms=ft["pause_prev_ms"],
            pause_after_ms=ft["pause_after_ms"],
            prev_phone_key=ft["prev_pk"],
            next_phone_key=ft["next_pk"],
            p_end_proto=p_end_proto,
            p_start_proto=p_start_proto,
        )

    Y_cep = cep_arr[:, :, :c_dim].reshape(n_tok, N_BINS_M * c_dim)
    Y_bap = bap_arr.reshape(n_tok, N_BINS_M * N_BAP)

    w_shared = {k: _fit_ridge(X, Y_cep, idxs, lam=28.0) for k, idxs in shared_clean.items() if len(idxs) >= 1}
    w_base = {
        k: _fit_ridge(X, Y_cep, idxs, lam=24.0, prior_W=w_shared.get(k.split(":", 1)[1]))
        for k, idxs in base_clean.items()
        if len(idxs) >= 1
    }
    w_phone: dict[str, np.ndarray] = {}
    for k, idxs in p_clean.items():
        if len(idxs) < 12:
            continue
        lang_pfx, ph_nm = k.split(":", 1)
        b_key = f"{lang_pfx}:{strip_allophone_suffix(ph_nm)}"
        w_phone[k] = _fit_ridge(X, Y_cep, idxs, lam=20.0, prior_W=w_base.get(b_key, w_shared.get(strip_allophone_suffix(ph_nm))))

    w_ps: dict[str, np.ndarray] = {}
    for k, idxs in ps_clean.items():
        if len(idxs) < 16:
            continue
        ph_k = k.split("|", 1)[0]
        lang_pfx, ph_nm = ph_k.split(":", 1)
        b_key = f"{lang_pfx}:{strip_allophone_suffix(ph_nm)}"
        parent = w_phone.get(ph_k, w_base.get(b_key, w_shared.get(strip_allophone_suffix(ph_nm))))
        w_ps[k] = _fit_ridge(X, Y_cep, idxs, lam=16.0, prior_W=parent)

    w_pns: dict[str, np.ndarray] = {}
    d_pns: dict[str, np.ndarray] = {}
    for k, idxs in pns_clean.items():
        _, pk, _, pt_k = k.split("|", 3)
        lang_pfx, ph_nm = pk.split(":", 1)
        b_key = f"{lang_pfx}:{strip_allophone_suffix(ph_nm)}"
        parent = w_ps.get(f"{pk}|{pt_k}", w_phone.get(pk, w_base.get(b_key, w_shared.get(strip_allophone_suffix(ph_nm)))))
        min_pns_ridge = 40 if lang_pfx == "en" else (32 if lang_pfx in ("ja", "ko") else 24)
        if len(idxs) >= min_pns_ridge:
            w_pns[k] = _fit_ridge(X, Y_cep, idxs, lam=14.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res = Y_cep[arr].astype(np.float64) - (X[arr].astype(np.float64) @ parent)
            d_pns[k] = ((float(len(idxs)) / (float(len(idxs)) + 6.0)) * np.mean(res, axis=0)).reshape(N_BINS_M, c_dim)

    w_bap_ps = {k: _fit_ridge(X, Y_bap, idxs, lam=24.0) for k, idxs in ps_clean.items() if len(idxs) >= 4}
    for k, idxs in shared_clean.items():
        if len(idxs) >= 4:
            w_bap_ps[f"{k}|0"] = _fit_ridge(X, Y_bap, idxs, lam=26.0)

    for tbl in (t_pns, t_pn, t_ps, t_p, t_base, t_shared):
        payload.update(tbl)
    payload["gv_glob"] = np.median(t_ps["gv_ps_std"].astype(np.float64), axis=0).astype(np.float16)
    payload.update(_pack_protos("p_start_proto", p_start_proto))
    payload.update(_pack_protos("p_end_proto", p_end_proto))
    payload.update(_pack_weights("w_shared", w_shared))
    payload.update(_pack_weights("w_base", w_base))
    payload.update(_pack_weights("w_phone", w_phone))
    payload.update(_pack_weights("w_ps", w_ps))
    payload.update(_pack_weights("w_pns", w_pns))
    payload.update(_pack_weights("d_pns", d_pns))
    payload.update(_pack_weights("w_bap_ps", w_bap_ps))

    g_c32 = cep_arr[:, :, 1:40].astype(np.float32)
    g_idx = int(np.argmin(np.sum((g_c32 - np.mean(g_c32, axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["glob_cep"] = cep_arr[g_idx].astype(np.float16)
    payload["glob_bap"] = bap_arr[g_idx].astype(np.float16)
    payload["glob_vp"] = vp_arr[g_idx].astype(np.float16)

    n_train_utts = len(all_zh_utts) + sum(len(v) for v in en_tasks_by_spk.values())
    payload["sil_cep64"] = sil_cep64
    payload["sil_bap6"] = sil_bap6
    payload["speaker_f0_med_hz"] = np.array([speaker_f0_med_hz], dtype=np.float32)
    payload["ref_log_amp"] = np.array([ref_log_amp], dtype=np.float32)
    payload["n_train_utts"] = np.array([n_train_utts], dtype=np.int32)
    payload["c_dim"] = np.array([c_dim], dtype=np.int32)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    with open(tmp_p, "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(tmp_p, out_p)

    clear_sf_native_multilingual_cache()
    clear_base_router_cache()
    size_mb = out_p.stat().st_size / (1024.0 * 1024.0)
    kb_chk = MultilingualIPAKnowledge.load(out_p)
    for req_lang in ("zh", "en", "ja", "ko"):
        assert any(k.startswith(f"{req_lang}:") for k in kb_chk.ctx_base), f"Missing {req_lang}: in ctx_base"

    # 8. Build synthesis-domain male_s16_{zh,en,ja,ko}_profile.json + _pool.npz
    en_flat_texts = [t for spk in ARCTIC_MALE_SPEAKERS for t in en_texts_by_spk[spk]]
    prof_texts = _load_male_profile_texts(excl, all_zh_utts, en_flat_texts, n_utts=24)
    profiles_report = build_male_s16_source_profiles(
        kb_path=out_p,
        dry_prof=dry_prof,
        texts_by_lang=prof_texts,
    )

    summary = {
        "schema": "male_native_multilingual_stage16",
        "anchor_speaker": ANCHOR_SPEAKER,
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "zh_speakers": zh_speakers,
        "en_speakers": list(ARCTIC_MALE_SPEAKERS),
        "ja_source": "jsut_train_tokens_warped_to_ssb1863",
        "ko_source": "kss_train_tokens_warped_to_ssb1863",
        "zero_leakage_verified": True,
        "n_train_utts": n_train_utts,
        "n_train_tokens": n_tok,
        "tokens_by_lang": {lg: int(lang_counts[lg]) for lg in ("zh", "en", "ja", "ko")},
        "n_strict_tokens": int(np.sum(purity_arr)),
        "npz_size_mb": round(size_mb, 3),
        "speaker_f0_med_hz": round(speaker_f0_med_hz, 2),
        "ref_log_amp": round(ref_log_amp, 4),
        "c0_shifts": {
            "en_to_zh": round(en_c0_shift, 4),
            "ja_to_zh": round(ja_c0_shift, 4),
            "ko_to_zh": round(ko_c0_shift, 4),
        },
        "medoid_counts": {
            "ctx_pns": n_pns,
            "ctx_pn": n_pn,
            "ctx_ps": n_ps,
            "ctx_p": n_p,
            "ctx_base": n_base,
            "ipa_shared": n_shared,
        },
        "ridge_counts": {
            "w_shared": len(w_shared),
            "w_base": len(w_base),
            "w_phone": len(w_phone),
            "w_ps": len(w_ps),
            "w_pns": len(w_pns),
            "d_pns": len(d_pns),
            "w_bap_ps": len(w_bap_ps),
        },
        "zh_alignment": zh_align_diag,
        "en_alignment": en_align_diag,
        "source_profiles": profiles_report,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    Path(summary_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Male-Stage16] Built {out_p} ({size_mb:.2f} MB, f0={speaker_f0_med_hz:.2f} Hz, "
        f"tokens={dict(summary['tokens_by_lang'])}) in {summary['build_time_s']}s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    ap.add_argument("--k-max", type=int, default=6)
    ap.add_argument("--max-en", type=int, default=44000)
    ap.add_argument("--max-ja", type=int, default=42000)
    ap.add_argument("--max-ko", type=int, default=42000)
    ap.add_argument("--no-extra-zh", action="store_true")
    ap.add_argument("--stage-cache-dir", type=str, default=None)
    args = ap.parse_args()
    build_male_multilingual_kb(
        workers=args.workers,
        k_max=args.k_max,
        max_en_tokens=args.max_en,
        max_ja_tokens=args.max_ja,
        max_ko_tokens=args.max_ko,
        include_extra_zh=not args.no_extra_zh,
        stage_cache_dir=args.stage_cache_dir,
    )


if __name__ == "__main__":
    main()
