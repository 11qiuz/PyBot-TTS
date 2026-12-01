"""Build crisp pure-DSP Chinese Male Stage 7 base from AISHELL-3 (SSB0073 + SSB0139).

Zero neural networks (0.0 MB ML weights). Features & improvements:
- Pools two ~135 Hz wideband AISHELL-3 male speakers (~930 utterances) with gentle
  cepstral LTAS alignment (SSB0139 -> SSB0073).
- Uses exact BZNSYP feature extraction (analyze_v9 + _patch_unsmoothed_uv_env,
  is_trueenv=False) after -20.0 dBFS active RMS normalization.
- Voiced-core final trimming + outlier filtering eliminates consonant bleed.
- Transplants male-warped (alpha=0.90) studio obstruent onsets & human-calibrated
  timing from BZNSYP Stage 7 while keeping 100% native male finals & sonorants.
- Builds an analyzer-matched base_speaker_profile_male.json from rendered outputs.

Usage:
  1) Download transcripts + MP3s (requires network):
     D:\\Anaconda\\python.exe exp_20_pybot_larynx/acoustics/build_stage7_male_knowledge.py --download-only
  2) Decode WAVs, run GMM-HMM alignment, and build NPZ + male base profile:
     D:\\Anaconda\\python.exe exp_20_pybot_larynx/acoustics/build_stage7_male_knowledge.py --all
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace as dc_replace
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any
import urllib.request

import numpy as np
from scipy.fft import rfftfreq
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LEGACY_ROOT = REPO_ROOT / "legacy"
for _p in (str(REPO_ROOT), str(LEGACY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_20_pybot_larynx import EXP_DIR, N_BAP, N_BINS, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_knowledge import _bin_segment  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage5_knowledge import _build_medoid_table_s5  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import _fit_ridge, _pack_protos, _pack_weights  # noqa: E402
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of  # noqa: E402
from exp_20_pybot_larynx.acoustics.knowledge_stage2 import (  # noqa: E402
    N_FINAL_BINS_S2,
    N_ONSET_BINS_S2,
    MedoidGroup,
    encode_next_place,
    encode_prev_fg,
)
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (  # noqa: E402
    D_ACOUSTIC_FEAT_S7,
    DEFAULT_UV_LEVEL_BOOST_DB_S7,
    N_COARSE_CEP_S7,
    STAGE7_KNOWLEDGE_PATH,
    AcousticKnowledgeStage7,
    extract_stage7_acoustic_features,
)
from exp_20_pybot_larynx.arbiter import (  # noqa: E402
    OBSTRUENT_MANNERS,
    Arbiter,
    classify_final_group,
    classify_onset_manner,
    classify_onset_place,
)
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    _populate_source_trueharm_fields,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    load_base_male_speaker_profile,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2  # noqa: E402
from exp_20_pybot_larynx.rules import default_stage5_rules  # noqa: E402
from exp_v5_eval.metrics import check_wav_sanity, read_wav  # noqa: E402
from exp_v8_data.fetch_corpus import ZH_COMMIT, ZH_REPO, _write_pcm16_wav  # noqa: E402
from exp_v14_fluent_zh_tts.align_v14 import train_and_align_ssb0502_v14  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm  # noqa: E402
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k  # noqa: E402
from pybot_tts_v2_recorded.engine import split_pinyin as _v2_split_pinyin  # noqa: E402

SPEAKERS: tuple[str, ...] = ("SSB0073", "SSB0139")
OBS_ONSETS: frozenset[str] = frozenset({
    "b", "p", "d", "t", "g", "k", "z", "c", "s", "zh", "ch", "sh", "j", "q", "x", "f", "h",
})
UV_WARP_ALPHA: float = 0.90

DATA_ROOT = EXP_DIR / "crossling_data"
OUT_KB_PATH = EXP_DIR / "acoustics" / "knowledge_stage7_male.npz"
OUT_SUMMARY_PATH = EXP_DIR / "acoustics" / "knowledge_stage7_male_summary.json"
OUT_PROFILE_PATH = EXP_DIR / "clone" / "base_speaker_profile_male.json"


def _spk_paths(spk: str) -> dict[str, Path]:
    ddir = DATA_ROOT / f"zh_male_{spk.lower()}"
    sl = spk.lower()
    return {
        "dir": ddir,
        "transcript": ddir / f"{spk}.json",
        "mp3_dir": ddir / "mp3",
        "wav_dir": ddir / "wav",
        "manifest": ddir / f"manifest_{sl}.json",
        "feats_cache": ddir / f"{sl}_feats_cache.pkl",
        "align": ddir / f"alignments_{sl}.json",
        "existing_wav_dir": LEGACY_ROOT / "exp_v8_data" / "corpus" / "zh" / spk,
    }


def _male_worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    for p in (str(REPO_ROOT), str(LEGACY_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _download_bytes(url: str, retries: int = 2) -> bytes:
    last_err = ""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PyBotTTS-MaleBase/2.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read()
        except Exception as exc:
            last_err = str(exc)
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Download failed for {url}: {last_err}")


def step_download(speakers: tuple[str, ...] = SPEAKERS, max_workers: int = 12) -> None:
    raw_base = f"https://raw.githubusercontent.com/{ZH_REPO}/{ZH_COMMIT}"
    for spk in speakers:
        sp = _spk_paths(spk)
        sp["dir"].mkdir(parents=True, exist_ok=True)
        sp["mp3_dir"].mkdir(parents=True, exist_ok=True)

        if not sp["transcript"].exists() or sp["transcript"].stat().st_size < 1024:
            print(f"[{spk}] Downloading {raw_base}/data/aishell3/{spk}.json ...", flush=True)
            sp["transcript"].write_bytes(_download_bytes(f"{raw_base}/data/aishell3/{spk}.json"))

        rows = json.loads(sp["transcript"].read_text(encoding="utf-8"))
        todo = []
        for r in rows:
            uid = str(r.get("id", "")).strip()
            audio_rel = str(r.get("audio") or f"audio/aishell3/{spk}/{uid}.mp3")
            dst_mp3 = sp["mp3_dir"] / f"{uid}.mp3"
            dst_wav = sp["wav_dir"] / f"{uid}.wav"
            old_wav = sp["existing_wav_dir"] / f"{uid}.wav"
            has_local = (
                (dst_mp3.exists() and dst_mp3.stat().st_size > 512)
                or (dst_wav.exists() and dst_wav.stat().st_size > 1024)
                or (old_wav.exists() and old_wav.stat().st_size > 1024)
            )
            if uid and not has_local:
                todo.append((uid, f"{raw_base}/{audio_rel}", dst_mp3))

        print(f"[{spk}] {len(rows)} rows, fetching {len(todo)} missing MP3s...", flush=True)
        if not todo:
            continue
        ok = 0
        errs = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_download_bytes, url): (uid, dst) for uid, url, dst in todo}
            for fut in as_completed(futs):
                uid, dst = futs[fut]
                try:
                    b = fut.result()
                    if len(b) <= 512:
                        raise RuntimeError(f"short MP3 ({len(b)} B)")
                    dst.write_bytes(b)
                    ok += 1
                except Exception as exc:
                    errs.append((uid, str(exc)))
        print(f"[{spk}] Download complete: ok={ok}, errors={len(errs)}", flush=True)
        if errs:
            print(f"[{spk}] Sample errors:", errs[:5], flush=True)


def _safe_split_pinyin(py: str) -> tuple[str, str, int] | None:
    s = str(py or "").strip().lower().replace("v", "ü")
    if not s:
        return None
    try:
        o, f, t = _v2_split_pinyin(s)
        return str(o), str(f), int(t)
    except Exception:
        return None


def _decode_mp3_to_24k(mp3_path: Path) -> np.ndarray:
    x, sr_in = sf.read(str(mp3_path), dtype="float64", always_2d=False)
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if int(sr_in) != SR:
        arr = resample_poly(arr, SR, int(sr_in))
    return arr


def step_decode_and_manifest(speakers: tuple[str, ...] = SPEAKERS, force: bool = False) -> None:
    for spk in speakers:
        sp = _spk_paths(spk)
        if sp["manifest"].is_file() and not force:
            doc = json.loads(sp["manifest"].read_text(encoding="utf-8"))
            if len(doc.get("utterances", [])) >= 400:
                print(f"[{spk}] Manifest already present ({len(doc['utterances'])} utts); skipping decode.", flush=True)
                continue

        rows = json.loads(sp["transcript"].read_text(encoding="utf-8"))
        sp["wav_dir"].mkdir(parents=True, exist_ok=True)
        valid_items = []
        skipped_parse = 0
        for r in rows:
            uid = str(r.get("id", "")).strip()
            text = str(r.get("text", "")).strip()
            pys = str(r.get("pinyin", "")).strip().split()
            if not uid or not text or len(text) != len(pys):
                skipped_parse += 1
                continue
            parsed = [_safe_split_pinyin(py) for py in pys]
            if any(p is None for p in parsed):
                skipped_parse += 1
                continue
            valid_items.append((uid, text, pys, parsed, str(r.get("split", "train"))))

        def _decode_one(item: tuple[Any, ...]) -> dict[str, Any] | None:
            uid, text, pys, parsed, split = item
            dst_wav = sp["wav_dir"] / f"{uid}.wav"
            if not dst_wav.is_file():
                old_wav = sp["existing_wav_dir"] / f"{uid}.wav"
                if old_wav.is_file():
                    shutil.copy2(old_wav, dst_wav)
                else:
                    mp3_p = sp["mp3_dir"] / f"{uid}.mp3"
                    if not mp3_p.is_file():
                        return None
                    x = _decode_mp3_to_24k(mp3_p)
                    _write_pcm16_wav(dst_wav, x, SR)
            x, sr = read_wav(dst_wav)
            san = check_wav_sanity(x, sr, expected_sr=SR, min_duration_s=0.35)
            if not san["ok"]:
                dst_wav.unlink(missing_ok=True)
                return None
            return {
                "id": uid,
                "speaker": spk,
                "gender": "male",
                "lang": "zh",
                "split": split,
                "text": text,
                "pinyin": pys,
                "parsed_syllables": [{"onset": str(o), "final": str(f), "tone": int(t)} for o, f, t in parsed],
                "path": str(dst_wav.resolve()).replace("\\", "/"),
                "sr": SR,
                "duration_s": san["duration_s"],
                "samples": int(len(x)),
            }

        records_map: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rec in pool.map(_decode_one, valid_items):
                if rec is not None:
                    records_map[rec["id"]] = rec

        records = [records_map[it[0]] for it in valid_items if it[0] in records_map]
        doc = {
            "schema": 1,
            "speaker": spk,
            "sr": SR,
            "total_utterances": len(records),
            "skipped_parse": skipped_parse,
            "utterances": records,
        }
        sp["manifest"].write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{spk}] Manifest saved: {len(records)} utts valid, {skipped_parse} skipped", flush=True)


def step_align(speakers: tuple[str, ...] = SPEAKERS, n_em: int = 5, force: bool = False) -> None:
    for spk in speakers:
        sp = _spk_paths(spk)
        if sp["align"].is_file() and not force:
            doc = json.loads(sp["align"].read_text(encoding="utf-8"))
            if len(doc.get("zh_train", {})) >= 400:
                print(f"[{spk}] Alignment already present ({len(doc['zh_train'])} train utts); skipping.", flush=True)
                continue
        manifest = json.loads(sp["manifest"].read_text(encoding="utf-8"))
        utts = manifest["utterances"]
        step_h = max(1, len(utts) // 10)
        held10 = {utts[i]["id"] for i in range(0, len(utts), step_h)[:10]}
        print(f"[{spk}] Running GMM-HMM alignment (n_em={n_em}, heldout={len(held10)})...", flush=True)
        doc = train_and_align_ssb0502_v14(
            manifest_path=sp["manifest"],
            cache_path=sp["feats_cache"],
            out_align_path=sp["align"],
            n_em=n_em,
            extra_exclude_ids=held10,
        )
        print(f"[{spk}] Alignment stats:", json.dumps(doc["stats"], indent=2), flush=True)


def _compute_cross_spk_eq_delta(
    tasks_by_spk: dict[str, list[tuple[Any, ...]]],
    ref_spk: str = "SSB0073",
    src_spk: str = "SSB0139",
    n_sample: int = 40,
) -> np.ndarray | None:
    """Compute smooth cepstral (q<=16) LTAS delta to align `src_spk` voiced tract to `ref_spk`."""
    from exp_v9_clarity_pro.hnm_v9 import analyze_v9

    if src_spk not in tasks_by_spk or not tasks_by_spk[src_spk] or ref_spk not in tasks_by_spk:
        return None

    def _mean_voiced_env(t_list: list[tuple[Any, ...]]) -> np.ndarray:
        pick = np.linspace(0, len(t_list) - 1, min(n_sample, len(t_list)), dtype=int)
        acc = np.zeros(N_BINS, dtype=np.float64)
        cnt = 0
        for idx in pick:
            _, _, _, wpath, ts, te, _ = t_list[int(idx)]
            x_full = read_bznsyp_wav_24k(Path(wpath))
            xa = _rms_norm(x_full[ts:te] if te > ts + 240 else x_full, target_dbfs=-20.0)
            fv9, _ = analyze_v9(xa, sr=SR)
            vm = fv9.voiced & (fv9.f0_hz > 50.0)
            if np.any(vm):
                acc += np.sum(fv9.log_env[vm], axis=0)
                cnt += int(np.sum(vm))
        return acc / max(1, cnt)

    m_ref = _mean_voiced_env(tasks_by_spk[ref_spk])
    m_src = _mean_voiced_env(tasks_by_spk[src_spk])
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    band = (freqs >= 150.0) & (freqs <= 4500.0)
    raw = (m_ref - float(np.mean(m_ref[band]))) - (m_src - float(np.mean(m_src[band])))
    cep17 = log_env_to_cep(raw[None, :], n_cep=17)
    sm = cep_to_log_env(cep17, n_bins=N_BINS)[0]
    taper_lo = np.clip((freqs - 80.0) / 80.0, 0.0, 1.0)
    taper_hi = np.where(freqs > 8500.0, np.clip(1.0 - (freqs - 8500.0) / 2000.0, 0.0, 1.0), 1.0)
    return np.clip(sm, -0.55, 0.55) * taper_lo * taper_hi


def _extract_male_utt_v2(
    task_full: tuple[str, str, str, str, int, int, list[tuple[Any, ...]], np.ndarray | None],
) -> dict[str, Any]:
    _male_worker_init()
    from exp_20_pybot_larynx.acoustics.knowledge_stage2 import encode_next_place, encode_prev_fg
    from exp_v9_clarity_pro.hnm_v9 import analyze_v9
    from exp_v12_natural_vocoder.v12_bank import _patch_unsmoothed_uv_env

    spk, uid, text, wav_rel, trim_s, trim_e, syls, eq_delta = task_full
    wav_p = Path(wav_rel)
    if not wav_p.is_absolute():
        wav_p = REPO_ROOT / wav_p
    x24_full = read_bznsyp_wav_24k(wav_p)
    xa_raw = x24_full[trim_s:trim_e] if trim_e > trim_s + 240 else x24_full
    xa = _rms_norm(xa_raw, target_dbfs=-20.0)

    # Exact BZNSYP feature extractor (is_trueenv=False parity)
    fv9, bgt8 = analyze_v9(xa, sr=SR)
    feats_p = _patch_unsmoothed_uv_env(xa, fv9, sr=SR, n_fft=N_FFT)
    bap6 = np.concatenate([feats_p.bap[:, :4], bgt8], axis=1)
    log_env = feats_p.log_env.copy()

    n_fr = len(feats_p.f0_hz)
    v_mask = feats_p.voiced & (feats_p.f0_hz > 50.0)
    if eq_delta is not None and np.any(v_mask):
        log_env[v_mask] = log_env[v_mask] + eq_delta[None, :]

    utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1))) if np.any(v_mask) else -4.3
    utt_f0_med = float(np.median(feats_p.f0_hz[v_mask])) if np.any(v_mask) else 135.0

    log_env_norm = log_env - utt_log_ref
    cep64 = log_env_to_cep(log_env_norm, n_cep=N_CEP).astype(np.float16)
    bap6_f16 = bap6.astype(np.float16)
    v_f16 = feats_p.voiced.astype(np.float16)
    ref_f0 = max(50.0, utt_f0_med)

    active_mask = np.zeros(n_fr, dtype=bool)
    onset_tokens: list[tuple[Any, ...]] = []
    final_tokens: list[tuple[Any, ...]] = []
    syl_records: list[tuple[Any, ...]] = []

    norm_syls = []
    for hz, raw_o, raw_f, tone, start_fr, split_abs_fr, end_fr, pause_ms, brk in syls:
        o, f = normalize_of(raw_o, raw_f)
        norm_syls.append((hz, o, f, int(tone), int(start_fr), int(split_abs_fr), int(end_fr), float(pause_ms), int(brk)))

    n_s = len(norm_syls)
    for si, (hz, o, f, t, start_fr, split_abs_fr, end_fr, pause_ms, brk) in enumerate(norm_syls):
        a = max(0, min(n_fr - 1, start_fr))
        b = max(a + 1, min(n_fr, end_fr))
        sp = max(a, min(b - 1, split_abs_fr))
        active_mask[a:b] = True

        if si == 0 or (a - norm_syls[si - 1][6]) >= 3 or norm_syls[si - 1][7] >= 25.0:
            prev_fg = "SIL"
        else:
            prev_fg = classify_final_group(norm_syls[si - 1][2])

        if si == n_s - 1 or pause_ms >= 25.0 or (norm_syls[si + 1][4] - b) >= 3:
            next_pl = "SIL"
        else:
            next_pl = classify_onset_place(norm_syls[si + 1][1])

        pos_id = 0 if prev_fg == "SIL" else (2 if next_pl == "SIL" else 1)
        prev_id = encode_prev_fg(prev_fg)
        next_id = encode_next_place(next_pl)
        dur_ms = float(b - a) * 5.0
        o_ms = float(max(0, sp - a)) * 5.0
        v_sub = v_mask[a:b]
        f0_st = float(12.0 * np.log2(np.median(feats_p.f0_hz[a:b][v_sub]) / ref_f0)) if np.any(v_sub) else 0.0

        on_uv_frac = -1.0
        is_obs = classify_onset_manner(o) in OBSTRUENT_MANNERS if o else False
        if o and sp > a:
            on_c = _bin_segment(cep64[a:sp].astype(np.float32), N_ONSET_BINS_S2).astype(np.float16)
            on_b = _bin_segment(bap6_f16[a:sp].astype(np.float32), N_ONSET_BINS_S2).astype(np.float16)
            on_v = _bin_segment(v_f16[a:sp].astype(np.float32), N_ONSET_BINS_S2).astype(np.float16)
            o_frac = float(sp - a) / float(max(1, b - a))
            on_uv_frac = float(np.mean(~feats_p.voiced[a:sp]))
            onset_tokens.append((o, f, classify_final_group(f), prev_id, next_id, pos_id, o_ms, o_frac, on_uv_frac, f0_st, on_c, on_b, on_v))
            f_a = sp
        else:
            f_a = a

        # Trim leading unvoiced obstruent bleed from the final segment so finals stay pure voiced vowels
        if is_obs and b > f_a:
            vf_rel = np.where(v_mask[f_a:b])[0]
            if len(vf_rel) > 0:
                f_a_trim = f_a + int(vf_rel[0])
                if (b - f_a_trim) >= 4:
                    f_a = f_a_trim

        f3_st = (0.0, 0.0, 0.0)
        cep0_mean = 0.0
        if b > f_a:
            fi_c = _bin_segment(cep64[f_a:b].astype(np.float32), N_FINAL_BINS_S2).astype(np.float16)
            fi_b = _bin_segment(bap6_f16[f_a:b].astype(np.float32), N_FINAL_BINS_S2).astype(np.float16)
            fi_v = _bin_segment(v_f16[f_a:b].astype(np.float32), N_FINAL_BINS_S2).astype(np.float16)
            cep0_mean = float(np.mean(fi_c[:, 0].astype(np.float32)))
            v_frac_fin = float(np.mean(v_mask[f_a:b]))
            is_clean_final = not ((dur_ms < 55.0) or (dur_ms > 550.0) or (t != 5 and (b - f_a) >= 6 and v_frac_fin < 0.55))
            final_tokens.append((o, classify_onset_place(o), f, t, prev_id, next_id, pos_id, dur_ms, f0_st, fi_c, fi_b, fi_v, is_clean_final))
            vf_idx = np.where(v_mask[f_a:b])[0]
            if len(vf_idx) >= 2:
                u_v = vf_idx.astype(np.float64) / float(max(1, (b - f_a) - 1))
                st_v = 12.0 * np.log2(feats_p.f0_hz[f_a:b][vf_idx] / ref_f0)
                p3 = np.interp([0.20, 0.50, 0.80], u_v, st_v)
                f3_st = (round(float(p3[0]), 3), round(float(p3[1]), 3), round(float(p3[2]), 3))
            elif len(vf_idx) == 1:
                val = round(float(12.0 * np.log2(feats_p.f0_hz[f_a:b][vf_idx[0]] / ref_f0)), 3)
                f3_st = (val, val, val)
            else:
                f3_st = (round(f0_st, 3), round(f0_st, 3), round(f0_st, 3))

        syl_records.append((si, hz, o, f, t, dur_ms, o_ms, on_uv_frac, f0_st, f3_st, cep0_mean, pos_id, brk, pause_ms))

    sil_mask = ~active_mask
    if np.any(sil_mask):
        sil_cep = np.mean(cep64[sil_mask].astype(np.float32), axis=0, dtype=np.float64)
        sil_bap = np.mean(bap6_f16[sil_mask].astype(np.float32), axis=0, dtype=np.float64)
        sil_cnt = int(np.sum(sil_mask))
    else:
        sil_cep = np.zeros(N_CEP, dtype=np.float64)
        sil_bap = np.ones(N_BAP, dtype=np.float64) * 0.95
        sil_cnt = 0

    return {
        "uid": f"{spk}/{uid}", "text": text, "utt_log_ref": utt_log_ref, "utt_f0_med": utt_f0_med,
        "onset_tokens": onset_tokens, "final_tokens": final_tokens, "syl_records": syl_records,
        "sil_cep": sil_cep, "sil_bap": sil_bap, "sil_cnt": sil_cnt,
    }


def _warp_cep64_uv_male(cep_arr: np.ndarray, alpha: float = UV_WARP_ALPHA, n_cep_out: int = N_CEP) -> np.ndarray:
    """Linearly frequency-warp `(..., C)` obstruent cepstra down by `alpha` for male cavity resonance."""
    arr = np.asarray(cep_arr, dtype=np.float64)
    lead_shape = arr.shape[:-1]
    c_in = arr.shape[-1]
    flat = arr.reshape(-1, c_in)
    if c_in < N_CEP:
        pad = np.zeros((flat.shape[0], N_CEP), dtype=np.float64)
        pad[:, :c_in] = flat
        flat = pad
    env = cep_to_log_env(flat, n_bins=N_BINS)
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    nyq = 0.5 * SR
    f_pivot = 9600.0
    f_src = np.interp(freqs, (0.0, f_pivot * alpha, nyq), (0.0, f_pivot, nyq))
    bin_pos = np.clip(f_src * (N_FFT / float(SR)), 0.0, float(N_BINS - 1))
    i0 = np.floor(bin_pos).astype(np.intp)
    i1 = np.minimum(N_BINS - 1, i0 + 1)
    frac = (bin_pos - i0)[None, :]
    warped = (1.0 - frac) * env[:, i0] + frac * env[:, i1]
    cep_out = log_env_to_cep(warped, n_cep=n_cep_out)
    return cep_out.reshape(*lead_shape, n_cep_out)


_F2M_SRC_KNOTS = np.array([0.0, 395.0, 1837.0, 3327.0, 4396.0, 7500.0, 12000.0], dtype=np.float64)
_F2M_OUT_KNOTS = np.array([0.0, 345.0, 1315.0, 2581.0, 3835.0, 7162.0, 12000.0], dtype=np.float64)

_MALE_CAL_TEXTS: tuple[str, ...] = (
    "清晨的阳光穿过树梢，整座城市渐渐醒来，街道上响起了熟悉的脚步声。",
    "请把窗边的笔记本递给我，顺便检查一下昨晚整理好的会议纪要。",
    "虽然这次试验的数据还有些波动，但只要耐心排查原因，结果一定会越来越稳。",
    "秋风吹过安静的湖面，远处的山峦与晚霞交织在一起，显得格外开阔。",
    "如果明天天气晴朗，我们就沿着河岸骑车去郊外，顺路买些新鲜的水果。",
    "无论面对多复杂的工程问题，先把边界条件理清楚，往往就能找到突破口。",
    "图书馆三楼的角落非常安静，很适合在周末下午静下心来读完一本厚书。",
    "列车穿过长长的隧道后，视野突然开朗，窗外是一望无际的金色麦田。",
    "这套纯信号处理合成器完全依靠声学物理建模，不依赖任何神经网络权重。",
    "夜深以后街区安静了许多，只剩路灯下的梧桐叶在微风里轻轻沙沙作响。",
    "想要把每个字都说清楚，除了声母爆发干脆之外，韵母的过渡也不能含糊。",
    "老朋友难得聚在一起吃饭，大家聊起过去几年的经历，气氛轻松又自然。",
    "在设计声学实验时，先用客观指标定位短板，再去逐项微调，效率会高得多。",
    "海港码头的雾气慢慢散去，几艘货轮拉响汽笛，缓缓驶向远方的航道。",
    "春雨过后空气特别清新，院子里的青草冒出了嫩芽，让人心情也跟着明亮起来。",
    "做好充足准备并不意味着万无一失，却能让我们在变化来临时更加从容。",
)


def _warp_cep_f2m_linear(
    cep_arr: np.ndarray,
    out_knots: np.ndarray = _F2M_OUT_KNOTS,
    src_knots: np.ndarray = _F2M_SRC_KNOTS,
    *,
    n_cep_out: int = N_CEP,
) -> np.ndarray:
    """Strictly linear 4-formant PCHIP cepstral warp from BZNSYP Female to Male vocal tract."""
    from exp_20_pybot_larynx.clone.adapter import _warp_log_env_3formant

    arr = np.asarray(cep_arr, dtype=np.float64)
    lead_shape = arr.shape[:-1]
    c_in = arr.shape[-1]
    flat = arr.reshape(-1, c_in)
    if c_in < N_CEP:
        pad = np.zeros((flat.shape[0], N_CEP), dtype=np.float64)
        pad[:, :c_in] = flat
        flat = pad
    env = cep_to_log_env(flat, n_bins=N_BINS)
    warped = _warp_log_env_3formant(env, out_knots, src_knots, sr=SR, n_fft=N_FFT)
    cep_out = log_env_to_cep(warped, n_cep=n_cep_out)
    return cep_out.reshape(*lead_shape, n_cep_out)


def _compute_f2m_eq_bias_cep64(
    m_fin_oft: dict[str, MedoidGroup],
    f_fin_oft: dict[str, MedoidGroup],
) -> np.ndarray:
    """Compute smooth (q<=16) male-vs-warped-female LTAS bias across shared finals."""
    shared = [k for k in sorted(m_fin_oft.keys()) if k in f_fin_oft and m_fin_oft[k].total_tokens >= 3]
    if not shared:
        return np.zeros(N_CEP, dtype=np.float64)
    if len(shared) > 400:
        idx = np.linspace(0, len(shared) - 1, 400, dtype=int)
        shared = [shared[int(i)] for i in idx]
    m_ceps = np.stack([np.mean(m_fin_oft[k].cep[:, 1:4, :], axis=(0, 1)) for k in shared], axis=0)
    f_ceps = np.stack([np.mean(f_fin_oft[k].cep[:, 1:4, :], axis=(0, 1)) for k in shared], axis=0)
    f_w_ceps = _warp_cep_f2m_linear(f_ceps, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=N_CEP)
    m_env = np.mean(cep_to_log_env(m_ceps, n_bins=N_BINS), axis=0)
    f_env = np.mean(cep_to_log_env(f_w_ceps, n_bins=N_BINS), axis=0)
    diff = m_env - f_env
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    eq_sm = cep_to_log_env(log_env_to_cep(diff[None, :], n_cep=17), n_bins=N_BINS)[0]
    taper_hi = np.where(freqs > 8500.0, np.clip(1.0 - (freqs - 8500.0) / 2000.0, 0.0, 1.0), 1.0)
    eq_sm = np.clip(eq_sm, -0.55, 0.55) * taper_hi
    return log_env_to_cep(eq_sm[None, :], n_cep=N_CEP)[0]


def _pack_medoid_dict(prefix: str, table: dict[str, MedoidGroup]) -> dict[str, np.ndarray]:
    keys = sorted(table.keys())
    max_k = max((len(k) for k in keys), default=1)
    offsets = [0]
    tok_cnt = []
    ceps, baps, vps, prevs, nexts, poss, durs, f0s, cszs = [], [], [], [], [], [], [], [], []
    for k in keys:
        g = table[k]
        m = int(g.cep.shape[0])
        offsets.append(offsets[-1] + m)
        tok_cnt.append(int(g.total_tokens))
        ceps.append(g.cep.astype(np.float16))
        baps.append(g.bap.astype(np.float16))
        vps.append(g.vp.astype(np.float16))
        prevs.append(g.ctx_prev.astype(np.int8))
        nexts.append(g.ctx_next.astype(np.int8))
        poss.append(g.ctx_pos.astype(np.int8))
        durs.append(g.ctx_dur_ms.astype(np.float32))
        f0s.append(g.ctx_f0_st.astype(np.float32))
        cszs.append(g.cluster_sz.astype(np.int32))
    return {
        f"{prefix}_keys": np.array(keys, dtype=f"<U{max_k}"),
        f"{prefix}_offsets": np.array(offsets, dtype=np.int32),
        f"{prefix}_tok_cnt": np.array(tok_cnt, dtype=np.int32),
        f"{prefix}_cep": np.concatenate(ceps, axis=0),
        f"{prefix}_bap": np.concatenate(baps, axis=0),
        f"{prefix}_vp": np.concatenate(vps, axis=0),
        f"{prefix}_ctx_prev": np.concatenate(prevs, axis=0),
        f"{prefix}_ctx_next": np.concatenate(nexts, axis=0),
        f"{prefix}_ctx_pos": np.concatenate(poss, axis=0),
        f"{prefix}_ctx_dur_ms": np.concatenate(durs, axis=0),
        f"{prefix}_ctx_f0_st": np.concatenate(f0s, axis=0),
        f"{prefix}_cluster_sz": np.concatenate(cszs, axis=0),
    }


def _build_analyzer_matched_male_profile(
    kb_m: AcousticKnowledgeStage7,
    dry_wav_paths: list[Path],
    cal_texts: list[str],
) -> tuple[Any, dict[str, Any]]:
    from pybot_webui.crossling import build_zh_run_control
    from pybot_webui.presets import VoiceParams

    # Extract authentic dry male glottal coherent phasor
    pick_dry = [dry_wav_paths[i] for i in np.linspace(0, len(dry_wav_paths) - 1, min(60, len(dry_wav_paths)), dtype=int)]
    dry_prof = extract_clone_profile_from_wavs(pick_dry, name="SSB0073-Dry", profile_id="zh_male_dry")
    coh_m = dry_prof.reconstruct_coherent_phasor()

    arbiter = Arbiter()
    rules5 = default_stage5_rules()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves: list[np.ndarray] = []
    ctrl_envs: list[np.ndarray] = []
    ctrl_baps: list[np.ndarray] = []
    ctrl_f0s: list[np.ndarray] = []

    for idx_u, txt in enumerate(cal_texts):
        vp = VoiceParams(seed=7100 + idx_u)
        ctrl, _ = build_zh_run_control(txt, f"male_base_cal_{idx_u}", kb_m, arbiter, rules5, vp)
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        if np.any(vm):
            ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
            ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
            ctrl_f0s.append(ctrl.f0_hz[vm])
        wav = synthesize_larynx_v2(
            ctrl,
            glottal_mode="dynamic_coherent",
            coherent_phasor=coh_m,
            uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
            seed=7100 + idx_u,
        )
        waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof_m = extract_clone_profile(
        waves,
        name="AISHELL3-Male (Stage7 Base v2)",
        profile_id="zh_male_stage7_v2",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    prof_m = _populate_source_trueharm_fields(prof_m, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=24)
    # Attach authentic dry male glottal coherent phasor (parity with build_base_speaker_profile + genuine male phase)
    prof_m = dc_replace(
        prof_m,
        glottal_phase_re=list(dry_prof.glottal_phase_re),
        glottal_phase_im=list(dry_prof.glottal_phase_im),
        glottal_phase_frames=int(dry_prof.glottal_phase_frames),
    )
    return prof_m, {
        "dry_f0_hz": dry_prof.f0_median_hz,
        "dry_rate_hz": dry_prof.syllable_rate_hz,
        "n_cal_utts": len(cal_texts),
    }


def step_build_kb_and_profile(speakers: tuple[str, ...] = SPEAKERS, max_workers: int = 8) -> dict[str, Any]:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    t0 = time.perf_counter()
    tasks_by_spk: dict[str, list[tuple[Any, ...]]] = {}
    ssb0073_wavs: list[Path] = []
    cal_texts: list[str] = []
    heldout_tot = 0

    for spk in speakers:
        sp = _spk_paths(spk)
        manifest = json.loads(sp["manifest"].read_text(encoding="utf-8"))
        wav_by_id = {u["id"]: u["path"] for u in manifest["utterances"]}
        align_doc = json.loads(sp["align"].read_text(encoding="utf-8"))
        zh_train = align_doc["zh_train"]
        heldout_tot += len(align_doc.get("zh_heldout", {}))
        spk_tasks = []
        for uid in sorted(zh_train.keys()):
            entry = zh_train[uid]
            wpath = wav_by_id.get(uid)
            if not wpath:
                continue
            if spk == "SSB0073":
                ssb0073_wavs.append(Path(wpath))
            txt_u = str(entry["text"])
            if 12 <= len(txt_u) <= 22:
                cal_texts.append(txt_u)
            syl_list = []
            for s in entry["syllables"]:
                pm = float(s.get("pause_after_ms", 0.0))
                brk = 3 if pm >= 200.0 else (2 if pm >= 25.0 else 0)
                s_start = int(s["syl_start"])
                f_sp = int(s["f_split"])
                s_end = int(s["syl_end"])
                syl_list.append((
                    str(s["hanzi"]), str(s["onset"]), str(s["final"]), int(s["tone"]),
                    s_start, s_start + f_sp, s_end, pm, brk,
                ))
            if syl_list:
                spk_tasks.append((spk, uid, txt_u, wpath, int(entry["trim_start_sample"]), int(entry["trim_stop_sample"]), syl_list))
        tasks_by_spk[spk] = spk_tasks

    eq_139 = _compute_cross_spk_eq_delta(tasks_by_spk, ref_spk="SSB0073", src_spk="SSB0139", n_sample=40)
    if eq_139 is not None:
        print(f"Computed SSB0139->SSB0073 smooth LTAS delta (max_abs={float(np.max(np.abs(eq_139))):.3f} np)", flush=True)

    tasks: list[tuple[Any, ...]] = []
    for spk in speakers:
        eq_d = eq_139 if spk == "SSB0139" else None
        for it in tasks_by_spk[spk]:
            tasks.append((*it, eq_d))

    n_utts = len(tasks)
    print(f"Extracting V9+UnsmoothedUV Stage 7 male tokens ({n_utts} utts across {speakers}, workers={max_workers})...", flush=True)

    utt_log_refs, utt_f0_meds = [], []
    sil_cep_sum = np.zeros(N_CEP, dtype=np.float64)
    sil_bap_sum = np.zeros(N_BAP, dtype=np.float64)
    sil_tot = 0
    onset_frac_list: dict[str, list[float]] = defaultdict(list)
    onset_ms_list: dict[str, list[float]] = defaultdict(list)
    onset_uv_list: dict[str, list[float]] = defaultdict(list)
    on_cep_l, on_bap_l, on_vp_l = [], [], []
    on_prev_l, on_next_l, on_pos_l, on_dur_l, on_f0_l = [], [], [], [], []
    on_of_idx: dict[str, list[int]] = defaultdict(list)
    on_grp_idx: dict[str, list[int]] = defaultdict(list)
    on_only_idx: dict[str, list[int]] = defaultdict(list)

    fi_cep_l, fi_bap_l, fi_vp_l = [], [], []
    fi_prev_l, fi_next_l, fi_pos_l, fi_dur_l, fi_f0_l, fi_tone_l = [], [], [], [], [], []
    fin_oft_all: dict[str, list[int]] = defaultdict(list)
    fin_oft_clean: dict[str, list[int]] = defaultdict(list)
    fin_pft_all: dict[str, list[int]] = defaultdict(list)
    fin_pft_clean: dict[str, list[int]] = defaultdict(list)
    fin_ft_all: dict[str, list[int]] = defaultdict(list)
    fin_ft_clean: dict[str, list[int]] = defaultdict(list)
    fin_f_all: dict[str, list[int]] = defaultdict(list)
    fin_f_clean: dict[str, list[int]] = defaultdict(list)
    utt_recs: dict[str, dict[str, Any]] = {}
    n_fin_total = 0
    n_fin_clean = 0

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_male_worker_init) as ex:
        for idx_done, res in enumerate(ex.map(_extract_male_utt_v2, tasks, chunksize=16), 1):
            uid = res["uid"]
            utt_log_refs.append(res["utt_log_ref"])
            utt_f0_meds.append(res["utt_f0_med"])
            sc = int(res["sil_cnt"])
            if sc > 0:
                sil_cep_sum += sc * res["sil_cep"]
                sil_bap_sum += sc * res["sil_bap"]
                sil_tot += sc
            utt_recs[uid] = {"text": res["text"], "utt_f0_med": res["utt_f0_med"], "syls": res["syl_records"]}
            for o, f, fg, prev_id, next_id, pos_id, o_ms, o_frac, uv_frac, f0_st, oc, ob, ov in res["onset_tokens"]:
                oi = len(on_cep_l)
                on_cep_l.append(oc); on_bap_l.append(ob); on_vp_l.append(ov)
                on_prev_l.append(prev_id); on_next_l.append(next_id); on_pos_l.append(pos_id)
                on_dur_l.append(o_ms); on_f0_l.append(f0_st)
                on_of_idx[f"{o}|{f}"].append(oi); on_grp_idx[f"{o}|{fg}"].append(oi); on_only_idx[o].append(oi)
                onset_frac_list[o].append(o_frac); onset_ms_list[o].append(o_ms)
                if uv_frac >= 0.0:
                    onset_uv_list[o].append(uv_frac)
            for o, place, f, t, prev_id, next_id, pos_id, dur_ms, f0_st, fc, fb, fv, is_clean in res["final_tokens"]:
                fi = len(fi_cep_l)
                n_fin_total += 1
                fi_cep_l.append(fc); fi_bap_l.append(fb); fi_vp_l.append(fv)
                fi_prev_l.append(prev_id); fi_next_l.append(next_id); fi_pos_l.append(pos_id)
                fi_dur_l.append(dur_ms); fi_f0_l.append(f0_st); fi_tone_l.append(t)
                fin_oft_all[f"{o}|{f}|{t}"].append(fi)
                fin_pft_all[f"{place}|{f}|{t}"].append(fi)
                fin_ft_all[f"{f}|{t}"].append(fi)
                fin_f_all[f].append(fi)
                if is_clean:
                    n_fin_clean += 1
                    fin_oft_clean[f"{o}|{f}|{t}"].append(fi)
                    fin_pft_clean[f"{place}|{f}|{t}"].append(fi)
                    fin_ft_clean[f"{f}|{t}"].append(fi)
                    fin_f_clean[f].append(fi)
            if idx_done % 200 == 0 or idx_done == n_utts:
                print(f"  Extracted {idx_done}/{n_utts} ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"Clean finals kept: {n_fin_clean}/{n_fin_total} ({100.0 * n_fin_clean / max(1, n_fin_total):.1f}%)", flush=True)

    fin_oft_idx = {k: (fin_oft_clean[k] if len(fin_oft_clean[k]) >= 1 else v) for k, v in fin_oft_all.items()}
    fin_pft_idx = {k: (fin_pft_clean[k] if len(fin_pft_clean[k]) >= 1 else v) for k, v in fin_pft_all.items()}
    fin_ft_idx = {k: (fin_ft_clean[k] if len(fin_ft_clean[k]) >= 1 else v) for k, v in fin_ft_all.items()}
    fin_f_idx = {k: (fin_f_clean[k] if len(fin_f_clean[k]) >= 1 else v) for k, v in fin_f_all.items()}

    sil_cep64 = (sil_cep_sum / max(1, sil_tot)).astype(np.float32)
    sil_bap6 = (sil_bap_sum / max(1, sil_tot)).astype(np.float32)
    on_cep = np.stack(on_cep_l, axis=0).astype(np.float16)
    on_bap = np.stack(on_bap_l, axis=0).astype(np.float16)
    on_vp = np.stack(on_vp_l, axis=0).astype(np.float16)
    on_prev = np.array(on_prev_l, dtype=np.int8)
    on_next = np.array(on_next_l, dtype=np.int8)
    on_pos = np.array(on_pos_l, dtype=np.int8)
    on_dur = np.array(on_dur_l, dtype=np.float32)
    on_f0 = np.array(on_f0_l, dtype=np.float32)
    fi_cep = np.stack(fi_cep_l, axis=0).astype(np.float16)
    fi_bap = np.stack(fi_bap_l, axis=0).astype(np.float16)
    fi_vp = np.stack(fi_vp_l, axis=0).astype(np.float16)
    fi_prev = np.array(fi_prev_l, dtype=np.int8)
    fi_next = np.array(fi_next_l, dtype=np.int8)
    fi_pos = np.array(fi_pos_l, dtype=np.int8)
    fi_dur = np.array(fi_dur_l, dtype=np.float32)
    fi_f0 = np.array(fi_f0_l, dtype=np.float32)

    from exp_20_pybot_larynx.acoustics.knowledge_stage2 import _load_medoid_table
    payload: dict[str, np.ndarray] = {}
    t_on_of, _ = _build_medoid_table_s5("on_of", on_of_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_S2, k_max=6)
    t_on_grp, _ = _build_medoid_table_s5("on_grp", on_grp_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_S2, k_max=5)
    t_on_only, _ = _build_medoid_table_s5("on_only", on_only_idx, on_cep, on_bap, on_vp, on_prev, on_next, on_pos, on_dur, on_f0, N_ONSET_BINS_S2, k_max=6)
    t_fin_oft, _ = _build_medoid_table_s5("fin_oft", fin_oft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=8, compute_gv=True)
    t_fin_pft, _ = _build_medoid_table_s5("fin_pft", fin_pft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=6)
    t_fin_ft, _ = _build_medoid_table_s5("fin_ft", fin_ft_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=6)
    t_fin_f, _ = _build_medoid_table_s5("fin_f", fin_f_idx, fi_cep, fi_bap, fi_vp, fi_prev, fi_next, fi_pos, fi_dur, fi_f0, N_FINAL_BINS_S2, k_max=4)

    # Load BZNSYP Stage 7 KB and transplant male-warped obstruent onsets + studio completion for sparse finals
    kb_f = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    m_on_of = _load_medoid_table(t_on_of, "on_of")
    m_on_grp = _load_medoid_table(t_on_grp, "on_grp")
    m_on_only = _load_medoid_table(t_on_only, "on_only")
    m_fin_oft = _load_medoid_table(t_fin_oft, "fin_oft")
    gv_map: dict[str, np.ndarray] = {
        str(k): v.astype(np.float64)
        for k, v in zip(t_fin_oft.pop("fin_gv_oft_keys"), t_fin_oft.pop("fin_gv_oft_std"))
    }
    eq_f2m_cep64 = _compute_f2m_eq_bias_cep64(m_fin_oft, kb_f.fin_oft)

    n_fin_native = len(m_fin_oft)
    n_fin_completed = 0
    for k, grp in kb_f.fin_oft.items():
        if k not in m_fin_oft or m_fin_oft[k].total_tokens < 4:
            warped_c = _warp_cep_f2m_linear(grp.cep, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=N_CEP) + eq_f2m_cep64[None, None, :]
            m_fin_oft[k] = MedoidGroup(
                cep=warped_c,
                bap=grp.bap.copy(),
                vp=grp.vp.copy(),
                ctx_prev=grp.ctx_prev.copy(),
                ctx_next=grp.ctx_next.copy(),
                ctx_pos=grp.ctx_pos.copy(),
                ctx_dur_ms=grp.ctx_dur_ms.copy(),
                ctx_f0_st=grp.ctx_f0_st.copy(),
                cluster_sz=grp.cluster_sz.copy(),
                total_tokens=max(4, min(12, int(grp.total_tokens))),
            )
            if k in kb_f.fin_gv_oft:
                gv_map[k] = kb_f.fin_gv_oft[k].copy()
            n_fin_completed += 1

    # Also complete sparse fin_ft / fin_pft / fin_f if completely absent
    m_fin_pft = _load_medoid_table(t_fin_pft, "fin_pft")
    m_fin_ft = _load_medoid_table(t_fin_ft, "fin_ft")
    m_fin_f = _load_medoid_table(t_fin_f, "fin_f")
    for tgt_tbl, src_tbl, min_tok in ((m_fin_pft, kb_f.fin_pft, 3), (m_fin_ft, kb_f.fin_ft, 2), (m_fin_f, kb_f.fin_f, 2)):
        for k, grp in src_tbl.items():
            if k not in tgt_tbl:
                warped_c = _warp_cep_f2m_linear(grp.cep, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=N_CEP) + eq_f2m_cep64[None, None, :]
                tgt_tbl[k] = MedoidGroup(
                    cep=warped_c, bap=grp.bap.copy(), vp=grp.vp.copy(),
                    ctx_prev=grp.ctx_prev.copy(), ctx_next=grp.ctx_next.copy(), ctx_pos=grp.ctx_pos.copy(),
                    ctx_dur_ms=grp.ctx_dur_ms.copy(), ctx_f0_st=grp.ctx_f0_st.copy(), cluster_sz=grp.cluster_sz.copy(),
                    total_tokens=max(min_tok, min(8, int(grp.total_tokens))),
                )

    for tgt_tbl, src_tbl in ((m_on_of, kb_f.on_of), (m_on_grp, kb_f.on_grp), (m_on_only, kb_f.on_only)):
        for k, grp in src_tbl.items():
            o_key = k.split("|", 1)[0]
            if o_key in OBS_ONSETS:
                tgt_tbl[k] = MedoidGroup(
                    cep=_warp_cep64_uv_male(grp.cep, alpha=UV_WARP_ALPHA, n_cep_out=N_CEP),
                    bap=grp.bap.copy(),
                    vp=grp.vp.copy(),
                    ctx_prev=grp.ctx_prev.copy(),
                    ctx_next=grp.ctx_next.copy(),
                    ctx_pos=grp.ctx_pos.copy(),
                    ctx_dur_ms=grp.ctx_dur_ms.copy(),
                    ctx_f0_st=np.zeros_like(grp.ctx_f0_st),
                    cluster_sz=grp.cluster_sz.copy(),
                    total_tokens=int(grp.total_tokens),
                )

    # Fill sparse sonorant onsets (m/n/l/r) with F2M warped studio medoids
    for k, grp in kb_f.on_of.items():
        o_key = k.split("|", 1)[0]
        if o_key in ("m", "n", "l", "r") and (k not in m_on_of or m_on_of[k].total_tokens < 3):
            warped_c = _warp_cep_f2m_linear(grp.cep, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=N_CEP) + eq_f2m_cep64[None, None, :]
            m_on_of[k] = MedoidGroup(
                cep=warped_c, bap=grp.bap.copy(), vp=grp.vp.copy(),
                ctx_prev=grp.ctx_prev.copy(), ctx_next=grp.ctx_next.copy(), ctx_pos=grp.ctx_pos.copy(),
                ctx_dur_ms=grp.ctx_dur_ms.copy(), ctx_f0_st=grp.ctx_f0_st.copy(), cluster_sz=grp.cluster_sz.copy(),
                total_tokens=max(3, min(8, int(grp.total_tokens))),
            )

    for tbl in (
        _pack_medoid_dict("on_of", m_on_of),
        _pack_medoid_dict("on_grp", m_on_grp),
        _pack_medoid_dict("on_only", m_on_only),
        _pack_medoid_dict("fin_oft", m_fin_oft),
        _pack_medoid_dict("fin_pft", m_fin_pft),
        _pack_medoid_dict("fin_ft", m_fin_ft),
        _pack_medoid_dict("fin_f", m_fin_f),
    ):
        payload.update(tbl)
    gv_keys = sorted(gv_map.keys())
    max_gvk = max((len(k) for k in gv_keys), default=1)
    gv_mat = np.stack([gv_map[k] for k in gv_keys], axis=0)
    payload["fin_gv_oft_keys"] = np.array(gv_keys, dtype=f"<U{max_gvk}")
    payload["fin_gv_oft_std"] = gv_mat.astype(np.float16)
    payload["fin_gv_glob"] = np.median(gv_mat, axis=0).astype(np.float16)

    # Native male final prototypes + sonorant onset prototypes; warped BZNSYP obstruent onset prototypes
    f_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    f_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    o_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    gi = 0; oi = 0
    for uid, rec in utt_recs.items():
        for s in rec["syls"]:
            o, f = s[2], s[3]
            f_end_acc[f].append(fi_cep[gi, -1, 1:9].astype(np.float64))
            f_start_acc[f].append(fi_cep[gi, 0, 1:9].astype(np.float64))
            if o and s[6] > 0 and oi < len(on_cep):
                o_start_acc[o].append(on_cep[oi, 0, 1:9].astype(np.float64))
                oi += 1
            gi += 1

    f_end_proto = {k: np.mean(v, axis=0) for k, v in f_end_acc.items()}
    f_start_proto = {k: np.mean(v, axis=0) for k, v in f_start_acc.items()}
    o_start_proto = {k: np.mean(v, axis=0) for k, v in o_start_acc.items()}
    for o_key, vec8 in kb_f.o_start_proto.items():
        if o_key in OBS_ONSETS:
            p10 = np.zeros((1, 10), dtype=np.float64); p10[0, 1:9] = vec8
            o_start_proto[o_key] = _warp_cep64_uv_male(p10, alpha=UV_WARP_ALPHA, n_cep_out=10)[0, 1:9]
        elif o_key not in o_start_proto:
            p10 = np.zeros((1, 10), dtype=np.float64); p10[0, 1:9] = vec8
            o_start_proto[o_key] = _warp_cep_f2m_linear(p10, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=10)[0, 1:9] + eq_f2m_cep64[1:9]
    for f_key, vec8 in kb_f.f_end_proto.items():
        if f_key not in f_end_proto:
            p10 = np.zeros((1, 10), dtype=np.float64); p10[0, 1:9] = vec8
            f_end_proto[f_key] = _warp_cep_f2m_linear(p10, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=10)[0, 1:9] + eq_f2m_cep64[1:9]
    for f_key, vec8 in kb_f.f_start_proto.items():
        if f_key not in f_start_proto:
            p10 = np.zeros((1, 10), dtype=np.float64); p10[0, 1:9] = vec8
            f_start_proto[f_key] = _warp_cep_f2m_linear(p10, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=10)[0, 1:9] + eq_f2m_cep64[1:9]
    payload.update(_pack_protos("f_end_proto", f_end_proto))
    payload.update(_pack_protos("f_start_proto", f_start_proto))
    payload.update(_pack_protos("o_start_proto", o_start_proto))

    # Build Ridge design matrix (gi == n_fin_total guaranteed since sp <= b - 1)
    assert gi == n_fin_total, f"Token alignment mismatch: {gi} != {n_fin_total}"
    X_fin = np.empty((gi, D_ACOUSTIC_FEAT_S7), dtype=np.float32)
    X_on = np.empty((oi, D_ACOUSTIC_FEAT_S7), dtype=np.float32)
    on_by_of: dict[str, list[int]] = defaultdict(list)
    on_by_og: dict[str, list[int]] = defaultdict(list)
    on_by_o: dict[str, list[int]] = defaultdict(list)

    gi = 0; oi = 0
    for uid, rec in utt_recs.items():
        syls = rec["syls"]; ns = len(syls)
        for si, s in enumerate(syls):
            _, _, o, f, t, dur_ms, on_ms, _, _, f3_st, _, pos_id, brk, pause_ms = s
            is_p = (si == 0 or pos_id == 0); is_n = (si == ns - 1 or pos_id == 2)
            row = extract_stage7_acoustic_features(
                prev_final="SIL" if is_p else syls[si - 1][3],
                prev_tone=0 if is_p else int(syls[si - 1][4]),
                next_onset="SIL" if is_n else syls[si + 1][2],
                next_final="SIL" if is_n else syls[si + 1][3],
                next_tone=0 if is_n else int(syls[si + 1][4]),
                pos_id=pos_id, dur_ms=dur_ms, on_ms=on_ms, f3_st=f3_st, brk=brk,
                pause_prev_ms=999.0 if is_p else float(syls[si - 1][13]),
                pause_after_ms=999.0 if is_n else pause_ms,
                f_end_proto=f_end_proto, o_start_proto=o_start_proto, f_start_proto=f_start_proto,
            )
            X_fin[gi] = row
            if o and on_ms > 0 and oi < len(on_cep):
                X_on[oi] = row
                on_by_of[f"{o}|{f}"].append(oi)
                on_by_og[f"{o}|{classify_final_group(f)}"].append(oi)
                on_by_o[o].append(oi)
                oi += 1
            gi += 1

    by_oft = fin_oft_idx
    by_pft = fin_pft_idx
    by_ft = fin_ft_idx

    c_dim = N_COARSE_CEP_S7
    Y_fin = fi_cep[:, :, :c_dim].reshape(gi, N_FINAL_BINS_S2 * c_dim)
    w_ft = {k: _fit_ridge(X_fin, Y_fin, idxs, lam=28.0) for k, idxs in by_ft.items() if len(idxs) >= 1}
    w_pft = {}
    for k, idxs in by_pft.items():
        if len(idxs) >= 8:
            _, f_p, t_p = k.split("|", 2)
            w_pft[k] = _fit_ridge(X_fin, Y_fin, idxs, lam=20.0, prior_W=w_ft.get(f"{f_p}|{t_p}"))
    w_oft, d_oft = {}, {}
    for k, idxs in by_oft.items():
        o_p, f_p, t_p = k.split("|", 2)
        parent = w_pft.get(f"{classify_onset_place(o_p)}|{f_p}|{t_p}", w_ft.get(f"{f_p}|{t_p}"))
        if len(idxs) >= 10:
            w_oft[k] = _fit_ridge(X_fin, Y_fin, idxs, lam=14.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res = Y_fin[arr].astype(np.float64) - (X_fin[arr].astype(np.float64) @ parent)
            d_oft[k] = ((len(idxs) / (len(idxs) + 5.0)) * np.mean(res, axis=0)).reshape(N_FINAL_BINS_S2, c_dim)

    # Sonorant onsets from native male Ridge; obstruents from exact linear male-warped BZNSYP Ridge
    Y_on = on_cep[:, :, :c_dim].reshape(oi, N_ONSET_BINS_S2 * c_dim)
    w_on_o = {k: _fit_ridge(X_on, Y_on, idxs, lam=30.0) for k, idxs in on_by_o.items() if len(idxs) >= 1 and k not in OBS_ONSETS}
    w_on_og = {}
    for k, idxs in on_by_og.items():
        o_p = k.split("|", 1)[0]
        if o_p not in OBS_ONSETS and len(idxs) >= 8:
            w_on_og[k] = _fit_ridge(X_on, Y_on, idxs, lam=20.0, prior_W=w_on_o.get(o_p))
    w_on_of, d_on_of = {}, {}
    for k, idxs in on_by_of.items():
        o_p, f_p = k.split("|", 1)
        if o_p in OBS_ONSETS:
            continue
        parent = w_on_og.get(f"{o_p}|{classify_final_group(f_p)}", w_on_o.get(o_p))
        if len(idxs) >= 8:
            w_on_of[k] = _fit_ridge(X_on, Y_on, idxs, lam=14.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res = Y_on[arr].astype(np.float64) - (X_on[arr].astype(np.float64) @ parent)
            d_on_of[k] = ((len(idxs) / (len(idxs) + 5.0)) * np.mean(res, axis=0)).reshape(N_ONSET_BINS_S2, c_dim)

    # Exact linear operator M_uv (28, 28) mapping female coarse cep[:28] -> warped male cep[:28]
    M_uv = _warp_cep64_uv_male(np.eye(c_dim, dtype=np.float64), alpha=UV_WARP_ALPHA, n_cep_out=c_dim)  # (c_dim, c_dim) rows = outputs of basis i
    # Wait: for row vector v @ M_uv vs M_uv.T @ v: basis[i] -> M_uv[i, :] so v @ M_uv maps row v -> warped row!
    v_test = np.random.default_rng(42).normal(size=(5, c_dim))
    assert np.allclose(v_test @ M_uv, _warp_cep64_uv_male(v_test, alpha=UV_WARP_ALPHA, n_cep_out=c_dim), atol=1e-10)

    for k, wf in kb_f.w_on_o.items():
        if k.split("|", 1)[0] in OBS_ONSETS:
            w_on_o[k] = (wf.reshape(D_ACOUSTIC_FEAT_S7, N_ONSET_BINS_S2, c_dim) @ M_uv).reshape(D_ACOUSTIC_FEAT_S7, N_ONSET_BINS_S2 * c_dim)
    for k, wf in kb_f.w_on_og.items():
        if k.split("|", 1)[0] in OBS_ONSETS:
            w_on_og[k] = (wf.reshape(D_ACOUSTIC_FEAT_S7, N_ONSET_BINS_S2, c_dim) @ M_uv).reshape(D_ACOUSTIC_FEAT_S7, N_ONSET_BINS_S2 * c_dim)
    for k, wf in kb_f.w_on_of.items():
        if k.split("|", 1)[0] in OBS_ONSETS:
            w_on_of[k] = (wf.reshape(D_ACOUSTIC_FEAT_S7, N_ONSET_BINS_S2, c_dim) @ M_uv).reshape(D_ACOUSTIC_FEAT_S7, N_ONSET_BINS_S2 * c_dim)
    for k, df in kb_f.d_on_of.items():
        if k.split("|", 1)[0] in OBS_ONSETS:
            d_on_of[k] = df @ M_uv

    Y_bap = fi_bap.reshape(gi, N_FINAL_BINS_S2 * N_BAP)
    w_bap_ft = {k: _fit_ridge(X_fin, Y_bap, idxs, lam=28.0) for k, idxs in by_ft.items() if len(idxs) >= 1}
    for k, wf in kb_f.w_bap_ft.items():
        if k not in w_bap_ft:
            w_bap_ft[k] = wf.copy()

    # Exact linear F2M operator M_v (28, 28) + LTAS bias b_v (28,) for sparse/missing final Ridge completion
    M_v = _warp_cep_f2m_linear(np.eye(c_dim, dtype=np.float64), _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=c_dim)
    b_v = eq_f2m_cep64[:c_dim]
    v_test_f2m = np.random.default_rng(7).normal(size=(4, c_dim))
    assert np.allclose(v_test_f2m @ M_v, _warp_cep_f2m_linear(v_test_f2m, _F2M_OUT_KNOTS, _F2M_SRC_KNOTS, n_cep_out=c_dim), atol=1e-10)

    def _transform_fin_w(wf: np.ndarray) -> np.ndarray:
        wm = wf.reshape(D_ACOUSTIC_FEAT_S7, N_FINAL_BINS_S2, c_dim) @ M_v
        wm[0, :, :] += b_v[None, :]
        return wm.reshape(D_ACOUSTIC_FEAT_S7, N_FINAL_BINS_S2 * c_dim)

    n_w_oft_native = len(w_oft)
    n_w_oft_completed = 0
    for k, wf in kb_f.w_ft.items():
        if k not in w_ft:
            w_ft[k] = _transform_fin_w(wf)
    for k, wf in kb_f.w_pft.items():
        if k not in w_pft:
            w_pft[k] = _transform_fin_w(wf)
    for k, wf in kb_f.w_oft.items():
        if k not in w_oft:
            w_oft[k] = _transform_fin_w(wf)
            d_oft.pop(k, None)
            n_w_oft_completed += 1
    print(
        f"Studio male-warped completion: fin_oft {n_fin_native} native + {n_fin_completed} completed = {len(m_fin_oft)}; "
        f"w_oft {n_w_oft_native} native + {n_w_oft_completed} completed = {len(w_oft)}",
        flush=True,
    )

    for prefix, wmap in (
        ("w_ft", w_ft), ("w_pft", w_pft), ("w_oft", w_oft), ("d_oft", d_oft),
        ("w_on_o", w_on_o), ("w_on_og", w_on_og), ("w_on_of", w_on_of), ("d_on_of", d_on_of),
        ("w_bap_ft", w_bap_ft),
    ):
        payload.update(_pack_weights(prefix, wmap))

    on_g_idx = int(np.argmin(np.sum((on_cep[:, :, 1:40].astype(np.float32) - np.mean(on_cep[:, :, 1:40].astype(np.float32), axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["on_glob_cep"] = on_cep[on_g_idx].astype(np.float16)
    payload["on_glob_bap"] = on_bap[on_g_idx].astype(np.float16)
    payload["on_glob_vp"] = on_vp[on_g_idx].astype(np.float16)
    fi_g_idx = int(np.argmin(np.sum((fi_cep[:, :, 1:40].astype(np.float32) - np.mean(fi_cep[:, :, 1:40].astype(np.float32), axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["fin_glob_cep"] = fi_cep[fi_g_idx].astype(np.float16)
    payload["fin_glob_bap"] = fi_bap[fi_g_idx].astype(np.float16)
    payload["fin_glob_vp"] = fi_vp[fi_g_idx].astype(np.float16)

    # Obstruent timings: 0.92 * human-labeled BZNSYP onset_ms + BZNSYP onset_frac / onset_uv_frac; sonorants: native male
    on_keys = sorted(set(onset_frac_list.keys()) | set(kb_f.onset_frac.keys()))
    on_keys = [k for k in on_keys if k in onset_frac_list or k in OBS_ONSETS]
    max_ok = max((len(k) for k in on_keys), default=1)
    payload["onset_frac_keys"] = np.array(on_keys, dtype=f"<U{max_ok}")
    payload["onset_frac_vals"] = np.array(
        [kb_f.onset_frac.get(k, float(np.median(onset_frac_list[k]))) if k in OBS_ONSETS else float(np.median(onset_frac_list[k])) for k in on_keys],
        dtype=np.float32,
    )
    payload["onset_ms_vals"] = np.array(
        [0.92 * kb_f.onset_ms[k] if (k in OBS_ONSETS and k in kb_f.onset_ms) else float(np.median(onset_ms_list[k])) for k in on_keys],
        dtype=np.float32,
    )
    uv_keys = sorted(set(onset_uv_list.keys()) | (set(kb_f.onset_uv_frac.keys()) & OBS_ONSETS))
    max_uvk = max((len(k) for k in uv_keys), default=1)
    payload["onset_uv_keys"] = np.array(uv_keys, dtype=f"<U{max_uvk}")
    payload["onset_uv_vals"] = np.array(
        [kb_f.onset_uv_frac.get(k, float(np.median(onset_uv_list[k]))) if k in OBS_ONSETS else float(np.median(onset_uv_list[k])) for k in uv_keys],
        dtype=np.float32,
    )
    payload["sil_cep64"] = sil_cep64
    payload["sil_bap6"] = sil_bap6
    payload["speaker_f0_med_hz"] = np.array([float(np.median(utt_f0_meds))], dtype=np.float32)
    payload["ref_log_amp"] = np.array([float(np.median(utt_log_refs))], dtype=np.float32)
    payload["n_train_utts"] = np.array([n_utts], dtype=np.int32)
    payload["c_dim"] = np.array([c_dim], dtype=np.int32)
    payload["is_trueenv"] = np.array([0], dtype=np.int32)

    OUT_KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_KB_PATH, **payload)
    kb7_m = AcousticKnowledgeStage7.load(OUT_KB_PATH)
    assert kb7_m.n_train_utts == n_utts and not kb7_m.is_trueenv

    # Synthesize 16 punctuated prose calibration sentences for analyzer-matched male base speaker profile
    prof_m, prof_meta = _build_analyzer_matched_male_profile(kb7_m, sorted(ssb0073_wavs), list(_MALE_CAL_TEXTS))
    OUT_PROFILE_PATH.write_text(prof_m.to_json(), encoding="utf-8")
    load_base_male_speaker_profile.cache_clear()

    summary = {
        "speakers": list(speakers),
        "ml_weights_mb": 0.0,
        "n_train_utts": n_utts,
        "n_heldout_utts": heldout_tot,
        "is_trueenv": False,
        "uv_warp_alpha": UV_WARP_ALPHA,
        "clean_finals": f"{n_fin_clean}/{n_fin_total}",
        "fin_oft_native": n_fin_native,
        "fin_oft_completed": n_fin_completed,
        "w_oft_native": n_w_oft_native,
        "w_oft_completed": n_w_oft_completed,
        "ref_log_amp": round(float(payload["ref_log_amp"][0]), 4),
        "npz_size_mb": round(OUT_KB_PATH.stat().st_size / (1024 * 1024), 2),
        "speaker_f0_med_hz": round(float(payload["speaker_f0_med_hz"][0]), 2),
        "profile_f0_hz": prof_m.f0_median_hz,
        "profile_f14_hz": prof_m.true_f14_hz,
        "profile_mel_q32_std": round(float(np.std(prof_m.true_env_mel_q32)), 4) if prof_m.true_env_mel_q32 else 0.0,
        "profile_rate_hz": prof_m.syllable_rate_hz,
        "profile_pause_ms": prof_m.mean_pause_ms,
        **prof_meta,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved Male Stage 7 KB v2:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force-decode", action="store_true")
    ap.add_argument("--force-align", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.download_only:
        step_download()
    if args.all or args.decode:
        step_decode_and_manifest(force=args.force_decode)
    if args.all or args.align:
        step_align(force=args.force_align)
    if args.all or args.build:
        step_build_kb_and_profile(max_workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
