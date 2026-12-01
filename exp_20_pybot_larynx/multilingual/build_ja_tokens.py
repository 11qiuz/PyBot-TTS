#!/usr/bin/env python3
"""Build JSUT TRAIN acoustic token bank and Japanese empirical duration tables (zero leakage)."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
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
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_CEP, SR  # noqa: E402
from exp_20_pybot_larynx.clone import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.multilingual.ja_frontend import (  # noqa: E402
    PROSODY_JA_TABLES_PATH,
    parse_openjtalk_fullcontext,
    split_openjtalk_phone,
)
from exp_20_pybot_larynx.multilingual.schema import lookup_ipa_info  # noqa: E402

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora")
JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
DEFAULT_TOKENS_OUT = EXP_DIR / "crossling_data" / "ja_jsut_train_tokens.pkl"
DEFAULT_JSUT_PROFILE_OUT = EXP_DIR / "multilingual" / "jsut_source_profile.json"
N_BINS_M = 5


def _worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _bin_segment(arr: np.ndarray, n_bins: int = N_BINS_M) -> np.ndarray:
    n = len(arr)
    if n <= 0:
        raise ValueError("Empty segment")
    if n >= n_bins:
        edges = np.linspace(0, n, n_bins + 1, dtype=np.int32)
        out = [np.mean(arr[edges[b] : edges[b + 1]], axis=0) for b in range(n_bins)]
        return np.stack(out, axis=0)
    xp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    xq = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
    if arr.ndim == 1:
        return np.interp(xq, xp, arr)
    cols = [np.interp(xq, xp, arr[:, d]) for d in range(arr.shape[1])]
    return np.stack(cols, axis=1)


def _decode_24k_mono(wav_bytes: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float64")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != SR:
        frac = Fraction(SR, int(sr)).limit_denominator(100)
        x = resample_poly(x, frac.numerator, frac.denominator)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.99:
        x = x * (0.99 / peak)
    return x


def _worker_process_utt(task: tuple[str, bytes, list[str]]) -> dict[str, Any]:
    uid, wav_bytes, lab_lines = task
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    x = _decode_24k_mono(wav_bytes)
    log_env, f0_hz, voiced, bap6 = analyze_true_harmonic_env(x, sr=SR, hop=HOP, n_fft=1024, bap_scale=0.50)
    n_fr = len(log_env)

    vm_f0 = voiced & (f0_hz >= 60.0) & (f0_hz <= 480.0)
    utt_log_ref = (
        float(np.median(np.mean(log_env[vm_f0], axis=1)))
        if np.any(vm_f0)
        else float(np.median(np.mean(log_env, axis=1)))
    )
    cep64 = log_env_to_cep(log_env - utt_log_ref, n_cep=N_CEP)

    # Parse .lab timestamps + fullcontext labels
    parsed_spans: list[tuple[int, int, dict[str, Any]]] = []
    for raw in lab_lines:
        parts = raw.strip().split(None, 2)
        if len(parts) < 3:
            continue
        t0_fr = max(0, min(n_fr, int(round((int(parts[0]) * 1e-7) / 0.005))))
        t1_fr = max(t0_fr, min(n_fr, int(round((int(parts[1]) * 1e-7) / 0.005))))
        parsed = parse_openjtalk_fullcontext([parts[2]])
        if parsed:
            parsed_spans.append((t0_fr, t1_fr, parsed[0]))

    # Track accent-phrase IDs identically to JapaneseFrontend
    phrase_id = 0
    prev_a2: int | None = None
    items: list[tuple[int, int, dict[str, Any], int]] = []
    for t0_fr, t1_fr, info in parsed_spans:
        ph = info["phone"]
        if ph in ("pau", "sil"):
            phrase_id += 1
            prev_a2 = None
            items.append((t0_fr, t1_fr, info, -1))
            continue
        a2 = info["a2"]
        if prev_a2 is not None and a2 is not None and a2 == 1 and prev_a2 > 1 and items and items[-1][2]["phone"] not in ("pau", "sil"):
            phrase_id += 1
        items.append((t0_fr, t1_fr, info, phrase_id))
        if a2 is not None:
            prev_a2 = a2

    n_items = len(items)
    dur_samples: dict[str, list[float]] = defaultdict(list)
    utt_tokens: list[dict[str, Any]] = []
    phrase_phone_counts: dict[int, int] = defaultdict(int)

    # Pre-split tokens to know phrase_phone_counts cleanly
    prelim: list[dict[str, Any]] = []
    for idx_i, (t0_fr, t1_fr, info, pid) in enumerate(items):
        tok = info["phone"]
        if tok in ("pau", "sil"):
            continue
        if tok == "cl":
            dur_ms = float(max(0, t1_fr - t0_fr) * 5.0)
            if dur_ms >= 15.0:
                dur_samples["ja:cl"].append(dur_ms)
            continue

        nf_tot = max(1, t1_fr - t0_fr)
        splits = split_openjtalk_phone(tok)
        a2 = max(1, int(info["a2"] or 1))
        acc_type = int(info["f2"] or 0)
        if acc_type == 0:
            is_high = a2 >= 2
            is_nuc = False
        elif acc_type == 1:
            is_high = a2 == 1
            is_nuc = a2 == 1
        else:
            is_high = 2 <= a2 <= acc_type
            is_nuc = a2 == acc_type
        stress = 2 if is_nuc else (1 if is_high else 0)

        nxt_is_pause = idx_i + 1 >= n_items or items[idx_i + 1][2]["phone"] in ("pau", "sil", "cl")
        prv_is_pause = idx_i == 0 or items[idx_i - 1][2]["phone"] in ("pau", "sil", "cl")
        pause_after = 120.0 if nxt_is_pause else 0.0
        pause_prev = 120.0 if prv_is_pause else 0.0

        cur = t0_fr
        for s_idx, (ipa_s, frac, is_dev) in enumerate(splits):
            if s_idx == len(splits) - 1:
                e = t1_fr
            else:
                e = min(t1_fr - 1, max(cur + 1, cur + int(round(nf_tot * frac)))) if nf_tot >= 2 else t1_fr
            s = min(cur, max(0, e - 1)) if t1_fr > t0_fr else cur
            cur = e
            if e <= s or e > n_fr or s < 0:
                continue
            seg_ms = float((e - s) * 5.0)
            pk = f"ja:{ipa_s}"
            if len(splits) == 1 and not is_dev and 15.0 <= seg_ms <= 450.0:
                dur_samples[pk].append(seg_ms)

            cep_5 = _bin_segment(cep64[s:e], N_BINS_M).astype(np.float16)
            bap_5 = _bin_segment(bap6[s:e], N_BINS_M).astype(np.float16)
            vp_5 = _bin_segment(voiced[s:e].astype(np.float64), N_BINS_M).astype(np.float16)

            f0_seg = f0_hz[s:e]
            v_seg = voiced[s:e] & (f0_seg >= 60.0) & (f0_seg <= 480.0)
            if np.any(v_seg):
                f0_med_hz = float(np.median(f0_seg[v_seg]))
                f0_filled = np.where(v_seg, f0_seg, f0_med_hz)
                f0_hz_5 = _bin_segment(f0_filled, N_BINS_M).astype(np.float32)
            else:
                f0_med_hz = 0.0
                f0_hz_5 = np.zeros(N_BINS_M, dtype=np.float32)

            ipa_info = lookup_ipa_info(ipa_s)
            v_frac = float(np.mean(vp_5))
            if is_dev:
                purity_ok = False
            elif ipa_info.voiced and not ipa_info.manner == "stop":
                purity_ok = (e - s) >= 3 and v_frac >= 0.45
            else:
                purity_ok = (e - s) >= 2

            phrase_phone_counts[pid] += 1
            prelim.append(
                {
                    "utt_id": uid,
                    "phone_idx": len(prelim),
                    "word_idx": pid,
                    "lang": "ja",
                    "ipa": ipa_s,
                    "allophone": ipa_s,
                    "stress": stress,
                    "cep_5": cep_5,
                    "bap_5": bap_5,
                    "vp_5": vp_5,
                    "dur_ms": seg_ms,
                    "_f0_med_hz": f0_med_hz,
                    "_f0_hz_5": f0_hz_5,
                    "pause_prev_ms": pause_prev if s_idx == 0 else 0.0,
                    "pause_after_ms": pause_after if s_idx == len(splits) - 1 else 0.0,
                    "purity_ok": purity_ok,
                    "is_func": False,
                }
            )

    # Annotate phrase-level word_n_phones & initial/final
    for i, t in enumerate(prelim):
        pid = int(t["word_idx"])
        t["word_n_phones"] = phrase_phone_counts[pid]
        t["is_word_initial"] = (i == 0) or (prelim[i - 1]["word_idx"] != pid) or (t["pause_prev_ms"] >= 20.0)
        t["is_word_final"] = (i == len(prelim) - 1) or (prelim[i + 1]["word_idx"] != pid) or (t["pause_after_ms"] >= 20.0)
        utt_tokens.append(t)

    return {
        "uid": uid,
        "utt_log_ref": utt_log_ref,
        "f0_med_hz": float(np.median(f0_hz[vm_f0])) if np.any(vm_f0) else 0.0,
        "dur_samples": dict(dur_samples),
        "tokens": utt_tokens,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--eval-json", type=Path, default=JA_EVAL_JSON)
    ap.add_argument("--tokens-out", type=Path, default=DEFAULT_TOKENS_OUT)
    ap.add_argument("--prosody-out", type=Path, default=PROSODY_JA_TABLES_PATH)
    ap.add_argument("--profile-out", type=Path, default=DEFAULT_JSUT_PROFILE_OUT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    eval_obj = json.loads(args.eval_json.read_text(encoding="utf-8"))
    excluded_ids = set(str(x) for x in eval_obj["excluded_train_ids"])
    if len(excluded_ids) != 100:
        raise AssertionError(f"Expected 100 excluded_train_ids in {args.eval_json}, got {len(excluded_ids)}")

    jsut_dir = args.cache_root / "jsut_parquet"
    lab_dir = args.cache_root / "jsut_lab"
    parquet_files = sorted(jsut_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {jsut_dir}")

    all_tokens: list[dict[str, Any]] = []
    utt_log_refs: list[float] = []
    utt_f0_meds: list[float] = []
    dur_acc: dict[str, list[float]] = defaultdict(list)
    seen_train_ids: set[str] = set()
    profile_wavs_24k: list[np.ndarray] = []

    print(f"[build_ja_tokens] Scanning {len(parquet_files)} JSUT shards (excluding {len(excluded_ids)} heldout IDs, workers={args.workers})...", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for shard_idx, pq_path in enumerate(parquet_files):
            tbl = pq.read_table(pq_path, columns=["audio"])
            tasks: list[tuple[str, bytes, list[str]]] = []
            for audio in tbl["audio"].to_pylist():
                ap_str = str((audio or {}).get("path") or "")
                m = re.search(r"(BASIC5000_\d{4})", ap_str)
                if not m:
                    continue
                uid = m.group(1)
                if uid in excluded_ids:
                    continue
                lab_p = lab_dir / f"{uid}.lab"
                if not lab_p.is_file():
                    continue
                seen_train_ids.add(uid)
                wav_bytes = audio["bytes"]
                if uid <= "BASIC5000_0060":
                    profile_wavs_24k.append(_decode_24k_mono(wav_bytes))
                lab_lines = lab_p.read_text(encoding="utf-8").splitlines()
                tasks.append((uid, wav_bytes, lab_lines))

            for res in ex.map(_worker_process_utt, tasks, chunksize=24):
                utt_log_refs.append(res["utt_log_ref"])
                if res["f0_med_hz"] > 0.0:
                    utt_f0_meds.append(res["f0_med_hz"])
                for k, vals in res["dur_samples"].items():
                    dur_acc[k].extend(vals)
                all_tokens.extend(res["tokens"])

            print(
                f"[build_ja_tokens] shard {shard_idx + 1}/{len(parquet_files)} done: "
                f"train_utts={len(seen_train_ids)}, tokens={len(all_tokens)} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if seen_train_ids & excluded_ids:
        raise AssertionError("CRITICAL LEAKAGE: held-out IDs appeared in training tokens")
    if len(seen_train_ids) != 4900:
        raise AssertionError(f"Expected 4900 training utterances, got {len(seen_train_ids)}")

    speaker_f0_med_hz = float(np.median(utt_f0_meds))
    ref_log_amp = float(np.median(utt_log_refs))

    # Fill F0 semitones relative to speaker_f0_med_hz & remove temporary raw Hz fields
    for tok in all_tokens:
        f0_m = float(tok.pop("_f0_med_hz"))
        f0_5 = tok.pop("_f0_hz_5")
        if f0_m > 0.0:
            tok["f0_med_st"] = float(12.0 * math.log2(f0_m / speaker_f0_med_hz))
            tok["f0_st_5"] = (12.0 * np.log2(np.maximum(f0_5, 40.0) / speaker_f0_med_hz)).astype(np.float32)
        else:
            tok["f0_med_st"] = 0.0
            tok["f0_st_5"] = np.zeros(N_BINS_M, dtype=np.float32)

    # Save prosody_ja_tables.npz (allow_pickle=False)
    p_keys = sorted(dur_acc.keys())
    med_durs = np.array([float(np.median(dur_acc[k])) for k in p_keys], dtype=np.float32)
    tok_cnts = np.array([len(dur_acc[k]) for k in p_keys], dtype=np.int32)
    max_len = max((len(k) for k in p_keys), default=1)
    args.prosody_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.prosody_out,
        phone_keys=np.array(p_keys, dtype=f"<U{max_len}"),
        med_dur_ms=med_durs,
        tok_counts=tok_cnts,
    )
    print(f"[build_ja_tokens] Saved {args.prosody_out} ({len(p_keys)} JA phone duration entries)", flush=True)

    payload = {
        "speaker_f0_med_hz": speaker_f0_med_hz,
        "ref_log_amp": ref_log_amp,
        "n_utts": len(seen_train_ids),
        "n_tokens": len(all_tokens),
        "excluded_train_ids": sorted(excluded_ids),
        "tokens": all_tokens,
    }
    args.tokens_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.tokens_out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[build_ja_tokens] Saved {args.tokens_out} ({len(all_tokens):,} tokens)", flush=True)

    # Extract jsut_source_profile.json from 60 clean training WAVs (BASIC5000_0001..0060)
    jsut_prof = extract_clone_profile(profile_wavs_24k, name="jsut_basic5000_train", profile_id="jsut_train")
    args.profile_out.parent.mkdir(parents=True, exist_ok=True)
    args.profile_out.write_text(jsut_prof.to_json(), encoding="utf-8")
    print(
        f"[build_ja_tokens] Saved {args.profile_out} (F0={jsut_prof.f0_median_hz:.2f} Hz, "
        f"voiced={jsut_prof.total_voiced_s:.1f}s across {len(profile_wavs_24k)} utts)",
        flush=True,
    )
    print(
        f"[build_ja_tokens] DONE: {args.tokens_out} ({len(all_tokens):,} tokens, "
        f"F0_med={speaker_f0_med_hz:.2f} Hz, ref_log_amp={ref_log_amp:.4f}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
