"""Stage P9 generalized target/parallel Mandarin 0.0 MB bank builder.

Builds target-specific `MultilingualIPAKnowledge` NPZ (`allow_pickle=False`) and matching
source profile/pool from either local real recordings (L4r) or Colab F5 FLAC output (L4 / Phase 1).
Does not modify frozen `zh_nat_p6_bank.py`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BAP, N_BINS, N_CEP, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import _stratify_and_select_tokens
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import (
    _extract_tokens_from_warped_rec,
    _pack_zhen_kb,
    _raw_rec_to_analyzed,
    _worker_init_threads,
)
from exp_v11_align_gmm.gmm_hmm_aligner import _train_and_align_gmm
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm

from .en_nat_p5_female_bank import _is_valid_audio_bytes
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    _build_p6_source_profile,
    _decode_24k_mono_bytes,
    _read_24k_pcm,
    _safe_analyze_zh_utt_task,
)
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT

REAL_BANKS_DIR = OUT_ROOT / "banks_real"
F5_BANKS_DIR = OUT_ROOT / "banks_f5"


def _load_wav24_any(wav_src: Path | str | bytes) -> np.ndarray:
    if isinstance(wav_src, (bytes, bytearray)):
        raw = bytes(wav_src)
        if not _is_valid_audio_bytes(raw):
            raise ValueError("Invalid audio bytes")
        arr, _ = _decode_24k_mono_bytes(raw)
        return arr
    p = Path(wav_src)
    arr, _ = _read_24k_pcm(p)
    return arr


def _estimate_f0_hint(arrays: Sequence[np.ndarray], default_hz: float = 160.0) -> float:
    vals: list[float] = []
    for arr in arrays[:12]:
        _, f0, voi, _ = analyze_true_harmonic_env(arr, sr=SR)
        vm = voi & (f0 > 50.0)
        if np.any(vm):
            vals.append(float(np.median(f0[vm])))
    return float(np.median(vals)) if vals else float(default_hz)


def _filter_tokens_by_shared_keys(
    raw_tokens: list[dict[str, Any]],
    shared_token_keys: set[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Optional Phase 1 helper: keep tokens matching a shared `(utt_id, ipa, pos_tag)` keyset."""
    out = []
    for tok in raw_tokens:
        k = (str(tok.get("utt_id", "")), str(tok.get("ipa", "")), str(tok.get("ctx_pns", "")))
        if k in shared_token_keys:
            out.append(tok)
    return out


def build_target_zh_bank(
    bank_name: str,
    tasks: Sequence[tuple[str, str, Path | str | bytes]],
    out_dir: Path,
    *,
    max_utts: int | None = None,
    shared_token_keys: set[tuple[str, str, str]] | None = None,
    workers: int = 8,
    base_f0_hint: float | None = None,
    log=print,
) -> dict[str, Any]:
    """Build one target-specific `0.0 MB` Mandarin bank (`knowledge_<bank_name>.npz`, `allow_pickle=False`)."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_tasks = list(tasks[: int(max_utts)]) if max_utts is not None else list(tasks)
    if len(use_tasks) < 30:
        raise RuntimeError(f"Too few utterances ({len(use_tasks)}) for bank {bank_name}")

    decoded: list[tuple[str, str, np.ndarray]] = []
    for uid, txt, wav_src in use_tasks:
        try:
            arr24 = _load_wav24_any(wav_src)
        except Exception:
            continue
        if len(arr24) < int(0.35 * SR):
            continue
        decoded.append((str(uid), str(txt).strip(), arr24))

    if len(decoded) < 30:
        raise RuntimeError(f"Too few valid decoded utterances ({len(decoded)}) for bank {bank_name}")

    f0_hint = float(base_f0_hint) if base_f0_hint is not None else _estimate_f0_hint([x[2] for x in decoded])
    ana_tasks = [(uid, bank_name, "zh", f0_hint, txt, arr24, None) for uid, txt, arr24 in decoded]

    log(f"[P9-Bank] Analyzing {len(ana_tasks)} utterances for {bank_name} (f0_hint={f0_hint:.1f}Hz, workers={workers})...", flush=True)
    if int(workers) > 1 and len(ana_tasks) >= 8:
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
            raw_recs = [r for r in ex.map(_safe_analyze_zh_utt_task, ana_tasks, chunksize=12) if r is not None]
    else:
        raw_recs = [r for r in (_safe_analyze_zh_utt_task(t) for t in ana_tasks) if r is not None]

    recs = [_raw_rec_to_analyzed(r) for r in raw_recs]
    if len(recs) < 25:
        raise RuntimeError(f"Too few analyzed utterances for {bank_name}: {len(recs)}")

    ixs = np.linspace(0, len(recs) - 1, min(24, len(recs)), dtype=int)
    dry_waves = [_rms_norm(recs[int(ix)]["wav"].astype(np.float64), target_dbfs=-20.0) for ix in ixs]
    dry_prof = extract_clone_profile(
        dry_waves,
        name=f"P9_{bank_name.upper()}_DRY",
        profile_id=f"p9_{bank_name}_dry",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    dry_prof_p = out_dir / f"{bank_name}_dry_profile.json"
    dry_prof_p.write_text(json.dumps(dry_prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    f0_vals, amp_vals = [], []
    for rec in recs:
        fe = rec["feats"]
        vm = fe.voiced & (fe.f0_hz > 50.0)
        if np.any(vm):
            f0_vals.append(float(np.median(fe.f0_hz[vm])))
            amp_vals.append(float(np.median(np.mean(fe.log_env[vm, 1:257], axis=1))))
    spk_f0 = float(np.median(f0_vals)) if f0_vals else float(dry_prof.f0_median_hz)
    ref_amp = float(np.median(amp_vals)) if amp_vals else -4.6

    warped_recs = [
        {
            "id": str(rec["id"]),
            "raw_id": str(rec["id"]),
            "speaker": str(rec["speaker"]),
            "wav": rec["wav"],
            "feats": rec["feats"],
            "bap6": rec["bap6"],
            "ipas": rec["ipas"],
            "plan_phones": rec["plan_phones"],
        }
        for rec in recs
    ]
    gmm, bounds_map = _train_and_align_gmm(warped_recs, n_em=4, sr=SR, hop=HOP)
    del gmm

    raw_tokens: list[dict[str, Any]] = []
    for wrec in warped_recs:
        bnds = bounds_map.get(wrec["id"])
        if bnds:
            raw_tokens.extend(_extract_tokens_from_warped_rec(wrec, "zh", bnds))

    if shared_token_keys is not None:
        raw_tokens = _filter_tokens_by_shared_keys(raw_tokens, shared_token_keys)

    picked = _stratify_and_select_tokens(raw_tokens, lang="zh", max_total_tokens=22000, max_per_ctx=48)
    sil_cep64 = np.zeros(N_CEP, dtype=np.float32)
    sil_cep64[0] = float((-16.0 - ref_amp) * math.sqrt(N_BINS))
    sil_bap6 = np.full(N_BAP, 0.99, dtype=np.float32)

    kb_path = out_dir / f"knowledge_{bank_name}.npz"
    pack_info = _pack_zhen_kb(
        out_path=kb_path,
        tokens_by_lang={"zh": picked, "en": []},
        sil_cep64=sil_cep64,
        sil_bap6=sil_bap6,
        speaker_f0_med_hz=spk_f0,
        ref_log_amp=ref_amp,
        n_train_utts=len(recs),
        k_max=6,
    )
    prof_texts = [recs[int(ix)]["text"] for ix in ixs]
    src_info = _build_p6_source_profile(
        bank_name=bank_name,
        kb_path=kb_path,
        dry_prof=dry_prof,
        texts=prof_texts,
        out_dir=out_dir,
    )

    summary = {
        "schema": "zh-nat-p9-bank-build-v1",
        "bank": bank_name,
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "n_utts_requested": len(use_tasks),
        "n_utts_used": len(recs),
        "n_raw_tokens": len(raw_tokens),
        "speaker_f0_med_hz": round(spk_f0, 2),
        "ref_log_amp": round(ref_amp, 4),
        "kb_path": str(kb_path),
        "dry_profile_path": str(dry_prof_p),
        **pack_info,
        "source_profile": src_info,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    write_json(out_dir / "build_summary.json", summary)
    log(
        f"[P9-Bank-Done] {bank_name}: utts={len(recs)} tokens={pack_info['n_tokens']} "
        f"f0={spk_f0:.1f}Hz size={pack_info['npz_size_mb']}MB time={summary['build_time_s']}s",
        flush=True,
    )
    return summary


def build_real_target_banks(
    *,
    manifest_path: Path = MANIFEST_PATH,
    targets: Sequence[str] = ("ssb0139", "ssb0966", "neuvillette"),
    n_utts: int = 300,
    out_root: Path = REAL_BANKS_DIR,
    workers: int = 8,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    """Build real-recording dedicated banks (`L4r`) from frozen `heldout_manifest.json`."""
    mf = read_json(manifest_path)
    out: dict[str, Any] = {}
    for tgt in targets:
        td = mf["targets"][tgt]
        pool = list(td.get("real_bank_pool") or [])
        if len(pool) < 50:
            log(f"[P9-Bank] Skipping real bank for {tgt}: pool={len(pool)} < 50", flush=True)
            continue
        use_n = min(int(n_utts), len(pool))
        bank_name = f"real_{tgt}_n{use_n}"
        bank_dir = out_root / f"{tgt}_n{use_n}"
        sum_p = bank_dir / "build_summary.json"
        if not force and sum_p.is_file() and (bank_dir / f"knowledge_{bank_name}.npz").is_file():
            log(f"[P9-Bank] Reusing cached {bank_name} at {bank_dir}", flush=True)
            out[tgt] = read_json(sum_p)
            continue
        tasks = [(str(r["id"]), str(r["text"]), Path(str(r["path"]))) for r in pool[:use_n]]
        out[tgt] = build_target_zh_bank(
            bank_name,
            tasks,
            bank_dir,
            max_utts=use_n,
            workers=workers,
            base_f0_hint=float(td.get("f0_med_hz") or 150.0),
            log=log,
        )
    return out


def build_f5_target_banks(
    *,
    f5_dir: Path,
    manifest_path: Path = MANIFEST_PATH,
    targets: Sequence[str] | None = None,
    n_utts_list: Sequence[int] = (100, 200, 500),
    out_root: Path = F5_BANKS_DIR,
    workers: int = 8,
    force: bool = False,
    log=print,
) -> dict[str, dict[int, Any]]:
    """Build F5 target-specific banks (`L4` + N-scan) from Colab F5 output directory."""
    f5_mf_p = f5_dir / "manifest.json"
    if not f5_mf_p.is_file():
        raise FileNotFoundError(f"Missing Colab F5 manifest: {f5_mf_p}")
    f5_mf = read_json(f5_mf_p)
    held_mf = read_json(manifest_path)

    by_tgt: dict[str, list[dict[str, Any]]] = {}
    for rec in f5_mf.get("records", []):
        if rec.get("split_kind", "bank500") != "bank500":
            continue
        if not rec.get("sanity_ok", True):
            continue
        tgt = str(rec["target"])
        by_tgt.setdefault(tgt, []).append(rec)

    sel_targets = list(targets) if targets else sorted(by_tgt.keys())
    results: dict[str, dict[int, Any]] = {}
    for tgt in sel_targets:
        recs = by_tgt.get(tgt, [])
        if not recs:
            log(f"[P9-Bank] No F5 bank500 records for {tgt}", flush=True)
            continue
        td = held_mf["targets"].get(tgt, {})
        f0_hint = float(td.get("f0_med_hz") or 160.0)
        results[tgt] = {}
        for n_val in n_utts_list:
            if len(recs) < int(n_val) and int(n_val) != len(recs):
                # Still build if closest max count when n_val > len(recs)? Only build exact or max once.
                if n_val > len(recs):
                    continue
            bank_name = f"f5_{tgt}_n{n_val}"
            bank_dir = out_root / f"{tgt}_n{n_val}"
            sum_p = bank_dir / "build_summary.json"
            if not force and sum_p.is_file() and (bank_dir / f"knowledge_{bank_name}.npz").is_file():
                results[tgt][int(n_val)] = read_json(sum_p)
                continue
            tasks = [(str(r["id"]), str(r["text"]), f5_dir / str(r["wav"])) for r in recs[: int(n_val)]]
            results[tgt][int(n_val)] = build_target_zh_bank(
                bank_name,
                tasks,
                bank_dir,
                max_utts=int(n_val),
                workers=workers,
                base_f0_hint=f0_hint,
                log=log,
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 generalized target bank builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_real = sub.add_parser("build-real", help="Build real-recording banks (L4r) for eligible heldout targets")
    p_real.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p_real.add_argument("--targets", type=str, default="ssb0139,ssb0966,neuvillette")
    p_real.add_argument("--n-utts", type=int, default=300)
    p_real.add_argument("--workers", type=int, default=8)
    p_real.add_argument("--force", action="store_true")

    p_f5 = sub.add_parser("build-f5", help="Build F5 target banks (L4 + N-scan) from Colab output")
    p_f5.add_argument("--f5-dir", type=Path, required=True)
    p_f5.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p_f5.add_argument("--targets", type=str, default="all")
    p_f5.add_argument("--n-utts", type=str, default="100,200,500")
    p_f5.add_argument("--workers", type=int, default=8)
    p_f5.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "build-real":
        tgts = [t.strip() for t in args.targets.split(",") if t.strip()]
        build_real_target_banks(
            manifest_path=args.manifest,
            targets=tgts,
            n_utts=int(args.n_utts),
            workers=int(args.workers),
            force=bool(args.force),
        )
    else:
        tgts = None if args.targets.strip().lower() == "all" else [t.strip() for t in args.targets.split(",") if t.strip()]
        ns = [int(x.strip()) for x in args.n_utts.split(",") if x.strip()]
        build_f5_target_banks(
            f5_dir=args.f5_dir,
            manifest_path=args.manifest,
            targets=tgts,
            n_utts_list=ns,
            workers=int(args.workers),
            force=bool(args.force),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
