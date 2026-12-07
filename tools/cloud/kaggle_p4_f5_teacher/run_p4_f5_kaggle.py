#!/usr/bin/env python3
"""Kaggle GPU F5-TTS offline teacher corpus generator for PyBot-TTS P4.

Synthesizes 24 kHz mono PCM_16 WAVs for two equal-size English subsets
(`f5_aew_500` and `f5_ljs_500`) conditioned on a single clean independent
US male reference clip (`ref_aew.wav`), then packages `/kaggle/working/p4_f5_en_teacher.zip`.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

TARGET_SR = 24000
DEFAULT_OUT_DIR = Path("/kaggle/working/p4_f5_raw")
DEFAULT_WORK_DIR = Path("/kaggle/working")
LOCAL_FALLBACK_INPUT = Path(r"D:\ZaWu\PyBotTTS\.cache\kaggle_upload\pybot-p4-f5-inputs")


def _discover_input_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if (explicit / "prompts_p4.json").is_file():
            return explicit
        raise FileNotFoundError(f"prompts_p4.json not found in {explicit}")
    for cand in (Path("/kaggle/input/pybot-p4-f5-inputs"), LOCAL_FALLBACK_INPUT):
        if (cand / "prompts_p4.json").is_file():
            return cand
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        hits = sorted(k_in.rglob("prompts_p4.json"))
        if hits:
            return hits[0].parent
    raise FileNotFoundError("Could not locate prompts_p4.json under /kaggle/input or local fallback")


def _to_24k_mono_and_write(audio, src_sr: int, dst: Path) -> tuple[float, bool]:
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float64).squeeze()
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if int(src_sr) != TARGET_SR and arr.size > 0:
        frac = Fraction(TARGET_SR, int(src_sr)).limit_denominator(256)
        arr = resample_poly(arr, frac.numerator, frac.denominator)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    dur_s = float(arr.size) / float(TARGET_SR)
    sane = bool(arr.size > 0 and dur_s >= 0.35 and rms > 1e-4 and peak <= 1.0 and np.all(np.isfinite(arr)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.asarray(arr, dtype=np.float32), TARGET_SR, subtype="PCM_16")
    return dur_s, sane


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate P4 F5-TTS single-speaker EN teacher corpus.")
    ap.add_argument("--input-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit per subset for smoke tests")
    args = ap.parse_args()

    # Keep large HF checkpoint cache outside /kaggle/working output volume
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    os.environ.setdefault("TORCH_HOME", "/tmp/torch_cache")

    if not args.skip_install:
        print("[P4-F5] Installing f5-tts + audio deps...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])

    import torch
    from f5_tts.api import F5TTS

    in_dir = _discover_input_dir(args.input_dir)
    prompts = json.loads((in_dir / "prompts_p4.json").read_text(encoding="utf-8"))
    ref_wav = str(in_dir / prompts["ref_wav"])
    ref_text = str(prompts["ref_text"]).strip()
    if not Path(ref_wav).is_file():
        raise FileNotFoundError(f"Missing ref_wav: {ref_wav}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[P4-F5] device={device} ref={Path(ref_wav).name} ref_text={ref_text!r}", flush=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_init = time.perf_counter()
    try:
        tts = F5TTS(model="F5TTS_v1_Base", device=device)
        model_name = "F5TTS_v1_Base"
    except Exception:
        tts = F5TTS(model="F5TTS_Base", device=device)
        model_name = "F5TTS_Base"

    # Warmup
    try:
        tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text="Warmup test.", show_info=lambda *_: None)
    except TypeError:
        tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text="Warmup test.")
    init_s = time.perf_counter() - t_init
    print(f"[P4-F5] Loaded {model_name} in {init_s:.1f}s", flush=True)

    raw_dir = args.work_dir / "p4_f5_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    errors: list[str] = []
    subset_stats: dict[str, dict[str, object]] = {}

    for subset_name, items in prompts["subsets"].items():
        if args.limit > 0:
            items = items[: args.limit]
        t_sub = time.perf_counter()
        ok_cnt = 0
        sane_cnt = 0
        tot_dur = 0.0
        for idx, row in enumerate(items, start=1):
            uid = str(row["id"])
            text = str(row["text"]).strip()
            dst = raw_dir / subset_name / f"{uid}.wav"
            try:
                ts = time.perf_counter()
                if torch.cuda.is_available():
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=text)
                    torch.cuda.synchronize()
                else:
                    wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=text)
                gen_s = time.perf_counter() - ts
                dur_s, sane = _to_24k_mono_and_write(wav, int(sr), dst)
                ok_cnt += 1
                if sane:
                    sane_cnt += 1
                tot_dur += dur_s
                records.append(
                    {
                        "subset": subset_name,
                        "id": uid,
                        "text": text,
                        "wav": f"{subset_name}/{uid}.wav",
                        "duration_s": round(dur_s, 4),
                        "gen_wall_s": round(gen_s, 4),
                        "sanity_ok": sane,
                    }
                )
            except Exception as exc:
                errors.append(f"{subset_name}/{uid}: {exc}")
            if idx % 50 == 0 or idx == len(items):
                el = time.perf_counter() - t_sub
                print(
                    f"[P4-F5] {subset_name}: {idx}/{len(items)} ok={ok_cnt} sane={sane_cnt} "
                    f"audio={tot_dur:.1f}s wall={el:.1f}s",
                    flush=True,
                )
        subset_stats[subset_name] = {
            "n_expected": len(items),
            "n_generated": ok_cnt,
            "n_sane": sane_cnt,
            "total_audio_s": round(tot_dur, 2),
            "wall_s": round(time.perf_counter() - t_sub, 2),
        }

    manifest = {
        "schema": "pybot-p4-f5-teacher-v1",
        "model": model_name,
        "device": device,
        "ref_wav": prompts["ref_wav"],
        "ref_text": ref_text,
        "subset_stats": subset_stats,
        "n_errors": len(errors),
        "errors": errors[:50],
        "records": records,
    }
    manifest_p = raw_dir / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    top_manifest_p = args.work_dir / "manifest.json"
    top_manifest_p.write_text(manifest_p.read_text(encoding="utf-8"), encoding="utf-8")

    peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    stats = {
        "model": model_name,
        "device": device,
        "init_s": round(init_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "subset_stats": subset_stats,
        "n_errors": len(errors),
    }
    stats_p = args.work_dir / "stats.json"
    stats_p.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    zip_path = args.work_dir / "p4_f5_en_teacher.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(raw_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(raw_dir))

    # Remove unzipped WAVs in /kaggle/working so Kaggle saves one clean zip artifact
    for p in sorted(raw_dir.rglob("*"), reverse=True):
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            p.rmdir()

    print(f"[P4-F5-Done] zip={zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB) stats={stats}", flush=True)


if __name__ == "__main__":
    main()
