#!/usr/bin/env python3
"""Build a self-contained Google Colab notebook for Stage P6 Mandarin dual-gender F5-TTS distillation.

Embeds `prompts_p6_zh.json`, `ref_zh_male.wav`, and `ref_zh_female.wav` directly
(gzip + base64) and generates 500 + 500 = 1,000 24 kHz lossless 16-bit FLAC files
packaged into `/content/p6_f5_zh_dual_teacher.zip`.
"""

from __future__ import annotations

import ast
import base64
import gzip
import json
from pathlib import Path

from exp_20_pybot_larynx import REPO_ROOT

UPLOAD_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-inputs"
OUT_COLAB_NB = REPO_ROOT.parent / ".cache" / "colab" / "p6_f5_zh_dual_teacher.ipynb"
SANDBOX_UPLOADS_DIR = (
    Path(r"C:\Users\MECHREVO\.gemini\antigravity\brain\65e01c71-5d62-41ef-a4aa-90b675603541\browser_sandbox\uploads")
)


def _b64_gz(path: Path) -> str:
    return base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9)).decode("ascii")


def _to_source_lines(code: str) -> list[str]:
    return [line + "\n" for line in code.strip().splitlines()]


def main() -> None:
    prompts_p = UPLOAD_DIR / "prompts_p6_zh.json"
    ref_m_p = UPLOAD_DIR / "ref_zh_male.wav"
    ref_f_p = UPLOAD_DIR / "ref_zh_female.wav"
    for p in (prompts_p, ref_m_p, ref_f_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing prepared P6 input: {p}")

    prompts_b64 = _b64_gz(prompts_p)
    ref_m_b64 = _b64_gz(ref_m_p)
    ref_f_b64 = _b64_gz(ref_f_p)

    cell1 = f'''import base64, gzip, os, subprocess, sys
from pathlib import Path

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"

in_dir = Path("/content/p6_inputs")
in_dir.mkdir(parents=True, exist_ok=True)
(in_dir / "prompts_p6_zh.json").write_bytes(gzip.decompress(base64.b64decode({prompts_b64!r})))
(in_dir / "ref_zh_male.wav").write_bytes(gzip.decompress(base64.b64decode({ref_m_b64!r})))
(in_dir / "ref_zh_female.wav").write_bytes(gzip.decompress(base64.b64decode({ref_f_b64!r})))
print("[P6-Setup] Decoded inputs:", sorted(p.name for p in in_dir.iterdir()), flush=True)

subprocess.run(["nvidia-smi"], check=False)
import torch
assert torch.cuda.is_available(), "CUDA GPU not selected! Switch Colab Runtime to GPU."
print("[P6-Setup] CUDA device:", torch.cuda.get_device_name(0), flush=True)

print("[P6-Setup] Installing f5-tts + audio deps...", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])
print("[P6-Setup] Ready.", flush=True)
'''

    cell2 = '''from fractions import Fraction
import json, time, zipfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from f5_tts.api import F5TTS

TARGET_SR = 24000
in_dir = Path("/content/p6_inputs")
work_dir = Path("/content")
raw_dir = work_dir / "p6_f5_raw"
raw_dir.mkdir(parents=True, exist_ok=True)

prompts = json.loads((in_dir / "prompts_p6_zh.json").read_text(encoding="utf-8"))


def _to_24k_mono_flac(audio, src_sr: int, dst: Path) -> tuple[float, bool]:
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
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    dur_s = float(arr.size) / float(TARGET_SR)
    sane = bool(arr.size > 0 and dur_s >= 0.35 and rms > 1e-4 and peak <= 1.0 and np.all(np.isfinite(arr)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.asarray(arr, dtype=np.float32), TARGET_SR, format="FLAC", subtype="PCM_16")
    return dur_s, sane


torch.cuda.reset_peak_memory_stats()
t_init = time.perf_counter()
try:
    tts = F5TTS(model="F5TTS_v1_Base", device="cuda")
    model_name = "F5TTS_v1_Base"
except Exception:
    tts = F5TTS(model="F5TTS_Base", device="cuda")
    model_name = "F5TTS_Base"

first_sub = next(iter(prompts["subsets"].values()))
try:
    tts.infer(ref_file=str(in_dir / first_sub["ref_wav"]), ref_text=str(first_sub["ref_text"]), gen_text="你好，这是一次热身测试。", show_info=lambda *_: None)
except TypeError:
    tts.infer(ref_file=str(in_dir / first_sub["ref_wav"]), ref_text=str(first_sub["ref_text"]), gen_text="你好，这是一次热身测试。")
init_s = time.perf_counter() - t_init
print(f"[P6-F5] Loaded {model_name} on {torch.cuda.get_device_name(0)} in {init_s:.1f}s", flush=True)

records = []
errors = []
subset_stats = {}

for subset_name, spec in prompts["subsets"].items():
    ref_wav = str(in_dir / spec["ref_wav"])
    ref_text = str(spec["ref_text"]).strip()
    items = spec["items"]
    t_sub = time.perf_counter()
    ok_cnt = 0
    sane_cnt = 0
    tot_dur = 0.0
    for idx, row in enumerate(items, start=1):
        uid = str(row["id"])
        text = str(row["text"]).strip()
        dst = raw_dir / subset_name / f"{uid}.flac"
        try:
            ts = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=text)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - ts
            dur_s, sane = _to_24k_mono_flac(wav, int(sr), dst)
            ok_cnt += 1
            if sane:
                sane_cnt += 1
            tot_dur += dur_s
            records.append({
                "subset": subset_name,
                "id": uid,
                "text": text,
                "wav": f"{subset_name}/{uid}.flac",
                "duration_s": round(dur_s, 4),
                "gen_wall_s": round(gen_s, 4),
                "sanity_ok": sane,
            })
        except Exception as exc:
            errors.append(f"{subset_name}/{uid}: {exc}")
        if idx % 50 == 0 or idx == len(items):
            el = time.perf_counter() - t_sub
            print(
                f"[P6-F5] {subset_name}: {idx}/{len(items)} ok={ok_cnt} sane={sane_cnt} "
                f"audio={tot_dur:.1f}s wall={el:.1f}s",
                flush=True,
            )
    subset_stats[subset_name] = {
        "ref_wav": spec["ref_wav"],
        "ref_id": spec["ref_id"],
        "ref_text": ref_text,
        "n_expected": len(items),
        "n_generated": ok_cnt,
        "n_sane": sane_cnt,
        "total_audio_s": round(tot_dur, 2),
        "wall_s": round(time.perf_counter() - t_sub, 2),
    }

manifest = {
    "schema": "pybot-p6-zh-dual-teacher-v1",
    "model": model_name,
    "device": f"cuda ({torch.cuda.get_device_name(0)})",
    "subset_stats": subset_stats,
    "n_errors": len(errors),
    "errors": errors[:50],
    "records": records,
}
(raw_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
stats = {
    "model": model_name,
    "gpu": torch.cuda.get_device_name(0),
    "init_s": round(init_s, 2),
    "peak_vram_mb": round(peak_vram_mb, 1),
    "subset_stats": subset_stats,
    "n_errors": len(errors),
}
(raw_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

zip_path = work_dir / "p6_f5_zh_dual_teacher.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(raw_dir))

print(f"[P6-F5-Done] zip={zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB) stats={stats}", flush=True)
'''

    cell3 = '''from google.colab import files
files.download("/content/p6_f5_zh_dual_teacher.zip")
print("[P6-COLAB-DOWNLOAD-TRIGGERED]", flush=True)
'''

    for idx, src in enumerate((cell1, cell2, cell3), start=1):
        ast.parse(src)
        print(f"[Build-P6-NB] Cell {idx} ast.parse OK ({len(src)} chars)")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_source_lines(src)}
            for src in (cell1, cell2, cell3)
        ],
    }

    payload = json.dumps(nb, ensure_ascii=False, indent=2) + "\n"
    for dst in (OUT_COLAB_NB, SANDBOX_UPLOADS_DIR / "p6_f5_zh_dual_teacher.ipynb"):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(payload, encoding="utf-8")
        print(f"[Build-P6-NB] Wrote {dst} ({dst.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
