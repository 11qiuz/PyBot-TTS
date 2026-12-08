#!/usr/bin/env python3
"""Build self-contained Google Colab notebook `p6_f5_zh_male_v2.ipynb`.

Generates:
  1. `f5_zh_male_v2_500`: 500 zero-leakage Mandarin utterances using verified standard
     broadcast reference `SSB09660014.wav` (129.8 Hz, sharp `s`/`sh` contrast).
  2. `f5_story_welt` & `f5_story_sparkle`: 6-paragraph *《看不见的女朋友》* bonus
     ceiling demos in Welt's & Sparkle's voices (~15 extra seconds on T4 GPU).
Packages everything into `/content/p6_f5_zh_male_v2.zip`.
"""

from __future__ import annotations

import ast
import base64
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity
from tools.naturalness.en_nat_p4_welt_demo import STORY_PAIRS
from tools.naturalness.zh_nat_p6_bank import collect_p6_zh_excluded_texts, normalize_zh_cjk

ORIG_UPLOAD_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-inputs"
V2_INPUT_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-male-v2"
OUT_COLAB_NB = REPO_ROOT.parent / ".cache" / "colab" / "p6_f5_zh_male_v2.ipynb"

BROADCAST_REF_WAV = EXP_DIR / "crossling_data" / "zh_male_broadcast" / "wav24k" / "SSB09660014.wav"
BROADCAST_REF_ID = "SSB09660014"
BROADCAST_REF_TEXT = "上海，证券交易所，个股期权模拟交易正在推进中。"

WELT_REF_WAV = EXP_DIR / "crossling_data" / "zh_welt_studio" / "wav24k" / "welt_hf_4663_SideX_sys1_welt_104.wav"
WELT_REF_ID = "welt_hf_4663_SideX_sys1_welt_104"
WELT_REF_TEXT = "不清楚，帕姆也说不上来，它只是有种直觉。"

SPARKLE_REF_WAV = EXP_DIR / "samples_stage13_multilingual" / "sparkle_demo" / "ref_wav" / "VO_ZH_Archive_Sparkle_4.wav"
SPARKLE_REF_ID = "sparkle_s4_e"
SPARKLE_REF_TEXT = "然后，在演出高潮时突然冲上天空，砰！"
SPARKLE_CLIP_START_S = 8.5
SPARKLE_CLIP_END_S = 12.14


def _load_24k_mono_rms(path: Path, *, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
    w, sr_in = sf.read(path, dtype="float64")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if start_s is not None and end_s is not None:
        s0 = max(0, int(round(start_s * int(sr_in))))
        s1 = min(len(w), int(round(end_s * int(sr_in))))
        w = w[s0:s1]
    if int(sr_in) != SR and len(w) > 0:
        g = math.gcd(SR, int(sr_in))
        w = resample_poly(w, SR // g, int(sr_in) // g)
    arr = _rms_norm(np.asarray(w, dtype=np.float64), target_dbfs=-20.0)
    if not check_wav_sanity(arr, SR)["ok"]:
        raise RuntimeError(f"Reference WAV failed sanity check: {path}")
    return arr


def _b64_gz(path: Path) -> str:
    return base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9)).decode("ascii")


def _to_source_lines(code: str) -> list[str]:
    return [line + "\n" for line in code.strip().splitlines()]


def prepare_v2_inputs() -> Path:
    """Validate and stage all clean inputs under `V2_INPUT_DIR`."""
    orig_prompts_p = ORIG_UPLOAD_DIR / "prompts_p6_zh.json"
    if not orig_prompts_p.is_file():
        raise FileNotFoundError(f"Missing prepared prompts: {orig_prompts_p}")
    orig_prompts = json.loads(orig_prompts_p.read_text(encoding="utf-8"))
    male_items: list[dict[str, Any]] = orig_prompts["subsets"]["f5_zh_male_500"]["items"]
    if len(male_items) < 400:
        raise RuntimeError(f"Unexpected male prompt count: {len(male_items)}")

    excl = collect_p6_zh_excluded_texts()
    ref_norm = normalize_zh_cjk(BROADCAST_REF_TEXT)
    item_norms = {normalize_zh_cjk(x["text"]) for x in male_items}
    if not ref_norm or ref_norm in excl or ref_norm in item_norms:
        raise RuntimeError(f"Broadcast male reference overlaps excluded or training texts: {BROADCAST_REF_ID}")
    if item_norms & excl:
        raise RuntimeError("Training prompt overlap with excluded set detected!")

    V2_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_male_p = V2_INPUT_DIR / "ref_zh_male_v2.wav"
    ref_welt_p = V2_INPUT_DIR / "ref_welt.wav"
    ref_sparkle_p = V2_INPUT_DIR / "ref_sparkle.wav"

    sf.write(str(ref_male_p), _load_24k_mono_rms(BROADCAST_REF_WAV).astype(np.float32), SR, subtype="PCM_16")
    sf.write(str(ref_welt_p), _load_24k_mono_rms(WELT_REF_WAV).astype(np.float32), SR, subtype="PCM_16")
    sf.write(
        str(ref_sparkle_p),
        _load_24k_mono_rms(SPARKLE_REF_WAV, start_s=SPARKLE_CLIP_START_S, end_s=SPARKLE_CLIP_END_S).astype(np.float32),
        SR,
        subtype="PCM_16",
    )

    story_items = [{"id": f"story_{i + 1:02d}", "text": zh} for i, (zh, _) in enumerate(STORY_PAIRS[:6])]
    doc = {
        "schema": "pybot-p6-zh-male-v2-prompts",
        "zero_overlap_verified": True,
        "subsets": {
            "f5_zh_male_v2_500": {
                "ref_wav": "ref_zh_male_v2.wav",
                "ref_id": BROADCAST_REF_ID,
                "ref_text": BROADCAST_REF_TEXT,
                "items": male_items,
            },
            "f5_story_welt": {
                "ref_wav": "ref_welt.wav",
                "ref_id": WELT_REF_ID,
                "ref_text": WELT_REF_TEXT,
                "items": story_items,
            },
            "f5_story_sparkle": {
                "ref_wav": "ref_sparkle.wav",
                "ref_id": SPARKLE_REF_ID,
                "ref_text": SPARKLE_REF_TEXT,
                "items": story_items,
            },
        },
    }
    prompts_p = V2_INPUT_DIR / "prompts_p6_zh_male_v2.json"
    prompts_p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return V2_INPUT_DIR


def main() -> None:
    in_dir = prepare_v2_inputs()
    prompts_b64 = _b64_gz(in_dir / "prompts_p6_zh_male_v2.json")
    ref_m_b64 = _b64_gz(in_dir / "ref_zh_male_v2.wav")
    ref_w_b64 = _b64_gz(in_dir / "ref_welt.wav")
    ref_s_b64 = _b64_gz(in_dir / "ref_sparkle.wav")

    cell1 = f'''import base64, gzip, os, subprocess, sys
from pathlib import Path

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"

in_dir = Path("/content/p6_v2_inputs")
in_dir.mkdir(parents=True, exist_ok=True)
(in_dir / "prompts_p6_zh_male_v2.json").write_bytes(gzip.decompress(base64.b64decode({prompts_b64!r})))
(in_dir / "ref_zh_male_v2.wav").write_bytes(gzip.decompress(base64.b64decode({ref_m_b64!r})))
(in_dir / "ref_welt.wav").write_bytes(gzip.decompress(base64.b64decode({ref_w_b64!r})))
(in_dir / "ref_sparkle.wav").write_bytes(gzip.decompress(base64.b64decode({ref_s_b64!r})))
print("[P6-V2-Setup] Decoded inputs:", sorted(p.name for p in in_dir.iterdir()), flush=True)

subprocess.run(["nvidia-smi"], check=False)
import torch
assert torch.cuda.is_available(), "CUDA GPU not selected! Switch Colab Runtime to T4 GPU."
print("[P6-V2-Setup] CUDA device:", torch.cuda.get_device_name(0), flush=True)

print("[P6-V2-Setup] Installing f5-tts + audio deps...", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])
print("[P6-V2-Setup] Ready.", flush=True)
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
in_dir = Path("/content/p6_v2_inputs")
work_dir = Path("/content")
raw_dir = work_dir / "p6_f5_zh_male_v2"
raw_dir.mkdir(parents=True, exist_ok=True)

prompts = json.loads((in_dir / "prompts_p6_zh_male_v2.json").read_text(encoding="utf-8"))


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
print(f"[P6-V2-F5] Loaded {model_name} on {torch.cuda.get_device_name(0)} in {init_s:.1f}s", flush=True)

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
                try:
                    wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=text, show_info=lambda *_: None)
                except TypeError:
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
                f"[P6-V2-F5] {subset_name}: {idx}/{len(items)} ok={ok_cnt} sane={sane_cnt} audio={tot_dur:.1f}s wall={el:.1f}s",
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
    "schema": "pybot-p6-zh-male-v2-v1",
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

zip_path = work_dir / "p6_f5_zh_male_v2.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(raw_dir))

print(f"[P6-V2-Done] zip={zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB) stats={stats}", flush=True)
'''

    cell3 = '''from google.colab import files
files.download("/content/p6_f5_zh_male_v2.zip")
print("[P6-COLAB-V2-DOWNLOAD-TRIGGERED]", flush=True)
'''

    for idx, src in enumerate((cell1, cell2, cell3), start=1):
        ast.parse(src)
        print(f"[Build-P6-V2-NB] Cell {idx} ast.parse OK ({len(src)} chars)")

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

    OUT_COLAB_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_COLAB_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Build-P6-V2-NB] Wrote {OUT_COLAB_NB} ({OUT_COLAB_NB.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
