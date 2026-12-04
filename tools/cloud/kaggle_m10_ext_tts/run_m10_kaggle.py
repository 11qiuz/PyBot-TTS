#!/usr/bin/env python3
"""Kaggle T4 external open-source TTS benchmark runner for PyBot-TTS M10 (ZH+EN).

Runs up to 4 external open-source systems under isolated try/except blocks so one
package/download failure never aborts the rest:
  - Tier 1: Piper (CPU, native ZH+EN, non-cloning)
  - Tier 2: Kokoro-82M (CPU, native ZH+EN, non-cloning)
  - Tier 3a: OpenVoice V2 (isolated venv, CPU/GPU zero-shot cloning)
  - Tier 3b: F5-TTS (T4 GPU fp16, primary zero-shot ZH+EN cloning ruler)

Writes 24 kHz mono PCM_16 WAVs, `ext_manifest.json`, `ext_stats.json` into
`/kaggle/working/m10_ext_out/` and packages `/kaggle/working/m10_ext_out.zip`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any
import urllib.request
import zipfile

TARGET_SR = 24000
DEFAULT_OUT_DIR = Path("/kaggle/working/m10_ext_out")
DEFAULT_ZIP_PATH = Path("/kaggle/working/m10_ext_out.zip")
LOCAL_FALLBACK_INPUT = Path(r"D:\ZaWu\PyBotTTS\.cache\kaggle_upload\pybot-m10-eval-inputs")
ALL_SYSTEMS = ("piper", "kokoro", "openvoice_v2", "f5_tts")

_CJK_RUN_RE = re.compile(r"([\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+)")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def _discover_input_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if (explicit / "prompts_m10.json").is_file():
            return explicit
        raise FileNotFoundError(f"prompts_m10.json not found in --input-dir: {explicit}")

    direct_candidates = [
        Path("/kaggle/input/pybot-m10-eval-inputs"),
        LOCAL_FALLBACK_INPUT,
    ]
    for cand in direct_candidates:
        if (cand / "prompts_m10.json").is_file():
            return cand

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        hits = sorted(kaggle_input.rglob("prompts_m10.json"))
        if hits:
            return hits[0].parent

    raise FileNotFoundError("Could not locate prompts_m10.json under /kaggle/input or local cache")


def _split_zh_en_segments(text: str, default_lang: str = "zh") -> list[tuple[str, str]]:
    """Split mixed ZH/EN text into [(segment, 'zh'|'en'), ...] preserving order."""
    txt = str(text or "").strip()
    if not txt:
        return []
    if default_lang in ("zh", "en") and not (_HAS_CJK_RE.search(txt) and re.search(r"[A-Za-z]", txt)):
        lang = "zh" if _HAS_CJK_RE.search(txt) else ("en" if re.search(r"[A-Za-z]", txt) else default_lang)
        return [(txt, lang)]

    segs: list[tuple[str, str]] = []
    for part in _CJK_RUN_RE.split(txt):
        chunk = part.strip()
        if not chunk:
            continue
        if _HAS_CJK_RE.search(chunk):
            segs.append((chunk, "zh"))
        elif re.search(r"[A-Za-z0-9]", chunk):
            segs.append((chunk, "en"))
        elif segs:
            prev_txt, prev_lang = segs[-1]
            segs[-1] = (prev_txt + chunk, prev_lang)
    return segs or [(txt, default_lang if default_lang in ("zh", "en") else "zh")]


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def _site_packages_bytes(py_exe: str = sys.executable) -> int:
    try:
        out = subprocess.check_output(
            [py_exe, "-c", "import site,json; print(json.dumps(site.getsitepackages()))"],
            text=True,
        )
        dirs = [Path(p) for p in json.loads(out.strip())]
    except Exception:
        dirs = []
    return sum(_dir_size_bytes(d) for d in dirs if d.exists())


def _hf_cache_bytes() -> int:
    roots = [
        Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))),
        Path.home() / ".cache" / "torch",
        Path("/kaggle/working/models_cache"),
    ]
    seen: set[Path] = set()
    total = 0
    for r in roots:
        rp = r.resolve() if r.exists() else r
        if rp not in seen and rp.exists():
            seen.add(rp)
            total += _dir_size_bytes(rp)
    return total


def _to_24k_mono_and_write(audio: Any, src_sr: int, dst: Path) -> tuple[float, bool]:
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
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    dur_s = float(arr.size) / float(TARGET_SR)
    sane = bool(arr.size > 0 and dur_s >= 0.20 and rms > 1e-4 and peak <= 1.0 and np.all(np.isfinite(arr)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.asarray(arr, dtype=np.float32), TARGET_SR, subtype="PCM_16")
    return dur_s, sane


def _concat_with_silence(segments: list[Any], sr: int, gap_s: float = 0.04) -> Any:
    import numpy as np

    if not segments:
        return np.zeros(int(0.25 * sr), dtype=np.float32)
    if len(segments) == 1:
        return np.asarray(segments[0], dtype=np.float32).reshape(-1)
    gap = np.zeros(max(1, int(round(gap_s * sr))), dtype=np.float32)
    out: list[Any] = []
    for idx, seg in enumerate(segments):
        s = np.asarray(seg, dtype=np.float32).reshape(-1)
        if s.size == 0:
            continue
        if out:
            out.append(gap)
        out.append(s)
    return np.concatenate(out) if out else np.zeros(int(0.25 * sr), dtype=np.float32)


def _select_best_ref(enroll_rows: list[dict[str, Any]], input_dir: Path, target_dur_s: float = 6.0) -> tuple[Path, str]:
    """Select the cleanest 4-10s enrollment WAV (closest to target_dur_s)."""
    ranked = sorted(
        enroll_rows,
        key=lambda r: (
            0 if 3.0 <= float(r.get("duration_s", 0.0)) <= 10.0 else 1,
            abs(float(r.get("duration_s", 0.0)) - target_dur_s),
        ),
    )
    chosen = ranked[0]
    return input_dir / str(chosen["wav"]), str(chosen.get("text", "")).strip()


def _build_eval_jobs(prompts: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for row in prompts.get("fixed_texts_zh", []):
        jobs.append({
            "subset": "fixed_zh",
            "id": str(row["id"]),
            "speaker": "native_zh",
            "lang": "zh",
            "text": str(row["text"]),
        })
    for row in prompts.get("fixed_texts_en", []):
        jobs.append({
            "subset": "fixed_en",
            "id": str(row["id"]),
            "speaker": "native_en",
            "lang": "en",
            "text": str(row["text"]),
        })
    for row in prompts.get("sf_seam_mixed", []):
        jobs.append({
            "subset": "sf_seam",
            "id": str(row["id"]),
            "speaker": "sf_seam",
            "lang": "mixed",
            "text": str(row["text"]),
        })
    for row in prompts.get("xling_items", []):
        jobs.append({
            "subset": "xling_120",
            "id": str(row["id"]),
            "speaker": str(row["speaker"]),
            "lang": str(row["lang"]),
            "text": str(row["text"]),
        })
    pt = prompts.get("paired_timbre", {})
    for spk in pt.get("speakers", []):
        for row in pt.get("test_items", []):
            uid = str(row["uid"])
            jobs.append({
                "subset": "paired_timbre",
                "id": f"pt_{spk}_{uid}",
                "uid": uid,
                "speaker": str(spk),
                "lang": str(row.get("lang", "en")),
                "text": str(row["text"]),
            })
    return jobs


def _summarize_system(
    *,
    system: str,
    device: str,
    cloning: bool,
    install_ok: bool,
    n_expected: int,
    records: list[dict[str, Any]],
    model_plus_dep_bytes: int,
    peak_vram_mb: float,
    warmup_s: float,
    errors: list[str],
) -> dict[str, Any]:
    import numpy as np

    rtfs = [float(r["rtf"]) for r in records if r.get("rtf") is not None and math.isfinite(float(r["rtf"]))]
    walls = [float(r["gen_wall_s"]) for r in records if r.get("gen_wall_s") is not None]
    durs = [float(r["duration_s"]) for r in records if r.get("duration_s") is not None]
    sane_cnt = sum(1 for r in records if r.get("sanity_ok"))
    return {
        "system": system,
        "device": device,
        "zero_shot_cloning": cloning,
        "install_ok": install_ok,
        "n_expected": int(n_expected),
        "n_ok": len(records),
        "n_failed": max(0, int(n_expected) - len(records)),
        "completion_rate": round(len(records) / max(1, n_expected), 4),
        "sanity_ok_count": int(sane_cnt),
        "sanity_rate": round(sane_cnt / max(1, len(records)), 4) if records else 0.0,
        "model_plus_dep_mb": round(float(model_plus_dep_bytes) / (1024.0 * 1024.0), 2),
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "warmup_s": round(float(warmup_s), 3),
        "total_wall_s": round(float(sum(walls)), 3),
        "total_audio_s": round(float(sum(durs)), 3),
        "med_rtf": round(float(np.median(rtfs)), 4) if rtfs else None,
        "p90_rtf": round(float(np.percentile(rtfs, 90)), 4) if rtfs else None,
        "errors": errors[:20],
    }


def _download_piper_voice(model_dir: Path, voice_rel_prefix: str, name: str) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_p = model_dir / f"{name}.onnx"
    cfg_p = model_dir / f"{name}.onnx.json"
    if onnx_p.is_file() and cfg_p.is_file():
        return onnx_p

    # Try piper.download_voices first, then direct HuggingFace fallback.
    try:
        _run_cmd([sys.executable, "-m", "piper.download_voices", name, "--download-dir", str(model_dir)])
    except Exception:
        pass
    if onnx_p.is_file() and cfg_p.is_file():
        return onnx_p

    base = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{voice_rel_prefix}"
    for suffix, target in ((".onnx", onnx_p), (".onnx.json", cfg_p)):
        url = base + suffix
        print(f"[piper] downloading {url}", flush=True)
        urllib.request.urlretrieve(url, str(target))
    return onnx_p


def _synthesize_piper_pcm(voice: Any, text: str) -> tuple[Any, int]:
    import numpy as np

    chunks: list[Any] = []
    sr = int(getattr(getattr(voice, "config", None), "sample_rate", 22050))
    if hasattr(voice, "synthesize"):
        for audio_chunk in voice.synthesize(text):
            if hasattr(audio_chunk, "audio_int16_bytes"):
                arr = np.frombuffer(audio_chunk.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                sr = int(getattr(audio_chunk, "sample_rate", sr))
                chunks.append(arr)
            elif hasattr(audio_chunk, "audio_float_array"):
                arr = np.asarray(audio_chunk.audio_float_array, dtype=np.float32)
                sr = int(getattr(audio_chunk, "sample_rate", sr))
                chunks.append(arr)
            elif isinstance(audio_chunk, (bytes, bytearray)):
                chunks.append(np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0)
    if not chunks and hasattr(voice, "synthesize_stream_raw"):
        raw = b"".join(voice.synthesize_stream_raw(text))
        chunks.append(np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0)
    return (np.concatenate(chunks) if chunks else np.zeros(int(0.25 * sr), dtype=np.float32)), sr


def run_piper(
    jobs: list[dict[str, Any]],
    out_dir: Path,
    model_cache: Path,
    skip_install: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors: list[str] = []
    before_bytes = _site_packages_bytes() + _dir_size_bytes(model_cache / "piper")
    try:
        if not skip_install:
            _run_cmd([sys.executable, "-m", "pip", "install", "-q", "piper-tts", "onnxruntime", "soundfile", "scipy", "numpy"])
        from piper.voice import PiperVoice
    except Exception as exc:
        return [], _summarize_system(
            system="piper",
            device="cpu",
            cloning=False,
            install_ok=False,
            n_expected=len(jobs),
            records=[],
            model_plus_dep_bytes=0,
            peak_vram_mb=0.0,
            warmup_s=0.0,
            errors=[f"install/import failed: {exc}"],
        )

    piper_dir = model_cache / "piper"
    zh_model = _download_piper_voice(piper_dir, "zh/zh_CN/huayan/medium/zh_CN-huayan-medium", "zh_CN-huayan-medium")
    en_model = _download_piper_voice(piper_dir, "en/en_US/lessac/medium/en_US-lessac-medium", "en_US-lessac-medium")

    t0 = time.perf_counter()
    voice_zh = PiperVoice.load(str(zh_model), use_cuda=False)
    voice_en = PiperVoice.load(str(en_model), use_cuda=False)
    # Warmup
    _synthesize_piper_pcm(voice_zh, "你好。")
    _synthesize_piper_pcm(voice_en, "Hello.")
    warmup_s = time.perf_counter() - t0
    dep_bytes = max(0, _site_packages_bytes() + _dir_size_bytes(piper_dir) - before_bytes)

    # Cache unique (text, lang) inferences since Piper is non-cloning, while measuring actual synthesis RTF.
    import numpy as np

    synth_cache: dict[tuple[str, str], tuple[Path, float, float, bool]] = {}
    records: list[dict[str, Any]] = []
    for job in jobs:
        dst = out_dir / "wavs" / "piper" / job["subset"] / job["speaker"] / f"{job['id']}.wav"
        ckey = (job["text"], job["lang"])
        try:
            if ckey in synth_cache:
                cached_wav, dur_s, gen_s, sane = synth_cache[ckey]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_wav, dst)
                rtf = gen_s / max(dur_s, 1e-3)
                records.append({**job, "system": "piper", "wav": dst.relative_to(out_dir).as_posix(), "duration_s": round(dur_s, 4), "gen_wall_s": 0.0, "rtf": round(rtf, 4), "cached_from": cached_wav.relative_to(out_dir).as_posix(), "sanity_ok": sane})
                continue

            ts = time.perf_counter()
            segs = _split_zh_en_segments(job["text"], default_lang="zh" if job["lang"] in ("zh", "mixed") else "en")
            rendered: list[Any] = []
            for seg_txt, seg_lang in segs:
                pcm, sr = _synthesize_piper_pcm(voice_zh if seg_lang == "zh" else voice_en, seg_txt)
                if sr != TARGET_SR and pcm.size > 0:
                    from scipy.signal import resample_poly
                    frac = Fraction(TARGET_SR, int(sr)).limit_denominator(256)
                    pcm = resample_poly(pcm.astype(np.float64), frac.numerator, frac.denominator).astype(np.float32)
                rendered.append(pcm)
            full_pcm = _concat_with_silence(rendered, TARGET_SR, gap_s=0.03)
            gen_s = time.perf_counter() - ts
            dur_s, sane = _to_24k_mono_and_write(full_pcm, TARGET_SR, dst)
            rtf = gen_s / max(dur_s, 1e-3)
            synth_cache[ckey] = (dst, dur_s, gen_s, sane)
            records.append({**job, "system": "piper", "wav": dst.relative_to(out_dir).as_posix(), "duration_s": round(dur_s, 4), "gen_wall_s": round(gen_s, 4), "rtf": round(rtf, 4), "sanity_ok": sane})
        except Exception as exc:
            errors.append(f"{job['id']}: {exc}")

    return records, _summarize_system(
        system="piper",
        device="cpu",
        cloning=False,
        install_ok=True,
        n_expected=len(jobs),
        records=records,
        model_plus_dep_bytes=dep_bytes,
        peak_vram_mb=0.0,
        warmup_s=warmup_s,
        errors=errors,
    )


def run_kokoro(
    jobs: list[dict[str, Any]],
    out_dir: Path,
    skip_install: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors: list[str] = []
    before_bytes = _site_packages_bytes() + _hf_cache_bytes()
    try:
        if not skip_install:
            if shutil.which("apt-get") and not shutil.which("espeak-ng"):
                subprocess.run(["apt-get", "update", "-qq"], check=False)
                subprocess.run(["apt-get", "install", "-y", "-qq", "espeak-ng"], check=False)
            _run_cmd([sys.executable, "-m", "pip", "install", "-q", "kokoro>=0.9.4", "misaki[zh,en]", "soundfile", "scipy", "numpy"])
        from kokoro import KPipeline
        import numpy as np
    except Exception as exc:
        return [], _summarize_system(
            system="kokoro",
            device="cpu",
            cloning=False,
            install_ok=False,
            n_expected=len(jobs),
            records=[],
            model_plus_dep_bytes=0,
            peak_vram_mb=0.0,
            warmup_s=0.0,
            errors=[f"install/import failed: {exc}"],
        )

    t0 = time.perf_counter()
    try:
        pipe_zh = KPipeline(lang_code="z", device="cpu", repo_id="hexgrad/Kokoro-82M-v1.1-zh")
        zh_voice = "zf_001"
    except Exception:
        pipe_zh = KPipeline(lang_code="z", device="cpu", repo_id="hexgrad/Kokoro-82M")
        zh_voice = "zf_xiaoxiao"
    pipe_en = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
    en_voice = "af_heart"

    def _gen(pipe: Any, text: str, voice: str) -> Any:
        chunks = [np.asarray(audio, dtype=np.float32).reshape(-1) for _, _, audio in pipe(text, voice=voice, speed=1.0)]
        return np.concatenate(chunks) if chunks else np.zeros(int(0.25 * TARGET_SR), dtype=np.float32)

    try:
        _gen(pipe_zh, "你好世界。", zh_voice)
    except Exception:
        zh_voice = "zf_xiaoxiao"
        _gen(pipe_zh, "你好世界。", zh_voice)
    _gen(pipe_en, "Hello world.", en_voice)
    warmup_s = time.perf_counter() - t0
    dep_bytes = max(0, _site_packages_bytes() + _hf_cache_bytes() - before_bytes)

    synth_cache: dict[tuple[str, str], tuple[Path, float, float, bool]] = {}
    records: list[dict[str, Any]] = []
    for job in jobs:
        dst = out_dir / "wavs" / "kokoro" / job["subset"] / job["speaker"] / f"{job['id']}.wav"
        ckey = (job["text"], job["lang"])
        try:
            if ckey in synth_cache:
                cached_wav, dur_s, gen_s, sane = synth_cache[ckey]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_wav, dst)
                rtf = gen_s / max(dur_s, 1e-3)
                records.append({**job, "system": "kokoro", "wav": dst.relative_to(out_dir).as_posix(), "duration_s": round(dur_s, 4), "gen_wall_s": 0.0, "rtf": round(rtf, 4), "cached_from": cached_wav.relative_to(out_dir).as_posix(), "sanity_ok": sane})
                continue

            ts = time.perf_counter()
            segs = _split_zh_en_segments(job["text"], default_lang="zh" if job["lang"] in ("zh", "mixed") else "en")
            rendered = [
                _gen(pipe_zh if seg_lang == "zh" else pipe_en, seg_txt, zh_voice if seg_lang == "zh" else en_voice)
                for seg_txt, seg_lang in segs
            ]
            full_pcm = _concat_with_silence(rendered, TARGET_SR, gap_s=0.03)
            gen_s = time.perf_counter() - ts
            dur_s, sane = _to_24k_mono_and_write(full_pcm, TARGET_SR, dst)
            rtf = gen_s / max(dur_s, 1e-3)
            synth_cache[ckey] = (dst, dur_s, gen_s, sane)
            records.append({**job, "system": "kokoro", "wav": dst.relative_to(out_dir).as_posix(), "duration_s": round(dur_s, 4), "gen_wall_s": round(gen_s, 4), "rtf": round(rtf, 4), "sanity_ok": sane})
        except Exception as exc:
            errors.append(f"{job['id']}: {exc}")

    return records, _summarize_system(
        system="kokoro",
        device="cpu",
        cloning=False,
        install_ok=True,
        n_expected=len(jobs),
        records=records,
        model_plus_dep_bytes=dep_bytes,
        peak_vram_mb=0.0,
        warmup_s=warmup_s,
        errors=errors,
    )


_OPENVOICE_WORKER_CODE = r'''
import json, os, re, shutil, sys, time, traceback
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from melo.api import TTS as MeloTTS
from openvoice import se_extractor
from openvoice.api import ToneColorConverter

TARGET_SR = 24000
HAS_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
CJK_SPLIT = re.compile(r"([\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+)")

def split_zh_en(text, default_lang="zh"):
    txt = str(text or "").strip()
    if not txt:
        return []
    if default_lang in ("zh", "en") and not (HAS_CJK.search(txt) and re.search(r"[A-Za-z]", txt)):
        return [(txt, "zh" if HAS_CJK.search(txt) else ("en" if re.search(r"[A-Za-z]", txt) else default_lang))]
    segs = []
    for part in CJK_SPLIT.split(txt):
        ch = part.strip()
        if not ch:
            continue
        if HAS_CJK.search(ch):
            segs.append((ch, "zh"))
        elif re.search(r"[A-Za-z0-9]", ch):
            segs.append((ch, "en"))
        elif segs:
            segs[-1] = (segs[-1][0] + ch, segs[-1][1])
    return segs or [(txt, default_lang)]

def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    prompts = json.loads(Path(cfg["prompts_json"]).read_text(encoding="utf-8"))
    input_dir = Path(cfg["input_dir"])
    out_dir = Path(cfg["out_dir"])
    jobs = cfg["jobs"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    ckpt_dir = Path(snapshot_download("myshell-ai/OpenVoiceV2"))
    conv_cfg = ckpt_dir / "converter" / "config.json"
    conv_ckpt = ckpt_dir / "converter" / "checkpoint.pth"
    converter = ToneColorConverter(str(conv_cfg), device=device)
    converter.load_ckpt(str(conv_ckpt))

    melo_zh = MeloTTS(language="ZH", device=device)
    melo_en = MeloTTS(language="EN", device=device)
    zh_spk_id = list(melo_zh.hps.data.spk2id.values())[0]
    en_spk_key = "EN-US" if "EN-US" in melo_en.hps.data.spk2id else list(melo_en.hps.data.spk2id.keys())[0]
    en_spk_id = melo_en.hps.data.spk2id[en_spk_key]

    src_se_zh = torch.load(str(ckpt_dir / "base_speakers" / "ses" / "zh.pth"), map_location=device)
    en_ses_name = "en-us.pth" if (ckpt_dir / "base_speakers" / "ses" / "en-us.pth").is_file() else "en-default.pth"
    src_se_en = torch.load(str(ckpt_dir / "base_speakers" / "ses" / en_ses_name), map_location=device)

    tmp_dir = Path(cfg["tmp_dir"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target_ses = {}
    for spk, info in prompts.get("xling_targets", {}).items():
        ranks = sorted(info["enroll"], key=lambda r: abs(float(r.get("duration_s", 0.0)) - 6.0))
        ref_wav = str(input_dir / ranks[0]["wav"])
        se, _ = se_extractor.get_se(ref_wav, converter, vad=False)
        target_ses[("xling", spk)] = se.to(device)
    for spk, rows in prompts.get("paired_timbre", {}).get("enroll", {}).items():
        ranks = sorted(rows, key=lambda r: abs(float(r.get("duration_s", 0.0)) - 6.0))
        ref_wav = str(input_dir / ranks[0]["wav"])
        se, _ = se_extractor.get_se(ref_wav, converter, vad=False)
        target_ses[("paired_timbre", spk)] = se.to(device)
    warmup_s = time.perf_counter() - t0

    records = []
    errors = []
    for job in jobs:
        dst = out_dir / "wavs" / "openvoice_v2" / job["subset"] / job["speaker"] / f"{job['id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            ts = time.perf_counter()
            if job["subset"] == "paired_timbre":
                tgt_se = target_ses[("paired_timbre", job["speaker"])]
            elif ("xling", job["speaker"]) in target_ses:
                tgt_se = target_ses[("xling", job["speaker"])]
            else:
                default_spk = "ascend_2" if job["lang"] in ("zh", "mixed") else "bdl"
                tgt_se = target_ses.get(("xling", default_spk), next(iter(target_ses.values())))

            segs = split_zh_en(job["text"], default_lang="zh" if job["lang"] in ("zh", "mixed") else "en")
            seg_wavs = []
            for s_idx, (seg_txt, seg_lang) in enumerate(segs):
                base_tmp = tmp_dir / f"base_{s_idx}.wav"
                conv_tmp = tmp_dir / f"conv_{s_idx}.wav"
                if seg_lang == "zh":
                    melo_zh.tts_to_file(seg_txt, zh_spk_id, str(base_tmp), speed=1.0, quiet=True)
                    src_se = src_se_zh
                else:
                    melo_en.tts_to_file(seg_txt, en_spk_id, str(base_tmp), speed=1.0, quiet=True)
                    src_se = src_se_en
                converter.convert(audio_src_path=str(base_tmp), src_se=src_se, tgt_se=tgt_se, output_path=str(conv_tmp), message="@MyShell")
                w, sr = sf.read(str(conv_tmp), dtype="float64")
                if w.ndim == 2:
                    w = np.mean(w, axis=1)
                if int(sr) != TARGET_SR and w.size > 0:
                    frac = Fraction(TARGET_SR, int(sr)).limit_denominator(256)
                    w = resample_poly(w, frac.numerator, frac.denominator)
                seg_wavs.append(w.astype(np.float32))
            if len(seg_wavs) > 1:
                gap = np.zeros(int(0.03 * TARGET_SR), dtype=np.float32)
                joined = []
                for w in seg_wavs:
                    if joined:
                        joined.append(gap)
                    joined.append(w)
                arr = np.concatenate(joined).astype(np.float64)
            else:
                arr = seg_wavs[0].astype(np.float64)
            gen_s = time.perf_counter() - ts
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            if peak > 0.98:
                arr = arr * (0.98 / peak)
            rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
            dur_s = float(arr.size) / float(TARGET_SR)
            sane = bool(arr.size > 0 and dur_s >= 0.20 and rms > 1e-4 and peak <= 1.0 and np.all(np.isfinite(arr)))
            sf.write(str(dst), arr.astype(np.float32), TARGET_SR, subtype="PCM_16")
            rel_wav = dst.relative_to(out_dir).as_posix()
            records.append({**job, "system": "openvoice_v2", "wav": rel_wav, "duration_s": round(dur_s, 4), "gen_wall_s": round(gen_s, 4), "rtf": round(gen_s / max(dur_s, 1e-3), 4), "sanity_ok": sane})
        except Exception as exc:
            errors.append(f"{job['id']}: {exc}")

    peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    Path(cfg["result_json"]).write_text(json.dumps({"device": device, "warmup_s": warmup_s, "peak_vram_mb": peak_vram_mb, "records": records, "errors": errors}, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def run_openvoice_v2(
    prompts: dict[str, Any],
    jobs: list[dict[str, Any]],
    input_dir: Path,
    out_dir: Path,
    work_root: Path,
    skip_install: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    venv_dir = work_root / "venvs" / "openvoice"
    venv_py = venv_dir / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    before_cache = _hf_cache_bytes()
    try:
        if not skip_install:
            if not venv_py.is_file():
                _run_cmd([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)])
            _run_cmd([str(venv_py), "-m", "pip", "install", "-q", "git+https://github.com/myshell-ai/OpenVoice.git", "git+https://github.com/myshell-ai/MeloTTS.git", "huggingface_hub", "soundfile", "scipy", "numpy"])
            _run_cmd([str(venv_py), "-m", "unidic", "download"], check=False)
    except Exception as exc:
        return [], _summarize_system(
            system="openvoice_v2",
            device="unknown",
            cloning=True,
            install_ok=False,
            n_expected=len(jobs),
            records=[],
            model_plus_dep_bytes=_dir_size_bytes(venv_dir),
            peak_vram_mb=0.0,
            warmup_s=0.0,
            errors=[f"venv install failed: {exc}"],
        )

    tmp_root = work_root / "tmp_openvoice"
    tmp_root.mkdir(parents=True, exist_ok=True)
    worker_py = tmp_root / "worker_openvoice.py"
    cfg_json = tmp_root / "cfg.json"
    result_json = tmp_root / "result.json"
    prompts_tmp = tmp_root / "prompts_m10.json"
    prompts_tmp.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    worker_py.write_text(_OPENVOICE_WORKER_CODE, encoding="utf-8")
    cfg_json.write_text(
        json.dumps(
            {
                "prompts_json": str(prompts_tmp),
                "input_dir": str(input_dir),
                "out_dir": str(out_dir),
                "tmp_dir": str(tmp_root / "scratch"),
                "result_json": str(result_json),
                "jobs": jobs,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    try:
        _run_cmd([str(venv_py), str(worker_py), str(cfg_json)])
        res = json.loads(result_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], _summarize_system(
            system="openvoice_v2",
            device="unknown",
            cloning=True,
            install_ok=True,
            n_expected=len(jobs),
            records=[],
            model_plus_dep_bytes=_dir_size_bytes(venv_dir) + max(0, _hf_cache_bytes() - before_cache),
            peak_vram_mb=0.0,
            warmup_s=0.0,
            errors=[f"worker execution failed: {exc}"],
        )

    dep_bytes = _dir_size_bytes(venv_dir) + max(0, _hf_cache_bytes() - before_cache)
    return list(res.get("records", [])), _summarize_system(
        system="openvoice_v2",
        device=str(res.get("device", "unknown")),
        cloning=True,
        install_ok=True,
        n_expected=len(jobs),
        records=list(res.get("records", [])),
        model_plus_dep_bytes=dep_bytes,
        peak_vram_mb=float(res.get("peak_vram_mb", 0.0)),
        warmup_s=float(res.get("warmup_s", 0.0)),
        errors=list(res.get("errors", [])),
    )


def run_f5_tts(
    prompts: dict[str, Any],
    jobs: list[dict[str, Any]],
    input_dir: Path,
    out_dir: Path,
    skip_install: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors: list[str] = []
    before_bytes = _site_packages_bytes() + _hf_cache_bytes()
    try:
        if not skip_install:
            _run_cmd([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])
        import torch
        from f5_tts.api import F5TTS
    except Exception as exc:
        return [], _summarize_system(
            system="f5_tts",
            device="cuda" if shutil.which("nvidia-smi") else "cpu",
            cloning=True,
            install_ok=False,
            n_expected=len(jobs),
            records=[],
            model_plus_dep_bytes=0,
            peak_vram_mb=0.0,
            warmup_s=0.0,
            errors=[f"install/import failed: {exc}"],
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        tts = F5TTS(model="F5TTS_v1_Base", device=device)
    except Exception:
        tts = F5TTS(model="F5TTS_Base", device=device)

    ref_map: dict[tuple[str, str], tuple[str, str]] = {}
    for spk, info in prompts.get("xling_targets", {}).items():
        rw, rt = _select_best_ref(info["enroll"], input_dir)
        ref_map[("xling", spk)] = (str(rw), rt)
    for spk, rows in prompts.get("paired_timbre", {}).get("enroll", {}).items():
        rw, rt = _select_best_ref(rows, input_dir)
        ref_map[("paired_timbre", spk)] = (str(rw), rt)

    # Warmup using a short bdl enrollment clip + EN test text
    warm_ref_wav, warm_ref_txt = ref_map.get(("xling", "bdl"), next(iter(ref_map.values())))
    try:
        tts.infer(ref_file=warm_ref_wav, ref_text=warm_ref_txt, gen_text="Warmup test.", show_info=lambda *_: None)
    except TypeError:
        tts.infer(ref_file=warm_ref_wav, ref_text=warm_ref_txt, gen_text="Warmup test.")
    warmup_s = time.perf_counter() - t0
    dep_bytes = max(0, _site_packages_bytes() + _hf_cache_bytes() - before_bytes)

    records: list[dict[str, Any]] = []
    for job in jobs:
        dst = out_dir / "wavs" / "f5_tts" / job["subset"] / job["speaker"] / f"{job['id']}.wav"
        if job["subset"] == "paired_timbre":
            ref_wav, ref_txt = ref_map[("paired_timbre", job["speaker"])]
        elif ("xling", job["speaker"]) in ref_map:
            ref_wav, ref_txt = ref_map[("xling", job["speaker"])]
        else:
            default_spk = "ascend_2" if job["lang"] in ("zh", "mixed") else "bdl"
            ref_wav, ref_txt = ref_map.get(("xling", default_spk), (warm_ref_wav, warm_ref_txt))

        try:
            ts = time.perf_counter()
            if torch.cuda.is_available():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_txt, gen_text=job["text"])
            else:
                wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_txt, gen_text=job["text"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gen_s = time.perf_counter() - ts
            dur_s, sane = _to_24k_mono_and_write(wav, int(sr), dst)
            rtf = gen_s / max(dur_s, 1e-3)
            records.append({**job, "system": "f5_tts", "wav": dst.relative_to(out_dir).as_posix(), "duration_s": round(dur_s, 4), "gen_wall_s": round(gen_s, 4), "rtf": round(rtf, 4), "sanity_ok": sane})
        except Exception as exc:
            errors.append(f"{job['id']}: {exc}")

    peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    return records, _summarize_system(
        system="f5_tts",
        device=f"{device}_fp16" if device == "cuda" else "cpu",
        cloning=True,
        install_ok=True,
        n_expected=len(jobs),
        records=records,
        model_plus_dep_bytes=dep_bytes,
        peak_vram_mb=peak_vram_mb,
        warmup_s=warmup_s,
        errors=errors,
    )


def _zip_directory(src_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory holding prompts_m10.json and refs/")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for WAVs + manifests")
    parser.add_argument("--zip-out", type=Path, default=DEFAULT_ZIP_PATH, help="Archive output zip path")
    parser.add_argument("--systems", default=",".join(ALL_SYSTEMS), help="Comma-separated systems to run")
    parser.add_argument("--max-items", type=int, default=0, help="Optional cap on jobs per system (0 = all)")
    parser.add_argument("--skip-install", action="store_true", help="Do not run pip install steps")
    parser.add_argument("--dry-run", action="store_true", help="Validate bundle & job list without installing/running models")
    args = parser.parse_args()

    input_dir = _discover_input_dir(args.input_dir)
    prompts = json.loads((input_dir / "prompts_m10.json").read_text(encoding="utf-8"))
    jobs = _build_eval_jobs(prompts)
    if args.max_items > 0:
        jobs = jobs[: args.max_items]
    systems = [s.strip() for s in str(args.systems).split(",") if s.strip()]

    print(f"[m10_kaggle] input_dir={input_dir} jobs={len(jobs)} systems={systems}", flush=True)
    if args.dry_run:
        print(json.dumps({"input_dir": str(input_dir), "n_jobs": len(jobs), "systems": systems, "sample_job": jobs[0] if jobs else None}, indent=2, ensure_ascii=False))
        return

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir.parent / "_m10_work"
    model_cache = work_root / "models"
    work_root.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    all_stats: dict[str, Any] = {}

    for sys_name in systems:
        print(f"\n=== Running external TTS system: {sys_name} ===", flush=True)
        try:
            if sys_name == "piper":
                recs, stats = run_piper(jobs, out_dir, model_cache, skip_install=args.skip_install)
            elif sys_name == "kokoro":
                recs, stats = run_kokoro(jobs, out_dir, skip_install=args.skip_install)
            elif sys_name == "openvoice_v2":
                recs, stats = run_openvoice_v2(prompts, jobs, input_dir, out_dir, work_root, skip_install=args.skip_install)
            elif sys_name == "f5_tts":
                recs, stats = run_f5_tts(prompts, jobs, input_dir, out_dir, skip_install=args.skip_install)
            else:
                raise ValueError(f"Unknown system: {sys_name}")
        except Exception as exc:
            traceback.print_exc()
            recs = []
            stats = {
                "system": sys_name,
                "install_ok": False,
                "n_expected": len(jobs),
                "n_ok": 0,
                "errors": [f"unhandled failure: {exc}"],
            }
        all_records.extend(recs)
        all_stats[sys_name] = stats
        print(f"[{sys_name}] stats={json.dumps(stats, ensure_ascii=False)}", flush=True)

    (out_dir / "ext_manifest.json").write_text(
        json.dumps(
            {
                "schema": "pybot_m10_ext_out_v1",
                "input_schema": prompts.get("schema"),
                "target_sr": TARGET_SR,
                "n_jobs_per_system": len(jobs),
                "items": all_records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "ext_stats.json").write_text(
        json.dumps({"schema": "pybot_m10_ext_stats_v1", "systems": all_stats}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _zip_directory(out_dir, args.zip_out)
    print(f"[m10_kaggle] Wrote {len(all_records)} items -> {out_dir} and {args.zip_out}", flush=True)


if __name__ == "__main__":
    main()
