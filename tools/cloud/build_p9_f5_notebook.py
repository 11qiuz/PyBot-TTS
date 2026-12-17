#!/usr/bin/env python3
"""Build lightweight, base64-free Google Colab notebooks + separate input bundles for Stage P9 F5-TTS.

Design:
  - Code and binary audio are strictly separated:
      * Input bundle: `D:\\ZaWu\\PyBotTTS\\.cache\\colab_inputs\\p9_f5_targets_bundle.zip` (~2.3 MB)
      * Pure-code notebook: `D:\\ZaWu\\PyBotTTS\\.cache\\colab\\p9_f5_targets_teacher.ipynb` (< 25 KB)
  - Any prompt missing a ground-truth transcript (`sparkle`, `ascend_spk17`) is pre-transcribed
    offline locally using cached `faster-whisper` (`WHISPER_DIR`), avoiding Colab PyAV/cuBLAS bugs.
  - Colab Cell 2 performs true length-bucketed Tensor Batching via `ema_model.sample` + `vocoder.decode`
    (with 1-per-target reference prep, local SSD async FLAC encoding, disk-level resume compatible with
    existing Drive FLACs, and automatic fallback to `tts.infer` if API differs).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import REPO_ROOT
from tools.naturalness.en_nat_p4_welt_demo import STORY_PAIRS
from tools.naturalness.zh_nat_p6_bank import collect_p6_zh_excluded_texts, load_p6_zh_eval_texts, normalize_zh_cjk
from tools.naturalness.zh_p9_heldout import MANIFEST_PATH as HELDOUT_MANIFEST_PATH

ORIG_UPLOAD_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-inputs"
BUNDLE_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs"
OUT_COLAB_DIR = REPO_ROOT.parent / ".cache" / "colab"


def _to_source_lines(code: str) -> list[str]:
    return [line + "\n" for line in code.strip().splitlines()]


def _validate_notebook_ast(nb: dict[str, Any]) -> None:
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"<colab_cell_{idx}>")


def _load_500_prompts() -> list[dict[str, str]]:
    prompts_p = ORIG_UPLOAD_DIR / "prompts_p6_zh.json"
    if not prompts_p.is_file():
        raise FileNotFoundError(f"Missing prepared prompts: {prompts_p}")
    doc = json.loads(prompts_p.read_text(encoding="utf-8"))
    items = doc["subsets"]["f5_zh_male_500"]["items"]
    excl = collect_p6_zh_excluded_texts()
    out: list[dict[str, str]] = []
    for row in items:
        txt = str(row["text"]).strip()
        nrm = normalize_zh_cjk(txt)
        if not nrm or nrm in excl:
            raise RuntimeError(f"Prompt leaked excluded text: {row}")
        out.append({"id": str(row["id"]), "text": txt})
    return out


def _pre_transcribe_missing_prompts(
    targets_payload: dict[str, dict[str, Any]],
    wav_paths: dict[str, Path],
    *,
    log=print,
) -> None:
    """Transcribe prompts lacking known text offline via cached local faster-whisper."""
    need = [t for t, s in targets_payload.items() if s.get("needs_whisper_asr") or not s.get("ref_text")]
    if not need:
        return

    from faster_whisper import WhisperModel
    from tools.judge.judge_cli import WHISPER_DIR

    log(f"[P9-LocalASR] Pre-transcribing {len(need)} prompts offline: {need}", flush=True)
    wm = WhisperModel(
        "large-v3-turbo",
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        download_root=str(WHISPER_DIR),
    )
    for tgt in need:
        wp = wav_paths[tgt]
        arr, sr = sf.read(str(wp), dtype="float32")
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        if int(sr) != 16000 and len(arr) > 0:
            g = math.gcd(int(sr), 16000)
            arr = resample_poly(arr.astype(np.float64), 16000 // g, int(sr) // g).astype(np.float32)
        segs, _ = wm.transcribe(
            arr,
            language="zh",
            beam_size=5,
            vad_filter=False,
            initial_prompt="以下是普通话的句子。",
        )
        txt = "".join(sg.text for sg in segs).strip()
        if not txt:
            raise RuntimeError(f"Offline Whisper returned empty transcript for {tgt}: {wp}")
        targets_payload[tgt]["ref_text"] = txt
        targets_payload[tgt]["needs_whisper_asr"] = False
        targets_payload[tgt]["ref_text_source"] = "local_whisper_offline"
        log(f"  [{tgt}] ref_text = {txt!r}", flush=True)


def build_targets_notebook(
    *,
    heldout_manifest_path: Path = HELDOUT_MANIFEST_PATH,
    out_nb: Path = OUT_COLAB_DIR / "p9_f5_targets_teacher.ipynb",
    out_bundle: Path = BUNDLE_DIR / "p9_f5_targets_bundle.zip",
    pre_transcribe: bool = True,
    log=print,
) -> tuple[Path, Path]:
    """Build lightweight pure-code Colab notebook + separate `p9_f5_targets_bundle.zip`."""
    if not heldout_manifest_path.is_file():
        raise FileNotFoundError(f"Missing heldout manifest: {heldout_manifest_path}. Run zh_p9_heldout freeze first.")
    hm = json.loads(heldout_manifest_path.read_text(encoding="utf-8"))
    prompts_500 = _load_500_prompts()
    dev10, _ = load_p6_zh_eval_texts()
    dev10_items = [{"id": uid, "text": txt} for uid, txt in dev10]
    story6_items = [{"id": f"story_{i + 1:02d}", "text": zh} for i, (zh, _) in enumerate(STORY_PAIRS[:6])]

    eval_norms = {normalize_zh_cjk(x["text"]) for x in dev10_items + story6_items}
    targets_payload: dict[str, dict[str, Any]] = {}
    prompt_wav_paths: dict[str, Path] = {}

    for tgt, td in hm["targets"].items():
        fp = td["f5_prompt"]
        wav_p = Path(fp["wav"])
        if not wav_p.is_file():
            raise FileNotFoundError(f"Missing f5_prompt wav for {tgt}: {wav_p}")
        ref_txt = str(fp.get("text") or "").strip()
        if ref_txt and normalize_zh_cjk(ref_txt) in eval_norms:
            raise RuntimeError(f"f5_prompt text for {tgt} overlaps dev10/story6!")
        prompt_wav_paths[tgt] = wav_p
        targets_payload[tgt] = {
            "target": tgt,
            "split": td["split"],
            "gender": td["gender"],
            "ref_id": fp["id"],
            "ref_wav": f"prompts/{tgt}_prompt.wav",
            "ref_text": ref_txt,
            "ref_text_source": "manifest" if ref_txt else "missing",
            "needs_whisper_asr": bool(fp.get("needs_whisper_asr", False)),
            "has_story6": tgt in ("welt", "sparkle"),
        }

    if pre_transcribe:
        _pre_transcribe_missing_prompts(targets_payload, prompt_wav_paths, log=log)
        for tgt, spec in targets_payload.items():
            if spec["ref_text"] and normalize_zh_cjk(spec["ref_text"]) in eval_norms:
                raise RuntimeError(f"Transcribed prompt for {tgt} overlaps dev10/story6!")

    meta_doc = {
        "schema": "pybot-p9-f5-targets-inputs-v2",
        "targets": targets_payload,
        "dev10": dev10_items,
        "bank500": prompts_500,
        "story6": story6_items,
    }

    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta.json", json.dumps(meta_doc, ensure_ascii=False, indent=2))
        for tgt, wp in prompt_wav_paths.items():
            zf.write(wp, arcname=f"prompts/{tgt}_prompt.wav")
    bundle_mb = out_bundle.stat().st_size / (1024 * 1024)

    cell0_md = (
        "# PyBot-TTS Stage P9 Phase 0 — 高效 Batch 版 10 目标 F5-TTS 教师\n\n"
        "- **代码与数据分离**：把 `p9_f5_targets_bundle.zip`（约 2.3 MB）放到 Google Drive `MyDrive/pybot_p9/inputs/` 或直接拖到 Colab `/content/` 下。\n"
        "- **Tensor Batching + 本地高速缓存写盘**：按显存自动设置 `BATCH_SIZE`（T4=16 / L4=32 / A100=64），长度排序分桶，每目标只预处理 1 次参考音。\n"
        "- **无缝断点续跑**：自动扫描 `WORK_DIR/<target>/<split_kind>/<id>.flac`，已有结果直接保留复用，不会浪费之前跑完的句子。\n"
    )

    cell1 = '''import os, subprocess, sys, zipfile
from pathlib import Path

USE_DRIVE = True
TARGET_FILTER = None  # 例如 ["welt", "sparkle"]；None = 全部 10 个目标
BATCH_SIZE_OVERRIDE = None  # None = 按 GPU 显存自动选择 (T4=16, L4=32, A100=64)

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"

WORK_DIR = Path("/content/p9_f5_out")
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        WORK_DIR = Path("/content/drive/MyDrive/pybot_p9_f5_out")
    except Exception as e:
        print("[P9-Setup] Google Drive not mounted, using local /content/p9_f5_out:", e, flush=True)

IN_DIR = Path("/content/p9_inputs")
IN_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

bundle_candidates = [
    Path("/content/p9_f5_targets_bundle.zip"),
    Path("/content/drive/MyDrive/pybot_p9/inputs/p9_f5_targets_bundle.zip"),
    Path("/content/drive/MyDrive/p9_f5_targets_bundle.zip"),
]
bundle_found = next((p for p in bundle_candidates if p.is_file()), None)
if bundle_found is not None:
    with zipfile.ZipFile(bundle_found, "r") as zf:
        zf.extractall(IN_DIR)
    print("[P9-Setup] Extracted input bundle:", bundle_found, "->", IN_DIR, flush=True)
elif (IN_DIR / "meta.json").is_file():
    print("[P9-Setup] Reusing existing inputs in", IN_DIR, flush=True)
else:
    raise FileNotFoundError(
        "未找到 p9_f5_targets_bundle.zip！请将它上传到 /content/ 或 Google Drive MyDrive/pybot_p9/inputs/ 后重跑 Cell 1。"
    )

subprocess.run(["nvidia-smi"], check=False)
import torch
assert torch.cuda.is_available(), "CUDA GPU not selected! Switch Colab Runtime to GPU."
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
AUTO_BATCH = 16 if vram_gb < 18 else (32 if vram_gb < 36 else 64)
BATCH_SIZE = int(BATCH_SIZE_OVERRIDE or AUTO_BATCH)
print(f"[P9-Setup] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | BATCH_SIZE={BATCH_SIZE} | WORK_DIR={WORK_DIR}", flush=True)

print("[P9-Setup] Installing f5-tts, soundfile, scipy...", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])
print("[P9-Setup] Ready.", flush=True)
'''

    cell2 = '''from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json, os, re, shutil, time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torchaudio
from f5_tts.api import F5TTS
from f5_tts.infer.utils_infer import (
    cfg_strength as DEFAULT_CFG,
    convert_char_to_pinyin,
    hop_length as DEFAULT_HOP,
    nfe_step as DEFAULT_NFE,
    preprocess_ref_audio_text,
    speed as DEFAULT_SPEED,
    sway_sampling_coef as DEFAULT_SWAY,
    target_rms as DEFAULT_TARGET_RMS,
    target_sample_rate as DEFAULT_SR,
)

TARGET_SR = int(DEFAULT_SR)
HOP_LEN = int(DEFAULT_HOP)
NFE_STEPS = int(DEFAULT_NFE)
CFG_STR = float(DEFAULT_CFG)
SWAY_COEF = float(DEFAULT_SWAY)
SPEED_VAL = float(DEFAULT_SPEED)
TARGET_RMS = float(DEFAULT_TARGET_RMS)
ZH_PAUSE_RE = re.compile(r"[。，、；：？！.,;:?!]")

IN_DIR = Path("/content/p9_inputs")
LOCAL_OUT = Path("/content/local_f5_out")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
meta_doc = json.loads((IN_DIR / "meta.json").read_text(encoding="utf-8"))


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


def _scan_existing_flacs(root_dir: Path, tgt: str, skinds: tuple[str, ...] = ("dev10", "bank500", "story6")) -> set[str]:
    """Fast directory scan via os.scandir (avoids per-file sf.info open over Drive FUSE)."""
    found: set[str] = set()
    for sk in skinds:
        sub = root_dir / tgt / sk
        if not sub.is_dir():
            continue
        try:
            with os.scandir(sub) as it:
                for ent in it:
                    if ent.name.endswith(".flac") and ent.is_file():
                        try:
                            if ent.stat().st_size > 1000:
                                found.add(f"{tgt}/{sk}/{ent.name}")
                        except OSError:
                            pass
        except OSError:
            pass
    return found


def _prep_ref_tensor(ref_wav_path: str, ref_text_raw: str, device: str) -> tuple[torch.Tensor, str, int, int, float]:
    ref_audio_proc, ref_text_clean = preprocess_ref_audio_text(ref_wav_path, ref_text_raw, show_info=lambda *_: None)
    audio, sr = torchaudio.load(ref_audio_proc)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    rms = float(torch.sqrt(torch.mean(torch.square(audio))))
    if rms < TARGET_RMS and rms > 1e-8:
        audio = audio * (TARGET_RMS / rms)
    if int(sr) != TARGET_SR:
        audio = torchaudio.functional.resample(audio, int(sr), TARGET_SR)
    audio = audio.to(device)
    ref_audio_len = int(audio.shape[-1] // HOP_LEN)
    ref_text_len = max(1, len(ref_text_clean.encode("utf-8")) + 3 * len(ZH_PAUSE_RE.findall(ref_text_clean)))
    return audio, ref_text_clean, ref_audio_len, ref_text_len, rms


def _run_batch(tts_obj, cond_1: torch.Tensor, ref_text_clean: str, ref_audio_len: int, ref_text_len: int, ref_rms: float, texts: list[str]) -> list[np.ndarray]:
    B = len(texts)
    full_texts = [ref_text_clean + t for t in texts]
    pinyin_list = convert_char_to_pinyin(full_texts)
    durs = []
    for t in texts:
        g_len = max(1, len(t.encode("utf-8")) + 3 * len(ZH_PAUSE_RE.findall(t)))
        gen_frames = max(12, int(ref_audio_len / ref_text_len * g_len / SPEED_VAL))
        durs.append(ref_audio_len + gen_frames)
    dur_tensor = torch.tensor(durs, device=cond_1.device, dtype=torch.long)
    lens_tensor = torch.full((B,), ref_audio_len, device=cond_1.device, dtype=torch.long)
    cond_batch = cond_1.expand(B, -1)

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        generated, _ = tts_obj.ema_model.sample(
            cond=cond_batch,
            text=pinyin_list,
            duration=dur_tensor,
            lens=lens_tensor,
            steps=NFE_STEPS,
            cfg_strength=CFG_STR,
            sway_sampling_coef=SWAY_COEF,
        )
        mel = generated.to(torch.float32)[:, ref_audio_len:, :].permute(0, 2, 1)
        if getattr(tts_obj, "mel_spec_type", "vocos") == "bigvgan":
            waves = tts_obj.vocoder(mel).squeeze(1)
        else:
            waves = tts_obj.vocoder.decode(mel)
        if ref_rms < TARGET_RMS and ref_rms > 1e-8:
            waves = waves * (ref_rms / TARGET_RMS)
    waves_np = waves.detach().cpu().numpy()
    out_list = []
    for i, dur_tot in enumerate(durs):
        n_samp = max(1, int((dur_tot - ref_audio_len) * HOP_LEN))
        out_list.append(waves_np[i, :n_samp])
    return out_list


# 1. Load F5-TTS (reuse existing instance in globals if already loaded)
t0 = time.perf_counter()
if "tts" in globals() and globals().get("tts") is not None:
    model_name = globals().get("model_name", "F5TTS_v1_Base")
    print(f"[P9-F5] Reusing loaded {model_name}", flush=True)
else:
    try:
        tts = F5TTS(model="F5TTS_v1_Base", device="cuda")
        model_name = "F5TTS_v1_Base"
    except Exception:
        tts = F5TTS(model="F5TTS_Base", device="cuda")
        model_name = "F5TTS_Base"

first_spec = next(iter(meta_doc["targets"].values()))
USE_BATCHING = True
try:
    c1, rtc, ral, rtl, rrms = _prep_ref_tensor(str(IN_DIR / first_spec["ref_wav"]), first_spec["ref_text"], "cuda")
    test_ws = _run_batch(tts, c1, rtc, ral, rtl, rrms, ["你好，这是一次批处理热身测试。", "今天天气真不错。"])
    assert len(test_ws) == 2 and all(len(w) > int(0.35 * TARGET_SR) and np.all(np.isfinite(w)) for w in test_ws)
    print(f"[P9-F5] {model_name} Tensor-Batching verified (BS={BATCH_SIZE}) in {time.perf_counter() - t0:.1f}s", flush=True)
except Exception as exc:
    USE_BATCHING = False
    print(f"[P9-F5] Tensor-Batching check failed ({exc!r}), falling back to single-item tts.infer", flush=True)
    tts.infer(ref_file=str(IN_DIR / first_spec["ref_wav"]), ref_text=first_spec["ref_text"], gen_text="你好，这是一次热身测试。")

# 2. Load previous manifest + fast os.scandir resume scan
manifest_p = WORK_DIR / "manifest.json"
existing_records = {}
if manifest_p.is_file():
    try:
        prev = json.loads(manifest_p.read_text(encoding="utf-8"))
        for r in prev.get("records", []):
            existing_records[(r["target"], r["split_kind"], r["id"])] = r
    except Exception:
        pass

selected_targets = list(meta_doc["targets"].keys()) if TARGET_FILTER is None else list(TARGET_FILTER)
errors = []
io_pool = ThreadPoolExecutor(max_workers=4)

for tgt in selected_targets:
    spec = meta_doc["targets"][tgt]
    ref_wav_str = str(IN_DIR / spec["ref_wav"])
    ref_text_raw = str(spec["ref_text"]).strip()
    assert ref_text_raw, f"Missing ref_text for {tgt}"

    jobs = [("dev10", x) for x in meta_doc["dev10"]] + [("bank500", x) for x in meta_doc["bank500"]]
    if spec.get("has_story6"):
        jobs += [("story6", x) for x in meta_doc["story6"]]

    t_scan = time.perf_counter()
    drive_have = _scan_existing_flacs(WORK_DIR, tgt)
    local_have = _scan_existing_flacs(LOCAL_OUT, tgt)

    pending = []
    resumed_cnt = 0
    for skind, row in jobs:
        uid = str(row["id"])
        txt = str(row["text"]).strip()
        rel_wav = f"{tgt}/{skind}/{uid}.flac"
        if rel_wav in drive_have:
            existing_records.setdefault((tgt, skind, uid), {
                "target": tgt, "split": spec["split"], "split_kind": skind,
                "id": uid, "text": txt, "wav": rel_wav,
                "duration_s": None, "gen_wall_s": 0.0, "sanity_ok": True,
            })
            resumed_cnt += 1
        elif rel_wav in local_have:
            pending.append((skind, uid, txt, rel_wav, True))
        else:
            pending.append((skind, uid, txt, rel_wav, False))

    todo = [j for j in pending if not j[4]]
    copy_only = [j for j in pending if j[4]]
    print(f"[{tgt}] total={len(jobs)} resumed_drive={resumed_cnt} local_cached={len(copy_only)} todo={len(todo)} (scan={time.perf_counter()-t_scan:.2f}s)", flush=True)

    t_tgt = time.perf_counter()
    if todo:
        todo.sort(key=lambda x: len(x[2]))
        if USE_BATCHING:
            c1, rtc, ral, rtl, rrms = _prep_ref_tensor(ref_wav_str, ref_text_raw, "cuda")
            futures = []
            for b_idx, start in enumerate(range(0, len(todo), BATCH_SIZE), start=1):
                chunk = todo[start : start + BATCH_SIZE]
                ts = time.perf_counter()
                try:
                    waves = _run_batch(tts, c1, rtc, ral, rtl, rrms, [x[2] for x in chunk])
                    torch.cuda.synchronize()
                    batch_wall = time.perf_counter() - ts
                    per_wall = batch_wall / max(1, len(chunk))
                    for (skind, uid, txt, rel_wav, _), w_arr in zip(chunk, waves):
                        fut = io_pool.submit(_to_24k_mono_flac, w_arr, TARGET_SR, LOCAL_OUT / rel_wav)
                        futures.append((skind, uid, txt, rel_wav, per_wall, fut))
                except Exception as exc:
                    print(f"  [{tgt}] batch fallback ({exc!r})", flush=True)
                    for skind, uid, txt, rel_wav, _ in chunk:
                        try:
                            ts1 = time.perf_counter()
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                wav1, sr1, _ = tts.infer(ref_file=ref_wav_str, ref_text=ref_text_raw, gen_text=txt)
                            torch.cuda.synchronize()
                            fut = io_pool.submit(_to_24k_mono_flac, wav1, int(sr1), LOCAL_OUT / rel_wav)
                            futures.append((skind, uid, txt, rel_wav, time.perf_counter() - ts1, fut))
                        except Exception as exc2:
                            errors.append({"target": tgt, "split_kind": skind, "id": uid, "error": repr(exc2)})
                done_n = start + len(chunk)
                if b_idx % 2 == 0 or done_n >= len(todo):
                    wall = max(1e-3, time.perf_counter() - t_tgt)
                    print(f"  [{tgt}] infer {done_n}/{len(todo)} ({done_n / wall:.2f} utts/s, wall={wall:.1f}s)", flush=True)

            for skind, uid, txt, rel_wav, per_wall, fut in futures:
                dur_s, sane = fut.result()
                existing_records[(tgt, skind, uid)] = {
                    "target": tgt, "split": spec["split"], "split_kind": skind,
                    "id": uid, "text": txt, "wav": rel_wav,
                    "duration_s": round(dur_s, 4), "gen_wall_s": round(per_wall, 4), "sanity_ok": sane,
                }
        else:
            for idx1, (skind, uid, txt, rel_wav, _) in enumerate(todo, start=1):
                try:
                    ts1 = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        wav1, sr1, _ = tts.infer(ref_file=ref_wav_str, ref_text=ref_text_raw, gen_text=txt)
                    torch.cuda.synchronize()
                    dur_s, sane = _to_24k_mono_flac(wav1, int(sr1), LOCAL_OUT / rel_wav)
                    existing_records[(tgt, skind, uid)] = {
                        "target": tgt, "split": spec["split"], "split_kind": skind,
                        "id": uid, "text": txt, "wav": rel_wav,
                        "duration_s": round(dur_s, 4), "gen_wall_s": round(time.perf_counter() - ts1, 4), "sanity_ok": sane,
                    }
                except Exception as exc:
                    errors.append({"target": tgt, "split_kind": skind, "id": uid, "error": repr(exc)})

    # Sync newly generated local FLACs to Drive per target
    for skind, uid, txt, rel_wav, is_cached in pending:
        src_l = LOCAL_OUT / rel_wav
        dst_d = WORK_DIR / rel_wav
        if src_l.is_file() and not dst_d.is_file():
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_l, dst_d)
        if is_cached:
            existing_records.setdefault((tgt, skind, uid), {
                "target": tgt, "split": spec["split"], "split_kind": skind,
                "id": uid, "text": txt, "wav": rel_wav,
                "duration_s": None, "gen_wall_s": 0.0, "sanity_ok": True,
            })

    ckpt = {
        "schema": "pybot-p9-f5-targets-out-v2",
        "model": model_name,
        "batch_size": BATCH_SIZE if USE_BATCHING else 1,
        "targets": meta_doc["targets"],
        "records": list(existing_records.values()),
        "errors": errors,
    }
    manifest_p.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [{tgt}] synced to Drive (wall={time.perf_counter() - t_tgt:.1f}s, total_records={len(existing_records)})", flush=True)

io_pool.shutdown(wait=True)
print(f"[P9-F5-Done] total_records={len(existing_records)}, errors={len(errors)}", flush=True)
'''

    cell3 = '''import json, shutil, zipfile
from pathlib import Path

manifest_p = WORK_DIR / "manifest.json"
mf = json.loads(manifest_p.read_text(encoding="utf-8"))

def _pack_zip(zip_path: Path, split_filter: str | None) -> int:
    cnt = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(manifest_p, arcname="manifest.json")
        for rec in mf["records"]:
            if split_filter is not None and rec.get("split") != split_filter:
                continue
            wp_l = LOCAL_OUT / rec["wav"]
            wp_d = WORK_DIR / rec["wav"]
            wp = wp_l if wp_l.is_file() else wp_d
            if wp.is_file():
                zf.write(wp, arcname=rec["wav"])
                cnt += 1
    sz_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Zip] {zip_path} -> {cnt} FLACs ({sz_mb:.1f} MB)", flush=True)
    return cnt

_pack_zip(Path("/content/p9_f5_targets_dev.zip"), "dev")
_pack_zip(Path("/content/p9_f5_targets_heldout.zip"), "heldout")
print("[Ready] 下载以上 zip 解压到 D:/ZaWu/PyBotTTS/.cache/cloud_out/p9_f5_targets/ 即可。", flush=True)
'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": _to_source_lines(cell0_md)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_source_lines(cell1)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_source_lines(cell2)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_source_lines(cell3)},
        ],
    }
    _validate_notebook_ast(nb)
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    nb_kb = out_nb.stat().st_size / 1024.0
    log(
        f"[P9-Colab] Built pure-code {out_nb} ({nb_kb:.1f} KB, AST verified) + "
        f"bundle {out_bundle} ({bundle_mb:.2f} MB, {len(targets_payload)} targets)",
        flush=True,
    )
    return out_nb, out_bundle


def build_parallel_notebook_template(
    *,
    out_nb: Path = OUT_COLAB_DIR / "p9_f5_parallel_teacher.ipynb",
    out_prompts: Path = BUNDLE_DIR / "p9_f5_parallel_prompts.json",
    log=print,
) -> Path:
    """Build lightweight Phase 1 template notebook (code separated from prompts/audio)."""
    prompts_500 = _load_500_prompts()
    out_prompts.parent.mkdir(parents=True, exist_ok=True)
    out_prompts.write_text(json.dumps(prompts_500, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cell1 = '''import os, subprocess, sys
from pathlib import Path

WORK_DIR = Path("/content/drive/MyDrive/pybot_p9_f5_parallel_out")
INPUT_DIR = Path("/content/drive/MyDrive/pybot_p9/inputs")
N_PROMPTS = 300  # 由 Phase 0 的 N 扫描决定

from google.colab import drive
drive.mount("/content/drive", force_remount=False)
WORK_DIR.mkdir(parents=True, exist_ok=True)
assert (INPUT_DIR / "p9_f5_parallel_prompts.json").is_file(), f"Missing {INPUT_DIR / 'p9_f5_parallel_prompts.json'}"
assert (INPUT_DIR / "speakers_manifest.json").is_file(), f"Missing {INPUT_DIR / 'speakers_manifest.json'}"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])
'''

    cell2 = '''import json, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from f5_tts.api import F5TTS

prompts = json.loads((INPUT_DIR / "p9_f5_parallel_prompts.json").read_text(encoding="utf-8"))[:N_PROMPTS]
spk_mf = json.loads((INPUT_DIR / "speakers_manifest.json").read_text(encoding="utf-8"))
tts = F5TTS(model="F5TTS_v1_Base", device="cuda")

records = []
for row_s in spk_mf["speakers"]:
    spk = row_s["speaker"]
    ref_wav = str(INPUT_DIR / row_s["ref_wav"])
    ref_text = str(row_s["ref_text"])
    for p in prompts:
        dst = WORK_DIR / spk / f"{p['id']}.flac"
        if dst.is_file() and dst.stat().st_size > 1000:
            continue
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=p["text"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), np.asarray(wav, dtype=np.float32), int(sr), format="FLAC", subtype="PCM_16")
        records.append({"speaker": spk, "id": p["id"], "wav": f"{spk}/{p['id']}.flac"})
print("[P9-Phase1-Done] Generated:", len(records), flush=True)
'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_source_lines(cell1)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_source_lines(cell2)},
        ],
    }
    _validate_notebook_ast(nb)
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"[P9-Colab] Built Phase 1 template {out_nb} ({out_nb.stat().st_size / 1024:.1f} KB, AST verified)", flush=True)
    return out_nb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage P9 F5-TTS Colab notebooks")
    parser.add_argument("--mode", choices=("targets", "parallel"), default="targets")
    parser.add_argument("--manifest", type=Path, default=HELDOUT_MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--out-bundle", type=Path, default=None)
    parser.add_argument("--no-pre-transcribe", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "targets":
        out = args.out or (OUT_COLAB_DIR / "p9_f5_targets_teacher.ipynb")
        bnd = args.out_bundle or (BUNDLE_DIR / "p9_f5_targets_bundle.zip")
        build_targets_notebook(
            heldout_manifest_path=args.manifest,
            out_nb=out,
            out_bundle=bnd,
            pre_transcribe=not bool(args.no_pre_transcribe),
        )
    else:
        out = args.out or (OUT_COLAB_DIR / "p9_f5_parallel_teacher.ipynb")
        build_parallel_notebook_template(out_nb=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
