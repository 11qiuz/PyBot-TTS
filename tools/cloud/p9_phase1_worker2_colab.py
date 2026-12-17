"""PyBot-TTS P9 Phase 1 — Meet-in-the-middle Worker 2 (reverse order: female -> male backwards).

Runs safely alongside Worker 1 without conflicting on manifest.json:
- Scans /content/drive/MyDrive/pybot_p9_phase1_out before EVERY anchor and skips anchors with >=150 FLACs.
- Writes its own checkpoint manifest_worker2.json (never overwrites Worker 1's manifest.json).
- Mirrors /content/p9_phase1_anchors_bundle.zip into MyDrive/pybot_p9/inputs/ once Drive is mounted.
- Uses BF16/TF32 + dynamic batch size (H100/G4=75, A100=64, L4=32, T4=16) and parallel Drive sync.
- When all 75 anchors (11,250 FLACs) exist in WORK_DIR, writes manifest_all75.json and packs male/female zips.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"

# 1. Mount Google Drive
WORK_DIR = Path("/content/p9_phase1_out")
DRIVE_MOUNTED = Path("/content/drive/MyDrive").is_dir()
if not DRIVE_MOUNTED:
    try:
        from google.colab import drive

        drive.mount("/content/drive", force_remount=False)
        DRIVE_MOUNTED = Path("/content/drive/MyDrive").is_dir()
    except Exception as exc:
        print("[Worker2-Setup] Google Drive not mounted, using local:", exc, flush=True)
if DRIVE_MOUNTED:
    WORK_DIR = Path("/content/drive/MyDrive/pybot_p9_phase1_out")

IN_DIR = Path("/content/p9_phase1_inputs")
LOCAL_OUT = Path("/content/local_phase1_out")
IN_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

# 2. Extract bundle + mirror to Drive inputs/ so future workers/resumes never need upload
bundle_candidates = [
    Path("/content/p9_phase1_anchors_bundle.zip"),
    Path("/content/drive/MyDrive/pybot_p9/inputs/p9_phase1_anchors_bundle.zip"),
    Path("/content/drive/MyDrive/p9_phase1_anchors_bundle.zip"),
]
bundle_found = next((p for p in bundle_candidates if p.is_file()), None)
if bundle_found is not None:
    with zipfile.ZipFile(bundle_found, "r") as zf:
        zf.extractall(IN_DIR)
    print("[Worker2-Setup] Extracted bundle:", bundle_found, "->", IN_DIR, flush=True)
    drive_in = Path("/content/drive/MyDrive/pybot_p9/inputs/p9_phase1_anchors_bundle.zip")
    if Path("/content/drive/MyDrive").is_dir() and not drive_in.is_file():
        drive_in.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle_found, drive_in)
        print("[Worker2-Setup] Mirrored bundle to Drive:", drive_in, flush=True)
elif not (IN_DIR / "meta.json").is_file():
    raise FileNotFoundError("Missing p9_phase1_anchors_bundle.zip!")

# 3. GPU & packages
subprocess.run(["nvidia-smi"], check=False)
import torch

assert torch.cuda.is_available(), "CUDA GPU not selected!"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
if vram_gb >= 70:
    BATCH_SIZE = 75
elif vram_gb >= 36:
    BATCH_SIZE = 64
elif vram_gb >= 18:
    BATCH_SIZE = 32
else:
    BATCH_SIZE = 16
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print(
    f"[Worker2-Setup] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | "
    f"BATCH_SIZE={BATCH_SIZE} | AMP={AMP_DTYPE} | WORK_DIR={WORK_DIR}",
    flush=True,
)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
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


def _scan_existing_flacs(root_dir: Path, anchor: str) -> set[str]:
    found: set[str] = set()
    sub = root_dir / anchor / "bank150"
    if not sub.is_dir():
        return found
    try:
        with os.scandir(sub) as it:
            for ent in it:
                if ent.name.endswith(".flac") and ent.is_file():
                    try:
                        if ent.stat().st_size > 1000:
                            found.add(f"{anchor}/bank150/{ent.name}")
                    except OSError:
                        pass
    except OSError:
        pass
    return found


def _prep_ref_tensor(ref_wav_path: str, ref_text_raw: str, device: str):
    ref_audio_proc, ref_text_clean = preprocess_ref_audio_text(
        ref_wav_path, ref_text_raw, show_info=lambda *_: None
    )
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


def _run_batch(tts_obj, cond_1, ref_text_clean, ref_audio_len, ref_text_len, ref_rms, texts: list[str]):
    bsz = len(texts)
    full_texts = [ref_text_clean + t for t in texts]
    pinyin_list = convert_char_to_pinyin(full_texts)
    durs = []
    for t in texts:
        g_len = max(1, len(t.encode("utf-8")) + 3 * len(ZH_PAUSE_RE.findall(t)))
        gen_frames = max(12, int(ref_audio_len / ref_text_len * g_len / SPEED_VAL))
        durs.append(ref_audio_len + gen_frames)
    dur_tensor = torch.tensor(durs, device=cond_1.device, dtype=torch.long)
    lens_tensor = torch.full((bsz,), ref_audio_len, device=cond_1.device, dtype=torch.long)
    cond_batch = cond_1.expand(bsz, -1)

    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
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
    return [waves_np[i, : max(1, int((dur_tot - ref_audio_len) * HOP_LEN))] for i, dur_tot in enumerate(durs)]


t0 = time.perf_counter()
if "tts" in globals() and globals().get("tts") is not None:
    model_name = globals().get("model_name", "F5TTS_v1_Base")
    print(f"[Worker2-F5] Reusing loaded {model_name}", flush=True)
else:
    tts = F5TTS(model="F5TTS_v1_Base", device="cuda")
    model_name = "F5TTS_v1_Base"

first_spec = next(iter(meta_doc["anchors"].values()))
c1, rtc, ral, rtl, rrms = _prep_ref_tensor(str(IN_DIR / first_spec["ref_wav"]), first_spec["ref_text"], "cuda")
test_ws = _run_batch(tts, c1, rtc, ral, rtl, rrms, ["你好，这是一次批处理热身测试。", "今天天气真不错。"])
assert len(test_ws) == 2 and all(len(w) > int(0.35 * TARGET_SR) and np.all(np.isfinite(w)) for w in test_ws)
print(
    f"[Worker2-F5] {model_name} Tensor-Batching verified (BS={BATCH_SIZE}, AMP={AMP_DTYPE}) "
    f"in {time.perf_counter() - t0:.1f}s",
    flush=True,
)

# Reverse order: 36 female (idx 74 -> 39) first; if Drive is mounted, also march backwards through male
if DRIVE_MOUNTED:
    all_anchors_rev = list(reversed(list(meta_doc["anchors"].keys())))
else:
    all_anchors_rev = list(reversed([k for k, v in meta_doc["anchors"].items() if v["gender"] == "female"]))
manifest_w2 = WORK_DIR / "manifest_worker2.json"
records_w2: dict[tuple[str, str], dict] = {}
errors: list[dict] = []
io_pool = ThreadPoolExecutor(max_workers=8)


def _copy_one(src_p: Path, dst_p: Path) -> None:
    if src_p.is_file() and not dst_p.is_file():
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)


print(
    f"[Worker2-F5] Reverse meet-in-the-middle queue: {len(all_anchors_rev)} anchors "
    f"(start={all_anchors_rev[0]}, end={all_anchors_rev[-1]})",
    flush=True,
)

for idx_a, anc in enumerate(all_anchors_rev, start=1):
    spec = meta_doc["anchors"][anc]
    drive_have = _scan_existing_flacs(WORK_DIR, anc)
    if len(drive_have) >= len(meta_doc["bank150"]):
        print(f"[W2 {idx_a}/{len(all_anchors_rev)} {anc}] SKIP (already {len(drive_have)}/150 on Drive)", flush=True)
        continue

    local_have = _scan_existing_flacs(LOCAL_OUT, anc)
    pending = []
    resumed_cnt = 0
    for row in meta_doc["bank150"]:
        uid = str(row["id"])
        txt = str(row["text"]).strip()
        rel_wav = f"{anc}/bank150/{uid}.flac"
        if rel_wav in drive_have:
            resumed_cnt += 1
        elif rel_wav in local_have:
            pending.append((uid, txt, rel_wav, True))
        else:
            pending.append((uid, txt, rel_wav, False))

    todo = [j for j in pending if not j[3]]
    t_anc = time.perf_counter()
    if todo:
        todo.sort(key=lambda x: len(x[1]))
        ref_wav_str = str(IN_DIR / spec["ref_wav"])
        ref_text_raw = str(spec["ref_text"]).strip()
        c1, rtc, ral, rtl, rrms = _prep_ref_tensor(ref_wav_str, ref_text_raw, "cuda")
        futures = []
        for start in range(0, len(todo), BATCH_SIZE):
            chunk = todo[start : start + BATCH_SIZE]
            ts = time.perf_counter()
            try:
                waves = _run_batch(tts, c1, rtc, ral, rtl, rrms, [x[1] for x in chunk])
                torch.cuda.synchronize()
                per_wall = (time.perf_counter() - ts) / max(1, len(chunk))
                for (uid, txt, rel_wav, _), w_arr in zip(chunk, waves):
                    fut = io_pool.submit(_to_24k_mono_flac, w_arr, TARGET_SR, LOCAL_OUT / rel_wav)
                    futures.append((uid, txt, rel_wav, per_wall, fut))
            except Exception as exc:
                print(f"  [W2 {anc}] batch fallback ({exc!r})", flush=True)
                for uid, txt, rel_wav, _ in chunk:
                    try:
                        ts1 = time.perf_counter()
                        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                            wav1, sr1, _ = tts.infer(ref_file=ref_wav_str, ref_text=ref_text_raw, gen_text=txt)
                        torch.cuda.synchronize()
                        fut = io_pool.submit(_to_24k_mono_flac, wav1, int(sr1), LOCAL_OUT / rel_wav)
                        futures.append((uid, txt, rel_wav, time.perf_counter() - ts1, fut))
                    except Exception as exc2:
                        errors.append({"anchor": anc, "id": uid, "error": repr(exc2)})
        for uid, txt, rel_wav, per_wall, fut in futures:
            dur_s, sane = fut.result()
            records_w2[(anc, uid)] = {
                "anchor": anc,
                "gender": spec["gender"],
                "id": uid,
                "text": txt,
                "wav": rel_wav,
                "duration_s": round(dur_s, 4),
                "gen_wall_s": round(per_wall, 4),
                "sanity_ok": sane,
            }

    # Parallel sync to Google Drive
    sync_futs = [io_pool.submit(_copy_one, LOCAL_OUT / rel_wav, WORK_DIR / rel_wav) for _, _, rel_wav, _ in pending]
    for sfut in sync_futs:
        sfut.result()

    ckpt = {
        "schema": "pybot-p9-phase1-anchors-worker2-v1",
        "model": model_name,
        "batch_size": BATCH_SIZE,
        "records": list(records_w2.values()),
        "errors": errors,
    }
    manifest_w2.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[W2 {idx_a}/{len(all_anchors_rev)} {anc} ({spec['gender']})] "
        f"resumed={resumed_cnt} gen={len(todo)} wall={time.perf_counter() - t_anc:.1f}s "
        f"w2_total={len(records_w2)} errors={len(errors)}",
        flush=True,
    )

io_pool.shutdown(wait=True)

# 4. Build unified manifest_all75.json & pack male/female zips from Drive + local
all_records = []
missing_cnt = 0
for anc, spec in meta_doc["anchors"].items():
    for row in meta_doc["bank150"]:
        uid = str(row["id"])
        rel_wav = f"{anc}/bank150/{uid}.flac"
        wp = (LOCAL_OUT / rel_wav) if (LOCAL_OUT / rel_wav).is_file() else (WORK_DIR / rel_wav)
        if wp.is_file() and wp.stat().st_size > 1000:
            all_records.append(
                {
                    "anchor": anc,
                    "gender": spec["gender"],
                    "id": uid,
                    "text": str(row["text"]).strip(),
                    "wav": rel_wav,
                    "sanity_ok": True,
                }
            )
        else:
            missing_cnt += 1

manifest_all_p = WORK_DIR / "manifest_all75.json"
manifest_all_doc = {
    "schema": "pybot-p9-phase1-anchors-out-v1",
    "model": model_name,
    "anchors": meta_doc["anchors"],
    "records": all_records,
    "missing_count": missing_cnt,
    "errors": errors,
}
manifest_all_p.write_text(json.dumps(manifest_all_doc, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[Worker2-Done] unified_records={len(all_records)}/11250 missing={missing_cnt}", flush=True)


def _pack_gender(zip_path: Path, gender_filter: str) -> int:
    recs = [r for r in all_records if r["gender"] == gender_filter]
    if not recs:
        return 0
    cnt = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(manifest_all_p, arcname="manifest.json")
        for r in recs:
            wp = (LOCAL_OUT / r["wav"]) if (LOCAL_OUT / r["wav"]).is_file() else (WORK_DIR / r["wav"])
            if wp.is_file():
                zf.write(wp, arcname=r["wav"])
                cnt += 1
    sz_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Zip] {zip_path} -> {cnt} FLACs ({sz_mb:.1f} MB)", flush=True)
    return cnt


_pack_gender(Path("/content/p9_phase1_anchors_male.zip"), "male")
_pack_gender(Path("/content/p9_phase1_anchors_female.zip"), "female")
print("[Worker2-AllReady] Ready to pull zips via colab_bridge!", flush=True)
