"""Stage P9 Phase 1: Prepare K=75 AISHELL-3 Multi-Anchor Colab Bundle & Notebook.

Selects 39 clean male + 36 clean female AISHELL-3 speakers (strictly disjoint from
all P9 dev/heldout targets and locked baseline speakers), builds 5.5-10.5s 24 kHz
prompt WAVs with exact ground-truth transcripts, selects a phonetically balanced
`bank150` prompt set, and generates `p9_phase1_anchors_teacher.ipynb`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence
import urllib.request
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import HOP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.expressive import parse_expressive_text
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import BASE_LOCKED_SPEAKERS
from exp_20_pybot_larynx.multilingual.renderer import _parse_language_runs, register_default_frontends
from exp_20_pybot_larynx.multilingual.schema import (
    classify_universal_art_class,
    get_language_frontend,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity

from .en_nat_step1 import STUDIO_SEED
from .m15_lj_data import read_json
from .zh_p7_eigenvtract_prior import AISHELL3_SUBSET_DIR, get_excluded_speakers_set
from .zh_p7_phase3_eval import FORBIDDEN_SPEAKERS
from .zh_p9_heldout import (
    AISHELL3_HF_TREE_TMPL,
    AISHELL3_HF_WAV_TMPL,
    DEFAULT_PROXY,
    MANIFEST_PATH,
    _load_aishell3_content_map,
)

COLAB_INPUTS_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs"
COLAB_DIR = REPO_ROOT.parent / ".cache" / "colab"
AISHELL3_PHASE1_CACHE = REPO_ROOT.parent / ".cache" / "aishell3_phase1_prompts"
P9_TARGETS_BUNDLE_ZIP = COLAB_INPUTS_DIR / "p9_f5_targets_bundle.zip"
OUT_BUNDLE_ZIP = COLAB_INPUTS_DIR / "p9_phase1_anchors_bundle.zip"
OUT_NOTEBOOK = COLAB_DIR / "p9_phase1_anchors_teacher.ipynb"
OUT_SUMMARY_MD = REPO_ROOT / "docs" / "gates" / "zh_nat_p9" / "p9_phase1_anchors_plan_summary.md"


def _make_opener(proxy: str | None) -> urllib.request.OpenerDirector:
    if proxy and proxy.strip():
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener()


def _http_get_bytes(opener: urllib.request.OpenerDirector, url: str, *, retries: int = 3, timeout: int = 30) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PyBotTTS-Phase1Builder/1.0"})
            with opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _read_resample_24k(path: Path) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if int(sr) != SR and len(arr) > 0:
        frac = Fraction(SR, int(sr)).limit_denominator(256)
        arr = resample_poly(arr, frac.numerator, frac.denominator)
    return arr


def _parse_spk_info(spk_info_path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for line in spk_info_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 4 and parts[0].upper().startswith("SSB"):
            out[parts[0].upper()] = {
                "age": parts[1].strip(),
                "gender": parts[2].strip().lower(),
                "accent": parts[3].strip().lower(),
            }
    return out


def select_clean_anchors(
    spk_info: dict[str, dict[str, str]],
    excluded: set[str],
    local_spks: set[str],
    *,
    n_female_target: int = 36,
) -> tuple[list[str], list[str]]:
    """Select all 39 clean AISHELL-3 males + 36 stratified clean females."""
    clean_m = sorted(s for s, info in spk_info.items() if info["gender"] == "male" and s not in excluded)
    clean_f = sorted(s for s, info in spk_info.items() if info["gender"] == "female" and s not in excluded)

    local_f = sorted(s for s in clean_f if s in local_spks)
    extra_needed = max(0, int(n_female_target) - len(local_f))
    remote_f = [s for s in clean_f if s not in local_spks]

    # Pick extra non-local females prioritizing underrepresented age groups (C, A) and south/north balance
    chosen_extra: list[str] = []
    if extra_needed > 0 and remote_f:
        age_cnt = Counter(spk_info[s]["age"] for s in local_f)
        acc_cnt = Counter(spk_info[s]["accent"] for s in local_f)
        remaining = list(remote_f)
        while len(chosen_extra) < extra_needed and remaining:
            remaining.sort(key=lambda s: (age_cnt[spk_info[s]["age"]], acc_cnt[spk_info[s]["accent"]], s))
            pick = remaining.pop(0)
            chosen_extra.append(pick)
            age_cnt[spk_info[pick]["age"]] += 1
            acc_cnt[spk_info[pick]["accent"]] += 1

    sel_f = sorted(local_f + chosen_extra)[:n_female_target]
    selected = clean_m + sel_f
    assert len(set(selected) & excluded) == 0, "Zero-leakage check failed!"
    return clean_m, sel_f


def _ensure_remote_candidates(
    spk: str,
    content_map: dict[str, str],
    opener: urllib.request.OpenerDirector,
    *,
    max_dl: int = 4,
) -> list[Path]:
    spk_cache = AISHELL3_PHASE1_CACHE / spk
    spk_cache.mkdir(parents=True, exist_ok=True)
    cached = sorted(p for p in spk_cache.glob("*.wav") if p.stat().st_size > 2000 and p.stem in content_map)
    if len(cached) >= max_dl:
        return cached

    entries = None
    matched_split = "train"
    for split in ("train", "test"):
        tree_url = f"https://huggingface.co/api/datasets/shenyunhang/AISHELL-3/tree/main/{split}/wav/{spk}"
        try:
            raw = _http_get_bytes(opener, tree_url, retries=2, timeout=30)
            entries = json.loads(raw.decode("utf-8"))
            if entries:
                matched_split = split
                break
        except Exception:
            continue
    if not entries:
        raise RuntimeError(f"Could not list AISHELL-3 HF wav dir (train/test) for {spk}")

    cands: list[tuple[int, str, str]] = []
    for ent in entries:
        rel_p = str(ent.get("path") or "")
        if not rel_p.lower().endswith(".wav"):
            continue
        wname = Path(rel_p).name
        stem = Path(wname).stem
        txt = content_map.get(stem, "").strip()
        if len(txt) < 4:
            continue
        # Prefer mid-length utterances (10-22 chars) -> clean 2.8-5.0s clips
        pref = 0 if (10 <= len(txt) <= 22) else 1
        cands.append((pref, abs(len(txt) - 16), wname))

    cands.sort()
    out_paths: list[Path] = []
    for _, _, wname in cands:
        dst = spk_cache / wname
        if not dst.is_file() or dst.stat().st_size <= 2000:
            wav_url = f"https://huggingface.co/datasets/shenyunhang/AISHELL-3/resolve/main/{matched_split}/wav/{spk}/{wname}"
            try:
                data = _http_get_bytes(opener, wav_url, retries=3, timeout=30)
                if len(data) > 2000:
                    dst.write_bytes(data)
            except Exception:
                continue
        if dst.is_file() and dst.stat().st_size > 2000:
            out_paths.append(dst)
        if len(out_paths) >= max_dl:
            break
    return sorted(set(cached + out_paths))


def build_anchor_prompt_wav(
    spk: str,
    local_dir: Path | None,
    content_map: dict[str, str],
    opener: urllib.request.OpenerDirector,
    prompts_out_dir: Path,
) -> dict[str, Any]:
    """Assemble one 5.5-10.5s 24 kHz prompt WAV + ground-truth transcript + acoustic stats."""
    if local_dir is not None and local_dir.is_dir():
        cand_files = sorted(local_dir.glob("*.wav"))
    else:
        cand_files = _ensure_remote_candidates(spk, content_map, opener, max_dl=4)

    valid_clips: list[tuple[float, str, str, np.ndarray]] = []
    for p in cand_files:
        txt = content_map.get(p.stem, "").strip()
        if len(txt) < 3:
            continue
        w24 = _read_resample_24k(p)
        dur = float(len(w24)) / float(SR)
        if dur < 2.2 or not check_wav_sanity(w24, SR)["ok"]:
            continue
        valid_clips.append((dur, p.stem, txt, w24))

    if not valid_clips:
        raise RuntimeError(f"No valid AISHELL-3 prompt clips found for {spk}")

    # Pick 1 clip if already [5.5, 10.5]s, else 2 (or 3 if <5.0s) clips
    single = [c for c in valid_clips if 5.5 <= c[0] <= 10.5]
    if single:
        chosen = [single[0]]
    else:
        chosen = list(valid_clips[:2])
        tot_dur = sum(c[0] for c in chosen) + 0.15 * max(0, len(chosen) - 1)
        if tot_dur < 5.0 and len(valid_clips) >= 3:
            chosen.append(valid_clips[2])

    gap = np.zeros(int(round(0.15 * SR)), dtype=np.float64)
    pieces: list[np.ndarray] = []
    texts: list[str] = []
    for idx_c, (_d, _stem, txt, w24) in enumerate(chosen):
        if idx_c > 0:
            pieces.append(gap)
        pieces.append(w24)
        texts.append(txt)

    w_cat = _rms_norm(np.concatenate(pieces, axis=0), target_dbfs=-20.0)
    if not check_wav_sanity(w_cat, SR)["ok"]:
        raise RuntimeError(f"Prompt sanity check failed for {spk}")

    ref_text = "".join(texts).strip()
    if ref_text and ref_text[-1] not in "。！？.!?":
        ref_text += "。"

    prompts_out_dir.mkdir(parents=True, exist_ok=True)
    rel_wav = f"prompts/{spk.lower()}_prompt.wav"
    dst_wav = prompts_out_dir / f"{spk.lower()}_prompt.wav"
    sf.write(str(dst_wav), np.clip(w_cat, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")

    _, f0, voi, bap = analyze_true_harmonic_env(w_cat, sr=SR, hop=HOP, n_fft=N_FFT)
    vm = voi & (f0 > 45.0)
    f0_med = float(np.median(f0[vm])) if np.any(vm) else 160.0
    bap0_med = float(np.median(bap[vm, 0])) if np.any(vm) else 0.10

    return {
        "anchor": spk.lower(),
        "spk_id": spk,
        "ref_id": "+".join(c[1] for c in chosen),
        "ref_wav": rel_wav,
        "ref_text": ref_text,
        "dur_s": round(float(len(w_cat)) / float(SR), 3),
        "f0_med_hz": round(f0_med, 2),
        "bap0": round(bap0_med, 4),
        "local_cached_wav_path": str(dst_wav),
    }


def select_balanced_bank150(
    bank500: Sequence[dict[str, Any]],
    *,
    n_select: int = 150,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Greedily pick 150 sentences from `bank500` maximizing phone-tone & transition coverage."""
    register_default_frontends()
    fe = get_language_frontend("zh")
    assert fe is not None

    sent_toks: list[set[tuple[str, int]]] = []
    sent_bis: list[set[tuple[str, str]]] = []
    all_toks: set[tuple[str, int]] = set()
    all_bis: set[tuple[str, str]] = set()
    valid_rows: list[dict[str, Any]] = []

    for idx_s, row in enumerate(bank500):
        txt = str(row["text"]).strip()
        toks: set[tuple[str, int]] = set()
        bis: set[tuple[str, str]] = set()
        ok = True
        try:
            segs = parse_expressive_text(txt, emotion_mode="auto", emotion_intensity=0.75, stability=0.55, auto_breath=True)
            for s_idx, seg in enumerate(segs):
                if seg.kind != "speech":
                    continue
                _norm, runs = _parse_language_runs(seg.text, allow_english=True)
                for r_idx, (lang, payload) in enumerate(runs):
                    if lang != "zh":
                        continue
                    r_evs, _, _ = fe.plan_run(
                        payload,
                        base_f0_hz=180.0,
                        speed=1.0,
                        pause_scale=1.0,
                        seed=STUDIO_SEED + idx_s * 31 + s_idx * 7 + r_idx,
                        clause_pos=(0.0, 1.0),
                        is_clause_final=True,
                        start_fr=0,
                    )
                    prev_pk = "sil"
                    for ev in r_evs:
                        if ev.is_pause:
                            prev_pk = "sil"
                            continue
                        base_ipa = strip_allophone_suffix(ev.ipa)
                        pk = f"zh:{strip_allophone_suffix(str(ev.allophone or base_ipa))}"
                        ptag = int(normalize_prosody_tag(ev.lang, ev.prosody_tag, base_ipa))
                        toks.add((pk, ptag))
                        bis.add((prev_pk, pk))
                        prev_pk = pk
        except Exception:
            ok = False
        if not ok or not toks:
            continue
        valid_rows.append(row)
        sent_toks.append(toks)
        sent_bis.append(bis)
        all_toks |= toks
        all_bis |= bis

    tok_cnt: Counter[tuple[str, int]] = Counter()
    bi_cnt: Counter[tuple[str, str]] = Counter()
    chosen_idx: list[int] = []
    used: set[int] = set()

    while len(chosen_idx) < min(int(n_select), len(valid_rows)):
        best_i = -1
        best_score = -1.0
        for i in range(len(valid_rows)):
            if i in used:
                continue
            sc = sum((3.0 if tok_cnt[t] == 0 else 0.35 / (1.0 + tok_cnt[t])) for t in sent_toks[i])
            sc += sum((1.0 if bi_cnt[b] == 0 else 0.10 / (1.0 + bi_cnt[b])) for b in sent_bis[i])
            if sc > best_score:
                best_score = sc
                best_i = i
        if best_i < 0:
            break
        used.add(best_i)
        chosen_idx.append(best_i)
        for t in sent_toks[best_i]:
            tok_cnt[t] += 1
        for b in sent_bis[best_i]:
            bi_cnt[b] += 1

    cov_toks = {t for t, c in tok_cnt.items() if c > 0}
    cov_bis = {b for b, c in bi_cnt.items() if c > 0}
    stats = {
        "bank500_total": len(bank500),
        "bank500_valid": len(valid_rows),
        "bank150_selected": len(chosen_idx),
        "unique_phone_tones_500": len(all_toks),
        "unique_phone_tones_150": len(cov_toks),
        "phone_tone_cov_pct": round(100.0 * len(cov_toks) / max(1, len(all_toks)), 2),
        "unique_bigrams_500": len(all_bis),
        "unique_bigrams_150": len(cov_bis),
        "bigram_cov_pct": round(100.0 * len(cov_bis) / max(1, len(all_bis)), 2),
    }
    return [valid_rows[i] for i in chosen_idx], stats


def _lines(text: str) -> list[str]:
    return [ln + "\n" for ln in text.splitlines()]


def build_colab_notebook(out_path: Path) -> Path:
    """Create valid nbformat 4.5 Colab F5-TTS batch notebook for all 75 Phase 1 anchors."""
    cell0_md = _lines(
        """# PyBot-TTS Stage P9 Phase 1 — K=75 多说话人锚点 F5-TTS Batch 蒸馏笔记本

- **数据输入**：上传 `p9_phase1_anchors_bundle.zip` 到 Google Drive `MyDrive/pybot_p9/inputs/` 或 Colab `/content/`。
- **高效 Batch 推理**：自动识别显存设置 `BATCH_SIZE`（T4=16 / L4=32 / A100=64），全量 `75 × 150 = 11,250` 句在 **A100 上预计 ~25–35 分钟**（L4 ~55 分钟）。
- **分片与断点续跑**：可通过 `SHARD_FILTER = "male"`（39 位）或 `"female"`（36 位）分两段运行，全部落盘到 `MyDrive/pybot_p9_phase1_out` 并支持秒级续跑。"""
    )

    cell1_code = _lines(
        """import os, subprocess, sys, zipfile
from pathlib import Path

USE_DRIVE = True
SHARD_FILTER = None  # None = 全部 75 位；可选 "male" (39 位) 或 "female" (36 位)
ANCHOR_FILTER = None  # 例如 ["ssb0009", "ssb0011"]；None = 按 SHARD_FILTER 全跑
BATCH_SIZE_OVERRIDE = None  # None = 按显存自动选 (T4=16, L4=32, A100=64)

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"

WORK_DIR = Path("/content/p9_phase1_out")
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        WORK_DIR = Path("/content/drive/MyDrive/pybot_p9_phase1_out")
    except Exception as e:
        print("[P9-Phase1-Setup] Google Drive not mounted, using local:", e, flush=True)

IN_DIR = Path("/content/p9_phase1_inputs")
IN_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

bundle_candidates = [
    Path("/content/p9_phase1_anchors_bundle.zip"),
    Path("/content/drive/MyDrive/pybot_p9/inputs/p9_phase1_anchors_bundle.zip"),
    Path("/content/drive/MyDrive/p9_phase1_anchors_bundle.zip"),
]
bundle_found = next((p for p in bundle_candidates if p.is_file()), None)
if bundle_found is not None:
    with zipfile.ZipFile(bundle_found, "r") as zf:
        zf.extractall(IN_DIR)
    print("[P9-Phase1-Setup] Extracted input bundle:", bundle_found, "->", IN_DIR, flush=True)
elif (IN_DIR / "meta.json").is_file():
    print("[P9-Phase1-Setup] Reusing existing inputs in", IN_DIR, flush=True)
else:
    raise FileNotFoundError("未找到 p9_phase1_anchors_bundle.zip！请上传到 /content/ 或 MyDrive/pybot_p9/inputs/ 后重跑。")

subprocess.run(["nvidia-smi"], check=False)
import torch
assert torch.cuda.is_available(), "CUDA GPU not selected! Switch Colab Runtime to GPU."
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
AUTO_BATCH = 16 if vram_gb < 18 else (32 if vram_gb < 36 else 64)
BATCH_SIZE = int(BATCH_SIZE_OVERRIDE or AUTO_BATCH)
print(f"[P9-Phase1-Setup] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | BATCH_SIZE={BATCH_SIZE} | WORK_DIR={WORK_DIR}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "f5-tts", "soundfile", "scipy", "numpy"])
print("[P9-Phase1-Setup] Ready.", flush=True)"""
    )

    cell2_code = _lines(
        """from concurrent.futures import ThreadPoolExecutor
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

IN_DIR = Path("/content/p9_phase1_inputs")
LOCAL_OUT = Path("/content/local_phase1_out")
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


t0 = time.perf_counter()
if "tts" in globals() and globals().get("tts") is not None:
    model_name = globals().get("model_name", "F5TTS_v1_Base")
    print(f"[P9-Phase1-F5] Reusing loaded {model_name}", flush=True)
else:
    try:
        tts = F5TTS(model="F5TTS_v1_Base", device="cuda")
        model_name = "F5TTS_v1_Base"
    except Exception:
        tts = F5TTS(model="F5TTS_Base", device="cuda")
        model_name = "F5TTS_Base"

first_spec = next(iter(meta_doc["anchors"].values()))
USE_BATCHING = True
try:
    c1, rtc, ral, rtl, rrms = _prep_ref_tensor(str(IN_DIR / first_spec["ref_wav"]), first_spec["ref_text"], "cuda")
    test_ws = _run_batch(tts, c1, rtc, ral, rtl, rrms, ["你好，这是一次批处理热身测试。", "今天天气真不错。"])
    assert len(test_ws) == 2 and all(len(w) > int(0.35 * TARGET_SR) and np.all(np.isfinite(w)) for w in test_ws)
    print(f"[P9-Phase1-F5] {model_name} Tensor-Batching verified (BS={BATCH_SIZE}) in {time.perf_counter() - t0:.1f}s", flush=True)
except Exception as exc:
    USE_BATCHING = False
    print(f"[P9-Phase1-F5] Tensor-Batching fallback ({exc!r})", flush=True)
    tts.infer(ref_file=str(IN_DIR / first_spec["ref_wav"]), ref_text=first_spec["ref_text"], gen_text="你好，这是一次热身测试。")

manifest_p = WORK_DIR / "manifest.json"
existing_records = {}
if manifest_p.is_file():
    try:
        prev = json.loads(manifest_p.read_text(encoding="utf-8"))
        for r in prev.get("records", []):
            existing_records[(r["anchor"], r["id"])] = r
    except Exception:
        pass

selected_anchors = [
    k for k, sp in meta_doc["anchors"].items()
    if (SHARD_FILTER is None or sp["gender"] == SHARD_FILTER)
    and (ANCHOR_FILTER is None or k in ANCHOR_FILTER)
]
print(f"[P9-Phase1-F5] Selected {len(selected_anchors)} anchors (SHARD_FILTER={SHARD_FILTER})", flush=True)

errors = []
io_pool = ThreadPoolExecutor(max_workers=4)

for idx_a, anc in enumerate(selected_anchors, start=1):
    spec = meta_doc["anchors"][anc]
    ref_wav_str = str(IN_DIR / spec["ref_wav"])
    ref_text_raw = str(spec["ref_text"]).strip()
    assert ref_text_raw, f"Missing ref_text for {anc}"

    drive_have = _scan_existing_flacs(WORK_DIR, anc)
    local_have = _scan_existing_flacs(LOCAL_OUT, anc)
    pending = []
    resumed_cnt = 0
    for row in meta_doc["bank150"]:
        uid = str(row["id"])
        txt = str(row["text"]).strip()
        rel_wav = f"{anc}/bank150/{uid}.flac"
        if rel_wav in drive_have:
            existing_records.setdefault((anc, uid), {
                "anchor": anc, "gender": spec["gender"], "id": uid, "text": txt,
                "wav": rel_wav, "duration_s": None, "gen_wall_s": 0.0, "sanity_ok": True,
            })
            resumed_cnt += 1
        elif rel_wav in local_have:
            pending.append((uid, txt, rel_wav, True))
        else:
            pending.append((uid, txt, rel_wav, False))

    todo = [j for j in pending if not j[3]]
    t_anc = time.perf_counter()
    if todo:
        todo.sort(key=lambda x: len(x[1]))
        if USE_BATCHING:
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
                    print(f"  [{anc}] batch fallback ({exc!r})", flush=True)
                    for uid, txt, rel_wav, _ in chunk:
                        try:
                            ts1 = time.perf_counter()
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                wav1, sr1, _ = tts.infer(ref_file=ref_wav_str, ref_text=ref_text_raw, gen_text=txt)
                            torch.cuda.synchronize()
                            fut = io_pool.submit(_to_24k_mono_flac, wav1, int(sr1), LOCAL_OUT / rel_wav)
                            futures.append((uid, txt, rel_wav, time.perf_counter() - ts1, fut))
                        except Exception as exc2:
                            errors.append({"anchor": anc, "id": uid, "error": repr(exc2)})
            for uid, txt, rel_wav, per_wall, fut in futures:
                dur_s, sane = fut.result()
                existing_records[(anc, uid)] = {
                    "anchor": anc, "gender": spec["gender"], "id": uid, "text": txt,
                    "wav": rel_wav, "duration_s": round(dur_s, 4), "gen_wall_s": round(per_wall, 4), "sanity_ok": sane,
                }
        else:
            for uid, txt, rel_wav, _ in todo:
                try:
                    ts1 = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        wav1, sr1, _ = tts.infer(ref_file=ref_wav_str, ref_text=ref_text_raw, gen_text=txt)
                    torch.cuda.synchronize()
                    dur_s, sane = _to_24k_mono_flac(wav1, int(sr1), LOCAL_OUT / rel_wav)
                    existing_records[(anc, uid)] = {
                        "anchor": anc, "gender": spec["gender"], "id": uid, "text": txt,
                        "wav": rel_wav, "duration_s": round(dur_s, 4), "gen_wall_s": round(time.perf_counter() - ts1, 4), "sanity_ok": sane,
                    }
                except Exception as exc:
                    errors.append({"anchor": anc, "id": uid, "error": repr(exc)})

    for uid, txt, rel_wav, is_cached in pending:
        src_l = LOCAL_OUT / rel_wav
        dst_d = WORK_DIR / rel_wav
        if src_l.is_file() and not dst_d.is_file():
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_l, dst_d)
        if is_cached:
            existing_records.setdefault((anc, uid), {
                "anchor": anc, "gender": spec["gender"], "id": uid, "text": txt,
                "wav": rel_wav, "duration_s": None, "gen_wall_s": 0.0, "sanity_ok": True,
            })

    ckpt = {
        "schema": "pybot-p9-phase1-anchors-out-v1",
        "model": model_name,
        "batch_size": BATCH_SIZE if USE_BATCHING else 1,
        "anchors": meta_doc["anchors"],
        "records": list(existing_records.values()),
        "errors": errors,
    }
    manifest_p.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{idx_a}/{len(selected_anchors)} {anc}] resumed={resumed_cnt} gen={len(todo)} wall={time.perf_counter() - t_anc:.1f}s total={len(existing_records)}", flush=True)

io_pool.shutdown(wait=True)
print(f"[P9-Phase1-Done] total_records={len(existing_records)}, errors={len(errors)}", flush=True)"""
    )

    cell3_code = _lines(
        """import json, zipfile
from pathlib import Path

manifest_p = WORK_DIR / "manifest.json"
mf = json.loads(manifest_p.read_text(encoding="utf-8"))

def _pack_gender_zip(zip_path: Path, gender_filter: str) -> int:
    cnt = 0
    recs = [r for r in mf["records"] if r.get("gender") == gender_filter]
    if not recs:
        print(f"[Zip] Skipping {zip_path} (no {gender_filter} records yet)", flush=True)
        return 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(manifest_p, arcname="manifest.json")
        for rec in recs:
            wp_l = LOCAL_OUT / rec["wav"]
            wp_d = WORK_DIR / rec["wav"]
            wp = wp_l if wp_l.is_file() else wp_d
            if wp.is_file():
                zf.write(wp, arcname=rec["wav"])
                cnt += 1
    sz_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Zip] {zip_path} -> {cnt} FLACs ({sz_mb:.1f} MB)", flush=True)
    return cnt

_pack_gender_zip(Path("/content/p9_phase1_anchors_male.zip"), "male")
_pack_gender_zip(Path("/content/p9_phase1_anchors_female.zip"), "female")
print("[Ready] 下载以上 zip 解压到 D:/ZaWu/PyBotTTS/.cache/cloud_out/p9_phase1_anchors/ 即可。", flush=True)"""
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": cell0_md},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1_code},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2_code},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell3_code},
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def run_build(*, proxy: str | None = DEFAULT_PROXY, n_female: int = 36, n_prompts: int = 150) -> dict[str, Any]:
    mf = read_json(MANIFEST_PATH)
    excluded = {
        str(s).upper()
        for s in (
            set(mf["targets"].keys())
            | set(get_excluded_speakers_set())
            | set(FORBIDDEN_SPEAKERS)
            | set(BASE_LOCKED_SPEAKERS)
        )
    }
    spk_info = _parse_spk_info(AISHELL3_SUBSET_DIR / "spk-info.txt")
    local_spks = {p.name.upper() for p in (AISHELL3_SUBSET_DIR / "wav").iterdir() if p.is_dir()}
    sel_m, sel_f = select_clean_anchors(spk_info, excluded, local_spks, n_female_target=n_female)
    all_sel = sel_m + sel_f

    content_map = _load_aishell3_content_map(AISHELL3_SUBSET_DIR / "content.txt")
    opener = _make_opener(proxy)
    test_cnt_p = AISHELL3_PHASE1_CACHE / "test_content.txt"
    if not test_cnt_p.is_file():
        test_cnt_p.parent.mkdir(parents=True, exist_ok=True)
        test_url = "https://huggingface.co/datasets/shenyunhang/AISHELL-3/resolve/main/test/content.txt"
        test_cnt_p.write_bytes(_http_get_bytes(opener, test_url, retries=3, timeout=30))
    content_map.update(_load_aishell3_content_map(test_cnt_p))
    prompts_dir = AISHELL3_PHASE1_CACHE / "_prompts_24k"

    anchors_meta: dict[str, dict[str, Any]] = {}
    print(f"[Phase1-Bundle] Preparing {len(all_sel)} anchor prompts (male={len(sel_m)}, female={len(sel_f)})...", flush=True)
    for idx, spk in enumerate(all_sel, start=1):
        ldir = AISHELL3_SUBSET_DIR / "wav" / spk
        local_dir = ldir if ldir.is_dir() else None
        spec = build_anchor_prompt_wav(spk, local_dir, content_map, opener, prompts_dir)
        spec["gender"] = spk_info[spk]["gender"]
        spec["age"] = spk_info[spk]["age"]
        spec["accent"] = spk_info[spk]["accent"]
        anchors_meta[spec["anchor"]] = spec
        if idx % 15 == 0 or idx == len(all_sel):
            print(f"  [Phase1-Bundle] {idx}/{len(all_sel)} ready ({spk}: f0={spec['f0_med_hz']:.1f}Hz dur={spec['dur_s']:.2f}s)", flush=True)

    with zipfile.ZipFile(P9_TARGETS_BUNDLE_ZIP, "r") as zf:
        p9_meta = json.loads(zf.read("meta.json").decode("utf-8"))
    bank500 = list(p9_meta["bank500"])
    bank150, cov_stats = select_balanced_bank150(bank500, n_select=n_prompts)

    f0_m = [v["f0_med_hz"] for v in anchors_meta.values() if v["gender"] == "male"]
    f0_f = [v["f0_med_hz"] for v in anchors_meta.values() if v["gender"] == "female"]
    age_dist = Counter(v["age"] for v in anchors_meta.values())
    acc_dist = Counter(v["accent"] for v in anchors_meta.values())

    meta_doc = {
        "schema": "pybot-p9-phase1-anchors-v1",
        "anchors": {
            k: {kk: vv for kk, vv in v.items() if kk != "local_cached_wav_path"}
            for k, v in anchors_meta.items()
        },
        "bank150": bank150,
        "stats": {
            "n_anchors": len(anchors_meta),
            "n_male": len(sel_m),
            "n_female": len(sel_f),
            "total_utts_to_generate": len(anchors_meta) * len(bank150),
            "zero_leakage_overlap": 0,
            "male_f0_min_med_max": [round(min(f0_m), 1), round(float(np.median(f0_m)), 1), round(max(f0_m), 1)],
            "female_f0_min_med_max": [round(min(f0_f), 1), round(float(np.median(f0_f)), 1), round(max(f0_f), 1)],
            "age_dist": dict(sorted(age_dist.items())),
            "accent_dist": dict(sorted(acc_dist.items())),
            **cov_stats,
        },
    }

    COLAB_INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta.json", json.dumps(meta_doc, ensure_ascii=False, indent=2) + "\n")
        for spec in anchors_meta.values():
            zf.write(spec["local_cached_wav_path"], arcname=spec["ref_wav"])

    nb_path = build_colab_notebook(OUT_NOTEBOOK)
    zip_mb = OUT_BUNDLE_ZIP.stat().st_size / (1024 * 1024)

    lines = [
        "# Stage P9 Phase 1 多说话人锚点蒸馏准备报告",
        "",
        f"- 锚点总数：**`{len(anchors_meta)}`**（男声 **`{len(sel_m)}`** 位 + 女声 **`{len(sel_f)}`** 位）",
        f"- 零泄露校验：与全部 10 个 P9 目标及锁定基线说话人交集 = **`0`**",
        f"- 男声参考 F0 分布（min / med / max）：`{meta_doc['stats']['male_f0_min_med_max']}` Hz",
        f"- 女声参考 F0 分布（min / med / max）：`{meta_doc['stats']['female_f0_min_med_max']}` Hz",
        f"- 年龄/口音分布：`age={dict(sorted(age_dist.items()))}` | `accent={dict(sorted(acc_dist.items()))}`",
        f"- 平衡句表 `bank150` 覆盖率（相对 `bank500`）：音素-声调 **`{cov_stats['phone_tone_cov_pct']}%`** (`{cov_stats['unique_phone_tones_150']}/{cov_stats['unique_phone_tones_500']}`)，二元转移 **`{cov_stats['bigram_cov_pct']}%`** (`{cov_stats['unique_bigrams_150']}/{cov_stats['unique_bigrams_500']}`)",
        f"- 计划生成总量：`{len(anchors_meta)} × {len(bank150)} = {len(anchors_meta) * len(bank150):,}` 句",
        f"- 输入压缩包：`{OUT_BUNDLE_ZIP}` (`{zip_mb:.2f} MB`)",
        f"- Colab 笔记本：`{nb_path}`",
        "",
        "## Colab 执行步骤",
        "1. 将 `p9_phase1_anchors_bundle.zip` 上传至 Google Drive `MyDrive/pybot_p9/inputs/`（或直接拖到 Colab `/content/`）。",
        "2. 在 Colab 打开 `p9_phase1_anchors_teacher.ipynb`（推荐选 **A100** 或 **L4** GPU）。",
        "3. 如需分两次跑，在 Cell 1 设置 `SHARD_FILTER = \"male\"`（39 位）或 `\"female\"`（36 位）；留 `None` 则一次全跑。",
        "4. 跑完后运行 Cell 3，下载 `p9_phase1_anchors_male.zip` 与 `p9_phase1_anchors_female.zip` 解压到 `D:/ZaWu/PyBotTTS/.cache/cloud_out/p9_phase1_anchors/`。",
    ]
    OUT_SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Phase1-Bundle] Wrote {OUT_BUNDLE_ZIP} ({zip_mb:.2f} MB), {nb_path}, {OUT_SUMMARY_MD}", flush=True)
    return meta_doc["stats"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage P9 Phase 1 K=75 AISHELL-3 Colab bundle & notebook")
    parser.add_argument("--proxy", type=str, default=DEFAULT_PROXY)
    parser.add_argument("--n-female", type=int, default=36)
    parser.add_argument("--n-prompts", type=int, default=150)
    args = parser.parse_args(argv)
    run_build(proxy=args.proxy, n_female=int(args.n_female), n_prompts=int(args.n_prompts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
