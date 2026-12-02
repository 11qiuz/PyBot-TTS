#!/usr/bin/env python3
"""Zero-leakage non-locked P3 development benchmark & ablation harness (`samples/p3_dev/`).

Uses strictly non-locked dev speakers:
  - ASCEND parquet `train-00000`: `spk_1`, `spk_15`, `spk_24` (explicitly asserts id not in {2, 17})
  - `slt_full`: CMU-ARCTIC female (`en -> zh`, `en -> en`)
  - `zh_male_ssb0073`: Chinese male (`zh -> zh`, `zh -> en`, `zh -> ja`)
  - JSUT dev sentences: `BASIC5000_4801..4806` (disjoint from `ja_v1.json` 4901..5000 & train 0001..4800)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import kurtosis as scipy_kurtosis
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, SR  # noqa: E402
from exp_20_pybot_larynx.acoustics.knowledge import load_v15_index_cached  # noqa: E402
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0  # noqa: E402
from exp_20_pybot_larynx.clone.xling_profile import DEFAULT_XLING_CLONE_CONFIG, XlingCloneConfig  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    SF_NATIVE_JA_KB_PATH,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

ASCEND_PARQUET_0 = REPO_ROOT / "exp_20_pybot_larynx" / "crossling_data" / "ascend" / "parquet" / "train-00000-of-00003.parquet"
SLT_MANIFEST = REPO_ROOT / "exp_20_pybot_larynx" / "crossling_data" / "slt_full" / "manifest.json"
SSB_MANIFEST = REPO_ROOT / "exp_20_pybot_larynx" / "crossling_data" / "zh_male_ssb0073" / "manifest_ssb0073.json"
LJSPEECH_MANIFEST = REPO_ROOT / "exp_20_pybot_larynx" / "crossling_data" / "ljspeech_s11" / "manifest.json"
JSUT_PARQUET_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora\jsut_parquet")
XLING_V1_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
JA_V1_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
DEFAULT_DEV_ROOT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p3_dev"

EVAL_PYTHON_ENV = {
    "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site",
    "PYTHONNOUSERSITE": "1",
    "HF_HOME": r"D:\ZaWu\PyBotTTS\.cache\hf",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}

_SOS_2500_5000 = butter(4, [2500.0, 5000.0], btype="band", fs=float(SR), output="sos")
_SOS_5000_8000 = butter(4, [5000.0, 8000.0], btype="band", fs=float(SR), output="sos")


def _seed_for(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) % 1_000_000)


def _decode_audio_24k(audio_bytes: bytes | None = None, path: Path | None = None) -> np.ndarray:
    if audio_bytes is not None:
        x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float64")
    elif path is not None:
        x, sr = sf.read(str(path), dtype="float64")
    else:
        raise ValueError("Need audio_bytes or path")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != SR:
        frac = Fraction(SR, int(sr)).limit_denominator(100)
        x = resample_poly(x, frac.numerator, frac.denominator)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 0.98:
        x = x * (0.95 / pk)
    return np.asarray(x, dtype=np.float64)


def _write_wav_24k(path: Path, wav: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(wav, dtype=np.float64).ravel()
    pk = float(np.max(np.abs(arr))) if arr.size else 0.0
    if pk > 0.98:
        arr = arr * (0.95 / pk)
    sf.write(str(path), np.asarray(arr, dtype=np.float32), SR, subtype="PCM_16")
    return str(path.resolve())


def _load_locked_exclusions() -> tuple[set[str], set[str]]:
    locked_texts: set[str] = set()
    locked_ja_ids: set[str] = set()
    if XLING_V1_JSON.is_file():
        xd = json.loads(XLING_V1_JSON.read_text(encoding="utf-8"))
        for k in ("fixed_texts_zh", "fixed_texts_en"):
            locked_texts.update(str(t).strip() for t in xd.get(k, []))
    if JA_V1_JSON.is_file():
        jd = json.loads(JA_V1_JSON.read_text(encoding="utf-8"))
        locked_ja_ids.update(str(i) for i in jd.get("excluded_train_ids", []))
        for u in jd.get("jsut_heldout", []):
            locked_ja_ids.add(str(u.get("id", "")))
            locked_texts.add(str(u.get("text", "")).strip())
        locked_texts.update(str(t).strip() for t in jd.get("xling_zh_to_ja", {}).get("texts_ja", []))
    return locked_texts, locked_ja_ids


def _prepare_dataset(dataset_dir: Path) -> Path:
    meta_path = dataset_dir / "dev_dataset.json"
    if meta_path.is_file():
        return meta_path

    dataset_dir.mkdir(parents=True, exist_ok=True)
    locked_texts, locked_ja_ids = _load_locked_exclusions()

    speakers: dict[str, dict[str, Any]] = {}
    base_items: list[dict[str, Any]] = []
    c0_items: list[dict[str, Any]] = []
    references: dict[str, list[str]] = {}

    # 1. ASCEND unlocked speakers: spk_1 (F), spk_15 (M), spk_24
    tbl = pq.read_table(
        ASCEND_PARQUET_0,
        columns=["id", "original_speaker_id", "language", "transcription", "duration", "audio"],
    )
    rows_by_spk: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for uid, spk_id, lang, txt, dur, aud in zip(
        tbl["id"].to_pylist(),
        tbl["original_speaker_id"].to_pylist(),
        tbl["language"].to_pylist(),
        tbl["transcription"].to_pylist(),
        tbl["duration"].to_pylist(),
        tbl["audio"].to_pylist(),
    ):
        if spk_id not in (1, 15, 24):
            continue
        assert spk_id not in (2, 17), f"Locked speaker leakage detected: {spk_id}"
        l = str(lang).lower()
        t_clean = str(txt or "").strip()
        d_s = float(dur or 0.0)
        if l not in ("zh", "en") or not t_clean or d_s < 1.8 or d_s > 6.5:
            continue
        if t_clean in locked_texts:
            continue
        rows_by_spk.setdefault(int(spk_id), {"zh": [], "en": []})[l].append(
            {"id": str(uid), "text": t_clean, "dur": d_s, "bytes": aud["bytes"]}
        )

    for spk_id in (1, 15, 24):
        tag = f"spk_{spk_id}"
        zh_rows = sorted(rows_by_spk[spk_id]["zh"], key=lambda r: r["id"])
        en_rows = sorted(rows_by_spk[spk_id]["en"], key=lambda r: r["id"])
        enroll_paths: list[str] = []
        tot_s = 0.0
        used_zh_ids: set[str] = set()
        for r in zh_rows:
            if tot_s >= 45.0:
                break
            wav = _decode_audio_24k(audio_bytes=r["bytes"])
            wp = _write_wav_24k(dataset_dir / "real" / tag / "enroll" / f"{r['id']}.wav", wav)
            enroll_paths.append(wp)
            used_zh_ids.add(r["id"])
            tot_s += len(wav) / float(SR)

        held_zh = [r for r in zh_rows if r["id"] not in used_zh_ids][:5]
        held_en = en_rows[:8]
        assert len(held_zh) == 5 and len(held_en) == 8, f"Insufficient dev items for {tag}"

        ref_paths: list[str] = []
        eval_items: list[dict[str, Any]] = []
        for lang_k, sub_rows in (("zh", held_zh), ("en", held_en)):
            for r in sub_rows:
                wav = _decode_audio_24k(audio_bytes=r["bytes"])
                rw = _write_wav_24k(dataset_dir / "real" / tag / f"{lang_k}_{r['id']}.wav", wav)
                ref_paths.append(rw)
                c0_w = render_c0(wav, seed=_seed_for(f"c0:{tag}:{lang_k}:{r['id']}"))
                cw = _write_wav_24k(dataset_dir / "c0" / tag / f"{lang_k}_{r['id']}.wav", c0_w)
                uid_out = f"{tag}_{lang_k}_{r['id']}"
                c0_items.append(
                    {
                        "id": f"c0_{uid_out}",
                        "wav": cw,
                        "lang": lang_k,
                        "text": r["text"],
                        "speaker": tag,
                        "kind": "c0",
                        "pipeline": "c0",
                    }
                )
                eval_items.append({"id": uid_out, "lang": lang_k, "text": r["text"]})

        references[tag] = ref_paths
        speakers[tag] = {
            "speaker": tag,
            "enroll_lang": "zh",
            "enroll_wavs": enroll_paths,
            "eval_items": eval_items,
        }

    # 2. SLT female (en -> zh, en -> en)
    slt_doc = json.loads(SLT_MANIFEST.read_text(encoding="utf-8"))
    slt_train = [u for u in slt_doc["utterances"] if u["id"] in set(slt_doc["train_ids"])]
    slt_held = [u for u in slt_doc["utterances"] if u["id"] in set(slt_doc["heldout_ids"])][:6]
    slt_enroll: list[str] = []
    tot_s = 0.0
    for u in slt_train:
        if tot_s >= 35.0:
            break
        wp = str((REPO_ROOT / u["path"]).resolve())
        slt_enroll.append(wp)
        tot_s += float(u.get("duration_s", 3.0))

    bz_idx = load_v15_index_cached()["held_utt_metas"]
    zh_dev6 = [
        {"id": str(uid), "text": str(m["text"]).strip()}
        for uid, m in sorted(bz_idx.items())
        if str(m.get("text", "")).strip() and str(m["text"]).strip() not in locked_texts
    ][:6]
    assert len(zh_dev6) == 6 and len(slt_held) == 6

    slt_refs: list[str] = []
    slt_eval: list[dict[str, Any]] = []
    for u in slt_held:
        rp = str((REPO_ROOT / u["path"]).resolve())
        slt_refs.append(rp)
        wav = _decode_audio_24k(path=Path(rp))
        c0_w = render_c0(wav, seed=_seed_for(f"c0:slt:en:{u['id']}"))
        cw = _write_wav_24k(dataset_dir / "c0" / "slt" / f"en_{u['id']}.wav", c0_w)
        c0_items.append(
            {
                "id": f"c0_slt_en_{u['id']}",
                "wav": cw,
                "lang": "en",
                "text": str(u["text"]).strip(),
                "speaker": "slt",
                "kind": "c0",
                "pipeline": "c0",
            }
        )
        slt_eval.append({"id": f"slt_en_{u['id']}", "lang": "en", "text": str(u["text"]).strip()})
    for z in zh_dev6:
        slt_eval.append({"id": f"slt_zh_{z['id']}", "lang": "zh", "text": z["text"]})
    references["slt"] = slt_refs
    speakers["slt"] = {
        "speaker": "slt",
        "enroll_lang": "en",
        "enroll_wavs": slt_enroll,
        "eval_items": slt_eval,
    }

    # 3. SSB0073 Chinese male (zh -> zh, zh -> en, zh -> ja)
    ssb_doc = json.loads(SSB_MANIFEST.read_text(encoding="utf-8"))
    ssb_utts = [u for u in ssb_doc["utterances"] if Path(u["path"]).is_file() and str(u.get("text", "")).strip() not in locked_texts]
    ssb_enroll: list[str] = []
    tot_s = 0.0
    used_ssb = 0
    for u in ssb_utts:
        if tot_s >= 45.0:
            break
        ssb_enroll.append(str(Path(u["path"]).resolve()))
        tot_s += float(u.get("duration_s", 2.5))
        used_ssb += 1
    ssb_held_zh = ssb_utts[-6:]
    assert used_ssb + 6 <= len(ssb_utts)

    lj_doc = json.loads(LJSPEECH_MANIFEST.read_text(encoding="utf-8"))
    lj_hset = set(lj_doc.get("heldout_ids", []))
    en_dev6 = [
        {"id": str(u["id"]), "text": str(u["text"]).strip()}
        for u in lj_doc["utterances"]
        if u["id"] in lj_hset and str(u.get("text", "")).strip() not in locked_texts
    ][:6]

    ja_dev6: list[dict[str, str]] = []
    for shard in sorted(JSUT_PARQUET_DIR.glob("*.parquet")):
        tbl_j = pq.read_table(shard, columns=["audio", "transcription"])
        for a, raw_t in zip(tbl_j["audio"].to_pylist(), tbl_j["transcription"].to_pylist()):
            uid_j = Path(str((a or {}).get("path") or "")).stem
            if not uid_j.startswith("BASIC5000_"):
                continue
            num_j = int(uid_j.split("_", 1)[1])
            if 4801 <= num_j <= 4806:
                assert uid_j not in locked_ja_ids, f"Locked JA id leakage: {uid_j}"
                t_j = str(raw_t or "").strip()
                assert t_j not in locked_texts
                ja_dev6.append({"id": uid_j, "text": t_j})
    ja_dev6.sort(key=lambda r: r["id"])
    assert len(en_dev6) == 6 and len(ja_dev6) == 6

    ssb_refs: list[str] = []
    ssb_eval: list[dict[str, Any]] = []
    for u in ssb_held_zh:
        rp = str(Path(u["path"]).resolve())
        ssb_refs.append(rp)
        wav = _decode_audio_24k(path=Path(rp))
        c0_w = render_c0(wav, seed=_seed_for(f"c0:ssb0073:zh:{u['id']}"))
        cw = _write_wav_24k(dataset_dir / "c0" / "ssb0073" / f"zh_{u['id']}.wav", c0_w)
        c0_items.append(
            {
                "id": f"c0_ssb0073_zh_{u['id']}",
                "wav": cw,
                "lang": "zh",
                "text": str(u["text"]).strip(),
                "speaker": "ssb0073",
                "kind": "c0",
                "pipeline": "c0",
            }
        )
        ssb_eval.append({"id": f"ssb0073_zh_{u['id']}", "lang": "zh", "text": str(u["text"]).strip()})
    for e in en_dev6:
        ssb_eval.append({"id": f"ssb0073_en_{e['id']}", "lang": "en", "text": e["text"]})
    for j in ja_dev6:
        ssb_eval.append({"id": f"ssb0073_ja_{j['id']}", "lang": "ja", "text": j["text"]})

    references["ssb0073"] = ssb_refs
    speakers["ssb0073"] = {
        "speaker": "ssb0073",
        "enroll_lang": "zh",
        "enroll_wavs": ssb_enroll,
        "eval_items": ssb_eval,
    }

    # 4. Pre-render shared s13_native (`base`) references once
    kb = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
    assert kb is not None
    base_cache: dict[tuple[str, str], str] = {}
    for spk, sinfo in speakers.items():
        for it in sinfo["eval_items"]:
            lang_k = it["lang"]
            txt = it["text"]
            render_txt = f"[ja]{txt}[/ja]" if lang_k == "ja" else txt
            ckey = (lang_k, txt)
            if ckey not in base_cache:
                wb, _, _ = synthesize_multilingual_native(
                    render_txt,
                    knowledge=kb,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    target_profile=None,
                    seed=_seed_for(f"base:{lang_k}:{txt}"),
                    rms_target_db=-19.5,
                )
                base_cache[ckey] = _write_wav_24k(dataset_dir / "base" / f"{it['id']}.wav", wb)
            base_items.append(
                {
                    "id": f"base_{it['id']}",
                    "wav": base_cache[ckey],
                    "lang": lang_k,
                    "text": txt,
                    "speaker": spk,
                    "kind": "base",
                    "pipeline": "s13_native",
                }
            )

    doc = {
        "schema": 1,
        "speakers": speakers,
        "references": references,
        "base_items": base_items,
        "c0_items": c0_items,
    }
    meta_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[probe_p3_dev] Prepared unlocked dev dataset: {len(speakers)} speakers, {len(base_items)} eval utts, {len(c0_items)} C0 anchors")
    return meta_path


def _forensic_metrics(wav: np.ndarray, ctrl: Any, tgt_prof: Any) -> dict[str, float]:
    vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
    if np.count_nonzero(vm) >= 4:
        c32 = log_env_to_cep(np.asarray(ctrl.log_env[vm], dtype=np.float64), n_cep=32)
        c_sd = float(np.mean(np.std(c32[:, 6:28], axis=0)))
        f0v = np.asarray(ctrl.f0_hz[vm], dtype=np.float64)
        p25, p75 = np.percentile(f0v, [25.0, 75.0])
        iqr_st = float(12.0 * math.log2(max(40.0, p75) / max(40.0, p25)))
        f0_iqr_ratio = float(iqr_st / max(0.5, float(tgt_prof.f0_iqr_st)))
        idx_v = np.flatnonzero(vm)
        adj = idx_v[1:] == (idx_v[:-1] + 1)
        if np.any(adj):
            df0 = np.abs(12.0 * np.log2(ctrl.f0_hz[idx_v[1:][adj]] / ctrl.f0_hz[idx_v[:-1][adj]]))
            max_df0_st = float(np.max(df0))
        else:
            max_df0_st = 0.0
        bap0_med = float(np.median(ctrl.bap[vm, 0]))
    else:
        c_sd = 0.0
        f0_iqr_ratio = 0.0
        max_df0_st = 0.0
        bap0_med = 0.0

    # Active-speech excess kurtosis in 2.5-5 kHz and 5-8 kHz (debuzz check)
    arr = np.asarray(wav, dtype=np.float64).ravel()
    kurt_25_50 = 0.0
    kurt_50_80 = 0.0
    if len(arr) >= 512 and np.any(vm):
        mask_smp = np.repeat(vm, HOP)[: len(arr)]
        if len(mask_smp) < len(arr):
            mask_smp = np.pad(mask_smp, (0, len(arr) - len(mask_smp)))
        b1 = sosfiltfilt(_SOS_2500_5000, arr)[mask_smp]
        b2 = sosfiltfilt(_SOS_5000_8000, arr)[mask_smp]
        if len(b1) >= 240 and float(np.std(b1)) > 1e-8:
            kurt_25_50 = float(scipy_kurtosis(b1, fisher=True, bias=False))
        if len(b2) >= 240 and float(np.std(b2)) > 1e-8:
            kurt_50_80 = float(scipy_kurtosis(b2, fisher=True, bias=False))

    return {
        "c_sd": c_sd,
        "f0_iqr_ratio": f0_iqr_ratio,
        "max_df0_st": max_df0_st,
        "bap0_med": bap0_med,
        "kurt_2.5_5k": kurt_25_50,
        "kurt_5_8k": kurt_50_80,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Non-locked P3 dev harness")
    ap.add_argument("--tag", type=str, required=True, help="Experiment tag under samples/p3_dev/<tag>/")
    ap.add_argument("--config-json", type=str, default="", help="Optional JSON dict overriding XlingCloneConfig fields")
    ap.add_argument("--config-file", type=Path, default=None, help="Optional JSON file overriding XlingCloneConfig fields")
    ap.add_argument("--dev-root", type=Path, default=DEFAULT_DEV_ROOT)
    ap.add_argument("--no-asr", action="store_true", help="Skip Whisper ASR for rapid similarity screening")
    ap.add_argument("--full-ref-asr", action="store_true", help="Also run Whisper ASR on static base/c0 items")
    ap.add_argument("--fast-screen", action="store_true", help="Reuse baseline base/c0 ECAPA scores for rapid screening")
    args = ap.parse_args()

    t0 = time.perf_counter()
    register_default_frontends()
    kb = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
    assert kb is not None

    xling_cfg = DEFAULT_XLING_CLONE_CONFIG
    if args.config_file is not None:
        ov = json.loads(args.config_file.read_text(encoding="utf-8"))
        xling_cfg = XlingCloneConfig(**{**asdict(xling_cfg), **ov})
    elif args.config_json.strip():
        ov = json.loads(args.config_json)
        xling_cfg = XlingCloneConfig(**{**asdict(xling_cfg), **ov})

    dev_root: Path = args.dev_root
    ds_dir = dev_root / "dataset"
    ds_path = _prepare_dataset(ds_dir)
    ds = json.loads(ds_path.read_text(encoding="utf-8"))

    run_dir = dev_root / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = run_dir / "wavs"

    # Cache/enroll speaker profiles (freshly extracted so code updates in profile.py are always reflected)
    enrolled: dict[str, tuple[Any, str]] = {}
    for spk, sinfo in ds["speakers"].items():
        ewavs = [_decode_audio_24k(path=Path(p)) for p in sinfo["enroll_wavs"]]
        prof = extract_clone_profile(ewavs, name=f"dev_{spk}", profile_id=f"dev_{spk}", orig_sr_hint=SR)
        enrolled[spk] = (prof, str(sinfo["enroll_lang"]))

    synth_items: list[dict[str, Any]] = []
    forensics_by_dir: dict[str, list[dict[str, float]]] = {}
    all_forensics: list[dict[str, float]] = []

    for spk, sinfo in ds["speakers"].items():
        tgt_prof, enroll_lang = enrolled[spk]
        for idx, it in enumerate(sinfo["eval_items"]):
            lang_k = it["lang"]
            txt = it["text"]
            render_txt = f"[ja]{txt}[/ja]" if lang_k == "ja" else txt
            wav, ctrl, _ = synthesize_multilingual_native(
                render_txt,
                knowledge=kb,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=tgt_prof,
                clone_strength=0.90,
                xling_clone=True,
                target_enroll_lang=enroll_lang,
                xling_cfg=xling_cfg,
                seed=_seed_for(f"p3dev:{spk}:{lang_k}:{it['id']}") + idx,
                rms_target_db=-19.5,
            )
            wp = _write_wav_24k(wav_dir / spk / f"{it['id']}.wav", wav)
            fm = _forensic_metrics(wav, ctrl, tgt_prof)
            direction = f"{enroll_lang}->{lang_k}"
            forensics_by_dir.setdefault(direction, []).append(fm)
            all_forensics.append(fm)
            synth_items.append(
                {
                    "id": f"p3_{args.tag}_{it['id']}",
                    "wav": wp,
                    "lang": lang_k,
                    "text": txt,
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": "s13_p3_dev",
                }
            )

    baseline_judge_path = dev_root / "baseline" / "judge.json"
    fast_reuse = bool(args.fast_screen and baseline_judge_path.is_file())
    skip_ref_asr = (not args.full_ref_asr) and baseline_judge_path.is_file()
    if fast_reuse:
        manifest_items = synth_items
    else:
        ref_base_items = (
            [{**it, "text": ""} for it in ds["base_items"]] if skip_ref_asr else ds["base_items"]
        )
        ref_c0_items = (
            [{**it, "text": ""} for it in ds["c0_items"]] if skip_ref_asr else ds["c0_items"]
        )
        manifest_items = ref_base_items + ref_c0_items + synth_items
    man_path = run_dir / "manifest.json"
    man = {
        "schema": 1,
        "references": ds["references"],
        "items": manifest_items,
    }
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    judge_out = run_dir / "judge.json"
    env = os.environ.copy()
    env.update(EVAL_PYTHON_ENV)
    cmd = [
        sys.executable,
        "-B",
        str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
        "--manifest",
        str(man_path),
        "--out",
        str(judge_out),
    ]
    if args.no_asr:
        cmd.append("--no-asr")
    subprocess.check_call(cmd, cwd=str(REPO_ROOT), env=env)

    jdoc = json.loads(judge_out.read_text(encoding="utf-8"))
    synth_aggs = [a for a in jdoc["aggregates"] if a["pipeline"] == "s13_p3_dev"]
    if fast_reuse:
        base_j = json.loads(baseline_judge_path.read_text(encoding="utf-8"))
        base_lu = {
            (a["pipeline"], a["speaker"], a["lang"]): float(a["spk_sim_mean"])
            for a in base_j["aggregates"]
            if a.get("spk_sim_mean") is not None
        }
        for a in synth_aggs:
            sb = base_lu.get(("s13_native", a["speaker"], a["lang"]))
            sc = base_lu.get(("c0", a["speaker"], a["lang"]))
            if sb is not None and sc is not None and abs(sc - sb) > 1e-6 and a.get("spk_sim_mean") is not None:
                a["gap_closure"] = round((float(a["spk_sim_mean"]) - sb) / (sc - sb), 6)
    gcs = [float(a["gap_closure"]) for a in synth_aggs if a.get("gap_closure") is not None]
    sims = [float(a["spk_sim_mean"]) for a in synth_aggs if a.get("spk_sim_mean") is not None]
    errs = [float(a["asr_error_mean"]) for a in synth_aggs if a.get("asr_error_mean") is not None]

    # Directional breakdown (xling vs same-lang)
    dir_stats: dict[str, dict[str, Any]] = {}
    for a in synth_aggs:
        spk = a["speaker"]
        elang = ds["speakers"][spk]["enroll_lang"]
        direction = f"{elang}->{a['lang']}"
        bucket = dir_stats.setdefault(direction, {"sims": [], "gcs": [], "errs": []})
        if a["spk_sim_mean"] is not None:
            bucket["sims"].append(float(a["spk_sim_mean"]))
        if a["gap_closure"] is not None:
            bucket["gcs"].append(float(a["gap_closure"]))
        if a["asr_error_mean"] is not None:
            bucket["errs"].append(float(a["asr_error_mean"]))

    xling_gcs = [
        float(a["gap_closure"])
        for a in synth_aggs
        if a.get("gap_closure") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] != a["lang"]
    ]
    same_gcs = [
        float(a["gap_closure"])
        for a in synth_aggs
        if a.get("gap_closure") is not None and ds["speakers"][a["speaker"]]["enroll_lang"] == a["lang"]
    ]

    summary = {
        "tag": args.tag,
        "xling_cfg": asdict(xling_cfg),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "macro": {
            "gap_closure_mean": round(float(np.mean(gcs)), 4) if gcs else None,
            "xling_gap_closure_mean": round(float(np.mean(xling_gcs)), 4) if xling_gcs else None,
            "same_gap_closure_mean": round(float(np.mean(same_gcs)), 4) if same_gcs else None,
            "spk_sim_mean": round(float(np.mean(sims)), 4) if sims else None,
            "asr_error_mean": round(float(np.mean(errs)), 4) if errs else None,
            **{k: round(float(np.mean([f[k] for f in all_forensics])), 4) for k in all_forensics[0]},
        },
        "directions": {
            d: {
                "spk_sim": round(float(np.mean(v["sims"])), 4) if v["sims"] else None,
                "gap_closure": round(float(np.mean(v["gcs"])), 4) if v["gcs"] else None,
                "asr_err": round(float(np.mean(v["errs"])), 4) if v["errs"] else None,
            }
            for d, v in sorted(dir_stats.items())
        },
        "aggregates": synth_aggs,
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    m = summary["macro"]
    print(
        f"[p3_dev:{args.tag}] gap_closure={m['gap_closure_mean']} (xling={m['xling_gap_closure_mean']}, same={m['same_gap_closure_mean']}), "
        f"sim={m['spk_sim_mean']}, asr_err={m['asr_error_mean']}, c_sd={m['c_sd']}, "
        f"f0_iqr_rat={m['f0_iqr_ratio']}, kurt2.5_5k={m['kurt_2.5_5k']}, max_df0={m['max_df0_st']:.3f}, bap0={m['bap0_med']:.4f} ({summary['elapsed_s']}s)"
    )
    for d, dv in summary["directions"].items():
        print(f"  {d:8s}: sim={dv['spk_sim']}  gc={dv['gap_closure']}  err={dv['asr_err']}")
    for a in synth_aggs:
        print(f"    {a['speaker']:8s} {a['lang']:2s}: sim={a['spk_sim_mean']}  gc={a['gap_closure']}  err={a['asr_error_mean']}")


if __name__ == "__main__":
    main()
