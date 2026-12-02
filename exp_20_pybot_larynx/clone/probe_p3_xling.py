#!/usr/bin/env python3
"""Locked P3 ceiling evaluation on frozen `xling_v1.json` and `ja_v1.json`.

Writes outputs under `exp_20_pybot_larynx/samples/p3_ceiling/` and invokes
`tools/judge/judge_cli.py` in an isolated offline subprocess.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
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
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import kurtosis as scipy_kurtosis
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, SR  # noqa: E402
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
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

XLING_V1_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
JA_V1_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
XLING_V1_SHA256 = "512c483d8120a768fb10060cc3a569f5b829aa5602b4a9a11b7069cc42ecdcf8"
JA_V1_SHA256 = "aba264bcefe9c825eed8ef1a8cb1fd1b8833dd7b7a5190c762e273ac51bcb8ec"

P0_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline"
P1_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p1_en_debuzz"
P2_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p2_ja"
P3_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p3_ceiling"

EVAL_PYTHON_ENV = {
    "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site",
    "PYTHONNOUSERSITE": "1",
    "HF_HOME": r"D:\ZaWu\PyBotTTS\.cache\hf",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}

_SOS_2500_5000 = butter(4, [2500.0, 5000.0], btype="band", fs=float(SR), output="sos")
_SOS_5000_8000 = butter(4, [5000.0, 8000.0], btype="band", fs=float(SR), output="sos")
_XLING_PAIRS = {("ascend_17", "en"), ("ascend_2", "en"), ("bdl", "zh"), ("rms", "zh"), ("sparkle", "en")}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_frozen_sha256(path: Path, expected: str) -> str:
    raw = path.read_bytes()
    h_raw = hashlib.sha256(raw).hexdigest()
    h_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if expected not in (h_raw, h_lf):
        raise AssertionError(f"{path.name} SHA-256 mismatch: raw={h_raw}, lf={h_lf}, expected={expected}")
    return expected


def _seed_for(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) % 1_000_000)


def _decode_24k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float64")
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


def _resolve_path(p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (REPO_ROOT / pp)


def _forensic_metrics(wav: np.ndarray, ctrl: Any) -> dict[str, float]:
    vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
    if np.count_nonzero(vm) >= 4:
        c32 = log_env_to_cep(np.asarray(ctrl.log_env[vm], dtype=np.float64), n_cep=32)
        c_sd = float(np.mean(np.std(c32[:, 6:28], axis=0)))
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
        max_df0_st = 0.0
        bap0_med = 0.0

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
        "max_df0_st": max_df0_st,
        "bap0_med": bap0_med,
        "kurt_2.5_5k": kurt_25_50,
        "kurt_5_8k": kurt_50_80,
    }


def _bootstrap_mean_ci(vals: list[float], n_boot: int = 2000, seed: int = 2026) -> list[float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 1:
        v = round(float(arr[0]), 6)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _paired_bootstrap_ci(
    a_vals: list[float], b_vals: list[float], n_boot: int = 2000, seed: int = 2026
) -> dict[str, Any]:
    diffs = [float(b) - float(a) for a, b in zip(a_vals, b_vals)]
    return {
        "n": len(diffs),
        "mean_a": round(float(np.mean(a_vals)), 6) if a_vals else None,
        "mean_b": round(float(np.mean(b_vals)), 6) if b_vals else None,
        "mean_diff": round(float(np.mean(diffs)), 6) if diffs else None,
        "ci95": _bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed),
    }


def _strip_xling_key(it: dict[str, Any]) -> str:
    prefix = f"{it['speaker']}_{it['pipeline']}_"
    sid = str(it["id"])
    return sid[len(prefix) :] if sid.startswith(prefix) else sid


def _run_judge(manifest_path: Path, out_path: Path) -> None:
    env = os.environ.copy()
    env.update(EVAL_PYTHON_ENV)
    subprocess.check_call(
        [
            sys.executable,
            "-B",
            str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
            "--manifest",
            str(manifest_path),
            "--out",
            str(out_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
    )


def _synthesize_locked(out_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    _verify_frozen_sha256(XLING_V1_PATH, XLING_V1_SHA256)
    _verify_frozen_sha256(JA_V1_PATH, JA_V1_SHA256)

    register_default_frontends()
    kb = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
    assert kb is not None

    xling_doc = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))
    ja_doc = json.loads(JA_V1_PATH.read_text(encoding="utf-8"))

    # 1. Locked xling_v1 (120 items across 5 speakers)
    x_refs: dict[str, list[str]] = {}
    x_items: list[dict[str, Any]] = []
    forensics_xling: list[dict[str, float]] = []

    for spk, tinfo in xling_doc["targets"].items():
        enroll_lang = str(tinfo["enroll_lang"])
        raw_refs = tinfo.get("enroll_zh") or tinfo.get("enroll_en") or tinfo.get("refs_zh") or []
        ref_rel = [str(r["wav"]) for r in raw_refs]
        x_refs[spk] = ref_rel
        ewavs = [_decode_24k(_resolve_path(p)) for p in ref_rel]
        prof = extract_clone_profile(ewavs, name=spk, profile_id=spk, orig_sr_hint=SR)

        for lang_k, list_key in (("zh", "synth_texts_zh"), ("en", "synth_texts_en")):
            for idx, entry in enumerate(tinfo[list_key]):
                uid = str(entry["id"])
                txt = str(entry["text"])
                wav, ctrl, _ = synthesize_multilingual_native(
                    txt,
                    knowledge=kb,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    target_profile=prof,
                    clone_strength=0.90,
                    xling_clone=True,
                    target_enroll_lang=enroll_lang,
                    seed=_seed_for(f"p3_xling:{spk}:{lang_k}:{uid}") + idx,
                    rms_target_db=-19.5,
                )
                wp = _write_wav_24k(out_dir / "wavs" / "xling" / spk / f"{lang_k}_{uid}.wav", wav)
                forensics_xling.append(_forensic_metrics(wav, ctrl))
                x_items.append(
                    {
                        "id": f"{spk}_s13_p3_xling_{lang_k}_{uid}",
                        "wav": wp,
                        "lang": lang_k,
                        "text": txt,
                        "speaker": spk,
                        "kind": "synth",
                        "pipeline": "s13_p3_xling",
                    }
                )

    x_man_path = out_dir / "manifest_xling.json"
    x_man_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "eval_set": "eval_sets/xling_v1.json",
                "eval_set_sha256": XLING_V1_SHA256,
                "references": x_refs,
                "items": x_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Locked ja_v1 (60 multi_ja + 15 sparkle zh->ja = 75 items)
    j_refs: dict[str, list[str]] = {}
    j_items: list[dict[str, Any]] = []
    forensics_ja: list[dict[str, float]] = []

    for spk, minfo in ja_doc["multi_ja_targets"].items():
        j_refs[spk] = [str(w["wav"]) if isinstance(w, dict) else str(w) for w in minfo["ref_test_wavs"]]
        enroll_paths = [str(w["wav"]) if isinstance(w, dict) else str(w) for w in minfo["enroll_wavs"]]
        ewavs = [_decode_24k(_resolve_path(p)) for p in enroll_paths]
        prof = extract_clone_profile(ewavs, name=spk, profile_id=f"ja_{spk}", orig_sr_hint=SR)
        for idx, sent in enumerate(minfo["test_sentences"]):
            uid = str(sent["id"])
            txt = str(sent["text"])
            wav, ctrl, _ = synthesize_multilingual_native(
                f"[ja]{txt}[/ja]",
                knowledge=kb,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=prof,
                clone_strength=0.90,
                xling_clone=True,
                target_enroll_lang="ja",
                seed=2100 + idx,
                rms_target_db=-19.5,
            )
            wp = _write_wav_24k(out_dir / "wavs" / "ja" / spk / f"{uid}.wav", wav)
            forensics_ja.append(_forensic_metrics(wav, ctrl))
            j_items.append(
                {
                    "id": uid,
                    "wav": wp,
                    "lang": "ja",
                    "text": txt,
                    "speaker": spk,
                    "kind": "synth",
                    "pipeline": "clone_p3_xling",
                }
            )

    x_sp = ja_doc["xling_zh_to_ja"]
    j_refs["sparkle"] = [str(w["wav"]) for w in x_sp["enroll_wavs"]]
    sp_wavs = [_decode_24k(_resolve_path(p)) for p in j_refs["sparkle"]]
    sp_prof = extract_clone_profile(sp_wavs, name="sparkle", profile_id="ja_sparkle", orig_sr_hint=SR)
    for idx, txt in enumerate(x_sp["texts_ja"]):
        uid = f"xja_{idx:02d}"
        wav, ctrl, _ = synthesize_multilingual_native(
            f"[ja]{txt}[/ja]",
            knowledge=kb,
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=sp_prof,
            clone_strength=0.90,
            xling_clone=True,
            target_enroll_lang="zh",
            seed=2200 + idx,
            rms_target_db=-19.5,
        )
        wp = _write_wav_24k(out_dir / "wavs" / "ja" / "sparkle" / f"{uid}.wav", wav)
        forensics_ja.append(_forensic_metrics(wav, ctrl))
        j_items.append(
            {
                "id": uid,
                "wav": wp,
                "lang": "ja",
                "text": txt,
                "speaker": "sparkle",
                "kind": "synth",
                "pipeline": "clone_p3_xling",
            }
        )

    j_man_path = out_dir / "manifest_ja.json"
    j_man_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "eval_set": "eval_sets/ja_v1.json",
                "eval_set_sha256": JA_V1_SHA256,
                "references": j_refs,
                "items": j_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. 20-utt uncloned ZH/EN Mel-LSD invariance (target_profile=None)
    zh_lsd, en_lsd, max_abs = [], [], []
    for lang_k, key_name, bucket in (
        ("zh", "fixed_texts_zh", zh_lsd),
        ("en", "fixed_texts_en", en_lsd),
    ):
        for idx, txt in enumerate(xling_doc[key_name]):
            y_a, c_a, _ = synthesize_multilingual_native(txt, knowledge=kb, xling_clone=False, seed=2400 + idx)
            y_b, c_b, _ = synthesize_multilingual_native(txt, knowledge=kb, xling_clone=True, seed=2400 + idx)
            lsd_db = float(np.mean(np.sqrt(np.mean((8.685889638065035 * (c_a.log_env - c_b.log_env)) ** 2, axis=1))))
            bucket.append(lsd_db)
            max_abs.append(float(np.max(np.abs(y_a - y_b))))

    forensics = {
        "xling_120": {k: round(float(np.mean([f[k] for f in forensics_xling])), 4) for k in forensics_xling[0]},
        "ja_75": {k: round(float(np.mean([f[k] for f in forensics_ja])), 4) for k in forensics_ja[0]},
        "uncloned_invariance": {
            "n_zh": len(zh_lsd),
            "n_en": len(en_lsd),
            "zh_mel_lsd_max_db": round(float(max(zh_lsd)), 6),
            "en_mel_lsd_max_db": round(float(max(en_lsd)), 6),
            "wav_max_abs_diff": round(float(max(max_abs)), 8),
        },
    }
    (out_dir / "forensics.json").write_text(json.dumps(forensics, indent=2), encoding="utf-8")
    return x_man_path, j_man_path, forensics


def _summarize(out_dir: Path, forensics: dict[str, Any] | None = None) -> dict[str, Any]:
    p0_j = json.loads((P0_DIR / "judge.json").read_text(encoding="utf-8"))
    p1_j = json.loads((P1_DIR / "judge.json").read_text(encoding="utf-8"))
    p2_j = json.loads((P2_DIR / "judge.json").read_text(encoding="utf-8"))
    p3_x_j = json.loads((out_dir / "judge_xling.json").read_text(encoding="utf-8"))
    p3_ja_j = json.loads((out_dir / "judge_ja.json").read_text(encoding="utf-8"))
    if forensics is None and (out_dir / "forensics.json").is_file():
        forensics = json.loads((out_dir / "forensics.json").read_text(encoding="utf-8"))

    # --- XLING_V1 paired analysis ---
    p0_by_key = {(x["pipeline"], x["speaker"], x["lang"], _strip_xling_key(x)): x for x in p0_j["items"]}
    p1_by_key = {(x["speaker"], x["lang"], _strip_xling_key(x)): x for x in p1_j["items"] if x["pipeline"] == "s13_p1_xling"}
    p3_by_grp: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for x in p3_x_j["items"]:
        if x["pipeline"] == "s13_p3_xling":
            p3_by_grp.setdefault((x["speaker"], x["lang"]), []).append(x)

    p0_grp_sim: dict[tuple[str, str, str], float] = {}
    for pipe, spk, lang in {(x["pipeline"], x["speaker"], x["lang"]) for x in p0_j["items"]}:
        vals = [float(x["spk_sim"]) for x in p0_j["items"] if x["pipeline"] == pipe and x["speaker"] == spk and x["lang"] == lang and x.get("spk_sim") is not None]
        if vals:
            p0_grp_sim[(pipe, spk, lang)] = float(np.mean(vals))

    x_groups: list[dict[str, Any]] = []
    pool_sim_p1, pool_sim_p3, pool_err_p1, pool_err_p3 = [], [], [], []
    pool_sim_p0, pool_err_p0 = [], []
    pool_gc_p1, pool_gc_p3, pool_gc_p0 = [], [], []
    xl_sim_p1, xl_sim_p3, xl_err_p1, xl_err_p3, xl_gc_p1, xl_gc_p3 = [], [], [], [], [], []

    for (spk, lang) in sorted(p3_by_grp.keys()):
        items3 = p3_by_grp[(spk, lang)]
        nat_s = p0_grp_sim.get(("s13_native", spk, lang))
        c0_s = p0_grp_sim.get(("c0", spk, lang))
        has_gc = nat_s is not None and c0_s is not None and abs(c0_s - nat_s) > 1e-6

        g_sim1, g_sim3, g_err1, g_err3, g_gc1, g_gc3 = [], [], [], [], [], []
        for it3 in items3:
            k = _strip_xling_key(it3)
            it1 = p1_by_key.get((spk, lang, k))
            it0 = p0_by_key.get(("s13_clone", spk, lang, k))
            if it1 is None:
                continue
            s3, s1 = float(it3["spk_sim"]), float(it1["spk_sim"])
            e3, e1 = float(it3["asr_error"]), float(it1["asr_error"])
            g_sim3.append(s3)
            g_sim1.append(s1)
            g_err3.append(e3)
            g_err1.append(e1)
            pool_sim_p3.append(s3)
            pool_sim_p1.append(s1)
            pool_err_p3.append(e3)
            pool_err_p1.append(e1)
            if it0 is not None:
                s0 = float(it0["spk_sim"])
                e0 = float(it0["asr_error"])
                pool_sim_p0.append(s0)
                pool_err_p0.append(e0)
                if has_gc:
                    pool_gc_p0.append((s0 - nat_s) / (c0_s - nat_s))
            if has_gc:
                gc3 = (s3 - nat_s) / (c0_s - nat_s)
                gc1 = (s1 - nat_s) / (c0_s - nat_s)
                g_gc3.append(gc3)
                g_gc1.append(gc1)
                pool_gc_p3.append(gc3)
                pool_gc_p1.append(gc1)
                if (spk, lang) in _XLING_PAIRS:
                    xl_gc3 = gc3
                    xl_gc_p3.append(xl_gc3)
                    xl_gc_p1.append(gc1)
            if (spk, lang) in _XLING_PAIRS:
                xl_sim_p3.append(s3)
                xl_sim_p1.append(s1)
                xl_err_p3.append(e3)
                xl_err_p1.append(e1)

        x_groups.append(
            {
                "speaker": spk,
                "lang": lang,
                "is_cross_lingual": (spk, lang) in _XLING_PAIRS,
                "n": len(g_sim3),
                "asr_metric": items3[0].get("asr_metric"),
                "p1_spk_sim": round(float(np.mean(g_sim1)), 4),
                "p3_spk_sim": round(float(np.mean(g_sim3)), 4),
                "d_sim_p3_vs_p1": _paired_bootstrap_ci(g_sim1, g_sim3),
                "p1_asr_err": round(float(np.mean(g_err1)), 4),
                "p3_asr_err": round(float(np.mean(g_err3)), 4),
                "d_err_p3_vs_p1": _paired_bootstrap_ci(g_err1, g_err3),
                "c0_spk_sim": round(c0_s, 4) if c0_s is not None else None,
                "s13_native_spk_sim": round(nat_s, 4) if nat_s is not None else None,
                "p1_gap_closure": round(float(np.mean(g_gc1)), 4) if g_gc1 else None,
                "p3_gap_closure": round(float(np.mean(g_gc3)), 4) if g_gc3 else None,
                "d_gc_p3_vs_p1": _paired_bootstrap_ci(g_gc1, g_gc3) if g_gc1 else None,
            }
        )

    # --- JA_V1 paired analysis ---
    p2_map = {(x["pipeline"], x["speaker"], str(x["id"])): x for x in p2_j["items"]}
    p2_grp_sim: dict[tuple[str, str], float] = {}
    for pipe in ("base_s14", "c0_oracle", "clone_p2b_xling"):
        for spk in ("F1", "F2", "M1", "M2", "sparkle"):
            vals = [float(x["spk_sim"]) for x in p2_j["items"] if x["pipeline"] == pipe and x["speaker"] == spk and x.get("spk_sim") is not None]
            if vals:
                p2_grp_sim[(pipe, spk)] = float(np.mean(vals))

    ja_groups: list[dict[str, Any]] = []
    ja_sim_p2, ja_sim_p3, ja_err_p2, ja_err_p3, ja_gc_p2, ja_gc_p3 = [], [], [], [], [], []
    p3_ja_by_spk: dict[str, list[dict[str, Any]]] = {}
    for x in p3_ja_j["items"]:
        p3_ja_by_spk.setdefault(str(x["speaker"]), []).append(x)

    for spk in ("F1", "F2", "M1", "M2", "sparkle"):
        items3 = p3_ja_by_spk.get(spk, [])
        base_s = p2_grp_sim[("base_s14", spk)]
        c0_s = p2_grp_sim[("c0_oracle", spk)]
        denom = c0_s - base_s
        s2_l, s3_l, e2_l, e3_l, gc2_l, gc3_l = [], [], [], [], [], []
        for it3 in items3:
            it2 = p2_map[("clone_p2b_xling", spk, str(it3["id"]))]
            s3, s2 = float(it3["spk_sim"]), float(it2["spk_sim"])
            e3, e2 = float(it3["asr_error"]), float(it2["asr_error"])
            gc3 = (s3 - base_s) / denom
            gc2 = (s2 - base_s) / denom
            s3_l.append(s3)
            s2_l.append(s2)
            e3_l.append(e3)
            e2_l.append(e2)
            gc3_l.append(gc3)
            gc2_l.append(gc2)
            ja_sim_p3.append(s3)
            ja_sim_p2.append(s2)
            ja_err_p3.append(e3)
            ja_err_p2.append(e2)
            ja_gc_p3.append(gc3)
            ja_gc_p2.append(gc2)
        ja_groups.append(
            {
                "speaker": spk,
                "n": len(items3),
                "p2b_spk_sim": round(float(np.mean(s2_l)), 4),
                "p3_spk_sim": round(float(np.mean(s3_l)), 4),
                "d_sim_p3_vs_p2b": _paired_bootstrap_ci(s2_l, s3_l),
                "p2b_cer": round(float(np.mean(e2_l)), 4),
                "p3_cer": round(float(np.mean(e3_l)), 4),
                "d_cer_p3_vs_p2b": _paired_bootstrap_ci(e2_l, e3_l),
                "c0_spk_sim": round(c0_s, 4),
                "base_s14_spk_sim": round(base_s, 4),
                "p2b_gap_closure": round(float(np.mean(gc2_l)), 4),
                "p3_gap_closure": round(float(np.mean(gc3_l)), 4),
                "d_gc_p3_vs_p2b": _paired_bootstrap_ci(gc2_l, gc3_l),
            }
        )

    summary = {
        "schema": 1,
        "xling_v1_sha256": _verify_frozen_sha256(XLING_V1_PATH, XLING_V1_SHA256),
        "ja_v1_sha256": _verify_frozen_sha256(JA_V1_PATH, JA_V1_SHA256),
        "forensics": forensics,
        "xling_v1": {
            "pooled_all_120": {
                "spk_sim_p3_vs_p1": _paired_bootstrap_ci(pool_sim_p1, pool_sim_p3),
                "spk_sim_p3_vs_p0": _paired_bootstrap_ci(pool_sim_p0, pool_sim_p3),
                "asr_err_p3_vs_p1": _paired_bootstrap_ci(pool_err_p1, pool_err_p3),
                "asr_err_p3_vs_p0": _paired_bootstrap_ci(pool_err_p0, pool_err_p3),
            },
            "pooled_c0_anchored_90": {
                "gap_closure_p3_vs_p1": _paired_bootstrap_ci(pool_gc_p1, pool_gc_p3),
                "gap_closure_p3_vs_p0": _paired_bootstrap_ci(pool_gc_p0, pool_gc_p3),
            },
            "xling_5_targets_60": {
                "spk_sim_p3_vs_p1": _paired_bootstrap_ci(xl_sim_p1, xl_sim_p3),
                "asr_err_p3_vs_p1": _paired_bootstrap_ci(xl_err_p1, xl_err_p3),
                "gap_closure_p3_vs_p1_anchored": _paired_bootstrap_ci(xl_gc_p1, xl_gc_p3),
            },
            "groups": x_groups,
        },
        "ja_v1": {
            "pooled_all_75": {
                "spk_sim_p3_vs_p2b": _paired_bootstrap_ci(ja_sim_p2, ja_sim_p3),
                "cer_p3_vs_p2b": _paired_bootstrap_ci(ja_err_p2, ja_err_p3),
                "gap_closure_p3_vs_p2b": _paired_bootstrap_ci(ja_gc_p2, ja_gc_p3),
            },
            "groups": ja_groups,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Locked P3 ceiling evaluation on xling_v1 and ja_v1")
    ap.add_argument("--out-dir", type=Path, default=P3_DIR)
    ap.add_argument("--skip-synth", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.skip_synth:
        x_man = out_dir / "manifest_xling.json"
        j_man = out_dir / "manifest_ja.json"
        forensics = None
    else:
        x_man, j_man, forensics = _synthesize_locked(out_dir)

    x_judge = out_dir / "judge_xling.json"
    j_judge = out_dir / "judge_ja.json"
    if not args.skip_judge or not x_judge.is_file():
        _run_judge(x_man, x_judge)
    if not args.skip_judge or not j_judge.is_file():
        _run_judge(j_man, j_judge)

    summary = _summarize(out_dir, forensics=forensics)
    print(f"\n[probe_p3_xling] Done in {time.perf_counter() - t0:.1f}s -> {out_dir / 'summary.json'}")
    print(json.dumps({
        "xling_120_sim": summary["xling_v1"]["pooled_all_120"]["spk_sim_p3_vs_p1"],
        "xling_90_gc": summary["xling_v1"]["pooled_c0_anchored_90"]["gap_closure_p3_vs_p1"],
        "xling_120_err": summary["xling_v1"]["pooled_all_120"]["asr_err_p3_vs_p1"],
        "ja_75_sim": summary["ja_v1"]["pooled_all_75"]["spk_sim_p3_vs_p2b"],
        "ja_75_gc": summary["ja_v1"]["pooled_all_75"]["gap_closure_p3_vs_p2b"],
        "ja_75_cer": summary["ja_v1"]["pooled_all_75"]["cer_p3_vs_p2b"],
        "forensics": summary["forensics"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
