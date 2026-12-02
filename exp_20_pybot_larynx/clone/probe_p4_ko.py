#!/usr/bin/env python3
"""Locked P4 Korean evaluation probe on `eval_sets/ko_v1.json` (P4a vs P4b)."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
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

from exp_20_pybot_larynx import HOP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import LarynxControl, log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2  # noqa: E402
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    SF_NATIVE_JA_KB_PATH,
    SF_NATIVE_KO_KB_PATH,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity  # noqa: E402
from tools.judge.seam_metrics import seam_metrics  # noqa: E402

KO_V1_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ko_v1.json"
XLING_V1_PATH = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
KO_V1_SHA256 = "e2906dd89aa3d555689a51c100ae3b1b1dc41b1a5be3f630ecceb1cfc2110540"

EVAL_PYTHON_ENV = {
    "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site",
    "PYTHONNOUSERSITE": "1",
    "HF_HOME": r"D:\ZaWu\PyBotTTS\.cache\hf",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}

_SOS_2500_5000 = butter(4, [2500.0, 5000.0], btype="band", fs=float(SR), output="sos")
_SOS_5000_8000 = butter(4, [5000.0, 8000.0], btype="band", fs=float(SR), output="sos")


def _verify_frozen_sha256(path: Path, expected: str) -> str:
    raw = path.read_bytes()
    h_raw = hashlib.sha256(raw).hexdigest()
    h_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if expected not in (h_raw, h_lf):
        raise AssertionError(f"{path.name} SHA-256 mismatch: raw={h_raw}, lf={h_lf}, expected={expected}")
    return expected


def _resolve(p: str) -> Path:
    cand = Path(p)
    return cand if cand.is_absolute() else (REPO_ROOT / cand)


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


def _c0_resynthesize(wav_24k: np.ndarray, *, seed: int = 2026) -> np.ndarray:
    log_env, f0_hz, voiced, bap = analyze_true_harmonic_env(
        wav_24k, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
    )
    ctrl = LarynxControl(
        f0_hz=f0_hz,
        voiced=voiced,
        log_env=log_env,
        bap=np.clip(bap, 0.004, 0.995),
        glottal_tilt_db_per_oct=np.zeros(len(f0_hz), dtype=np.float64),
        jitter_frac=np.full(len(f0_hz), 0.0055, dtype=np.float64),
        shimmer_frac=np.full(len(f0_hz), 0.025, dtype=np.float64),
        n_samples=len(f0_hz) * HOP,
        rd=np.ones(len(f0_hz), dtype=np.float64),
    )
    y = synthesize_larynx_v2(ctrl, glottal_mode="dynamic_coherent", uv_level_boost_db=0.35, seed=seed)
    rms = float(np.sqrt(np.mean(y * y) + 1e-18))
    if rms > 1e-7:
        y = y * ((10.0 ** (-19.5 / 20.0)) / rms)
    return np.asarray(y, dtype=np.float64)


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
    if len(arr) >= 512 and np.any(vm):
        mask_smp = np.repeat(vm, HOP)[: len(arr)]
        if len(mask_smp) < len(arr):
            mask_smp = np.pad(mask_smp, (0, len(arr) - len(mask_smp)))
        b1 = sosfiltfilt(_SOS_2500_5000, arr)[mask_smp]
        if len(b1) >= 240 and float(np.std(b1)) > 1e-8:
            kurt_25_50 = float(scipy_kurtosis(b1, fisher=True, bias=False))
    return {
        "c_sd": c_sd,
        "max_df0_st": max_df0_st,
        "bap0_med": bap0_med,
        "kurt_2.5_5k": kurt_25_50,
    }


def _bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 2026) -> list[float] | None:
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


def _extract_switch_times_s(events: list[Any]) -> list[float]:
    times: list[float] = []
    prev_ev = None
    for ev in events:
        if getattr(ev, "is_pause", False):
            continue
        if prev_ev is not None and getattr(ev, "lang", "") != getattr(prev_ev, "lang", ""):
            t_fr = 0.5 * (float(prev_ev.end_fr) + float(ev.start_fr))
            times.append(t_fr * float(HOP) / float(SR))
        prev_ev = ev
    return times


def _mean_ko_fallback(meta: dict[str, Any]) -> float:
    rates = [float(d["ko_fallback_rate"]) for d in meta.get("dp_stats", []) if "ko_fallback_rate" in d]
    return float(np.mean(rates)) if rates else 0.0


def run_probe(
    *,
    stage: str,
    out_dir: Path,
    skip_judge: bool,
    compare_p4a_summary: Path | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    register_default_frontends()
    _verify_frozen_sha256(KO_V1_PATH, KO_V1_SHA256)

    ko_doc = json.loads(KO_V1_PATH.read_text(encoding="utf-8"))
    xl_doc = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))

    kb_path = SF_NATIVE_JA_KB_PATH if stage == "p4a" else SF_NATIVE_KO_KB_PATH
    kb = get_sf_native_multilingual_kb(kb_path)
    if kb is None:
        raise FileNotFoundError(f"Missing KB for stage {stage}: {kb_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    references: dict[str, list[str]] = {
        "sf": [str(_resolve(r["wav"] if isinstance(r, dict) else r)) for r in xl_doc["sf_seam"]["real_refs"]],
    }
    manifest_items: list[dict[str, Any]] = []

    # 1. SF on 50 KSS heldout
    print(f"[probe_p4_ko:{stage}] 1/4 Synthesizing sf_kss_50...", flush=True)
    kss_fb, kss_ok, kss_forensics = [], 0, []
    for idx, it in enumerate(ko_doc["kss_heldout"]):
        uid = str(it["id"])
        ref_txt = str(it["text"])
        synth_txt = str(it.get("expanded_text") or ref_txt)
        wav, ctrl, meta = synthesize_multilingual_native(
            f"[ko]{synth_txt}[/ko]",
            knowledge=kb,
            seam_params=DEFAULT_SEAM_PARAMS,
            seed=2026 + idx,
            rms_target_db=-19.5,
        )
        wp = _write_wav_24k(out_dir / "sf_kss_50" / f"{uid}.wav", wav)
        if check_wav_sanity(wav, SR, expected_sr=SR)["ok"]:
            kss_ok += 1
        kss_fb.append(_mean_ko_fallback(meta))
        kss_forensics.append(_forensic_metrics(wav, ctrl))
        manifest_items.append(
            {
                "id": f"kss_{uid}",
                "pipeline": f"sf_{stage}",
                "speaker": "sf",
                "lang": "ko",
                "kind": "synth",
                "text": ref_txt,
                "wav": wp,
            }
        )

    # 2. SF ZH+KO seam metrics (n=15)
    print(f"[probe_p4_ko:{stage}] 2/4 Measuring sf_ko_seam (n=15)...", flush=True)
    seam_lvl, seam_f0, seam_mcd, seam_ok, seam_sw = [], [], [], 0, 0
    for idx, txt in enumerate(ko_doc["sf_ko_seam"]["texts_zh_ko"]):
        wav, _ctrl, meta = synthesize_multilingual_native(
            txt,
            knowledge=kb,
            seam_params=DEFAULT_SEAM_PARAMS,
            return_events=True,
            seed=2300 + idx,
            rms_target_db=-19.5,
        )
        _write_wav_24k(out_dir / "sf_ko_seam" / f"seam_{idx:02d}.wav", wav)
        if check_wav_sanity(wav, SR, expected_sr=SR)["ok"]:
            seam_ok += 1
        sw = _extract_switch_times_s(meta.get("events", []))
        sm = seam_metrics(wav, SR, sw)
        seam_sw += int(sm["n_switches"])
        if sm["seam_level_db_p90"] is not None:
            seam_lvl.append(float(sm["seam_level_db_p90"]))
        if sm["seam_f0_st_p90"] is not None:
            seam_f0.append(float(sm["seam_f0_st_p90"]))
        if sm["seam_mcd_p90"] is not None:
            seam_mcd.append(float(sm["seam_mcd_p90"]))

    # Pre-synth shared SF base on the 15 test sentences
    first_spk = next(iter(ko_doc["multi_ko_targets"].values()))
    base_ko15: list[tuple[str, str, str, str]] = []
    for idx, sent in enumerate(first_spk["test_sentences"]):
        sid = str(sent["id"])
        txt = str(sent["text"])
        stxt = str(sent.get("expanded_text") or txt)
        yb, _cb, _mb = synthesize_multilingual_native(
            f"[ko]{stxt}[/ko]",
            knowledge=kb,
            seam_params=DEFAULT_SEAM_PARAMS,
            seed=2100 + idx,
            rms_target_db=-19.5,
        )
        wb = _write_wav_24k(out_dir / "multi_ko_base" / f"{sid}.wav", yb)
        base_ko15.append((sid, txt, stxt, wb))

    # 3. Multi-speaker Zeroth-Korean targets (4 speakers x 15 = 60, plus C0 resynthesis)
    print(f"[probe_p4_ko:{stage}] 3/4 Synthesizing multi_ko_targets (4 x 15 = 60) + C0...", flush=True)
    use_xling_clone = stage == "p4b"
    multi_ok = 0
    for spk, minfo in ko_doc["multi_ko_targets"].items():
        ref_paths = [str(_resolve(r["wav"])) for r in minfo["ref_test_wavs"]]
        references[spk] = ref_paths
        enroll_paths = [str(_resolve(r["wav"])) for r in minfo["enroll_wavs"]]
        enroll_wavs = [_decode_24k(Path(p)) for p in enroll_paths]
        prof = extract_clone_profile(enroll_wavs, name=f"zeroth_{spk}", profile_id=f"ko_{spk}", orig_sr_hint=SR)

        # C0 carrier ceiling on disjoint enroll_wavs (compared against ref_test_wavs)
        for c_idx, ew in enumerate(enroll_wavs):
            yc0 = _c0_resynthesize(ew, seed=2400 + c_idx)
            wc0 = _write_wav_24k(out_dir / "c0" / spk / f"c0_{c_idx:02d}.wav", yc0)
            manifest_items.append(
                {
                    "id": f"{spk}_c0_{c_idx:02d}",
                    "pipeline": "c0_resynth",
                    "speaker": spk,
                    "lang": "ko",
                    "kind": "c0",
                    "text": "",
                    "wav": wc0,
                }
            )

        for idx, (sid, txt, stxt, wb) in enumerate(base_ko15):
            manifest_items.append(
                {
                    "id": f"{spk}_base_{sid}",
                    "pipeline": f"base_{stage}",
                    "speaker": spk,
                    "lang": "ko",
                    "kind": "base",
                    "text": txt,
                    "wav": wb,
                }
            )
            ycl, _ccl, _mcl = synthesize_multilingual_native(
                f"[ko]{stxt}[/ko]",
                knowledge=kb,
                seam_params=DEFAULT_SEAM_PARAMS,
                target_profile=prof,
                clone_strength=0.90,
                xling_clone=use_xling_clone,
                target_enroll_lang="ko",
                seed=2100 + idx,
                rms_target_db=-19.5,
            )
            wcl = _write_wav_24k(out_dir / "multi_ko_clone" / spk / f"{sid}.wav", ycl)
            if check_wav_sanity(ycl, SR, expected_sr=SR)["ok"]:
                multi_ok += 1
            manifest_items.append(
                {
                    "id": f"{spk}_clone_{sid}",
                    "pipeline": f"clone_{stage}",
                    "speaker": spk,
                    "lang": "ko",
                    "kind": "synth",
                    "text": txt,
                    "wav": wcl,
                }
            )

    # 4. Cross-lingual ZH -> KO (sparkle x 15)
    print(f"[probe_p4_ko:{stage}] 4/4 Synthesizing xling_zh_to_ko (sparkle x 15)...", flush=True)
    xko = ko_doc["xling_zh_to_ko"]
    sp_refs = [str(_resolve(r["wav"])) for r in xko["enroll_wavs"]]
    references["sparkle"] = sp_refs
    sp_wavs = [_decode_24k(Path(p)) for p in sp_refs]
    sp_prof = extract_clone_profile(sp_wavs, name="sparkle", profile_id="ko_sparkle", orig_sr_hint=SR)
    # C0 carrier ceiling for sparkle using its own ZH audio (leaving-one-out filename differs so cross-utt applies if ref_paths match? Use different c0 paths!)
    for c_idx, swav in enumerate(sp_wavs):
        yc0 = _c0_resynthesize(swav, seed=2500 + c_idx)
        wc0 = _write_wav_24k(out_dir / "c0" / "sparkle" / f"c0_{c_idx:02d}.wav", yc0)
        manifest_items.append(
            {
                "id": f"sparkle_c0_{c_idx:02d}",
                "pipeline": "c0_resynth",
                "speaker": "sparkle",
                "lang": "ko",
                "kind": "c0",
                "text": "",
                "wav": wc0,
            }
        )

    xling_ok = 0
    for idx, txt in enumerate(xko["texts_ko"]):
        uid = f"xko_{idx:02d}"
        yb, _cb, _mb = synthesize_multilingual_native(
            f"[ko]{txt}[/ko]",
            knowledge=kb,
            seam_params=DEFAULT_SEAM_PARAMS,
            seed=2200 + idx,
            rms_target_db=-19.5,
        )
        wb = _write_wav_24k(out_dir / "sparkle_base" / f"{uid}.wav", yb)
        manifest_items.append(
            {
                "id": f"sparkle_base_{uid}",
                "pipeline": f"base_{stage}",
                "speaker": "sparkle",
                "lang": "ko",
                "kind": "base",
                "text": txt,
                "wav": wb,
            }
        )
        ycl, _ccl, _mcl = synthesize_multilingual_native(
            f"[ko]{txt}[/ko]",
            knowledge=kb,
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=sp_prof,
            clone_strength=0.90,
            xling_clone=use_xling_clone,
            target_enroll_lang="zh",
            seed=2200 + idx,
            rms_target_db=-19.5,
        )
        wcl = _write_wav_24k(out_dir / "sparkle_clone" / f"{uid}.wav", ycl)
        if check_wav_sanity(ycl, SR, expected_sr=SR)["ok"]:
            xling_ok += 1
        manifest_items.append(
            {
                "id": f"sparkle_clone_{uid}",
                "pipeline": f"clone_{stage}",
                "speaker": "sparkle",
                "lang": "ko",
                "kind": "synth",
                "text": txt,
                "wav": wcl,
            }
        )

    manifest = {
        "schema": 1,
        "eval_set": "eval_sets/ko_v1.json",
        "eval_set_sha256": KO_V1_SHA256,
        "references": references,
        "base_pipeline_map": {
            f"clone_{stage}": f"base_{stage}",
        },
        "items": manifest_items,
    }
    man_path = out_dir / "manifest.json"
    judge_path = out_dir / "judge.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not skip_judge:
        env = dict(os.environ)
        env.update(EVAL_PYTHON_ENV)
        print(f"[probe_p4_ko:{stage}] Running offline judge_cli.py on {len(manifest_items)} items...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
                "--manifest",
                str(man_path),
                "--out",
                str(judge_path),
            ],
            env=env,
            check=True,
        )

    judge = json.loads(judge_path.read_text(encoding="utf-8"))
    agg_idx = {(a["pipeline"], a["speaker"], a["lang"], a["kind"]): a for a in judge["aggregates"]}

    multi_spks = list(ko_doc["multi_ko_targets"].keys())
    m_base = [r for r in judge["items"] if r["speaker"] in multi_spks and r["pipeline"] == f"base_{stage}"]
    m_cl = [r for r in judge["items"] if r["speaker"] in multi_spks and r["pipeline"] == f"clone_{stage}"]
    m_c0 = [r for r in judge["items"] if r["speaker"] in multi_spks and r["pipeline"] == "c0_resynth"]

    c0_by_spk = {
        spk: float(np.mean([float(r["spk_sim"]) for r in m_c0 if r["speaker"] == spk and r["spk_sim"] is not None]))
        for spk in multi_spks
    }
    base_by_spk_id = {
        (r["speaker"], r["id"].replace("_base_", "_")): float(r["spk_sim"])
        for r in m_base if r["spk_sim"] is not None
    }
    paired_multi_gc = []
    for r in m_cl:
        bk = (r["speaker"], r["id"].replace("_clone_", "_"))
        if r["spk_sim"] is not None and bk in base_by_spk_id:
            bs = base_by_spk_id[bk]
            c0s = c0_by_spk[r["speaker"]]
            if abs(c0s - bs) > 1e-6:
                paired_multi_gc.append((float(r["spk_sim"]) - bs) / (c0s - bs))

    paired_kss_cer = None
    if compare_p4a_summary is not None and compare_p4a_summary.is_file():
        p4a_judge = json.loads((compare_p4a_summary.parent / "judge.json").read_text(encoding="utf-8"))
        err_a = {r["id"]: float(r["asr_error"]) for r in p4a_judge["items"] if r["pipeline"] == "sf_p4a" and r["asr_error"] is not None}
        err_b = {r["id"]: float(r["asr_error"]) for r in judge["items"] if r["pipeline"] == f"sf_{stage}" and r["asr_error"] is not None}
        cids = sorted(set(err_a) & set(err_b))
        diffs = [err_b[k] - err_a[k] for k in cids]
        paired_kss_cer = {
            "n": len(cids),
            "p4a_cer": round(float(np.mean([err_a[k] for k in cids])), 6),
            "cur_cer": round(float(np.mean([err_b[k] for k in cids])), 6),
            "diff_mean": round(float(np.mean(diffs)), 6),
            "ci95": _bootstrap_ci(diffs),
        }

    # Zero-regression check against Stage 14 when stage == p4b
    zero_reg = None
    if stage == "p4b":
        kb14 = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
        ja_doc = json.loads((REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json").read_text(encoding="utf-8"))
        lsd_by_lang: dict[str, list[float]] = {"zh": [], "en": [], "ja": []}
        probes = (
            ("zh", list(xl_doc["fixed_texts_zh"]), ""),
            ("en", list(xl_doc["fixed_texts_en"]), ""),
            ("ja", [it["text"] for it in ja_doc["jsut_heldout"][:10]], "ja"),
        )
        for lg, tlist, tag in probes:
            for idx, txt in enumerate(tlist):
                stxt = f"[{tag}]{txt}[/{tag}]" if tag else txt
                y14, c14, _ = synthesize_multilingual_native(stxt, knowledge=kb14, seed=2600 + idx)
                y15, c15, _ = synthesize_multilingual_native(stxt, knowledge=kb, seed=2600 + idx)
                if len(y14) != len(y15) or c14.log_env.shape != c15.log_env.shape:
                    raise AssertionError(f"Stage 15 shape mismatch on {lg}: {txt}")
                lsd_db = float(np.mean(np.sqrt(np.mean((8.685889638065035 * (c14.log_env - c15.log_env)) ** 2, axis=1))))
                lsd_by_lang[lg].append(lsd_db)
        zero_reg = {f"{lg}_mel_lsd_max_db": round(float(max(vals)), 6) for lg, vals in lsd_by_lang.items()}

    m_cl_sims = [float(r["spk_sim"]) for r in m_cl if r["spk_sim"] is not None]
    m_base_sims = [float(r["spk_sim"]) for r in m_base if r["spk_sim"] is not None]
    m_cl_errs = [float(r["asr_error"]) for r in m_cl if r["asr_error"] is not None]
    paired_multi_sim_diff = [
        float(r["spk_sim"]) - base_by_spk_id[(r["speaker"], r["id"].replace("_clone_", "_"))]
        for r in m_cl
        if r["spk_sim"] is not None and (r["speaker"], r["id"].replace("_clone_", "_")) in base_by_spk_id
    ]

    summary = {
        "schema": 1,
        "stage": stage,
        "kb_path": str(kb_path),
        "ko_v1_sha256": KO_V1_SHA256,
        "sf_kss_50": {
            "n": 50,
            "sanity_ok": kss_ok,
            "ko_fallback_mean": round(float(np.mean(kss_fb)), 6),
            "agg": agg_idx.get((f"sf_{stage}", "sf", "ko", "synth")),
            "paired_cer_vs_p4a": paired_kss_cer,
            "forensics": {k: round(float(np.mean([f[k] for f in kss_forensics])), 4) for k in kss_forensics[0]},
        },
        "sf_ko_seam": {
            "n": 15,
            "sanity_ok": seam_ok,
            "total_switches": seam_sw,
            "seam_level_db_p90_mean": round(float(np.mean(seam_lvl)), 4) if seam_lvl else None,
            "seam_f0_st_p90_mean": round(float(np.mean(seam_f0)), 4) if seam_f0 else None,
            "seam_mcd_p90_mean": round(float(np.mean(seam_mcd)), 4) if seam_mcd else None,
        },
        "multi_ko_targets": {
            "n": len(m_cl),
            "sanity_ok": multi_ok,
            "base_spk_sim_mean": round(float(np.mean(m_base_sims)), 6) if m_base_sims else None,
            "clone_spk_sim_mean": round(float(np.mean(m_cl_sims)), 6) if m_cl_sims else None,
            "paired_sim_diff_ci95": _bootstrap_ci(paired_multi_sim_diff),
            "gap_closure_mean": round(float(np.mean(paired_multi_gc)), 6) if paired_multi_gc else None,
            "gap_closure_ci95": _bootstrap_ci(paired_multi_gc),
            "clone_cer_mean": round(float(np.mean(m_cl_errs)), 6) if m_cl_errs else None,
            "by_speaker": {
                spk: {
                    "c0": agg_idx.get(("c0_resynth", spk, "ko", "c0")),
                    "base": agg_idx.get((f"base_{stage}", spk, "ko", "base")),
                    "clone": agg_idx.get((f"clone_{stage}", spk, "ko", "synth")),
                }
                for spk in multi_spks
            },
        },
        "xling_zh_to_ko_sparkle": {
            "n": len(xko["texts_ko"]),
            "sanity_ok": xling_ok,
            "c0": agg_idx.get(("c0_resynth", "sparkle", "ko", "c0")),
            "base": agg_idx.get((f"base_{stage}", "sparkle", "ko", "base")),
            "clone": agg_idx.get((f"clone_{stage}", "sparkle", "ko", "synth")),
        },
        "zero_regression_vs_stage14": zero_reg,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[probe_p4_ko:{stage}] Saved {sum_path} in {summary['elapsed_s']}s")
    print(json.dumps({
        "sf_kss_50_cer": summary["sf_kss_50"]["agg"],
        "sf_kss_50_fallback": summary["sf_kss_50"]["ko_fallback_mean"],
        "sf_kss_50_cer_vs_p4a": summary["sf_kss_50"]["paired_cer_vs_p4a"],
        "sf_ko_seam": summary["sf_ko_seam"],
        "multi_ko_overall": {
            k: summary["multi_ko_targets"][k]
            for k in ("base_spk_sim_mean", "clone_spk_sim_mean", "paired_sim_diff_ci95", "gap_closure_mean", "gap_closure_ci95", "clone_cer_mean")
        },
        "sparkle_zh_to_ko": summary["xling_zh_to_ko_sparkle"]["clone"],
        "zero_regression": zero_reg,
    }, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("p4a", "p4b"), required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--compare-p4a", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or (REPO_ROOT / "exp_20_pybot_larynx" / "samples" / f"{args.stage}_ko")
    run_probe(stage=args.stage, out_dir=out_dir, skip_judge=bool(args.skip_judge), compare_p4a_summary=args.compare_p4a)


if __name__ == "__main__":
    main()
