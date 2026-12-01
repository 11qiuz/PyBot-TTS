"""Locked P1 cross-lingual & seam evaluation on frozen `eval_sets/xling_v1.json` (M1)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.multilingual.renderer import DEFAULT_SEAM_PARAMS, synthesize_multilingual_native
from tools.judge.seam_metrics import seam_metrics

XLING_V1_PATH = EXP_DIR / "eval_sets" / "xling_v1.json"
XLING_V1_SHA256 = "512c483d8120a768fb10060cc3a569f5b829aa5602b4a9a11b7069cc42ecdcf8"
P0_DIR = EXP_DIR / "samples" / "p0_baseline"
P1_DIR = EXP_DIR / "samples" / "p1_xling"

EVAL_PYTHON_ENV = {
    "PYTHONPATH": r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site",
    "PYTHONNOUSERSITE": "1",
    "HF_HOME": r"D:\ZaWu\PyBotTTS\.cache\hf",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _bootstrap_mean_ci(vals: list[float], *, n_boot: int = 2000, seed: int = 2026) -> list[float] | None:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.size == 1:
        v = round(float(arr[0]), 6)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _extract_switches(events: list[Any]) -> list[tuple[float, int]]:
    non_p = [e for e in events if not e.is_pause]
    out: list[tuple[float, int]] = []
    for a, b in zip(non_p[:-1], non_p[1:]):
        if a.lang != b.lang and int(b.start_fr) - int(a.end_fr) < 6:
            out.append((float(b.start_fr) * 0.005, int(b.start_fr)))
    return out


def _run_level_gap_db(ctrl: Any, events: list[Any]) -> float:
    zh_vals, en_vals = [], []
    n_fr = len(ctrl.voiced)
    for ev in events:
        if ev.is_pause:
            continue
        s = max(0, int(ev.start_fr))
        e = min(n_fr, int(ev.end_fr))
        if e <= s:
            continue
        vm = np.asarray(ctrl.voiced[s:e], dtype=bool)
        if not np.any(vm):
            continue
        fr_db = 10.0 * np.log10(np.mean(np.exp(2.0 * ctrl.log_env[s:e][vm]), axis=-1) + 1e-18)
        if ev.lang == "zh":
            zh_vals.extend(fr_db.tolist())
        elif ev.lang == "en":
            en_vals.extend(fr_db.tolist())
    if not zh_vals or not en_vals:
        return float("nan")
    return abs(float(np.median(zh_vals)) - float(np.median(en_vals)))


def _mel_lsd_db(a: np.ndarray, b: np.ndarray, n_fft: int = 1024, hop: int = 240) -> float:
    n = min(len(a), len(b))
    if n < n_fft:
        return 0.0
    win = np.hanning(n_fft)
    lsds = []
    for i in range(0, n - n_fft + 1, hop):
        fa = np.log10(np.abs(np.fft.rfft(a[i : i + n_fft] * win)) + 1e-7) * 20.0
        fb = np.log10(np.abs(np.fft.rfft(b[i : i + n_fft] * win)) + 1e-7) * 20.0
        lsds.append(float(np.sqrt(np.mean((fa - fb) ** 2))))
    return float(np.mean(lsds)) if lsds else 0.0


def _strip_item_key(item: dict[str, Any]) -> str:
    uid = str(item["id"])
    spk = str(item["speaker"])
    pip = str(item["pipeline"])
    prefix = f"{spk}_{pip}_"
    return uid[len(prefix) :] if uid.startswith(prefix) else uid


def _enroll_targets(xling_doc: dict[str, Any]) -> dict[str, tuple[Any, str]]:
    targets = xling_doc["targets"]
    out: dict[str, tuple[Any, str]] = {}
    for spk in ("ascend_17", "ascend_2", "bdl", "rms", "sparkle"):
        tinfo = targets[spk]
        enroll_lang = str(tinfo["enroll_lang"])
        if spk.startswith("ascend"):
            entries = tinfo["enroll_zh"]
        elif spk in ("bdl", "rms"):
            entries = tinfo["enroll_en"]
        else:
            entries = tinfo["refs_zh"]
        wav_paths = [str(_REPO_ROOT / e["wav"]) for e in entries]
        prof = extract_clone_profile_from_wavs(wav_paths, name=f"p1_{spk}", profile_id=f"p1_{spk}")
        out[spk] = (prof, enroll_lang)
    return out


def synthesize_p1_locked(*, run_synth: bool = True) -> Path:
    actual_sha = _sha256_file(XLING_V1_PATH)
    if actual_sha != XLING_V1_SHA256:
        raise RuntimeError(f"xling_v1.json SHA mismatch: {actual_sha} != {XLING_V1_SHA256}")

    xling_doc = json.loads(XLING_V1_PATH.read_text(encoding="utf-8"))
    p0_man = json.loads((P0_DIR / "manifest.json").read_text(encoding="utf-8"))
    P1_DIR.mkdir(parents=True, exist_ok=True)
    man_path = P1_DIR / "manifest.json"
    seam_diag_path = P1_DIR / "seam_diag.json"

    if not run_synth and man_path.is_file() and seam_diag_path.is_file():
        return man_path

    enrolled = _enroll_targets(xling_doc)
    new_items: list[dict[str, Any]] = []

    # 1. P1a on frozen sf_seam (30 mixed sentences, paired against seam_params=None)
    sf_p0_items = [it for it in p0_man["items"] if it["speaker"] == "sf" and it["pipeline"] == "s13_native"]
    seam_raw: dict[str, dict[str, Any]] = {
        "p0": {"lvl": [], "vlvl": [], "strict_vlvl": [], "f0": [], "mcd": [], "run_gaps": []},
        "p1a": {"lvl": [], "vlvl": [], "strict_vlvl": [], "f0": [], "mcd": [], "run_gaps": []},
    }
    for idx, src_it in enumerate(sf_p0_items):
        key = _strip_item_key(src_it)
        txt = str(src_it["text"])
        seed = 2026 + idx

        t0 = time.perf_counter()
        w_p1a, c_p1a, m_p1a = synthesize_multilingual_native(
            txt,
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=None,
            return_events=True,
            seed=seed,
            rms_target_db=-19.5,
        )
        elapsed = time.perf_counter() - t0
        dur_s = len(w_p1a) / float(SR)
        wav_path = P1_DIR / "wavs" / "s13_p1a" / "sf" / f"{key}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), w_p1a, SR, subtype="PCM_16")
        new_items.append(
            {
                "id": f"sf_s13_p1a_{key}",
                "wav": str(wav_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "lang": "mixed",
                "text": txt,
                "speaker": "sf",
                "kind": "synth",
                "pipeline": "s13_p1a",
                "duration_s": round(dur_s, 4),
                "rtf": round(elapsed / max(1e-6, dur_s), 4),
            }
        )

        # Controlled paired seam metrics on exact same seed (seam_params=None vs DEFAULT_SEAM_PARAMS)
        w_p0, c_p0, m_p0 = synthesize_multilingual_native(
            txt,
            seam_params=None,
            target_profile=None,
            return_events=True,
            seed=seed,
            rms_target_db=-19.5,
        )
        for tag, wav, ctrl, meta in (("p0", w_p0, c_p0, m_p0), ("p1a", w_p1a, c_p1a, m_p1a)):
            evs = meta["events"]
            sw_pairs = _extract_switches(evs)
            gap_db = _run_level_gap_db(ctrl, evs)
            if np.isfinite(gap_db):
                seam_raw[tag]["run_gaps"].append(float(gap_db))
            sm = seam_metrics(wav, SR, [t for t, _ in sw_pairs])
            for (_, b_fr), lv, f0, mcd in zip(
                sw_pairs,
                sm.get("level_jumps_db", []),
                sm.get("f0_jumps_st", []),
                sm.get("mcd_jumps_db", []),
            ):
                vL = int(np.sum(ctrl.voiced[max(0, b_fr - 12) : b_fr]))
                vR = int(np.sum(ctrl.voiced[b_fr : b_fr + 12]))
                seam_raw[tag]["lvl"].append(float(lv) if lv is not None and np.isfinite(lv) else None)
                seam_raw[tag]["f0"].append(float(f0) if f0 is not None and np.isfinite(f0) else None)
                seam_raw[tag]["vlvl"].append(
                    float(lv)
                    if (lv is not None and np.isfinite(lv) and f0 is not None and np.isfinite(f0))
                    else None
                )
                seam_raw[tag]["strict_vlvl"].append(
                    float(lv)
                    if (lv is not None and np.isfinite(lv) and f0 is not None and np.isfinite(f0) and vL >= 6 and vR >= 6)
                    else None
                )
                seam_raw[tag]["mcd"].append(float(mcd) if mcd is not None and np.isfinite(mcd) else None)

    # Non-switch invariance check on fixed_texts_zh + fixed_texts_en
    max_ns_wav_diff = 0.0
    max_ns_lsd_db = 0.0
    for idx, txt in enumerate(xling_doc["fixed_texts_zh"] + xling_doc["fixed_texts_en"]):
        w0, _, _ = synthesize_multilingual_native(txt, seam_params=None, seed=6100 + idx, rms_target_db=-19.5)
        w1, _, _ = synthesize_multilingual_native(txt, seam_params=DEFAULT_SEAM_PARAMS, seed=6100 + idx, rms_target_db=-19.5)
        max_ns_wav_diff = max(max_ns_wav_diff, float(np.max(np.abs(w0 - w1))))
        max_ns_lsd_db = max(max_ns_lsd_db, _mel_lsd_db(w0, w1))

    seam_diag_path.write_text(
        json.dumps(
            {
                "seam_raw": seam_raw,
                "nonswitch": {
                    "n_utterances": len(xling_doc["fixed_texts_zh"]) + len(xling_doc["fixed_texts_en"]),
                    "max_wav_diff": max_ns_wav_diff,
                    "max_mel_lsd_db": max_ns_lsd_db,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. P1b cross-lingual cloned utterances (120 items aligned 1-to-1 with p0 s13_clone)
    p0_clone_items = [it for it in p0_man["items"] if it["pipeline"] == "s13_clone"]
    for idx, src_it in enumerate(p0_clone_items):
        spk = str(src_it["speaker"])
        lang = str(src_it["lang"])
        key = _strip_item_key(src_it)
        txt = str(src_it["text"])
        tgt_prof, enroll_lang = enrolled[spk]
        seed = 2026 + idx

        t0 = time.perf_counter()
        wav, _, _ = synthesize_multilingual_native(
            txt,
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt_prof,
            clone_strength=0.90,
            xling_clone=True,
            target_enroll_lang=enroll_lang,
            seed=seed,
            rms_target_db=-19.5,
        )
        elapsed = time.perf_counter() - t0
        dur_s = len(wav) / float(SR)
        wav_path = P1_DIR / "wavs" / "s13_p1_xling" / spk / f"{key}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), wav, SR, subtype="PCM_16")
        new_items.append(
            {
                "id": f"{spk}_s13_p1_xling_{key}",
                "wav": str(wav_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "lang": lang,
                "text": txt,
                "speaker": spk,
                "kind": "synth",
                "pipeline": "s13_p1_xling",
                "duration_s": round(dur_s, 4),
                "rtf": round(elapsed / max(1e-6, dur_s), 4),
            }
        )

    man = {
        "schema": 1,
        "eval_set": "eval_sets/xling_v1.json",
        "eval_set_sha256": XLING_V1_SHA256,
        "references": p0_man["references"],
        "items": new_items,
    }
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[probe_p1_xling] Synthesized {len(new_items)} items -> {man_path}")
    return man_path


def run_judge(man_path: Path, judge_out: Path) -> None:
    env = os.environ.copy()
    env.update(EVAL_PYTHON_ENV)
    cmd = [
        sys.executable,
        "-B",
        str(_REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
        "--manifest",
        str(man_path),
        "--out",
        str(judge_out),
    ]
    subprocess.check_call(cmd, cwd=str(_REPO_ROOT), env=env)


def _summarize_seam(seam_diag: dict[str, Any], p0_sf_items: list[dict[str, Any]], p1_sf_items: list[dict[str, Any]]) -> dict[str, Any]:
    sr = seam_diag["seam_raw"]
    out: dict[str, Any] = {"nonswitch": seam_diag["nonswitch"]}

    def _agg_vec(vals: list[float | None]) -> tuple[float | None, float | None, int]:
        xs = [float(x) for x in vals if x is not None and np.isfinite(x)]
        if not xs:
            return None, None, 0
        return round(float(np.percentile(xs, 90)), 4), round(float(np.median(xs)), 4), len(xs)

    for tag in ("p0", "p1a"):
        lvl_p90, lvl_med, n_lvl = _agg_vec(sr[tag]["lvl"])
        vl_p90, vl_med, n_vl = _agg_vec(sr[tag]["vlvl"])
        svl_p90, svl_med, n_svl = _agg_vec(sr[tag]["strict_vlvl"])
        f0_p90, f0_med, n_f0 = _agg_vec(sr[tag]["f0"])
        mcd_p90, _, _ = _agg_vec(sr[tag]["mcd"])
        gaps = sr[tag]["run_gaps"]
        out[tag] = {
            "n_switches": n_lvl,
            "n_voiced_switches": n_vl,
            "n_strict_voiced_switches": n_svl,
            "seam_level_db_p90": lvl_p90,
            "voiced_level_db_p90": vl_p90,
            "voiced_level_db_med": vl_med,
            "strict_voiced_level_db_p90": svl_p90,
            "seam_f0_st_p90": f0_p90,
            "seam_f0_st_med": f0_med,
            "seam_mcd_p90": mcd_p90,
            "run_level_gap_mean_db": round(float(np.mean(gaps)), 4) if gaps else None,
            "run_level_gap_ci95": _bootstrap_mean_ci(gaps),
        }

    # Paired bootstrap CIs for P1a - P0 where both are finite
    def _paired_diff(k: str) -> dict[str, Any]:
        diffs = [
            float(b) - float(a)
            for a, b in zip(sr["p0"][k], sr["p1a"][k])
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
        ]
        return {
            "n": len(diffs),
            "mean_diff": round(float(np.mean(diffs)), 4) if diffs else None,
            "ci95": _bootstrap_mean_ci(diffs),
        }

    p0_cer_by_k = {_strip_item_key(x): x.get("asr_error") for x in p0_sf_items}
    p1_cer_by_k = {_strip_item_key(x): x.get("asr_error") for x in p1_sf_items}
    cer_diffs = [
        float(p1_cer_by_k[k]) - float(p0_cer_by_k[k])
        for k in p0_cer_by_k
        if k in p1_cer_by_k and p0_cer_by_k[k] is not None and p1_cer_by_k[k] is not None
    ]
    p0_sim_by_k = {_strip_item_key(x): x.get("spk_sim") for x in p0_sf_items}
    p1_sim_by_k = {_strip_item_key(x): x.get("spk_sim") for x in p1_sf_items}
    sim_diffs = [
        float(p1_sim_by_k[k]) - float(p0_sim_by_k[k])
        for k in p0_sim_by_k
        if k in p1_sim_by_k and p0_sim_by_k[k] is not None and p1_sim_by_k[k] is not None
    ]

    out["paired_diff_p1a_minus_p0"] = {
        "seam_f0_st": _paired_diff("f0"),
        "voiced_level_db": _paired_diff("vlvl"),
        "strict_voiced_level_db": _paired_diff("strict_vlvl"),
        "run_level_gap_db": _paired_diff("run_gaps"),
        "cer": {
            "p0_mean": round(float(np.mean([v for v in p0_cer_by_k.values() if v is not None])), 4),
            "p1a_mean": round(float(np.mean([v for v in p1_cer_by_k.values() if v is not None])), 4),
            "diff_mean": round(float(np.mean(cer_diffs)), 4) if cer_diffs else None,
            "ci95": _bootstrap_mean_ci(cer_diffs),
        },
        "spk_sim": {
            "p0_mean": round(float(np.mean([v for v in p0_sim_by_k.values() if v is not None])), 4),
            "p1a_mean": round(float(np.mean([v for v in p1_sim_by_k.values() if v is not None])), 4),
            "diff_mean": round(float(np.mean(sim_diffs)), 4) if sim_diffs else None,
            "ci95": _bootstrap_mean_ci(sim_diffs),
        },
    }
    return out


def build_summary() -> dict[str, Any]:
    p0_j = json.loads((P0_DIR / "judge.json").read_text(encoding="utf-8"))
    p1_j = json.loads((P1_DIR / "judge.json").read_text(encoding="utf-8"))
    seam_diag = json.loads((P1_DIR / "seam_diag.json").read_text(encoding="utf-8"))

    p0_sf = [x for x in p0_j["items"] if x["speaker"] == "sf" and x["pipeline"] == "s13_native"]
    p1_sf = [x for x in p1_j["items"] if x["speaker"] == "sf" and x["pipeline"] == "s13_p1a"]
    seam_summary = _summarize_seam(seam_diag, p0_sf, p1_sf)

    # Index P0 items by (pipeline, speaker, lang, key)
    p0_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    p0_grp: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for it in p0_j["items"]:
        k = _strip_item_key(it)
        p0_by_key[(it["pipeline"], it["speaker"], it["lang"], k)] = it
        p0_grp.setdefault((it["pipeline"], it["speaker"], it["lang"]), []).append(it)

    p1_grp: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for it in p1_j["items"]:
        if it["pipeline"] == "s13_p1_xling":
            p1_grp.setdefault((it["speaker"], it["lang"]), []).append(it)

    clone_groups: list[dict[str, Any]] = []
    ascend_en_sim_vs_s13: list[float] = []
    ascend_en_sim_vs_webui: list[float] = []
    xling_all_sim_vs_s13: list[float] = []
    xling_all_sim_vs_webui: list[float] = []
    xling_all_err_vs_s13: list[float] = []
    xling_all_err_vs_native: list[float] = []

    xling_pairs = {("ascend_17", "en"), ("ascend_2", "en"), ("bdl", "zh"), ("rms", "zh"), ("sparkle", "en")}

    for (spk, lang) in sorted(p1_grp.keys()):
        p1_items = p1_grp[(spk, lang)]
        sims = [float(x["spk_sim"]) for x in p1_items if x.get("spk_sim") is not None]
        errs = [float(x["asr_error"]) for x in p1_items if x.get("asr_error") is not None]
        sim_mean = float(np.mean(sims))

        nat_items = p0_grp.get(("s13_native", spk, lang), [])
        c0_items = p0_grp.get(("c0", spk, lang), [])
        s13_p0_items = p0_grp.get(("s13_clone", spk, lang), [])
        wb_p0_items = p0_grp.get(("webui", spk, lang), [])

        nat_sim = float(np.mean([float(x["spk_sim"]) for x in nat_items if x.get("spk_sim") is not None])) if nat_items else None
        nat_err = float(np.mean([float(x["asr_error"]) for x in nat_items if x.get("asr_error") is not None])) if nat_items else None
        c0_sim = float(np.mean([float(x["spk_sim"]) for x in c0_items if x.get("spk_sim") is not None])) if c0_items else None
        p0_sim = float(np.mean([float(x["spk_sim"]) for x in s13_p0_items if x.get("spk_sim") is not None])) if s13_p0_items else None
        p0_err = float(np.mean([float(x["asr_error"]) for x in s13_p0_items if x.get("asr_error") is not None])) if s13_p0_items else None
        wb_sim = float(np.mean([float(x["spk_sim"]) for x in wb_p0_items if x.get("spk_sim") is not None])) if wb_p0_items else None
        wb_err = float(np.mean([float(x["asr_error"]) for x in wb_p0_items if x.get("asr_error") is not None])) if wb_p0_items else None

        gap_closure = None
        if c0_sim is not None and nat_sim is not None and abs(c0_sim - nat_sim) > 1e-6:
            gap_closure = round((sim_mean - nat_sim) / (c0_sim - nat_sim), 4)

        p1_map = {_strip_item_key(x): x for x in p1_items}
        d_s13_sim, d_wb_sim, d_s13_err, d_nat_err = [], [], [], []
        for k, x1 in p1_map.items():
            k_nat = k[len(lang) + 1 :] if k.startswith(f"{lang}_") else k
            x0 = p0_by_key.get(("s13_clone", spk, lang, k))
            xw = p0_by_key.get(("webui", spk, lang, k))
            xn = p0_by_key.get(("s13_native", spk, lang, k)) or p0_by_key.get(("s13_native", spk, lang, k_nat))
            if x0 and x1.get("spk_sim") is not None and x0.get("spk_sim") is not None:
                d_s13_sim.append(float(x1["spk_sim"]) - float(x0["spk_sim"]))
            if xw and x1.get("spk_sim") is not None and xw.get("spk_sim") is not None:
                d_wb_sim.append(float(x1["spk_sim"]) - float(xw["spk_sim"]))
            if x0 and x1.get("asr_error") is not None and x0.get("asr_error") is not None:
                d_s13_err.append(float(x1["asr_error"]) - float(x0["asr_error"]))
            if xn and x1.get("asr_error") is not None and xn.get("asr_error") is not None:
                d_nat_err.append(float(x1["asr_error"]) - float(xn["asr_error"]))

        if (spk, lang) in (("ascend_17", "en"), ("ascend_2", "en")):
            ascend_en_sim_vs_s13.extend(d_s13_sim)
            ascend_en_sim_vs_webui.extend(d_wb_sim)
        if (spk, lang) in xling_pairs:
            xling_all_sim_vs_s13.extend(d_s13_sim)
            xling_all_sim_vs_webui.extend(d_wb_sim)
            xling_all_err_vs_s13.extend(d_s13_err)
            xling_all_err_vs_native.extend(d_nat_err)

        clone_groups.append(
            {
                "speaker": spk,
                "lang": lang,
                "is_cross_lingual": (spk, lang) in xling_pairs,
                "n": len(p1_items),
                "asr_metric": p1_items[0].get("asr_metric"),
                "p1_spk_sim_mean": round(sim_mean, 4),
                "p1_spk_sim_ci95": _bootstrap_mean_ci(sims),
                "p1_asr_error_mean": round(float(np.mean(errs)), 4) if errs else None,
                "p1_asr_error_ci95": _bootstrap_mean_ci(errs),
                "p1_gap_closure": gap_closure,
                "p0_s13_clone_spk_sim": round(p0_sim, 4) if p0_sim is not None else None,
                "p0_s13_clone_asr_error": round(p0_err, 4) if p0_err is not None else None,
                "p0_webui_spk_sim": round(wb_sim, 4) if wb_sim is not None else None,
                "p0_webui_asr_error": round(wb_err, 4) if wb_err is not None else None,
                "s13_native_spk_sim": round(nat_sim, 4) if nat_sim is not None else None,
                "s13_native_asr_error": round(nat_err, 4) if nat_err is not None else None,
                "c0_spk_sim": round(c0_sim, 4) if c0_sim is not None else None,
                "delta_sim_vs_s13_clone": round(float(np.mean(d_s13_sim)), 4) if d_s13_sim else None,
                "delta_sim_vs_s13_clone_ci95": _bootstrap_mean_ci(d_s13_sim),
                "delta_sim_vs_webui": round(float(np.mean(d_wb_sim)), 4) if d_wb_sim else None,
                "delta_sim_vs_webui_ci95": _bootstrap_mean_ci(d_wb_sim),
                "delta_err_vs_s13_native": round(float(np.mean(d_nat_err)), 4) if d_nat_err else None,
            }
        )

    pooled = {
        "ascend_zh_to_en": {
            "n": len(ascend_en_sim_vs_s13),
            "delta_sim_vs_s13_clone_mean": round(float(np.mean(ascend_en_sim_vs_s13)), 4),
            "delta_sim_vs_s13_clone_ci95": _bootstrap_mean_ci(ascend_en_sim_vs_s13),
            "delta_sim_vs_webui_mean": round(float(np.mean(ascend_en_sim_vs_webui)), 4),
            "delta_sim_vs_webui_ci95": _bootstrap_mean_ci(ascend_en_sim_vs_webui),
        },
        "all_xling_5_targets": {
            "n": len(xling_all_sim_vs_s13),
            "delta_sim_vs_s13_clone_mean": round(float(np.mean(xling_all_sim_vs_s13)), 4),
            "delta_sim_vs_s13_clone_ci95": _bootstrap_mean_ci(xling_all_sim_vs_s13),
            "delta_sim_vs_webui_mean": round(float(np.mean(xling_all_sim_vs_webui)), 4),
            "delta_sim_vs_webui_ci95": _bootstrap_mean_ci(xling_all_sim_vs_webui),
            "delta_err_vs_s13_clone_mean": round(float(np.mean(xling_all_err_vs_s13)), 4),
            "delta_err_vs_s13_clone_ci95": _bootstrap_mean_ci(xling_all_err_vs_s13),
            "delta_err_vs_s13_native_mean": round(float(np.mean(xling_all_err_vs_native)), 4),
            "delta_err_vs_s13_native_ci95": _bootstrap_mean_ci(xling_all_err_vs_native),
        },
    }

    summary = {
        "schema": 1,
        "eval_set": "eval_sets/xling_v1.json",
        "eval_set_sha256": XLING_V1_SHA256,
        "n_p1_items": len(p1_j["items"]),
        "p1a_seam": seam_summary,
        "p1b_groups": clone_groups,
        "p1b_pooled": pooled,
    }
    out_path = P1_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked P1 evaluation on xling_v1.json")
    parser.add_argument("--skip-synth", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    man_path = synthesize_p1_locked(run_synth=not args.skip_synth)
    judge_out = P1_DIR / "judge.json"
    if not args.skip_judge or not judge_out.is_file():
        run_judge(man_path, judge_out)
    summary = build_summary()
    print("\n=== P1a Seam Summary ===")
    print(json.dumps(summary["p1a_seam"], ensure_ascii=False, indent=2))
    print("\n=== P1b Clone Groups ===")
    for g in summary["p1b_groups"]:
        print(
            f"{g['speaker']:9s} {g['lang']} | p1={g['p1_spk_sim_mean']:.4f} "
            f"(p0_s13={g['p0_s13_clone_spk_sim']}, webui={g['p0_webui_spk_sim']}, gc={g['p1_gap_closure']}) "
            f"| d_s13={g['delta_sim_vs_s13_clone']:+.4f} {g['delta_sim_vs_s13_clone_ci95']} "
            f"| err={g['p1_asr_error_mean']:.4f} (nat={g['s13_native_asr_error']})"
        )
    print("\n=== P1b Pooled ===")
    print(json.dumps(summary["p1b_pooled"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
