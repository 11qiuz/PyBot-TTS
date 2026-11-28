"""Anti-saturation forensic benchmark for Male + Universal Voice Cloning.

Measures physical & perceptual attributes that stay unsaturated even when
mean LTAS / F0-median / 5-way speaker-ID saturate:
  1. LPC-24 formant bandwidths B1..B4 (Hz) & B2..B4 MAE vs target's dry WAVs
  2. 4096-pt narrowband 0-1 kHz Harmonic-to-Interharmonic Ratio (HIR, dB)
  3. 4096-pt 1-2 kHz spectral peak-to-valley contrast (p90 - p25, dB)
  4. Voiced true-harmonic temporal spectral flux ratio (syn / ref)
  5. Upper F0 p90 overshoot (semitones vs target p90)
  6. Same-text DTW Mel-LSD / MCD / MCD-CMN (on text-matched pairs: Welt Clip 1 & BDL)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.fft import rfft, rfftfreq

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.clone.lsf_ops import env_to_lpc  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_melcd import (  # noqa: E402
    MANIFEST_PATH,
    _active_slice,
    _read_wav,
    _rms_norm,
    evaluate_utterance,
)
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env  # noqa: E402
from pybot_webui.engine import LarynxStudioEngine  # noqa: E402

OUT_PATH = Path(__file__).parent / "clone_forensics_report.json"

_ZH_PROBE_TEXT = (
    "今天天气真好，微风吹过树梢，适合出门散步。"
    "无论高音女声还是低沉男声，都可以灵活调控与平滑切换。"
)
_WELT_CLIP1_TEXT = "你好，我是瓦尔特·杨。遇到任何困难，欢迎随时来找我。"
_SPARKLE_PROBE_TEXT = (
    "有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。"
    "我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。"
)


def adjacent_voiced_flux(env: np.ndarray, voiced: np.ndarray) -> float:
    """Median log-envelope change between consecutive voiced frames."""
    adjacent = voiced[:-1] & voiced[1:]
    if not np.any(adjacent):
        raise ValueError("Insufficient consecutive voiced frames for spectral flux")
    delta = env[1:][adjacent] - env[:-1][adjacent]
    return float(np.median(np.sqrt(np.mean(delta ** 2, axis=1))))


def measure_physical_forensics(wav: np.ndarray, *, sr: int = SR) -> dict[str, Any]:
    """Extract unsaturated physical timbre, excitation & prosody metrics from a 24 kHz waveform."""
    x = np.asarray(wav, dtype=np.float64)
    env, f0, voi, _ = analyze_true_harmonic_env(x, sr=sr, hop=HOP, n_fft=N_FFT, bap_scale=1.0)
    vm = voi & (f0 > 45.0)
    if int(np.count_nonzero(vm)) < 12:
        raise ValueError("Insufficient voiced frames for forensic measurement")

    # 1. LPC-24 complex pole formant bandwidths B1..B4
    envs_v = env[vm]
    step = max(1, len(envs_v) // 160)
    a_lpc, _ = env_to_lpc(envs_v[::step], order=24, n_fft=N_FFT)
    b1s, b2s, b3s, b4s = [], [], [], []
    f1s, f2s, f3s, f4s = [], [], [], []
    for row in a_lpc:
        rts = np.roots(row)
        rts = rts[np.imag(rts) > 1e-5]
        hz = np.angle(rts) * (sr / (2.0 * math.pi))
        bw = -np.log(np.clip(np.abs(rts), 1e-6, 0.9999)) * (sr / math.pi)
        good = (hz > 180.0) & (hz < 5200.0) & (bw < 800.0)
        hz, bw = hz[good], bw[good]
        for lo, hi, fl, bl in (
            (220.0, 950.0, f1s, b1s),
            (850.0, 2400.0, f2s, b2s),
            (2000.0, 3400.0, f3s, b3s),
            (3100.0, 4800.0, f4s, b4s),
        ):
            m = (hz >= lo) & (hz < hi)
            if np.any(m):
                j = int(np.argmin(bw[m]))
                fl.append(float(hz[m][j]))
                bl.append(float(bw[m][j]))

    # 2 & 3. 4096-pt narrowband 0-1 kHz HIR and 1-2 kHz spectral peak-to-valley contrast
    nfft = 4096
    win = np.hanning(nfft)
    freqs = rfftfreq(nfft, 1.0 / sr)
    m_1_2k = (freqs >= 1000.0) & (freqs < 2000.0)
    hirs_0_1k: list[float] = []
    p90_p25_1_2k: list[float] = []
    v_idx = np.where(vm)[0][:: max(1, int(np.count_nonzero(vm)) // 80)]
    for fi in v_idx:
        c = int(fi) * HOP
        if c - nfft // 2 < 0 or c + nfft // 2 > len(x):
            continue
        db = 20.0 * np.log10(np.maximum(np.abs(rfft(x[c - nfft // 2 : c + nfft // 2] * win)), 1e-9))
        f0i = float(f0[fi])
        k_hi = max(2, int(1000.0 / f0i))
        vals: list[float] = []
        for k in range(1, k_hi):
            mp = (freqs >= k * f0i - 0.18 * f0i) & (freqs <= k * f0i + 0.18 * f0i)
            mv = (freqs >= (k + 0.5) * f0i - 0.18 * f0i) & (freqs <= (k + 0.5) * f0i + 0.18 * f0i)
            if np.any(mp) and np.any(mv):
                vals.append(float(np.max(db[mp]) - np.min(db[mv])))
        if vals:
            hirs_0_1k.append(float(np.median(vals)))
        p90_p25_1_2k.append(float(np.percentile(db[m_1_2k], 90) - np.percentile(db[m_1_2k], 25)))

    # 4. Frame-to-frame spectral flux on voiced true-harmonic log_env
    flux = adjacent_voiced_flux(env, vm)

    # 5. F0 distribution
    f0_v = f0[vm]
    return {
        "f1_4_hz": [round(float(np.median(z)), 0) if z else 0.0 for z in (f1s, f2s, f3s, f4s)],
        "b1_4_hz": [round(float(np.median(z)), 1) if z else 0.0 for z in (b1s, b2s, b3s, b4s)],
        "hir_0_1k_db": round(float(np.median(hirs_0_1k)) if hirs_0_1k else 0.0, 2),
        "p90_p25_1_2k_db": round(float(np.median(p90_p25_1_2k)) if p90_p25_1_2k else 0.0, 2),
        "flux": round(flux, 4),
        "f0_p10_hz": round(float(np.percentile(f0_v, 10)), 1),
        "f0_p50_hz": round(float(np.percentile(f0_v, 50)), 1),
        "f0_p90_hz": round(float(np.percentile(f0_v, 90)), 1),
    }


def _load_concat_active(paths: list[Path]) -> np.ndarray:
    chunks = [_active_slice(_read_wav(p), None, None) for p in paths]
    return _rms_norm(np.concatenate(chunks), target_dbfs=-20.0)


def _compare_pair(
    name: str,
    gender: str,
    syn: np.ndarray,
    ref: np.ndarray,
    *,
    same_text: bool,
    rtf: float,
) -> dict[str, Any]:
    ms = measure_physical_forensics(syn, sr=SR)
    mr = measure_physical_forensics(ref, sr=SR)
    b234_err = float(np.mean([abs(ms["b1_4_hz"][k] - mr["b1_4_hz"][k]) for k in (1, 2, 3)]))
    hir_err = abs(ms["hir_0_1k_db"] - mr["hir_0_1k_db"])
    p12_ratio = ms["p90_p25_1_2k_db"] / max(1e-6, mr["p90_p25_1_2k_db"])
    flux_ratio = ms["flux"] / max(1e-6, mr["flux"])
    f0_p90_err_st = abs(12.0 * math.log2(max(1.0, ms["f0_p90_hz"]) / max(1.0, mr["f0_p90_hz"])))
    row: dict[str, Any] = {
        "name": name,
        "gender": gender,
        "same_text": same_text,
        "rtf": round(rtf, 4),
        "ref": mr,
        "syn": ms,
        "b234_err_hz": round(b234_err, 1),
        "hir_0_1k_err_db": round(hir_err, 2),
        "p12_ratio": round(p12_ratio, 3),
        "flux_ratio": round(flux_ratio, 3),
        "f0_p90_err_st": round(f0_p90_err_st, 2),
    }
    if same_text:
        ev = evaluate_utterance(_rms_norm(syn, target_dbfs=-20.0), _rms_norm(ref, target_dbfs=-20.0), rtf=rtf, sr=SR)
        row["same_text_dtw"] = {
            "mel_lsd_db": ev["mel_lsd_db"],
            "mcd_db": ev["mcd_db"],
            "mcd_cmn_db": ev["mcd_cmn_db"],
            "f0_mae_st": ev["f0_mae_st"],
        }
    return row


def run(ceiling: str | None = None, *, output_dir: Path = OUT_PATH.parent) -> dict[str, Any]:
    ceiling = os.environ.get("PYBOT_CEILING", "release") if ceiling is None else ceiling
    if ceiling not in ("baseline", "v8", "release"):
        raise ValueError(f"Expected baseline, v8, or release, got {ceiling!r}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    def probe(name: str, gender: str, text: str, prompts: list[Path], refs: list[Path],
              *, same_text: bool, seed: int, strength: float, speed: float = 1.0) -> dict[str, Any]:
        if not prompts or not refs or not set(prompts).isdisjoint(refs):
            raise ValueError(f"Missing or overlapping prompt/reference clips for {name}")
        profile = eng.extract_and_save_clone_profile(
            name, [p.read_bytes() for p in prompts], profile_id=f"forensics_{name}", save_to_disk=False,
        )
        rec = eng.synthesize_segment(
            text, {"clone_profile_id": profile.profile_id, "imitation_strength": strength,
                   "speed": speed, "seed": seed},
            clip_id=name, clone_ceiling=ceiling,
        )
        row = _compare_pair(name, gender, rec.samples, _load_concat_active(refs), same_text=same_text, rtf=rec.rtf)
        row.update(prompt_files=[p.name for p in prompts], reference_files=[p.name for p in refs])
        return row

    rows: list[dict[str, Any]] = []

    demo_dir = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual"
    welt_dir = demo_dir / "welt_demo" / "ref_wav"
    rows.append(probe("welt_clip1", "M", _WELT_CLIP1_TEXT,
                      [welt_dir / f"VO_ZH_Archive_Welt_{i}.wav" for i in (2, 3, 4)],
                      [welt_dir / "VO_ZH_Archive_Welt_1.wav"],
                      same_text=True, seed=42, strength=0.92, speed=0.92))

    # 2 & 3. Mandarin benchmark males SSB0073 & SSB0139 (3-shot prompt -> heldout 7 clips)
    zh_utts = manifest["mandarin"]["utterances"]
    for idx_s, spk in enumerate(("SSB0073", "SSB0139")):
        spk_rows = sorted([u for u in zh_utts if u["speaker"] == spk], key=lambda u: u["id"])
        prompts = [REPO_ROOT / "legacy" / u["path"] for u in spk_rows[:3]]
        heldout = [REPO_ROOT / "legacy" / u["path"] for u in spk_rows[3:10]]
        rows.append(probe(f"{spk.lower()}_m", "M", _ZH_PROBE_TEXT, prompts, heldout,
                          same_text=False, seed=100 + idx_s, strength=0.92))

    # 4. English benchmark male BDL (3-shot prompt -> heldout same-text bdl_0003)
    en_bdl = sorted([u for u in manifest["english"]["utterances"] if u["speaker"] == "bdl" and u.get("text")], key=lambda u: u["id"])
    bdl_prompts = [REPO_ROOT / "legacy" / u["path"] for u in en_bdl[:3]]
    bdl_tgt = en_bdl[3]
    rows.append(probe("bdl_en_m", "M", bdl_tgt["text"], bdl_prompts, [REPO_ROOT / "legacy" / bdl_tgt["path"]],
                      same_text=True, seed=200, strength=0.90))

    # 5. Sparkle female regression guard (280 Hz)
    sparkle_dir = demo_dir / "sparkle_demo" / "ref_wav"
    rows.append(probe("sparkle_f", "F", _SPARKLE_PROBE_TEXT,
                      [sparkle_dir / f"VO_ZH_Archive_Sparkle_{i}.wav" for i in (2, 3, 4)],
                      [sparkle_dir / f"VO_ZH_Archive_Sparkle_{i}.wav" for i in (1, 6, 10)],
                      same_text=False, seed=300, strength=0.90))

    male_rows = [r for r in rows if r["gender"] == "M"]
    male_summary = {
        "n_males": len(male_rows),
        "b234_err_hz_mean": round(float(np.mean([r["b234_err_hz"] for r in male_rows])), 1),
        "hir_0_1k_err_db_mean": round(float(np.mean([r["hir_0_1k_err_db"] for r in male_rows])), 2),
        "p12_ratio_mean": round(float(np.mean([r["p12_ratio"] for r in male_rows])), 3),
        "flux_ratio_mean": round(float(np.mean([r["flux_ratio"] for r in male_rows])), 3),
        "f0_p90_err_st_mean": round(float(np.mean([r["f0_p90_err_st"] for r in male_rows])), 2),
        "rtf_mean": round(float(np.mean([r["rtf"] for r in male_rows])), 4),
    }
    doc = {"protocol": 2, "ceiling": ceiling, "male_summary": male_summary, "rows": rows}
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = OUT_PATH.name if ceiling == "release" else f"clone_forensics_{ceiling}.json"
    (output_dir / filename).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"=== FORENSICS ({ceiling}) | Male-4 Summary: {json.dumps(male_summary)} ===")
    for r in rows:
        dtw = r.get("same_text_dtw", {})
        dtw_s = f" | mcd={dtw['mcd_db']:.2f} cmn={dtw['mcd_cmn_db']:.2f} lsd={dtw['mel_lsd_db']:.3f}" if dtw else ""
        print(
            f"{r['name']:10s} ({r['gender']}) | B234_err={r['b234_err_hz']:5.1f}Hz "
            f"(syn={r['syn']['b1_4_hz']} vs ref={r['ref']['b1_4_hz']}) | "
            f"HIR01={r['syn']['hir_0_1k_db']:4.1f}/{r['ref']['hir_0_1k_db']:4.1f}dB | "
            f"p12={r['syn']['p90_p25_1_2k_db']:4.1f}/{r['ref']['p90_p25_1_2k_db']:4.1f} | "
            f"flux_r={r['flux_ratio']:.3f} | "
            f"p90={r['syn']['f0_p90_hz']:5.1f}/{r['ref']['f0_p90_hz']:5.1f}Hz ({r['f0_p90_err_st']:.2f}st)"
            f"{dtw_s}"
        )
    return doc


if __name__ == "__main__":
    run()
