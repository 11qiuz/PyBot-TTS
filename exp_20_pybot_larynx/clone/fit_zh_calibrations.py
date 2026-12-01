"""Fit & evaluate zero-leakage Mandarin output calibrations against same-utt C0 ceilings.

Subcommands:
  --fit-male-base  Fit ``native_zh_male_calibration.npz`` on 140 Neuvillette train utts,
                   select hyperparameters on 20 separate train utts, and evaluate ONCE
                   on the strict 19 zero-overlap ``held20`` sentences vs ``C0``.
  --fit-welt       Rebuild ``hsr_welt_zh.json`` strictly from ``enroll (52)``, fit
                   ``hsr_welt_zh_cal.npz`` on ``enroll``, tune on ``dev (8)``, and
                   evaluate ONCE on ``test (15)`` directly against ``Welt C0``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import assemble
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile_from_wavs,
    load_base_male_speaker_profile,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.zh_output_calibration import (
    ZhCalibrationConfig,
    ZhOutputCalibrator,
    prepare_training_example,
)
from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.clone.build_welt_tier3_v2_ab import buzz_measures
from exp_v5_eval.metrics import compute_spectral_distances
from pybot_webui import engine
from pybot_webui.presets import VoiceParams

NEU_DIR = EXP_DIR / "crossling_data" / "zh_male_neuvillette"
NEU_MANIFEST = NEU_DIR / "manifest_neuvillette.json"
NEU_ALIGN = NEU_DIR / "alignments_neuvillette_refined.json"

WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
WELT_PROFILE_PATH = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_welt_zh.json"
WELT_CAL_PATH = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_welt_zh_cal.npz"
MALE_CAL_PATH = EXP_DIR / "acoustics" / "native_zh_male_calibration.npz"
REPORT_PATH = EXP_DIR / "samples" / "zh_calibration_c0_report.json"


def _bz(wav: np.ndarray) -> float:
    bm = buzz_measures(_rms_norm(wav, -20.0))
    return float(max(0.0, float(bm["rho_mid"]) - 0.50) + max(0.0, float(bm["rho_high"]) - 0.35))


def _sanitize_text(txt: str) -> str:
    return re.sub(r"[…—]+", "，", txt).strip("，")


def _capture_uncal(
    studio: engine.LarynxStudioEngine,
    text: str,
    params: VoiceParams,
    uid: str,
    *,
    force_male_base: bool = False,
    force_female_base: bool = False,
) -> tuple[Any, Any, dict[str, Any], list[SyllableSpan], np.ndarray]:
    saved_male_kb = studio._kb_male
    saved_kb = studio._kb
    saved_coh = studio._coh_phasor
    if force_female_base:
        studio._kb_male = None
    elif force_male_base and studio._kb_male is not None:
        studio._kb = studio._kb_male
        studio._coh_phasor = studio._coh_phasor_male

    captured: list[tuple[Any, dict[str, Any]]] = []
    span_holder: list[list[SyllableSpan]] = []
    orig_build = engine.build_utterance_control

    def tap_build(*args: Any, **kwargs: Any) -> Any:
        zs = kwargs.get("zh_spans")
        res = orig_build(*args, **kwargs)
        if isinstance(zs, list):
            span_holder.append(list(zs))
        return res

    def tap_voc(control: Any, **kwargs: Any) -> np.ndarray:
        captured.append((control.copy(), kwargs))
        return synthesize_larynx_v2(control, **kwargs)

    try:
        with patch.object(engine, "build_utterance_control", tap_build), patch.object(
            engine, "synthesize_larynx_v2", tap_voc
        ):
            clip = studio.synthesize_segment(
                text, params, clip_id=uid, apply_zh_calibration=False
            )
    finally:
        studio._kb_male = saved_male_kb
        studio._kb = saved_kb
        studio._coh_phasor = saved_coh

    assert len(captured) == 1 and len(span_holder) == 1
    ctrl, kw = captured[0]
    return clip, ctrl, kw, span_holder[0], clip.samples


def _score_dev_candidates(
    prepared: list[Any],
    dev_captured: list[tuple[Any, dict[str, Any], list[SyllableSpan], np.ndarray, np.ndarray]],
    *,
    configs: list[tuple[ZhCalibrationConfig, tuple[tuple[float, float, float], ...]]],
    speaker_id: str,
    cal_scale: float = 1.0,
) -> tuple[ZhOutputCalibrator, list[dict[str, Any]]]:
    leaderboard: list[dict[str, Any]] = []
    candidates: list[tuple[float, dict[str, Any], ZhOutputCalibrator, list[np.ndarray]]] = []

    for c_idx, (cfg, strength_grid) in enumerate(configs, 1):
        base_cal = ZhOutputCalibrator.fit_from_prepared(
            prepared,
            config=cfg,
            env_strength=1.0,
            level_strength=0.0,
            bap_strength=0.0,
            n_fft=dev_captured[0][0].n_fft,
            sr=SR,
            speaker_id=speaker_id,
        )
        for env_s, lvl_s, bap_s in strength_grid:
            lsds, mcds, wavs = [], [], []
            for ctrl, kw, spans, ref_act, orig_samples in dev_captured:
                c_mod = base_cal.apply(
                    ctrl,
                    spans,
                    env_strength=env_s,
                    level_strength=lvl_s,
                    bap_strength=bap_s,
                    scale=cal_scale,
                )
                wav_raw = synthesize_larynx_v2(c_mod, **kw)
                act_w = _rms_norm(_active_slice(wav_raw, None, None), -20.0)
                sd = compute_spectral_distances(ref_act, act_w, sr=SR)
                lsds.append(float(sd["mel_lsd_db"]))
                mcds.append(float(sd["mcd_cmn_db"]))
                wavs.append(act_w)
            mean_lsd = float(np.mean(lsds))
            mean_mcd = float(np.mean(mcds))
            rec = {
                "mode": cfg.mode,
                "lam_scale": cfg.lam_scale,
                "phone_lam_scale": cfg.phone_lam_scale,
                "env_s": env_s,
                "lvl_s": lvl_s,
                "bap_s": bap_s,
                "dev_mel_lsd": round(mean_lsd, 4),
                "dev_mcd_cmn": round(mean_mcd, 4),
                "dev_max_bz": None,
            }
            cal_obj = ZhOutputCalibrator(
                models=base_cal.models,
                config=cfg,
                env_strength=env_s,
                level_strength=lvl_s,
                bap_strength=bap_s,
                n_fft=base_cal.n_fft,
                sr=SR,
                speaker_id=speaker_id,
                n_enroll=len(prepared),
            )
            candidates.append((mean_lsd, rec, cal_obj, wavs))
            print(
                f"  [dev {c_idx}/{len(configs)}] {cfg.mode} lam={cfg.lam_scale} s=({env_s},{lvl_s},{bap_s}) -> Mel-LSD={mean_lsd:.3f} dB MCD={mean_mcd:.2f}",
                flush=True,
            )

    candidates.sort(key=lambda t: t[0])
    best_cal: ZhOutputCalibrator | None = None
    for rank, (_lsd, rec, cal_obj, wavs) in enumerate(candidates):
        if rank < 4:
            max_bz = float(max(_bz(w) for w in wavs))
            rec["dev_max_bz"] = round(max_bz, 4)
            if best_cal is None and max_bz <= 0.12:
                best_cal = cal_obj
        leaderboard.append(rec)

    assert best_cal is not None, f"Top candidates exceeded bz <= 0.12: {[r['dev_max_bz'] for r in leaderboard[:4]]}"
    return best_cal, leaderboard


def fit_male_base(studio: engine.LarynxStudioEngine, n_train_fit: int = 140) -> dict[str, Any]:
    print("\n=== [1] FITTING NATIVE MALE BASE CALIBRATION ===", flush=True)
    t0 = time.perf_counter()
    manifest = json.loads(NEU_MANIFEST.read_text(encoding="utf-8"))
    align_doc = json.loads(NEU_ALIGN.read_text(encoding="utf-8"))
    meta_by_id = {u["id"]: u for u in manifest["utterances"]}
    held_ids = sorted(align_doc["held20_ids"])
    train_ids = sorted(u for u in align_doc["zh_train"] if u in meta_by_id)
    train_texts = {meta_by_id[u]["text"] for u in train_ids}

    # Stratified pick of 140 fit + 20 dev strictly inside zh_train (zero held20 overlap)
    by_len = sorted(train_ids, key=lambda uid: (len(meta_by_id[uid]["text"]), uid))
    dev_idxs = set(np.linspace(10, len(by_len) - 10, 20, dtype=int).tolist())
    dev_ids = [by_len[i] for i in sorted(dev_idxs)]
    pool_ids = [by_len[i] for i in range(len(by_len)) if i not in dev_idxs]
    fit_pick = [pool_ids[i] for i in np.linspace(0, len(pool_ids) - 1, n_train_fit, dtype=int).tolist()]

    print(f"[male-base] capturing uncal fit={len(fit_pick)}, dev={len(dev_ids)}...", flush=True)
    prepared = []
    for i, uid in enumerate(fit_pick, 1):
        m = meta_by_id[uid]
        txt = _sanitize_text(m["punct_text"])
        vp = VoiceParams(seed=3100 + i)
        _clip, ctrl, _kw, spans, samples = _capture_uncal(studio, txt, vp, f"mfit_{i}", force_male_base=True)
        ref_raw, _ = sf.read(m["path"], dtype="float64")
        ref_act = _rms_norm(_active_slice(ref_raw, None, None), -20.0)
        # Keep active reference aligned via full wav or trimmed wav cleanly
        prepared.append(prepare_training_example(ctrl, samples, spans, ref_raw, objective="output", n_cep=64, sr=SR))
        if i % 40 == 0:
            print(f"  prepared {i}/{len(fit_pick)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    dev_cap = []
    for i, uid in enumerate(dev_ids):
        m = meta_by_id[uid]
        txt = _sanitize_text(m["punct_text"])
        vp = VoiceParams(seed=4100 + i)
        _clip, ctrl, kw, spans, samples = _capture_uncal(studio, txt, vp, f"mdev_{i}", force_male_base=True)
        ref_raw, _ = sf.read(m["path"], dtype="float64")
        ref_act = _rms_norm(_active_slice(ref_raw, None, None), -20.0)
        dev_cap.append((ctrl, kw, spans, ref_act, samples))

    configs: list[tuple[ZhCalibrationConfig, tuple[tuple[float, float, float], ...]]] = []
    s_grid = ((0.85, 0.0, 0.0), (1.0, 0.40, 0.0), (1.0, 0.45, 0.30))
    for mode in ("state", "joint"):
        for lam in (0.004, 0.018):
            configs.append((ZhCalibrationConfig(mode=mode, n_centers=96, lam_scale=lam, phone_lam_scale=lam * 4.5, n_cep=64), s_grid))

    best_cal, lb = _score_dev_candidates(prepared, dev_cap, configs=configs, speaker_id="zh_male_neuvillette", cal_scale=1.0)
    print(f"[male-base] best dev candidate: {lb[0]}", flush=True)
    best_cal.save(MALE_CAL_PATH)
    studio.clear_zh_calibrator_cache()

    # Official held20 evaluation (both full 20 and strict 19 zero-text-overlap)
    saved_kb, saved_coh = studio._kb, studio._coh_phasor
    studio._kb = studio._kb_male
    studio._coh_phasor = studio._coh_phasor_male
    rows = []
    try:
        for i, uid in enumerate(held_ids):
            m = meta_by_id[uid]
            txt = _sanitize_text(m["punct_text"])
            ov = m["text"] in train_texts
            ref_raw, _ = sf.read(m["path"], dtype="float64")
            ref_act = _rms_norm(_active_slice(ref_raw, None, None), -20.0)

            vp = VoiceParams()
            # Measure raw (uncalibrated), calibrated (default engine path), and C0
            c_raw = studio.synthesize_segment(txt, vp, clip_id=f"hraw_{i}", apply_zh_calibration=False)
            c_cal = studio.synthesize_segment(txt, vp, clip_id=f"hcal_{i}", apply_zh_calibration=True)
            # C0 oracle on same heldout utterance
            cap = []
            with patch.object(engine, "synthesize_larynx_v2", lambda ctrl, **kw: (cap.append((ctrl.copy(), kw)), synthesize_larynx_v2(ctrl, **kw))[1]):
                studio.synthesize_segment(txt, vp, clip_id=f"hc0_{i}", apply_zh_calibration=False)
            controls, _ = assemble(c_raw.samples, cap[0][0], ref_act)
            c0_kw = {**cap[0][1], "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
            w_c0 = _rms_norm(synthesize_larynx_v2(controls["c0"], **c0_kw), -20.0)

            w_raw = _rms_norm(_active_slice(c_raw.samples, None, None), -20.0)
            w_cal = _rms_norm(_active_slice(c_cal.samples, None, None), -20.0)
            sd_raw = compute_spectral_distances(ref_act, w_raw, sr=SR)
            sd_cal = compute_spectral_distances(ref_act, w_cal, sr=SR)
            sd_c0 = compute_spectral_distances(ref_act, w_c0, sr=SR)
            sd_vs_c0_raw = compute_spectral_distances(w_c0, w_raw, sr=SR)
            sd_vs_c0_cal = compute_spectral_distances(w_c0, w_cal, sr=SR)
            rows.append({
                "uid": uid,
                "overlap": ov,
                "raw_lsd": float(sd_raw["mel_lsd_db"]),
                "cal_lsd": float(sd_cal["mel_lsd_db"]),
                "c0_lsd": float(sd_c0["mel_lsd_db"]),
                "raw_mcd": float(sd_raw["mcd_cmn_db"]),
                "cal_mcd": float(sd_cal["mcd_cmn_db"]),
                "raw_vs_c0": float(sd_vs_c0_raw["mel_lsd_db"]),
                "cal_vs_c0": float(sd_vs_c0_cal["mel_lsd_db"]),
                "cal_bz": round(_bz(w_cal), 4),
            })
    finally:
        studio._kb = saved_kb
        studio._coh_phasor = saved_coh

    strict = [r for r in rows if not r["overlap"]]
    summary = {
        "best_dev": lb[0],
        "held20_all": {
            "n": len(rows),
            "raw_mel_lsd": round(float(np.mean([r["raw_lsd"] for r in rows])), 3),
            "cal_mel_lsd": round(float(np.mean([r["cal_lsd"] for r in rows])), 3),
            "c0_mel_lsd": round(float(np.mean([r["c0_lsd"] for r in rows])), 3),
            "raw_mcd": round(float(np.mean([r["raw_mcd"] for r in rows])), 3),
            "cal_mcd": round(float(np.mean([r["cal_mcd"] for r in rows])), 3),
            "improved": sum(1 for r in rows if r["cal_lsd"] < r["raw_lsd"]),
            "max_bz": round(float(max(r["cal_bz"] for r in rows)), 4),
        },
        "held19_strict": {
            "n": len(strict),
            "raw_mel_lsd": round(float(np.mean([r["raw_lsd"] for r in strict])), 3),
            "cal_mel_lsd": round(float(np.mean([r["cal_lsd"] for r in strict])), 3),
            "c0_mel_lsd": round(float(np.mean([r["c0_lsd"] for r in strict])), 3),
            "raw_mcd": round(float(np.mean([r["raw_mcd"] for r in strict])), 3),
            "cal_mcd": round(float(np.mean([r["cal_mcd"] for r in strict])), 3),
            "raw_vs_c0_lsd": round(float(np.mean([r["raw_vs_c0"] for r in strict])), 3),
            "cal_vs_c0_lsd": round(float(np.mean([r["cal_vs_c0"] for r in strict])), 3),
            "improved": sum(1 for r in strict if r["cal_lsd"] < r["raw_lsd"]),
            "max_bz": round(float(max(r["cal_bz"] for r in strict)), 4),
        },
    }
    print("[male-base held result]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def fit_welt(studio: engine.LarynxStudioEngine) -> dict[str, Any]:
    print("\n=== [2] REBUILDING ZERO-LEAKAGE hsr_welt_zh.json & FITTING WELT CALIBRATION ===", flush=True)
    t0 = time.perf_counter()
    wman = json.loads(WELT_MANIFEST.read_text(encoding="utf-8"))
    enroll = wman["enroll"]
    dev = wman["dev"]
    test = wman["test"]

    # Rebuild hsr_welt_zh.json strictly from enroll WAVs ONLY (zero dev/test leakage!)
    enroll_wavs = [Path(u["path"]) for u in enroll]
    prof_w = extract_clone_profile_from_wavs(
        enroll_wavs,
        name="瓦尔特·杨 (Studio Enroll 52)",
        profile_id="hsr_welt_zh",
    )
    WELT_PROFILE_PATH.write_text(prof_w.to_json(), encoding="utf-8")
    with studio._clone_lock:
        studio._clone_profiles["hsr_welt_zh"] = prof_w
    studio.clear_zh_calibrator_cache()
    print(f"[welt] rebuilt profile hsr_welt_zh from {len(enroll_wavs)} enroll clips (f0={prof_w.f0_median_hz}Hz, rate={prof_w.syllable_rate_hz}Hz)", flush=True)

    def _welt_vp(seed: int) -> VoiceParams:
        return VoiceParams(
            preset_id="female_std",
            clone_profile_id="hsr_welt_zh",
            imitation_strength=0.95,
            clone_f0=True,
            clone_rate=True,
            emotion_mode="auto",
            auto_breath=True,
            seed=seed,
            target_dbfs=-20.0,
        )

    print(f"[welt] capturing uncal Tier3v3 on enroll={len(enroll)}, dev={len(dev)}...", flush=True)
    prepared = []
    for i, u in enumerate(enroll, 1):
        vp = _welt_vp(123)
        _clip, ctrl, _kw, spans, samples = _capture_uncal(studio, u["punct_text"], vp, f"wfit_{i}")
        ref_raw, _ = sf.read(u["path"], dtype="float64")
        prepared.append(prepare_training_example(ctrl, samples, spans, ref_raw, objective="output", n_cep=64, sr=SR))
        if i % 20 == 0 or i == len(enroll):
            print(f"  prepared {i}/{len(enroll)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    dev_cap = []
    for i, u in enumerate(dev):
        vp = _welt_vp(123)
        _clip, ctrl, kw, spans, samples = _capture_uncal(studio, u["punct_text"], vp, f"wdev_{i}")
        ref_raw, _ = sf.read(u["path"], dtype="float64")
        ref_act = _rms_norm(_active_slice(ref_raw, None, None), -20.0)
        dev_cap.append((ctrl, kw, spans, ref_act, samples))

    configs: list[tuple[ZhCalibrationConfig, tuple[tuple[float, float, float], ...]]] = []
    s_grid = ((0.85, 0.0, 0.0), (1.0, 0.40, 0.0), (1.0, 0.45, 0.30))
    for mode in ("state", "joint"):
        for lam in (0.005, 0.020):
            configs.append((ZhCalibrationConfig(mode=mode, n_centers=64, lam_scale=lam, phone_lam_scale=lam * 4.5, n_cep=64), s_grid))

    best_cal, lb = _score_dev_candidates(prepared, dev_cap, configs=configs, speaker_id="hsr_welt_zh", cal_scale=0.95)
    print(f"[welt] best dev candidate: {lb[0]}", flush=True)
    best_cal.save(WELT_CAL_PATH)
    studio.clear_zh_calibrator_cache()

    # Evaluate on ALL 15 frozen test sentences directly vs Real & Welt C0
    rows = []
    for i, u in enumerate(test):
        txt = u["punct_text"]
        ref_raw, _ = sf.read(u["path"], dtype="float64")
        ref_act = _rms_norm(_active_slice(ref_raw, None, None), -20.0)
        vp = _welt_vp(123)

        # Tier 2 Female base (clone_profile_id="hsr_welt_zh" with _kb_male=None)
        saved_mkb = studio._kb_male
        studio._kb_male = None
        try:
            c_t2 = studio.synthesize_segment(txt, vp, clip_id=f"wt2_{i}", apply_zh_calibration=False)
        finally:
            studio._kb_male = saved_mkb

        # Tier 3 v3 (uncalibrated) & Tier 3 v4 (calibrated via default sidecar auto-load!)
        c_v3 = studio.synthesize_segment(txt, vp, clip_id=f"wv3_{i}", apply_zh_calibration=False)
        c_v4 = studio.synthesize_segment(txt, vp, clip_id=f"wv4_{i}", apply_zh_calibration=True)

        # Same-utt Welt C0 oracle
        cap = []
        with patch.object(engine, "synthesize_larynx_v2", lambda ctrl, **kw: (cap.append((ctrl.copy(), kw)), synthesize_larynx_v2(ctrl, **kw))[1]):
            studio.synthesize_segment(txt, vp, clip_id=f"wc0_{i}", apply_zh_calibration=False)
        controls, _ = assemble(c_v3.samples, cap[0][0], ref_act)
        c0_kw = {**cap[0][1], "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
        w_c0 = _rms_norm(synthesize_larynx_v2(controls["c0"], **c0_kw), -20.0)

        w_t2 = _rms_norm(_active_slice(c_t2.samples, None, None), -20.0)
        w_v3 = _rms_norm(_active_slice(c_v3.samples, None, None), -20.0)
        w_v4 = _rms_norm(_active_slice(c_v4.samples, None, None), -20.0)

        s_c0 = compute_spectral_distances(ref_act, w_c0, sr=SR)
        s_t2 = compute_spectral_distances(ref_act, w_t2, sr=SR)
        s_v3 = compute_spectral_distances(ref_act, w_v3, sr=SR)
        s_v4 = compute_spectral_distances(ref_act, w_v4, sr=SR)
        v3_vs_c0 = compute_spectral_distances(w_c0, w_v3, sr=SR)
        v4_vs_c0 = compute_spectral_distances(w_c0, w_v4, sr=SR)

        rows.append({
            "id": u["id"],
            "c0_lsd": float(s_c0["mel_lsd_db"]),
            "t2_lsd": float(s_t2["mel_lsd_db"]),
            "v3_lsd": float(s_v3["mel_lsd_db"]),
            "v4_lsd": float(s_v4["mel_lsd_db"]),
            "t2_mcd": float(s_t2["mcd_cmn_db"]),
            "v3_mcd": float(s_v3["mcd_cmn_db"]),
            "v4_mcd": float(s_v4["mcd_cmn_db"]),
            "v3_vs_c0": float(v3_vs_c0["mel_lsd_db"]),
            "v4_vs_c0": float(v4_vs_c0["mel_lsd_db"]),
            "v4_bz": round(_bz(w_v4), 4),
        })
        print(
            f"  test[{i:02d}] {u['id'][:26]:26s}: C0={s_c0['mel_lsd_db']:.2f} | T2={s_t2['mel_lsd_db']:.2f} | v3={s_v3['mel_lsd_db']:.2f} -> v4={s_v4['mel_lsd_db']:.2f} (vs_C0: {v3_vs_c0['mel_lsd_db']:.2f}->{v4_vs_c0['mel_lsd_db']:.2f}) bz={rows[-1]['v4_bz']}",
            flush=True,
        )

    # Sparkle non-regression check
    sp_txt = "只要你想，我随时都可以为你准备一场盛大的演出。"
    sp_raw = studio.synthesize_segment(sp_txt, VoiceParams(clone_profile_id="hsr_sparkle_zh", imitation_strength=0.95, clone_rate=True, seed=123), clip_id="sp_chk", apply_zh_calibration=False)
    sp_cur = studio.synthesize_segment(sp_txt, VoiceParams(clone_profile_id="hsr_sparkle_zh", imitation_strength=0.95, clone_rate=True, seed=123), clip_id="sp_cur", apply_zh_calibration=True)
    sp_diff = float(np.max(np.abs(sp_raw.samples - sp_cur.samples)))

    summary = {
        "best_dev": lb[0],
        "n_enroll": len(enroll),
        "n_dev": len(dev),
        "n_test": len(test),
        "test_summary": {
            "c0_mel_lsd": round(float(np.mean([r["c0_lsd"] for r in rows])), 3),
            "tier2_mel_lsd": round(float(np.mean([r["t2_lsd"] for r in rows])), 3),
            "tier3_v3_mel_lsd": round(float(np.mean([r["v3_lsd"] for r in rows])), 3),
            "tier3_v4_mel_lsd": round(float(np.mean([r["v4_lsd"] for r in rows])), 3),
            "tier2_mcd_cmn": round(float(np.mean([r["t2_mcd"] for r in rows])), 3),
            "tier3_v3_mcd_cmn": round(float(np.mean([r["v3_mcd"] for r in rows])), 3),
            "tier3_v4_mcd_cmn": round(float(np.mean([r["v4_mcd"] for r in rows])), 3),
            "v3_vs_c0_lsd": round(float(np.mean([r["v3_vs_c0"] for r in rows])), 3),
            "v4_vs_c0_lsd": round(float(np.mean([r["v4_vs_c0"] for r in rows])), 3),
            "improved_over_v3": sum(1 for r in rows if r["v4_lsd"] < r["v3_lsd"]),
            "improved_over_t2": sum(1 for r in rows if r["v4_lsd"] < r["t2_lsd"]),
            "max_bz": round(float(max(r["v4_bz"] for r in rows)), 4),
        },
        "sparkle_max_abs_diff": sp_diff,
        "rows": rows,
    }
    print("[welt test result]", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-male-base", action="store_true")
    ap.add_argument("--fit-welt", action="store_true")
    ap.add_argument("--male-train-limit", type=int, default=140)
    args = ap.parse_args()

    clear_stage7_prosody_cache()
    load_base_male_speaker_profile.cache_clear()
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    report: dict[str, Any] = {}
    if args.fit_male_base:
        report["male_base"] = fit_male_base(studio, n_train_fit=args.male_train_limit)
    if args.fit_welt:
        report["welt"] = fit_welt(studio)

    if report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        if REPORT_PATH.exists():
            prev = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            prev.update(report)
            report = prev
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
