"""Stage P9 Phase 0: Ceiling Ladder (L0-L6) & Mel-Band Contribution Audit.

Measures speaker similarity on BOTH ECAPA-TDNN and CAM++ (`--sv2 campplus`), plus
Whisper CER (normalized Simplified Mandarin) across 10s / 30s / 60s reference tiers
and computes per-speaker denominator-normalized `gap_closure` + 2000x bootstrap 95% CI.

Levels:
  - L0:  Real human different utterance (eval_real vs ref_tier; LOO for sparkle)
  - L1:  PyBot C0 vocoder resynthesis of eval_real
  - L2:  Colab F5-TTS direct clone (requires `--f5-dir`)
  - L3:  PyBot C0 resynthesis of F5 output (requires `--f5-dir`)
  - L4:  F5 target-specific bank text-only synthesis + N-scan (requires `--f5-dir`)
  - L4r: Real-recording target-specific bank text-only synthesis (ssb0139, ssb0966, neuvillette)
  - L5:  L4 bank + lightweight P8 residual calibration (requires `--f5-dir`)
  - L6:  Production baseline (`p8_full` across 10/30/60s, plus `clean_traj` at 30s + 6-para stories)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _dequantize_cep_int8,
    extract_clone_profile_from_wavs,
    load_voiced_pool,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.clone.zh_p7_runtime import _FREQS, enroll_zh_p7_speaker
from exp_20_pybot_larynx.clone.zh_p8_runtime import apply_zh_p8_full_pipeline
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _concat_with_pauses
from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import _read_24k_pcm, load_p6_zh_eval_texts, normalize_zh_cer_text
from .zh_p7_phase3_eval import audit_audio_realism
from .zh_p9_bank_batch import F5_BANKS_DIR, REAL_BANKS_DIR
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT

GATE_DIR = REPO_ROOT / "docs" / "gates" / "zh_nat_p9"
ALL_LEVELS: tuple[str, ...] = ("L0", "L1", "L2", "L3", "L4", "L4r", "L5", "L6")


def compute_gap_closure(sim: float, sim_p8: float, sim_real: float) -> float | None:
    """Compute denominator-normalized `(sim - sim_p8) / (sim_real - sim_p8)`."""
    if not (math.isfinite(sim) and math.isfinite(sim_p8) and math.isfinite(sim_real)):
        return None
    denom = float(sim_real) - float(sim_p8)
    if abs(denom) < 1e-6:
        return None
    return float((float(sim) - float(sim_p8)) / denom)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float] | None:
    """Deterministic 2000x bootstrap 95% confidence interval for mean."""
    arr = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.size == 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(arr), size=(int(n_boot), len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def paired_bootstrap_gap_closure(
    sims: Sequence[float],
    sims_p8: Sequence[float],
    sim_real: float,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute point estimate and paired bootstrap 95% CI for per-target `gap_closure`."""
    a = np.asarray([float(x) for x in sims], dtype=np.float64)
    b = np.asarray([float(x) for x in sims_p8], dtype=np.float64)
    if len(a) == 0 or len(a) != len(b):
        return {"gap_closure": None, "ci95": None}
    denom = float(sim_real) - float(np.mean(b))
    if not math.isfinite(denom) or abs(denom) < 1e-6:
        return {"gap_closure": None, "ci95": None}
    vals = (a - b) / denom
    ci = bootstrap_ci(vals.tolist(), n_boot=n_boot, seed=seed)
    return {
        "gap_closure": round(float(np.mean(vals)), 4),
        "ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
    }


def _dtw_align_voiced_indices(src_feats: np.ndarray, tgt_feats: np.ndarray) -> np.ndarray:
    """Return index `idx[t]` in `src_feats` aligned to each frame `t` of `tgt_feats` via monotonic DP."""
    ns, dt = len(src_feats), len(tgt_feats)
    if ns == 0 or dt == 0:
        return np.zeros(dt, dtype=np.int32)
    # L2 distance matrix (dt, ns)
    diff = tgt_feats[:, None, :] - src_feats[None, :, :]
    cost = np.sum(diff * diff, axis=2)
    dp = np.full((dt, ns), np.inf, dtype=np.float64)
    bp = np.zeros((dt, ns), dtype=np.int32)
    dp[0, 0] = cost[0, 0]
    for i in range(1, dt):
        dp[i, 0] = dp[i - 1, 0] + cost[i, 0]
        bp[i, 0] = 0
    for j in range(1, ns):
        dp[0, j] = dp[0, j - 1] + cost[0, j]
        bp[0, j] = j - 1
    for i in range(1, dt):
        for j in range(1, ns):
            c_diag = dp[i - 1, j - 1]
            c_up = dp[i - 1, j]
            c_left = dp[i, j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                dp[i, j] = c_diag + cost[i, j]
                bp[i, j] = j - 1
            elif c_up <= c_left:
                dp[i, j] = c_up + cost[i, j]
                bp[i, j] = j
            else:
                dp[i, j] = c_left + cost[i, j]
                bp[i, j] = j - 1
    # Map each target frame i to last visited src frame
    out = np.zeros(dt, dtype=np.int32)
    i, j = dt - 1, ns - 1
    while i >= 0:
        out[i] = j
        if i == 0 and j == 0:
            break
        pj = int(bp[i, j])
        if pj == j:
            i -= 1
        elif i > 0 and pj == j - 1 and dp[i - 1, j - 1] <= dp[i, j - 1]:
            i -= 1
            j -= 1
        else:
            if j > 0 and dp[i, j - 1] < dp[i - 1, j - 1] if i > 0 else True:
                j -= 1
            else:
                i -= 1
                j = pj
    return np.clip(out, 0, ns - 1)


def _swap_mel_shape_groups(
    pred_env: np.ndarray,
    aligned_c0_env: np.ndarray,
    group: str,
) -> np.ndarray:
    """Replace only the specified Mel-DCT shape band (`1_7`, `8_23`, `24p`, `1_23`) on voiced frames."""
    c_pred = log_env_to_mel_dct(pred_env, n_dim=48, sr=SR)
    c_true = log_env_to_mel_dct(aligned_c0_env, n_dim=48, sr=SR)
    delta_full = aligned_c0_env - pred_env
    # Keep per-frame DC (Mel[0]) unchanged so loudness/energy is isolated from spectral shape
    dc_delta = np.zeros_like(c_pred)
    dc_delta[:, 0] = c_true[:, 0] - c_pred[:, 0]
    shape_delta = delta_full - mel_dct_to_log_env(dc_delta, sr=SR)

    def _band_diff(lo: int, hi: int) -> np.ndarray:
        blk = np.zeros_like(c_pred)
        blk[:, lo:hi] = c_true[:, lo:hi] - c_pred[:, lo:hi]
        return mel_dct_to_log_env(blk, sr=SR)

    d_1_7 = _band_diff(1, 8)
    d_8_23 = _band_diff(8, 24)
    d_24_47 = _band_diff(24, 48)
    d_rem = shape_delta - (d_1_7 + d_8_23 + d_24_47)

    if group == "mel1_7":
        return pred_env + d_1_7
    if group == "mel8_23":
        return pred_env + d_8_23
    if group == "mel24p":
        return pred_env + d_24_47 + d_rem
    if group == "mel1_23":
        return pred_env + d_1_7 + d_8_23
    raise ValueError(f"Unknown Mel group: {group!r}")


def _write_pcm24(path: Path, wav: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _rms_norm(np.asarray(wav, dtype=np.float64), target_dbfs=-20.0)
    if not check_wav_sanity(arr, SR)["ok"]:
        raise RuntimeError(f"WAV sanity failed: {path}")
    sf.write(str(path), np.clip(arr, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
    return path


def _load_bank_assets(bank_dir: Path, bank_name: str) -> tuple[MultilingualIPAKnowledge, VoiceCloneProfile]:
    kb = MultilingualIPAKnowledge.load(bank_dir / f"knowledge_{bank_name}.npz")
    dry_d = json.loads((bank_dir / f"{bank_name}_dry_profile.json").read_text(encoding="utf-8"))
    dry_prof = VoiceCloneProfile.from_dict(dry_d)
    return kb, dry_prof


def _load_bank_src_stats(
    bank_dir: Path,
    bank_name: str,
    fallback_prof: VoiceCloneProfile,
) -> dict[str, Any]:
    """Load source `src_stats` dict compatible with `apply_zh_p8_full_pipeline` from a built P9 bank."""
    prof_p = bank_dir / f"{bank_name}_zh_profile.json"
    src_prof = (
        VoiceCloneProfile.from_json(prof_p.read_text(encoding="utf-8"))
        if prof_p.is_file()
        else fallback_prof
    )
    pool = load_voiced_pool(bank_dir / f"{bank_name}_zh_pool.npz")
    if pool is not None:
        src_prof.voiced_pool = pool
        mel48 = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])
        env = normalize_env_shared_band(mel_dct_to_log_env(mel48, n_bins=N_BINS, sr=SR), _FREQS)
    else:
        env = np.zeros((1, N_BINS), dtype=np.float64)
    return {
        "bank_name": bank_name,
        "env": env,
        "h_voc": np.zeros(N_BINS, dtype=np.float64),
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }


def _synth_bank_text_only(
    kb: MultilingualIPAKnowledge,
    dry_prof: VoiceCloneProfile,
    text: str,
    *,
    seed: int,
) -> tuple[LarynxControl, np.ndarray]:
    ctrl, _ = build_multilingual_native_utterance(text, knowledge=kb, seam_params=None, seed=seed)
    coh = dry_prof.reconstruct_coherent_phasor()
    wav = synthesize_larynx_v2(
        ctrl,
        glottal_mode="dynamic_coherent",
        coherent_phasor=coh,
        uv_level_boost_db=0.35,
        seed=seed,
    )
    return ctrl, _rms_norm(wav, target_dbfs=-20.0)


class _ScoringRig:
    """Caches ECAPA, CAM++, and persistent Whisper ASR across all ladder items."""

    def __init__(self, *, load_asr: bool = True, asr_cache_path: Path | None = None) -> None:
        from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono

        self.jm = JudgeModels(load_asr=load_asr, sv2="campplus")
        self._load_16k = load_audio_16k_mono
        self._edit_distance = _edit_distance
        self.ecapa_cache: dict[Path, np.ndarray] = {}
        self.cam_cache: dict[Path, np.ndarray] = {}
        self.asr_cache_path = asr_cache_path
        self.asr_cache: dict[str, str] = {}
        if asr_cache_path is not None and asr_cache_path.is_file():
            try:
                self.asr_cache = {str(k): str(v) for k, v in json.loads(asr_cache_path.read_text(encoding="utf-8")).items()}
            except Exception:
                self.asr_cache = {}

    def _save_asr_cache(self) -> None:
        if self.asr_cache_path is not None:
            self.asr_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.asr_cache_path.write_text(json.dumps(self.asr_cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def embed_both(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        p = path.resolve()
        if p not in self.ecapa_cache:
            w16 = self._load_16k(p)
            self.ecapa_cache[p] = self.jm.embed(w16)
            self.cam_cache[p] = self.jm.embed_sv2(w16)
        return self.ecapa_cache[p], self.cam_cache[p]

    def transcribe_batch(self, items: Sequence[tuple[Path, str]]) -> None:
        if self.jm.whisper is None:
            return
        todo: list[Path] = []
        seen: set[str] = set()
        for p, ref_txt in items:
            rp = p.resolve()
            ks = str(rp)
            if not str(ref_txt).strip() or ks in self.asr_cache or ks in seen:
                continue
            seen.add(ks)
            todo.append(rp)
        if not todo:
            return
        print(f"[P9-ASR] Transcribing {len(todo)} items (cached={len(self.asr_cache)})...", flush=True)
        wmap = {rp: self._load_16k(rp) for rp in todo}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for idx, (rp, txt) in enumerate(pool.map(lambda r: (r, self.jm.transcribe(wmap[r], "zh")), todo), start=1):
                self.asr_cache[str(rp)] = txt
                if idx % 30 == 0 or idx == len(todo):
                    self._save_asr_cache()
                    print(f"  [P9-ASR] {idx}/{len(todo)}", flush=True)

    def score_group(
        self,
        *,
        items: Sequence[dict[str, Any]],
        ref_paths: Sequence[Path],
        p8_ecapa_items: Sequence[float] | None = None,
        p8_cam_items: Sequence[float] | None = None,
        real_ecapa: float | None = None,
        real_cam: float | None = None,
        leave_one_out: bool = False,
        run_asr: bool = True,
    ) -> dict[str, Any]:
        ref_res = [p.resolve() for p in ref_paths]
        for rp in ref_res:
            self.embed_both(rp)

        if run_asr:
            self.transcribe_batch([(Path(it["wav"]), str(it.get("text") or "")) for it in items])

        ec_full = _l2_norm(np.mean(np.stack([self.ecapa_cache[rp] for rp in ref_res], axis=0), axis=0))
        cm_full = _l2_norm(np.mean(np.stack([self.cam_cache[rp] for rp in ref_res], axis=0), axis=0))

        ec_vals: list[float] = []
        cm_vals: list[float] = []
        tot_ed, tot_chars = 0, 0
        utt_cers: list[float] = []

        for it in items:
            wp = Path(it["wav"]).resolve()
            src_ref = Path(it["source_ref_wav"]).resolve() if it.get("source_ref_wav") else wp
            ec_e, cm_e = self.embed_both(wp)

            if leave_one_out:
                rem = [rp for rp in ref_res if rp != wp and rp != src_ref]
                if not rem:
                    continue
                ec_c = _l2_norm(np.mean(np.stack([self.ecapa_cache[rp] for rp in rem], axis=0), axis=0))
                cm_c = _l2_norm(np.mean(np.stack([self.cam_cache[rp] for rp in rem], axis=0), axis=0))
            else:
                ec_c, cm_c = ec_full, cm_full

            ec_vals.append(float(np.dot(ec_e, ec_c)))
            cm_vals.append(float(np.dot(cm_e, cm_c)))

            ref_txt = str(it.get("text") or "").strip()
            if run_asr and ref_txt and str(wp) in self.asr_cache:
                r_seq = normalize_zh_cer_text(ref_txt)
                h_seq = normalize_zh_cer_text(self.asr_cache[str(wp)])
                if r_seq:
                    ed = self._edit_distance(r_seq, h_seq)
                    tot_ed += ed
                    tot_chars += len(r_seq)
                    utt_cers.append(float(ed) / float(len(r_seq)))

        ec_ci = bootstrap_ci(ec_vals)
        cm_ci = bootstrap_ci(cm_vals)
        cer_ci = bootstrap_ci(utt_cers) if utt_cers else None

        res: dict[str, Any] = {
            "n": len(ec_vals),
            "ecapa_mean": round(float(np.mean(ec_vals)), 4) if ec_vals else None,
            "ecapa_ci95": [round(ec_ci[0], 4), round(ec_ci[1], 4)] if ec_ci else None,
            "campplus_mean": round(float(np.mean(cm_vals)), 4) if cm_vals else None,
            "campplus_ci95": [round(cm_ci[0], 4), round(cm_ci[1], 4)] if cm_ci else None,
            "cer": round(float(tot_ed / tot_chars), 4) if tot_chars > 0 else None,
            "cer_ci95": [round(cer_ci[0], 4), round(cer_ci[1], 4)] if cer_ci else None,
            "ecapa_items": [round(x, 6) for x in ec_vals],
            "campplus_items": [round(x, 6) for x in cm_vals],
        }
        if (
            p8_ecapa_items is not None
            and real_ecapa is not None
            and len(p8_ecapa_items) == len(ec_vals)
            and len(ec_vals) > 0
        ):
            gc_e = paired_bootstrap_gap_closure(ec_vals, p8_ecapa_items, real_ecapa)
            res["ecapa_gap_closure"] = gc_e["gap_closure"]
            res["ecapa_gap_ci95"] = gc_e["ci95"]
        if (
            p8_cam_items is not None
            and real_cam is not None
            and len(p8_cam_items) == len(cm_vals)
            and len(cm_vals) > 0
        ):
            gc_c = paired_bootstrap_gap_closure(cm_vals, p8_cam_items, real_cam)
            res["campplus_gap_closure"] = gc_c["gap_closure"]
            res["campplus_gap_ci95"] = gc_c["ci95"]
        return res


def _run_l6_stories(
    eng: LarynxStudioEngine,
    profs_30s: dict[str, VoiceCloneProfile],
    ref_30s_paths: dict[str, list[Path]],
    rig: _ScoringRig,
    wav_dir: Path,
) -> dict[str, Any]:
    """Synthesize and score 6-paragraph stories for `welt` & `sparkle` under L6 (`p8_full` & `clean_traj`)."""
    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    out: dict[str, Any] = {}
    for sp, policy in (("welt", "male_s16"), ("sparkle", "female_sf")):
        prof = profs_30s[sp]
        ref_waves = [_read_24k_pcm(p)[0] for p in ref_30s_paths[sp]]
        ref_concat = _concat_with_pauses(ref_waves[:4], pause_s=0.35)
        for preset in ("p8_full", "clean_traj"):
            paras: list[np.ndarray] = []
            for idx, txt in enumerate(zh_ex):
                rec = eng.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "base_voice_policy": policy,
                        "clone_profile_id": prof.profile_id,
                        "imitation_strength": 0.90,
                        "habit_imitation_strength": 0.0,
                        "deep_habit": False,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": preset,
                        "seed": STUDIO_SEED + idx,
                    },
                )
                paras.append(np.asarray(rec.samples, dtype=np.float64))
            story_wav = _concat_with_pauses(paras, pause_s=0.45)
            wp = _write_pcm24(wav_dir / f"L6_story_{sp}_{preset}.wav", story_wav)
            ec_e, cm_e = rig.embed_both(wp)
            ec_ref = _l2_norm(np.mean(np.stack([rig.embed_both(p)[0] for p in ref_30s_paths[sp]], axis=0), axis=0))
            cm_ref = _l2_norm(np.mean(np.stack([rig.embed_both(p)[1] for p in ref_30s_paths[sp]], axis=0), axis=0))
            real_aud = audit_audio_realism(story_wav, ref_concat)
            out[f"{sp}/{preset}"] = {
                "ecapa_sim": round(float(np.dot(ec_e, ec_ref)), 4),
                "campplus_sim": round(float(np.dot(cm_e, cm_ref)), 4),
                "dur_s": round(len(story_wav) / float(SR), 2),
                **real_aud,
            }
    return out


def run_ceiling_ladder(
    *,
    manifest_path: Path = MANIFEST_PATH,
    levels: Sequence[str] = ("L0", "L1", "L4r", "L6"),
    ref_secs: Sequence[int] = (10, 30, 60),
    f5_dir: Path | None = None,
    real_banks_dir: Path = REAL_BANKS_DIR,
    f5_banks_dir: Path = F5_BANKS_DIR,
    mel_ablation: bool = True,
    out_root: Path = OUT_ROOT,
    skip_asr: bool = False,
    log=print,
) -> dict[str, Any]:
    """Run Stage P9 Phase 0 ceiling ladder and write JSON + Markdown reports."""
    mf = read_json(manifest_path)
    targets = mf["targets"]
    dev10, _ = load_p6_zh_eval_texts()
    wav_dir = out_root / "ladder_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rig = _ScoringRig(load_asr=not skip_asr, asr_cache_path=out_root / "ladder_asr_cache.json")
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    tier_keys = [f"{int(s)}s" for s in ref_secs]
    # Ensure L6 and L0 are evaluated when gap_closure needs them
    req_levels = list(dict.fromkeys(levels))

    # Pre-synthesize L1 (C0 resynthesis of eval_real) once per target
    c0_items_by_tgt: dict[str, list[dict[str, Any]]] = {}
    if "L1" in req_levels:
        log("[P9-Ladder] Synthesizing L1 (C0 resynthesis of eval_real)...", flush=True)
        for tgt, td in targets.items():
            c0_list: list[dict[str, Any]] = []
            for row in td["eval_real"]:
                src_p = Path(row["wav"])
                dst_p = wav_dir / "L1" / tgt / f"{row['id']}.wav"
                if not dst_p.is_file():
                    w24, _ = _read_24k_pcm(src_p)
                    log_env, f0, voi, bap = analyze_true_harmonic_env(w24, sr=SR, hop=HOP, n_fft=N_FFT)
                    ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=log_env, bap=bap)
                    syn = synthesize_larynx_v2(ctrl, glottal_mode="dynamic_coherent", seed=STUDIO_SEED)
                    _write_pcm24(dst_p, syn)
                c0_list.append({**row, "wav": str(dst_p), "source_ref_wav": str(src_p)})
            c0_items_by_tgt[tgt] = c0_list

    # Pre-synthesize L6 (production p8_full for all tiers, clean_traj for 30s) with tier deduplication
    l6_items: dict[tuple[str, str, str], list[dict[str, Any]]] = {}  # (tgt, tier, preset) -> items
    profs_by_tgt_tier: dict[tuple[str, str], VoiceCloneProfile] = {}
    if "L6" in req_levels:
        log("[P9-Ladder] Synthesizing L6 (production p8_full & clean_traj)...", flush=True)
        for tgt, td in targets.items():
            seen_tier_sig: dict[tuple[str, ...], str] = {}
            for tk in tier_keys:
                clips = td["ref_tiers"][tk]["clips"]
                sig = tuple(c["id"] for c in clips)
                if sig in seen_tier_sig:
                    prev_tk = seen_tier_sig[sig]
                    if (tgt, prev_tk) in profs_by_tgt_tier:
                        profs_by_tgt_tier[(tgt, tk)] = profs_by_tgt_tier[(tgt, prev_tk)]
                    l6_items[(tgt, tk, "p8_full")] = l6_items[(tgt, prev_tk, "p8_full")]
                    continue
                seen_tier_sig[sig] = tk

                presets = ("p8_full", "clean_traj") if tk == "30s" else ("p8_full",)
                need_synth = False
                for preset in presets:
                    for uid, _ in dev10:
                        if not (wav_dir / "L6" / preset / tgt / tk / f"{uid}.wav").is_file():
                            need_synth = True
                            break
                need_story_prof = (tk == "30s") and (tgt in ("welt", "sparkle"))
                prof: VoiceCloneProfile | None = None
                if need_synth or need_story_prof:
                    ref_ps = [Path(c["wav"]) for c in clips]
                    ref_ws = [_read_24k_pcm(p)[0] for p in ref_ps]
                    pid = f"p9_l6_{tgt}_{tk}"
                    prof = extract_clone_profile_from_wavs(ref_ps, name=pid, profile_id=pid)
                    prof.p7_data = enroll_zh_p7_speaker(ref_ws, prof)
                    profs_by_tgt_tier[(tgt, tk)] = prof
                    with eng._clone_lock:
                        eng._clone_profiles[pid] = prof

                for preset in presets:
                    rows_out: list[dict[str, Any]] = []
                    for i_u, (uid, txt) in enumerate(dev10):
                        dst_p = wav_dir / "L6" / preset / tgt / tk / f"{uid}.wav"
                        if not dst_p.is_file():
                            assert prof is not None
                            rec = eng.synthesize_segment(
                                txt,
                                {
                                    "engine_mode": "multilingual_s13",
                                    "quality_tier": "realtime",
                                    "base_voice_policy": td["policy"],
                                    "clone_profile_id": prof.profile_id,
                                    "imitation_strength": 0.90,
                                    "habit_imitation_strength": 0.0,
                                    "deep_habit": False,
                                    "clone_f0": True,
                                    "clone_rate": False,
                                    "zh_p7_preset": preset,
                                    "seed": STUDIO_SEED + i_u,
                                },
                            )
                            _write_pcm24(dst_p, rec.samples)
                        rows_out.append({"id": uid, "text": txt, "wav": str(dst_p)})
                    l6_items[(tgt, tk, preset)] = rows_out

    # Pre-synthesize L4r (real-recording dedicated banks, text-only without conversion)
    l4r_items: dict[str, list[dict[str, Any]]] = {}
    mel_ablation_items: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if "L4r" in req_levels:
        log("[P9-Ladder] Synthesizing L4r (real dedicated banks, text-only)...", flush=True)
        for tgt in targets:
            cands = sorted(real_banks_dir.glob(f"{tgt}_n*"))
            if not cands:
                continue
            bdir = cands[-1]
            bname = f"real_{bdir.name}"
            if not (bdir / f"knowledge_{bname}.npz").is_file():
                continue
            kb, dry_prof = _load_bank_assets(bdir, bname)
            rows_out = []
            for i_u, (uid, txt) in enumerate(dev10):
                dst_p = wav_dir / "L4r" / tgt / f"{uid}.wav"
                if not dst_p.is_file():
                    _, syn = _synth_bank_text_only(kb, dry_prof, txt, seed=STUDIO_SEED + i_u)
                    _write_pcm24(dst_p, syn)
                rows_out.append({"id": uid, "text": txt, "wav": str(dst_p)})
            l4r_items[tgt] = rows_out

            if mel_ablation:
                td = targets[tgt]
                coh = dry_prof.reconstruct_coherent_phasor()
                ab_groups = ("base", "mel1_7", "mel8_23", "mel24p", "mel1_23")
                mel_ablation_items[tgt] = {g: [] for g in ab_groups}
                for i_e, erow in enumerate(td["eval_real"]):
                    etxt = str(erow.get("text") or "").strip()
                    if not etxt:
                        continue
                    pred_ctrl, _ = build_multilingual_native_utterance(etxt, knowledge=kb, seam_params=None, seed=STUDIO_SEED + i_e)
                    vm_p = pred_ctrl.voiced
                    if int(np.sum(vm_p)) < 8:
                        continue
                    w_real, _ = _read_24k_pcm(Path(erow["wav"]))
                    c0_env, _, c0_voi, _ = analyze_true_harmonic_env(w_real, sr=SR, hop=HOP, n_fft=N_FFT)
                    if int(np.sum(c0_voi)) < 8:
                        continue
                    c0_v = c0_env[c0_voi]
                    pr_v = pred_ctrl.log_env[vm_p]
                    c0_dct = log_env_to_mel_dct(c0_v, n_dim=16, sr=SR)[:, 1:16]
                    pr_dct = log_env_to_mel_dct(pr_v, n_dim=16, sr=SR)[:, 1:16]
                    idx_map = _dtw_align_voiced_indices(c0_dct, pr_dct)
                    aligned_c0 = c0_v[idx_map]
                    for g in ab_groups:
                        dst_p = wav_dir / "L4r_mel_ab" / tgt / g / f"{erow['id']}.wav"
                        if not dst_p.is_file():
                            env_mod = pred_ctrl.log_env.copy()
                            if g != "base":
                                env_mod[vm_p] = _swap_mel_shape_groups(pr_v, aligned_c0, g)
                            c_mod = LarynxControl(
                                f0_hz=pred_ctrl.f0_hz,
                                voiced=pred_ctrl.voiced,
                                log_env=env_mod,
                                bap=pred_ctrl.bap,
                            )
                            wav_m = synthesize_larynx_v2(
                                c_mod,
                                glottal_mode="dynamic_coherent",
                                coherent_phasor=coh,
                                uv_level_boost_db=0.35,
                                seed=STUDIO_SEED + i_e,
                            )
                            _write_pcm24(dst_p, wav_m)
                        mel_ablation_items[tgt][g].append({"id": erow["id"], "text": etxt, "wav": str(dst_p)})

    # Optional F5 levels (L2, L3, L4, L5) when --f5-dir is supplied
    f5_dev10_items: dict[str, list[dict[str, Any]]] = {}
    f5_c0_items: dict[str, list[dict[str, Any]]] = {}
    l4_f5_items: dict[tuple[str, int], list[dict[str, Any]]] = {}
    l5_f5_items: dict[str, list[dict[str, Any]]] = {}

    if f5_dir is not None and f5_dir.is_dir():
        f5_mf = read_json(f5_dir / "manifest.json")
        for rec in f5_mf.get("records", []):
            if rec.get("split_kind") == "dev10" and rec.get("sanity_ok", True):
                tgt = str(rec["target"])
                wp = f5_dir / str(rec["wav"])
                if wp.is_file():
                    f5_dev10_items.setdefault(tgt, []).append({"id": str(rec["id"]), "text": str(rec["text"]), "wav": str(wp)})
        if "L3" in req_levels:
            for tgt, rows in f5_dev10_items.items():
                out_c0 = []
                for row in rows:
                    dst_p = wav_dir / "L3" / tgt / f"{row['id']}.wav"
                    if not dst_p.is_file():
                        w24, _ = _read_24k_pcm(Path(row["wav"]))
                        le, f0, voi, bap = analyze_true_harmonic_env(w24, sr=SR, hop=HOP, n_fft=N_FFT)
                        syn = synthesize_larynx_v2(LarynxControl(f0_hz=f0, voiced=voi, log_env=le, bap=bap), glottal_mode="dynamic_coherent", seed=STUDIO_SEED)
                        _write_pcm24(dst_p, syn)
                    out_c0.append({**row, "wav": str(dst_p)})
                f5_c0_items[tgt] = out_c0
        if "L4" in req_levels or "L5" in req_levels:
            for tgt in targets:
                for n_val in (100, 200, 500):
                    bdir = f5_banks_dir / f"{tgt}_n{n_val}"
                    bname = f"f5_{tgt}_n{n_val}"
                    if not (bdir / f"knowledge_{bname}.npz").is_file():
                        continue
                    kb, dry_prof = _load_bank_assets(bdir, bname)
                    rows_out = []
                    for i_u, (uid, txt) in enumerate(dev10):
                        dst_p = wav_dir / "L4" / f"{tgt}_n{n_val}" / f"{uid}.wav"
                        if not dst_p.is_file():
                            _, syn = _synth_bank_text_only(kb, dry_prof, txt, seed=STUDIO_SEED + i_u)
                            _write_pcm24(dst_p, syn)
                        rows_out.append({"id": uid, "text": txt, "wav": str(dst_p)})
                    l4_f5_items[(tgt, n_val)] = rows_out
            # L5: apply lightweight P8 residual calibration onto largest F5 bank (30s profile)
            if "L5" in req_levels and ("30s" in tier_keys):
                for tgt, td in targets.items():
                    avail_ns = [n for (t, n) in l4_f5_items if t == tgt]
                    if not avail_ns:
                        continue
                    max_n = max(avail_ns)
                    bdir = f5_banks_dir / f"{tgt}_n{max_n}"
                    bname = f"f5_{tgt}_n{max_n}"
                    kb, dry_prof = _load_bank_assets(bdir, bname)
                    src_stats = _load_bank_src_stats(bdir, bname, dry_prof)
                    base_phasor = dry_prof.reconstruct_coherent_phasor()
                    prof = profs_by_tgt_tier.get((tgt, "30s"))
                    if prof is None:
                        ref_ps = [Path(c["wav"]) for c in td["ref_tiers"]["30s"]["clips"]]
                        prof = extract_clone_profile_from_wavs(ref_ps, name=f"p9_l5_{tgt}", profile_id=f"p9_l5_{tgt}")
                        prof.p7_data = enroll_zh_p7_speaker([_read_24k_pcm(p)[0] for p in ref_ps], prof)
                    rows_out = []
                    for i_u, (uid, txt) in enumerate(dev10):
                        dst_p = wav_dir / "L5" / tgt / f"{uid}.wav"
                        if not dst_p.is_file():
                            ctrl, meta = build_multilingual_native_utterance(
                                txt,
                                knowledge=kb,
                                seam_params=None,
                                target_profile=prof,
                                seed=STUDIO_SEED + i_u,
                                return_events=True,
                            )
                            ctrl_p8, phasor_p8, _, synth_kw = apply_zh_p8_full_pipeline(
                                ctrl,
                                ctrl.copy(),
                                meta.get("events", ()),
                                src_stats,
                                prof.p7_data or {},
                                prof,
                                base_phasor,
                                strength=0.45,
                                clone_f0=True,
                                clone_rate=False,
                                base_id=td["policy"],
                            )
                            syn = synthesize_larynx_v2(
                                ctrl_p8,
                                glottal_mode="dynamic_coherent",
                                coherent_phasor=phasor_p8 if phasor_p8 is not None else base_phasor,
                                uv_level_boost_db=0.35,
                                seed=STUDIO_SEED + i_u,
                                **(synth_kw or {}),
                            )
                            _write_pcm24(dst_p, syn)
                        rows_out.append({"id": uid, "text": txt, "wav": str(dst_p)})
                    l5_f5_items[tgt] = rows_out

    # Score all tiers and levels
    scores_by_tier: dict[str, dict[str, dict[str, Any]]] = {}
    for tk in tier_keys:
        log(f"[P9-Ladder] Scoring tier {tk}...", flush=True)
        tier_scores: dict[str, dict[str, Any]] = {}

        # Score L0 and L6 first so we have per-item denominators for gap_closure
        l0_by_tgt: dict[str, dict[str, Any]] = {}
        l6_by_tgt: dict[str, dict[str, Any]] = {}

        for tgt, td in targets.items():
            ref_ps = [Path(c["wav"]) for c in td["ref_tiers"][tk]["clips"]]
            loo = bool(td.get("leave_one_out_eval", False))
            if "L0" in req_levels:
                l0_by_tgt[tgt] = rig.score_group(
                    items=td["eval_real"],
                    ref_paths=ref_ps,
                    leave_one_out=loo,
                    run_asr=False,
                )
            if "L6" in req_levels:
                l6_by_tgt[tgt] = rig.score_group(
                    items=l6_items[(tgt, tk, "p8_full")],
                    ref_paths=ref_ps,
                    real_ecapa=l0_by_tgt.get(tgt, {}).get("ecapa_mean"),
                    real_cam=l0_by_tgt.get(tgt, {}).get("campplus_mean"),
                    run_asr=(tk == "30s"),
                )
        if l0_by_tgt:
            tier_scores["L0_real"] = l0_by_tgt
        if l6_by_tgt:
            tier_scores["L6_p8_full"] = l6_by_tgt

        if "L6" in req_levels and tk == "30s":
            ct_map = {}
            for tgt, td in targets.items():
                ref_ps = [Path(c["wav"]) for c in td["ref_tiers"][tk]["clips"]]
                p8_s = l6_by_tgt.get(tgt, {})
                l0_s = l0_by_tgt.get(tgt, {})
                ct_map[tgt] = rig.score_group(
                    items=l6_items[(tgt, tk, "clean_traj")],
                    ref_paths=ref_ps,
                    p8_ecapa_items=p8_s.get("ecapa_items"),
                    p8_cam_items=p8_s.get("campplus_items"),
                    real_ecapa=l0_s.get("ecapa_mean"),
                    real_cam=l0_s.get("campplus_mean"),
                    run_asr=True,
                )
            tier_scores["L6_clean_traj"] = ct_map

        if "L1" in req_levels:
            l1_map = {}
            for tgt, td in targets.items():
                ref_ps = [Path(c["wav"]) for c in td["ref_tiers"][tk]["clips"]]
                loo = bool(td.get("leave_one_out_eval", False))
                l1_map[tgt] = rig.score_group(
                    items=c0_items_by_tgt[tgt],
                    ref_paths=ref_ps,
                    leave_one_out=loo,
                    run_asr=False,
                )
            tier_scores["L1_c0"] = l1_map

        if "L4r" in req_levels and l4r_items:
            l4r_map = {}
            for tgt, rows in l4r_items.items():
                ref_ps = [Path(c["wav"]) for c in targets[tgt]["ref_tiers"][tk]["clips"]]
                p8_s = l6_by_tgt.get(tgt, {})
                l0_s = l0_by_tgt.get(tgt, {})
                l4r_map[tgt] = rig.score_group(
                    items=rows,
                    ref_paths=ref_ps,
                    p8_ecapa_items=p8_s.get("ecapa_items"),
                    p8_cam_items=p8_s.get("campplus_items"),
                    real_ecapa=l0_s.get("ecapa_mean"),
                    real_cam=l0_s.get("campplus_mean"),
                    run_asr=(tk == "30s"),
                )
            tier_scores["L4r_real_bank"] = l4r_map

        if f5_dev10_items and "L2" in req_levels:
            tier_scores["L2_f5_direct"] = {
                tgt: rig.score_group(
                    items=rows,
                    ref_paths=[Path(c["wav"]) for c in targets[tgt]["ref_tiers"][tk]["clips"]],
                    p8_ecapa_items=l6_by_tgt.get(tgt, {}).get("ecapa_items"),
                    p8_cam_items=l6_by_tgt.get(tgt, {}).get("campplus_items"),
                    real_ecapa=l0_by_tgt.get(tgt, {}).get("ecapa_mean"),
                    real_cam=l0_by_tgt.get(tgt, {}).get("campplus_mean"),
                )
                for tgt, rows in f5_dev10_items.items()
            }
        if f5_c0_items and "L3" in req_levels:
            tier_scores["L3_f5_c0"] = {
                tgt: rig.score_group(
                    items=rows,
                    ref_paths=[Path(c["wav"]) for c in targets[tgt]["ref_tiers"][tk]["clips"]],
                    p8_ecapa_items=l6_by_tgt.get(tgt, {}).get("ecapa_items"),
                    p8_cam_items=l6_by_tgt.get(tgt, {}).get("campplus_items"),
                    real_ecapa=l0_by_tgt.get(tgt, {}).get("ecapa_mean"),
                    real_cam=l0_by_tgt.get(tgt, {}).get("campplus_mean"),
                )
                for tgt, rows in f5_c0_items.items()
            }
        if l4_f5_items and "L4" in req_levels:
            for n_val in (100, 200, 500):
                sub = {
                    tgt: rig.score_group(
                        items=l4_f5_items[(tgt, n_val)],
                        ref_paths=[Path(c["wav"]) for c in targets[tgt]["ref_tiers"][tk]["clips"]],
                        p8_ecapa_items=l6_by_tgt.get(tgt, {}).get("ecapa_items"),
                        p8_cam_items=l6_by_tgt.get(tgt, {}).get("campplus_items"),
                        real_ecapa=l0_by_tgt.get(tgt, {}).get("ecapa_mean"),
                        real_cam=l0_by_tgt.get(tgt, {}).get("campplus_mean"),
                    )
                    for tgt in targets
                    if (tgt, n_val) in l4_f5_items
                }
                if sub:
                    tier_scores[f"L4_f5_bank_n{n_val}"] = sub
        if l5_f5_items and "L5" in req_levels:
            tier_scores["L5_f5_p8resid"] = {
                tgt: rig.score_group(
                    items=rows,
                    ref_paths=[Path(c["wav"]) for c in targets[tgt]["ref_tiers"][tk]["clips"]],
                    p8_ecapa_items=l6_by_tgt.get(tgt, {}).get("ecapa_items"),
                    p8_cam_items=l6_by_tgt.get(tgt, {}).get("campplus_items"),
                    real_ecapa=l0_by_tgt.get(tgt, {}).get("ecapa_mean"),
                    real_cam=l0_by_tgt.get(tgt, {}).get("campplus_mean"),
                )
                for tgt, rows in l5_f5_items.items()
            }

        scores_by_tier[tk] = tier_scores

    # Mel-ablation scoring (at 30s tier if available, else first tier)
    mel_ab_scores: dict[str, dict[str, Any]] = {}
    if mel_ablation_items:
        ref_tk = "30s" if "30s" in tier_keys else tier_keys[0]
        for tgt, grp_map in mel_ablation_items.items():
            ref_ps = [Path(c["wav"]) for c in targets[tgt]["ref_tiers"][ref_tk]["clips"]]
            mel_ab_scores[tgt] = {
                grp: rig.score_group(items=rows, ref_paths=ref_ps, run_asr=False)
                for grp, rows in grp_map.items()
                if rows
            }

    # L6 6-paragraph story scoring (welt & sparkle at 30s tier)
    story_scores: dict[str, Any] = {}
    if "L6" in req_levels and ("30s" in tier_keys):
        profs_30 = {sp: profs_by_tgt_tier[(sp, "30s")] for sp in ("welt", "sparkle")}
        refs_30 = {sp: [Path(c["wav"]) for c in targets[sp]["ref_tiers"]["30s"]["clips"]] for sp in ("welt", "sparkle")}
        story_scores = _run_l6_stories(eng, profs_30, refs_30, rig, wav_dir)

    # Compute split summaries (dev / heldout / all)
    def _agg_split(tier_dict: dict[str, dict[str, Any]], split_name: str | None) -> dict[str, dict[str, Any]]:
        out_agg: dict[str, dict[str, Any]] = {}
        for lvl_name, by_tgt in tier_dict.items():
            sel = [
                (tgt, row)
                for tgt, row in by_tgt.items()
                if split_name is None or targets[tgt]["split"] == split_name
            ]
            if not sel:
                continue
            ecs = [float(r["ecapa_mean"]) for _, r in sel if r.get("ecapa_mean") is not None]
            cms = [float(r["campplus_mean"]) for _, r in sel if r.get("campplus_mean") is not None]
            cers = [float(r["cer"]) for _, r in sel if r.get("cer") is not None]
            gcs_e = [float(r["ecapa_gap_closure"]) for _, r in sel if r.get("ecapa_gap_closure") is not None]
            gcs_c = [float(r["campplus_gap_closure"]) for _, r in sel if r.get("campplus_gap_closure") is not None]
            out_agg[lvl_name] = {
                "n_targets": len(sel),
                "targets": [t for t, _ in sel],
                "ecapa_mean": round(float(np.mean(ecs)), 4) if ecs else None,
                "campplus_mean": round(float(np.mean(cms)), 4) if cms else None,
                "cer_mean": round(float(np.mean(cers)), 4) if cers else None,
                "ecapa_gap_closure_mean": round(float(np.mean(gcs_e)), 4) if gcs_e else None,
                "campplus_gap_closure_mean": round(float(np.mean(gcs_c)), 4) if gcs_c else None,
            }
        return out_agg

    split_summaries: dict[str, dict[str, Any]] = {}
    for tk, td in scores_by_tier.items():
        split_summaries[tk] = {
            "dev": _agg_split(td, "dev"),
            "heldout": _agg_split(td, "heldout"),
            "all": _agg_split(td, None),
        }

    # Strip raw per-item lists from gate summary while keeping full detail in ladder.json
    report = {
        "schema": "zh-nat-p9-ladder-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "f5_dir": str(f5_dir) if f5_dir else None,
        "levels": req_levels,
        "ref_tiers": tier_keys,
        "models": {"sv1": "ecapa-voxceleb", "sv2": "campplus-zh-cn", "asr": None if skip_asr else "faster-whisper/large-v3-turbo"},
        "split_summaries": split_summaries,
        "scores_by_tier": scores_by_tier,
        "mel_ablation_30s": mel_ab_scores,
        "story_scores_30s": story_scores,
    }
    write_json(out_root / "ladder.json", report)

    md_text = _render_ladder_markdown(report, targets)
    (out_root / "ladder.md").write_text(md_text, encoding="utf-8")

    # Archive compact gate files (strip heavy per-item arrays)
    gate_tag = "p9_phase0_full_ladder" if f5_dir else "p9_phase0_local_ladder"
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    compact_scores: dict[str, Any] = {}
    for tk, lvls in scores_by_tier.items():
        compact_scores[tk] = {
            lv: {
                tgt: {k: v for k, v in row.items() if k not in ("ecapa_items", "campplus_items")}
                for tgt, row in by_t.items()
            }
            for lv, by_t in lvls.items()
        }
    gate_doc = {**report, "scores_by_tier": compact_scores}
    write_json(GATE_DIR / f"{gate_tag}.json", gate_doc)
    (GATE_DIR / f"{gate_tag}.md").write_text(md_text, encoding="utf-8")
    log(f"[P9-Ladder] Wrote {out_root / 'ladder.md'} and {GATE_DIR / (gate_tag + '.md')}", flush=True)
    return report


def _render_ladder_markdown(report: dict[str, Any], targets: dict[str, Any]) -> str:
    lines = [
        "# Stage P9 Phase 0 天花板阶梯报告（ECAPA + CAM++ + Whisper CER）",
        "",
        f"- 生成时间：`{report['generated_at']}`",
        f"- 评测层级：`{', '.join(report['levels'])}` | 参考分档：`{', '.join(report['ref_tiers'])}`",
        "",
        "## 一、分档 × 分割汇总（30s 为主验收口径）",
        "",
        "| 分档 | 分割 | 层级 | 目标数 | ECAPA | CAM++ | CER | ECAPA GapClosure | CAM++ GapClosure |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tk, sdict in report["split_summaries"].items():
        for sp_name in ("dev", "heldout", "all"):
            for lv, row in sdict.get(sp_name, {}).items():
                ec = f"{row['ecapa_mean']:.4f}" if row["ecapa_mean"] is not None else "-"
                cm = f"{row['campplus_mean']:.4f}" if row["campplus_mean"] is not None else "-"
                cer = f"{row['cer_mean']:.4f}" if row["cer_mean"] is not None else "-"
                ge = f"{row['ecapa_gap_closure_mean']:+.3f}" if row["ecapa_gap_closure_mean"] is not None else "-"
                gc = f"{row['campplus_gap_closure_mean']:+.3f}" if row["campplus_gap_closure_mean"] is not None else "-"
                lines.append(f"| `{tk}` | `{sp_name}` | `{lv}` | {row['n_targets']} | {ec} | {cm} | {cer} | {ge} | {gc} |")

    # Detailed 30s table
    main_tk = "30s" if "30s" in report["scores_by_tier"] else report["ref_tiers"][0]
    lines += [
        "",
        f"## 二、主口径（`{main_tk}` 参考）逐目标明细",
        "",
        "| 目标 | 分割 | 层级 | ECAPA [95% CI] | CAM++ [95% CI] | CER | ECAPA GapClosure | CAM++ GapClosure |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for tgt in targets:
        sp = targets[tgt]["split"]
        for lv, by_t in report["scores_by_tier"][main_tk].items():
            if tgt not in by_t:
                continue
            r = by_t[tgt]
            ec = f"{r['ecapa_mean']:.4f} {r['ecapa_ci95']}" if r.get("ecapa_mean") is not None else "-"
            cm = f"{r['campplus_mean']:.4f} {r['campplus_ci95']}" if r.get("campplus_mean") is not None else "-"
            cer = f"{r['cer']:.4f}" if r.get("cer") is not None else "-"
            ge = f"{r['ecapa_gap_closure']:+.3f}" if r.get("ecapa_gap_closure") is not None else "-"
            gc = f"{r['campplus_gap_closure']:+.3f}" if r.get("campplus_gap_closure") is not None else "-"
            lines.append(f"| `{tgt}` | `{sp}` | `{lv}` | {ec} | {cm} | {cer} | {ge} | {gc} |")

    if report.get("mel_ablation_30s"):
        lines += [
            "",
            "## 三、L4r 真录专属底座 Mel-DCT 分组 C0 替换诊断（定位同人缺口）",
            "",
            "| 目标 | 分组 | ECAPA | CAM++ | CER |",
            "|---|---|---:|---:|---:|",
        ]
        for tgt, gmap in report["mel_ablation_30s"].items():
            for grp, r in gmap.items():
                ec = f"{r['ecapa_mean']:.4f}" if r.get("ecapa_mean") is not None else "-"
                cm = f"{r['campplus_mean']:.4f}" if r.get("campplus_mean") is not None else "-"
                cer = f"{r['cer']:.4f}" if r.get("cer") is not None else "-"
                lines.append(f"| `{tgt}` | `{grp}` | {ec} | {cm} | {cer} |")

    if report.get("story_scores_30s"):
        lines += [
            "",
            "## 四、L6 长故事物理与双声纹基线（30s 参考）",
            "",
            "| 样本 | ECAPA | CAM++ | `drop18` | `drop24` | `realism_ok` | `loudness_ok` |",
            "|---|---:|---:|---:|---:|:---:|:---:|",
        ]
        for k, r in report["story_scores_30s"].items():
            lines.append(
                f"| `{k}` | {r['ecapa_sim']:.4f} | {r['campplus_sim']:.4f} | {r['drop18']} | {r['drop24']} | {r['realism_ok']} | {r['loudness_ok']} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 Phase 0 ceiling ladder evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Run ceiling ladder evaluation")
    p_run.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p_run.add_argument("--levels", type=str, default="L0,L1,L4r,L6")
    p_run.add_argument("--ref-secs", type=str, default="10,30,60")
    p_run.add_argument("--f5-dir", type=Path, default=None)
    p_run.add_argument("--mel-ablation", action="store_true")
    p_run.add_argument("--skip-asr", action="store_true")
    args = parser.parse_args(argv)

    lvls = [x.strip() for x in args.levels.split(",") if x.strip()]
    rsecs = [int(x.strip()) for x in args.ref_secs.split(",") if x.strip()]
    run_ceiling_ladder(
        manifest_path=args.manifest,
        levels=lvls,
        ref_secs=rsecs,
        f5_dir=args.f5_dir,
        mel_ablation=bool(args.mel_ablation),
        skip_asr=bool(args.skip_asr),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
