"""Stage P8 Track 8B/Router Diagnostic: ssb0073 Base Routing & Stage 16 Attribution on ZH_DEV10.

Read-only diagnostic (strictly 0.0 MB runtime ML weights; zero edits to `exp_20_pybot_larynx/`
or Track 8A/8B/8C modules). Compares:
  1. `f5_zh_male_v2_500` (default P7/P8 route for `ssb0073`)
  2. `studio_zh_male_500` (forced via mock/patch on `zh_p7_runtime.select_zh_p7_base`)
  3. Stage 16 `male_s16` (`zh_p7_preset="off"`, standard V10/M12 baseline)
under Track 8A v2 (`_P8ASpectralPatch`), reporting `sim_tgt`, `sim_src`, `CER_norm`, and
4-band LTAS / voiced spectral deltas.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .m15_lj_data import write_json
from .zh_nat_p6_bank import _human_ref_acoustic_stats, _read_24k_pcm, load_p6_zh_eval_texts, normalize_zh_cer_text
from .zh_nat_p6_male_v2 import BANK_NAME as MALE_V2_BANK
from .zh_nat_p6_studio_male import BANK_NAME as STUDIO_MALE_BANK
from .zh_p7_highorder_clone import _materialize_p7_refs
from .zh_p7_phase3_eval import _build_source_base_embeddings
from .zh_p8_diag import P8_OUT_ROOT, SPECTRAL_BANDS_HZ, compute_4band_residuals, compute_4band_spectral_stats
from .zh_p8_spectral import P8_DEFAULT_PRESET, _P8ASpectralPatch


class _ForcedZhP7BasePatch:
    """Reusable context manager forcing `zh_p7_runtime.select_zh_p7_base` to a chosen bank."""

    def __init__(self, bank_name: str) -> None:
        if bank_name not in _rt.ZH_P7_BANKS:
            raise ValueError(f"Unknown bank {bank_name!r}; expected one of {tuple(_rt.ZH_P7_BANKS)}")
        self.bank_name = bank_name
        self._patcher: Any = None

    def __enter__(self) -> _ForcedZhP7BasePatch:
        real_fn = _rt.select_zh_p7_base
        spec = _rt.ZH_P7_BANKS[self.bank_name]
        bank_name = self.bank_name

        def _forced(tgt_prof: Any, *, base_policy: str = "auto", zh_p7_dir: Path | str | None = None) -> dict[str, Any]:
            res = real_fn(tgt_prof, base_policy=base_policy, zh_p7_dir=zh_p7_dir)
            d = Path(zh_p7_dir) if zh_p7_dir is not None else _rt.ZH_P7_DIR
            d_str = str(d.resolve())
            bp = _rt._load_bank_zh_profile(d_str, bank_name) if _rt._bank_files_ready(d, bank_name) else None
            base_syl = float(bp.syllable_rate_hz) if bp is not None else float(spec["default_syl_rate_hz"])
            base_bri = float(bp.bri_formant_sharp_db) if bp is not None else float(spec["default_bri_db"])
            rc, vp, uvc = _rt._compute_base_rate_and_clarity(base_syl, base_bri, same_domain_voiced=True)
            return {
                **res,
                "bank_name": bank_name,
                "canon_base": spec["canon_base"],
                "base_policy": spec["base_policy"],
                "rate_comp": float(rc),
                "presence_np": float(vp),
                "uv_crisp_np": float(uvc),
                "forced_override": True,
            }

        self._patcher = patch.object(_rt, "select_zh_p7_base", _forced)
        self._patcher.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        patcher = self._patcher
        self._patcher = None
        return patcher.__exit__(exc_type, exc, tb) if patcher is not None else False


def run_router_diag(
    *,
    out_root: Path = P8_OUT_ROOT,
    spectral_preset: str = P8_DEFAULT_PRESET,
    include_welt: bool = True,
    log=print,
) -> dict[str, Any]:
    """Run `ssb0073` (and optional `welt`) base-routing diagnostic under Track 8A v2 + Stage 16."""
    from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_p7_refs()
    ref_wavs = {sp: [_read_24k_pcm(p)[0] for p in ref_map[sp]] for sp in ("ssb0073", "welt")}
    human_spec_stats = {sp: compute_4band_spectral_stats(ref_wavs[sp]) for sp in ref_wavs}
    human_stats = {sp: _human_ref_acoustic_stats(ref_map[sp]) for sp in ref_wavs}

    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p8_diag_ssb0073", profile_id="p7_eval_ssb0073")
    with eng._clone_lock:
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
    for sp, prof in (("ssb0073", ssb73_prof), ("welt", welt_prof)):
        if getattr(prof, "p7_data", None) is None:
            prof.p7_data = _rt.enroll_zh_p7_speaker(ref_wavs[sp], prof)
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof

    route_ssb73 = _rt.select_zh_p7_base(ssb73_prof, base_policy="male_s16")
    route_welt = _rt.select_zh_p7_base(welt_prof, base_policy="male_s16")

    arms: list[dict[str, Any]] = [
        # ssb0073: 1) default v2, 2) forced studio, 3) Stage 16 male_s16 (rt & hq), + bare source baselines
        {"speaker": "ssb0073", "foil": "welt", "arm": "p8_v2_default", "pid": ssb73_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "clean_traj", "strength": 0.90, "default_bank": MALE_V2_BANK, "patches": [_P8ASpectralPatch(preset=spectral_preset)]},
        {"speaker": "ssb0073", "foil": "welt", "arm": "p8_studio_forced", "pid": ssb73_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "clean_traj", "strength": 0.90, "default_bank": STUDIO_MALE_BANK, "patches": [_ForcedZhP7BasePatch(STUDIO_MALE_BANK), _P8ASpectralPatch(preset=spectral_preset)]},
        {"speaker": "ssb0073", "foil": "welt", "arm": "s16_off_rt", "pid": ssb73_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "off", "strength": 0.90, "default_bank": "male_s16", "patches": []},
        {"speaker": "ssb0073", "foil": "welt", "arm": "s16_off_hq", "pid": ssb73_prof.profile_id, "policy": "male_s16", "qt": "hq", "preset": "off", "strength": 0.90, "default_bank": "male_s16", "patches": []},
        {"speaker": "ssb0073", "foil": "welt", "arm": "bare_v2", "pid": ssb73_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "clean_traj", "strength": 0.0, "default_bank": MALE_V2_BANK, "patches": []},
        {"speaker": "ssb0073", "foil": "welt", "arm": "bare_studio", "pid": ssb73_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "clean_traj", "strength": 0.0, "default_bank": STUDIO_MALE_BANK, "patches": [_ForcedZhP7BasePatch(STUDIO_MALE_BANK)]},
    ]
    if include_welt:
        arms.extend([
            {"speaker": "welt", "foil": "ssb0073", "arm": "p8_studio_default", "pid": welt_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "clean_traj", "strength": 0.90, "default_bank": STUDIO_MALE_BANK, "patches": [_P8ASpectralPatch(preset=spectral_preset)]},
            {"speaker": "welt", "foil": "ssb0073", "arm": "p8_v2_forced", "pid": welt_prof.profile_id, "policy": "male_s16", "qt": "realtime", "preset": "clean_traj", "strength": 0.90, "default_bank": MALE_V2_BANK, "patches": [_ForcedZhP7BasePatch(MALE_V2_BANK), _P8ASpectralPatch(preset=spectral_preset)]},
            {"speaker": "welt", "foil": "ssb0073", "arm": "s16_off_hq", "pid": welt_prof.profile_id, "policy": "male_s16", "qt": "hq", "preset": "off", "strength": 0.90, "default_bank": "male_s16", "patches": []},
        ])

    # Bare Stage 16 male_s16 clip samples (5 utterances) to obtain exact male_s16 source embedding
    bare_s16_16k: list[np.ndarray] = []
    for _, txt in dev10[:5]:
        rec0 = eng.synthesize_segment(
            txt,
            {
                "engine_mode": "multilingual_s13",
                "quality_tier": "realtime",
                "base_voice_policy": "male_s16",
                "clone_profile_id": None,
                "clone_f0": False,
                "clone_rate": False,
                "zh_p7_preset": "off",
                "seed": STUDIO_SEED,
            },
        )
        bare_s16_16k.append(_to_16k(np.asarray(rec0.samples, dtype=np.float64)))

    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    arm_dyn: dict[str, dict[str, Any]] = {}
    arm_wavs: dict[str, list[np.ndarray]] = {}

    for spec in arms:
        key = f"{spec['speaker']}/{spec['arm']}"
        sp = spec["speaker"]
        wavs_out: list[np.ndarray] = []
        banks_used: set[str] = set()
        f0s: list[float] = []
        with ExitStack() as stack:
            for cm in spec["patches"]:
                stack.enter_context(cm)
            for uid, txt in dev10:
                rec = eng.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": spec["qt"],
                        "base_voice_policy": spec["policy"],
                        "clone_profile_id": spec["pid"],
                        "imitation_strength": float(spec["strength"]),
                        "habit_imitation_strength": 0.0,
                        "deep_habit": False,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": spec["preset"],
                        "seed": STUDIO_SEED,
                    },
                )
                if not check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"]:
                    raise RuntimeError(f"WAV sanity failed for {key}/{uid}")
                if rec.zh_p7_bank:
                    banks_used.add(str(rec.zh_p7_bank))
                if float(rec.f0_median_hz) > 40.0:
                    f0s.append(float(rec.f0_median_hz))
                arr = np.asarray(rec.samples, dtype=np.float64)
                wavs_out.append(arr)
                judge_jobs.append((key, uid, txt, _to_16k(arr)))

        syn_f0 = float(np.median(f0s)) if f0s else 0.0
        tgt_f0 = float(human_stats[sp]["f0_med_hz"])
        df0 = round(12.0 * math.log2(syn_f0 / tgt_f0), 2) if (syn_f0 > 40.0 and tgt_f0 > 40.0) else 0.0
        src_bank = sorted(banks_used)[0] if banks_used else spec["default_bank"]
        arm_wavs[key] = wavs_out
        arm_dyn[key] = {
            "speaker": sp,
            "foil": spec["foil"],
            "arm": spec["arm"],
            "src_bank": src_bank,
            "zh_p7_preset": spec["preset"],
            "quality_tier": spec["qt"],
            "f0_med_hz": round(syn_f0, 2),
            "delta_f0_st": df0,
        }
        log(f"[P8-Router-Diag] {key}: bank={src_bank} f0={syn_f0:.1f}Hz ({df0:+.2f}st)", flush=True)

    log(f"[P8-Router-Diag] Scoring {len(judge_jobs)} Mandarin WAVs with Judge...", flush=True)
    jm = JudgeModels(load_asr=True)
    src_embs = _build_source_base_embeddings(jm)
    src_embs["male_s16"] = _l2_norm(np.mean(np.stack([jm.embed(w) for w in bare_s16_16k], axis=0), axis=0))
    centroids = {
        sp: _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map[sp]], axis=0), axis=0))
        for sp in ref_wavs
    }
    embs = {(k, uid): jm.embed(w16) for k, uid, _, w16 in judge_jobs}
    with ThreadPoolExecutor(max_workers=6) as pool:
        asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "zh")), judge_jobs))

    scored: dict[str, Any] = {}
    for key, meta in arm_dyn.items():
        sp = meta["speaker"]
        foil = meta["foil"]
        src_bank = meta["src_bank"]
        tot_ed, tot_ref = 0, 0
        s_tgt, s_fl, s_src = [], [], []
        for jk, uid, ref_txt, _ in judge_jobs:
            if jk != key:
                continue
            ed = _edit_distance(normalize_zh_cer_text(ref_txt), normalize_zh_cer_text(asrs[(jk, uid)]))
            tot_ed += ed
            tot_ref += len(normalize_zh_cer_text(ref_txt))
            s_tgt.append(float(np.dot(embs[(jk, uid)], centroids[sp])))
            s_fl.append(float(np.dot(embs[(jk, uid)], centroids[foil])))
            s_src.append(float(np.dot(embs[(jk, uid)], src_embs[src_bank])))

        mt, mf, ms = float(np.mean(s_tgt)), float(np.mean(s_fl)), float(np.mean(s_src))
        syn_spec = compute_4band_spectral_stats(arm_wavs[key])
        res4 = compute_4band_residuals(syn_spec, human_spec_stats[sp])
        scored[key] = {
            **meta,
            "cer_norm": round(float(tot_ed / max(1, tot_ref)), 4),
            "total_edits": int(tot_ed),
            "total_ref_chars": int(tot_ref),
            "sim_tgt": round(mt, 4),
            "sim_src": round(ms, 4),
            "margin_src": round(mt - ms, 4),
            "sim_foil": round(mf, 4),
            "margin_foil": round(mt - mf, 4),
            "ltas_delta_db": res4["ltas_delta_db"],
            "voiced_delta_db": res4["voiced_delta_db"],
            "voiced_shape_rmse_db": res4["voiced_shape_rmse_db"],
        }

    doc = {
        "schema": "zh-nat-p8-router-diag-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "spectral_preset": spectral_preset,
        "router_decisions": {"ssb0073": route_ssb73, "welt": route_welt},
        "arms": scored,
    }
    write_json(out_root / "p8_router_diag.json", doc)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P8 ssb0073 routing diagnostic under Track 8A v2 & Stage 16.")
    ap.add_argument("--out-root", type=Path, default=P8_OUT_ROOT)
    ap.add_argument("--spectral-preset", type=str, default=P8_DEFAULT_PRESET)
    ap.add_argument("--no-welt", action="store_true")
    args = ap.parse_args()
    doc = run_router_diag(out_root=args.out_root, spectral_preset=args.spectral_preset, include_welt=not args.no_welt)
    print("\n=== Router Decisions ===")
    for sp, rt in doc["router_decisions"].items():
        print(f"  {sp:8s} -> {rt['bank_name']:20s} score={rt['score']} dists={rt['distances']}")
    print("\n=== ZH_DEV10 Results ===")
    for k, r in doc["arms"].items():
        ld = r["ltas_delta_db"]
        vd = r["voiced_delta_db"]
        print(
            f"  {k:28s} | bank={r['src_bank']:18s} | sim_tgt={r['sim_tgt']:.4f} | sim_src={r['sim_src']:.4f} "
            f"(m={r['margin_src']:+.4f}) | CER={r['cer_norm']:.4f} ({r['total_edits']:2d}) | "
            f"LTAS_d=[{ld['80_1000']:+.2f}, {ld['1000_2100']:+.2f}, {ld['2200_4500']:+.2f}, {ld['4500_7800']:+.2f}] | "
            f"VOI_d=[{vd['80_1000']:+.2f}, {vd['1000_2100']:+.2f}, {vd['2200_4500']:+.2f}, {vd['4500_7800']:+.2f}]"
        )


if __name__ == "__main__":
    main()
