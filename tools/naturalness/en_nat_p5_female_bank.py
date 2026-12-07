"""Stage P5: Pure-English Single-Speaker Female Bank Study (`sf_en_p4` precursor).

Mirrors Stage P4 for US English female speakers (`lnh` true 24 kHz `f0~185.9Hz`
training/teacher bank vs unseen `clb` and `slt` evaluation targets), strictly 0.0 MB runtime
neural network weights (`allow_pickle=False` `.npz`), zero SF Mandarin warping, and zero
leakage against `clb`/`slt` enrollment, `DEV_KEYS`, `RULER-R1`, `m15_lj_prosody`, and
`collect_locked_exclusions()`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.build_bdl_rms_split import CACHE as ARCTIC_CACHE
from exp_20_pybot_larynx.clone import xling_profile as _xp
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    load_voiced_pool,
)
from exp_20_pybot_larynx.clone.xling_profile import XlingCloneConfig
from exp_20_pybot_larynx.multilingual import knowledge_ipa_native as _kn
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import (
    _align_and_extract_en_speaker,
    _stratify_and_select_tokens,
    _worker_analyze_arctic_utt,
    _worker_init,
    normalize_en_text,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_v5_eval.metrics import check_wav_sanity
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_bank import (
    _build_bank_source_profile,
    _pack_english_only_kb,
    collect_p4_excluded_texts,
)
from .en_nat_step1 import DEV_KEYS, RULER_MANIFEST, STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .en_nat_step3_diag import (
    _longest_internal_unvoiced_gap_frames,
    _synth_s13,
    _voiced_f0_stats,
    band_stats_ctrl,
    make_isolated_contrast_profile,
)
from .en_nat_step3_gate20 import load_ruler_r1_cases
from .m15_lj_data import read_json, write_json

OUT_ROOT = EXP_DIR / "samples" / "en_nat_p5_female"
DEFAULT_UPLOAD_DIR = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p5-female-inputs"
DEFAULT_F5_DIR = REPO_ROOT.parent / ".cache" / "cloud_out" / "p5_f5_female_en_teacher"
BANKS: tuple[str, ...] = ("real_lnh_500", "f5_lnh_500")
SYSTEMS: tuple[str, ...] = ("studio_base", "stage15_sf_hq", "real_lnh_500", "f5_lnh_500")
XLING_MODES: tuple[str, ...] = ("raw_sf", "src_only", "male_parity")


def _xling_cfg_for_mode(mode: str) -> XlingCloneConfig | None:
    """Return offline `XlingCloneConfig` override isolating the `sf` xling-branch behavior."""
    if mode not in XLING_MODES:
        raise ValueError(f"Unsupported xling_mode={mode!r}; expected {XLING_MODES}")
    if mode == "raw_sf":
        return None
    if mode == "src_only":
        return XlingCloneConfig(use_synth_source_for_xling=True)
    return XlingCloneConfig(
        use_synth_source_for_xling=True,
        strength_scale=0.86,
        mel_coral_d0=8,
        mel_coral_split_k=12,
        mel_coral_alpha_lo=0.05,
        mel_coral_alpha_hi=0.72,
    )


def _is_valid_audio_bytes(raw: bytes) -> bool:
    """Validate audio bytes directly on disk (immune to stale pre-scale manifest flags)."""
    try:
        arr, sr_in = sf.read(io.BytesIO(raw), dtype="float64")
    except Exception:
        return False
    arr = np.asarray(arr, dtype=np.float64).squeeze()
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return False
    dur_s = float(arr.size) / float(max(1, int(sr_in)))
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    return bool(dur_s >= 0.35 and rms > 1e-4 and peak <= 1.0 + 1e-4)


def _load_arctic_speaker_rows(speaker: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    shards = sorted(ARCTIC_CACHE.glob(f"{speaker}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No {speaker}-*.parquet shards found in {ARCTIC_CACHE}")
    rows: list[dict[str, Any]] = []
    for sh in shards:
        rows.extend(pq.ParquetFile(sh).read(columns=["file", "text", "audio"]).to_pylist())
    return rows


def _to_24k_pcm(audio_bytes: bytes) -> tuple[np.ndarray, float]:
    arr, sr_in = sf.read(io.BytesIO(audio_bytes), dtype="float64")
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    dur_s = len(arr) / float(sr_in)
    if int(sr_in) != SR:
        g = math.gcd(SR, int(sr_in))
        arr = resample_poly(arr, SR // g, int(sr_in) // g)
    return _rms_norm(arr, target_dbfs=-20.0), dur_s


def _arctic_utt_suffix(file_name: str) -> str:
    stem = Path(str(file_name)).stem
    return stem.split("-", 1)[-1] if "-" in stem else stem


def ensure_female_enrollment(
    *,
    out_root: Path = OUT_ROOT,
    n_clips: int = 6,
) -> tuple[list[Path], list[Path], set[str]]:
    """Deterministically materialize 6 disjoint clean enrollment WAVs each for `clb` and `slt`."""
    enroll_dir = out_root / "enroll"
    manifest_p = enroll_dir / "enroll_manifest.json"
    if manifest_p.is_file():
        mf = read_json(manifest_p)
        clb_ps = [Path(p) for p in mf["clb_paths"]]
        slt_ps = [Path(p) for p in mf["slt_paths"]]
        if len(clb_ps) == n_clips and len(slt_ps) == n_clips and all(p.is_file() for p in clb_ps + slt_ps):
            return clb_ps, slt_ps, set(mf["excluded_texts_norm"])

    base_excl = collect_p4_excluded_texts()
    clb_rows = {_arctic_utt_suffix(r["file"]): r for r in _load_arctic_speaker_rows("clb")}
    slt_rows = {_arctic_utt_suffix(r["file"]): r for r in _load_arctic_speaker_rows("slt")}

    selected: list[tuple[str, str, str, bytes, bytes]] = []
    for suf in sorted(set(clb_rows) & set(slt_rows)):
        rc, rs = clb_rows[suf], slt_rows[suf]
        txt = str(rc["text"]).strip()
        nt = normalize_en_text(txt)
        if not nt or nt in base_excl:
            continue
        wc, dc = _to_24k_pcm(rc["audio"]["bytes"])
        ws, ds = _to_24k_pcm(rs["audio"]["bytes"])
        if 2.8 <= dc <= 5.8 and 2.8 <= ds <= 5.8:
            selected.append((suf, txt, nt, rc["audio"]["bytes"], rs["audio"]["bytes"]))

    if len(selected) < n_clips:
        raise RuntimeError(f"Insufficient shared clb/slt enrollment candidates: {len(selected)} < {n_clips}")

    ixs = np.linspace(0, min(len(selected) - 1, n_clips * 12), n_clips, dtype=int)
    chosen = [selected[int(ix)] for ix in ixs]

    clb_ps, slt_ps = [], []
    excl_norms: set[str] = set()
    rows_meta: list[dict[str, str]] = []
    for suf, txt, nt, bc, bs in chosen:
        excl_norms.add(nt)
        wc, _ = _to_24k_pcm(bc)
        ws, _ = _to_24k_pcm(bs)
        pc = enroll_dir / "clb" / f"clb_{suf}.wav"
        ps = enroll_dir / "slt" / f"slt_{suf}.wav"
        pc.parent.mkdir(parents=True, exist_ok=True)
        ps.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(pc), wc.astype(np.float32), SR, subtype="PCM_16")
        sf.write(str(ps), ws.astype(np.float32), SR, subtype="PCM_16")
        clb_ps.append(pc)
        slt_ps.append(ps)
        rows_meta.append({"suffix": suf, "text": txt, "norm": nt})

    write_json(
        manifest_p,
        {
            "schema": "en-nat-p5-female-enroll-v1",
            "clb_paths": [str(p) for p in clb_ps],
            "slt_paths": [str(p) for p in slt_ps],
            "excluded_texts_norm": sorted(excl_norms),
            "items": rows_meta,
        },
    )
    return clb_ps, slt_ps, excl_norms


def collect_p5_excluded_texts(*, out_root: Path = OUT_ROOT, extra_norms: set[str] | None = None) -> set[str]:
    """Collect all P4 exclusions plus `clb`/`slt` enrollment prompt texts."""
    out = set(collect_p4_excluded_texts())
    mf_p = out_root / "enroll" / "enroll_manifest.json"
    if mf_p.is_file():
        mf = read_json(mf_p)
        out.update(str(x) for x in mf.get("excluded_texts_norm", []) if x)
    if extra_norms:
        out.update(extra_norms)
    return out


def prepare_p5_inputs(
    *,
    n_utts: int = 500,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    out_root: Path = OUT_ROOT,
) -> dict[str, Any]:
    """Build zero-leakage `f5_lnh_500` prompts + independent `ref_lnh.wav` for Colab."""
    clb_ps, slt_ps, enr_norms = ensure_female_enrollment(out_root=out_root)
    excluded = collect_p5_excluded_texts(out_root=out_root, extra_norms=enr_norms)
    lnh_rows = _load_arctic_speaker_rows("lnh")

    clean_lnh: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for r in lnh_rows:
        txt = str(r["text"]).strip()
        nt = normalize_en_text(txt)
        if not nt or nt in excluded or nt in seen_norm:
            continue
        seen_norm.add(nt)
        uid = Path(str(r["file"])).stem
        clean_lnh.append({"id": f"lnh_{uid}", "text": txt, "norm": nt, "audio_bytes": r["audio"]["bytes"]})

    if len(clean_lnh) < n_utts + 50:
        raise RuntimeError(f"Insufficient disjoint lnh rows: {len(clean_lnh)} < {n_utts + 50}")

    lnh_train = clean_lnh[:n_utts]
    ref_pool = clean_lnh[n_utts : n_utts + 150]
    best_ref = None
    best_dist = float("inf")
    for cand in ref_pool:
        arr_24, dur = _to_24k_pcm(cand["audio_bytes"])
        if 4.0 <= dur <= 7.5:
            d = abs(dur - 5.5)
            if d < best_dist:
                best_dist = d
                best_ref = (cand, arr_24, dur)
    if best_ref is None:
        raise RuntimeError("No suitable 4.0-7.5s independent reference clip found in lnh[500:650]")
    ref_item, ref_24, ref_dur = best_ref

    all_norms = {x["norm"] for x in lnh_train} | {ref_item["norm"]}
    assert not (all_norms & excluded), "Zero-leakage violation in prepare_p5_inputs!"
    assert ref_item["norm"] not in {x["norm"] for x in lnh_train}

    upload_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(upload_dir / "ref_lnh.wav"), ref_24.astype(np.float32), SR, subtype="PCM_16")
    prompts_doc = {
        "schema": "pybot-p5-female-inputs-v1",
        "ref_wav": "ref_lnh.wav",
        "ref_id": ref_item["id"],
        "ref_text": ref_item["text"],
        "ref_duration_s": round(ref_dur, 4),
        "subsets": {
            "f5_lnh_500": [{"id": x["id"], "text": x["text"]} for x in lnh_train],
        },
    }
    write_json(upload_dir / "prompts_p5_female.json", prompts_doc)

    audit = {
        "schema": "en-nat-p5-female-split-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_excluded_texts": len(excluded),
        "n_clb_enroll": len(clb_ps),
        "n_slt_enroll": len(slt_ps),
        "ref_clip": {"id": ref_item["id"], "text": ref_item["text"], "duration_s": round(ref_dur, 4)},
        "n_lnh_500": len(lnh_train),
        "zero_overlap_verified": True,
        "upload_dir": str(upload_dir),
    }
    write_json(out_root / "split_audit.json", audit)
    return audit


def _load_p5_bank_tasks(bank_name: str, *, upload_dir: Path, f5_dir: Path) -> list[tuple[str, str, str, bytes]]:
    prompts = read_json(upload_dir / "prompts_p5_female.json")
    if bank_name == "real_lnh_500":
        target_ids = {r["id"]: r["text"] for r in prompts["subsets"]["f5_lnh_500"]}
        lnh_rows = _load_arctic_speaker_rows("lnh")
        by_id: dict[str, tuple[str, str, str, bytes]] = {}
        for r in lnh_rows:
            uid = f"lnh_{Path(str(r['file'])).stem}"
            if uid in target_ids:
                by_id[uid] = (uid, bank_name, str(target_ids[uid]), r["audio"]["bytes"])
        tasks = [by_id[r["id"]] for r in prompts["subsets"]["f5_lnh_500"] if r["id"] in by_id]
        if len(tasks) != len(prompts["subsets"]["f5_lnh_500"]):
            raise RuntimeError(f"Missing real_lnh_500 rows: {len(tasks)}")
        return tasks

    if bank_name == "f5_lnh_500":
        mf_p = f5_dir / "manifest.json"
        if not mf_p.is_file():
            raise FileNotFoundError(f"Missing Colab F5 manifest: {mf_p}")
        mf = read_json(mf_p)
        tasks = []
        for rec in mf["records"]:
            if rec.get("subset") != "f5_lnh_500":
                continue
            wp = f5_dir / str(rec["wav"])
            if not wp.is_file():
                continue
            raw = wp.read_bytes()
            if _is_valid_audio_bytes(raw):
                tasks.append((str(rec["id"]), bank_name, str(rec["text"]), raw))
        if len(tasks) < 50:
            raise RuntimeError(f"Insufficient valid WAVs for {bank_name}: {len(tasks)}")
        return tasks

    raise ValueError(f"Unsupported bank_name={bank_name!r}")


def build_p5_bank(
    bank_name: str,
    *,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    f5_dir: Path = DEFAULT_F5_DIR,
    out_root: Path = OUT_ROOT,
    workers: int = 6,
    log=print,
) -> dict[str, Any]:
    """Extract & pack one pure-English single-female 0.0 MB bank without SF warping."""
    t0 = time.perf_counter()
    bank_dir = out_root / bank_name
    bank_dir.mkdir(parents=True, exist_ok=True)
    tasks = _load_p5_bank_tasks(bank_name, upload_dir=upload_dir, f5_dir=f5_dir)
    log(f"[P5-Build] Analyzing {len(tasks)} utterances for {bank_name} (workers={workers})...", flush=True)

    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
        recs = list(ex.map(_worker_analyze_arctic_utt, tasks, chunksize=16))

    ixs = np.linspace(0, len(recs) - 1, min(24, len(recs)), dtype=int)
    dry_waves = [_rms_norm(recs[int(ix)]["wav"].astype(np.float64), target_dbfs=-20.0) for ix in ixs]
    dry_prof = extract_clone_profile(dry_waves, name=f"P5_{bank_name}_DRY", profile_id=f"p5_{bank_name}_dry", orig_sr_hint=SR, include_codebook=False)

    dry_prof_p = bank_dir / f"{bank_name}_dry_profile.json"
    dry_prof_p.write_text(json.dumps(dry_prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    f0_vals, amp_vals = [], []
    for rec in recs:
        fe = rec["feats"]
        vm = fe.voiced & (fe.f0_hz > 55.0)
        if np.any(vm):
            f0_vals.append(float(np.median(fe.f0_hz[vm])))
            amp_vals.append(float(np.median(np.mean(fe.log_env[vm, 1:257], axis=1))))
    spk_f0 = float(np.median(f0_vals)) if f0_vals else float(dry_prof.f0_median_hz)
    ref_amp = float(np.median(amp_vals)) if amp_vals else -4.6

    utt_toks = _align_and_extract_en_speaker((bank_name, recs, None, None))
    annotated = [tok for ut in utt_toks for tok in ut]
    picked = _stratify_and_select_tokens(annotated, lang="en", max_total_tokens=20000, max_per_ctx=45)

    kb_path = bank_dir / f"knowledge_{bank_name}.npz"
    pack_info = _pack_english_only_kb(
        en_picked=picked,
        speaker_f0_med_hz=spk_f0,
        ref_log_amp=ref_amp,
        n_train_utts=len(recs),
        out_path=kb_path,
        k_max=6,
    )
    prof_texts = [recs[int(ix)]["text"] for ix in ixs]
    src_info = _build_bank_source_profile(bank_name=bank_name, kb_path=kb_path, dry_prof=dry_prof, texts=prof_texts, out_dir=bank_dir)

    summary = {
        "schema": "en-nat-p5-female-build-v1",
        "bank": bank_name,
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "warped_to_zh": False,
        "n_utts_used": len(recs),
        "n_annotated_tokens": len(annotated),
        "speaker_f0_med_hz": round(spk_f0, 2),
        "ref_log_amp": round(ref_amp, 4),
        "kb_path": str(kb_path),
        "dry_profile_path": str(dry_prof_p),
        **pack_info,
        "source_profile": src_info,
        "build_time_s": round(time.perf_counter() - t0, 2),
    }
    write_json(bank_dir / "build_summary.json", summary)
    log(
        f"[P5-Build-Done] {bank_name}: utts={len(recs)} tokens={pack_info['n_tokens_used']} "
        f"f0={spk_f0:.1f}Hz size={pack_info['npz_size_mb']}MB time={summary['build_time_s']}s",
        flush=True,
    )
    return summary


def eval_p5_system(
    system_name: str,
    *,
    out_root: Path = OUT_ROOT,
    skip_judge: bool = False,
    xling_mode: str = "raw_sf",
    report_name: str = "eval_report.json",
    log=print,
) -> dict[str, Any]:
    """Evaluate `studio_base`, `stage15_sf_hq`, `real_lnh_500`, or `f5_lnh_500` on `clb` + `slt`."""
    if system_name not in SYSTEMS:
        raise ValueError(f"Unsupported system_name={system_name!r}; expected {SYSTEMS}")
    if xling_mode not in XLING_MODES:
        raise ValueError(f"Unsupported xling_mode={xling_mode!r}; expected {XLING_MODES}")

    sys_dir = out_root / system_name
    sys_dir.mkdir(parents=True, exist_ok=True)
    clb_enroll, slt_enroll, _ = ensure_female_enrollment(out_root=out_root)
    clb_prof = extract_clone_profile_from_wavs(clb_enroll, name="p5_clb", profile_id="p5_eval_clb")
    slt_prof = extract_clone_profile_from_wavs(slt_enroll, name="p5_slt", profile_id="p5_eval_slt")

    mf = read_json(RULER_MANIFEST)
    by_key = {str(t["key"]): t for t in mf["trials"]}
    dev_texts = [(k, str(by_key[k]["text"])) for k in DEV_KEYS]
    short_c, long_c = load_ruler_r1_cases(speaker="bdl")
    r1_cases = short_c + long_c

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    f0_lo = make_isolated_contrast_profile(clb_prof, profile_id="p5_f0_lo", f0_ratio=2.0 ** (-2.0 / 12.0))
    f0_hi = make_isolated_contrast_profile(clb_prof, profile_id="p5_f0_hi", f0_ratio=2.0 ** (+2.0 / 12.0))
    rt_sl = make_isolated_contrast_profile(clb_prof, profile_id="p5_rate_slow", rate_ratio=0.82)
    rt_fs = make_isolated_contrast_profile(clb_prof, profile_id="p5_rate_fast", rate_ratio=1.18)
    with eng._clone_lock:
        for p in (clb_prof, slt_prof, f0_lo, f0_hi, rt_sl, rt_fs):
            eng._clone_profiles[p.profile_id] = p

    def _run_synth(txt: str, *, profile_id: str, clone_f0: bool = True, clone_rate: bool = False, **ov: Any):
        if system_name == "studio_base":
            return eng.synthesize_segment(
                txt,
                {"engine_mode": "studio", "clone_profile_id": profile_id, "clone_f0": clone_f0, "clone_rate": clone_rate, "seed": STUDIO_SEED, **ov},
            )
        return _synth_s13(
            eng,
            txt,
            profile_id=profile_id,
            base_voice_policy="female_sf",
            quality_tier="hq",
            deep_habit=False,
            clone_f0=clone_f0,
            clone_rate=clone_rate,
            **ov,
        )

    real_apply = _xp.apply_xling_clone_to_control
    cfg_ov = _xling_cfg_for_mode(xling_mode)
    ctx_patches = []
    if system_name in BANKS:
        kb_path = sys_dir / f"knowledge_{system_name}.npz"
        dry_prof = VoiceCloneProfile.from_json((sys_dir / f"{system_name}_dry_profile.json").read_text(encoding="utf-8"))
        src_prof = VoiceCloneProfile.from_json((sys_dir / f"{system_name}_en_profile.json").read_text(encoding="utf-8"))
        src_prof.voiced_pool = load_voiced_pool(sys_dir / f"{system_name}_en_pool.npz")
        kb = MultilingualIPAKnowledge.load(kb_path)
        coh = dry_prof.reconstruct_coherent_phasor()
        ctx_patches = [
            patch("exp_20_pybot_larynx.multilingual.renderer._resolve_base_choice", lambda *a, **kw: ("sf", system_name, "p5_eval", {}, {}, kb)),
            patch("exp_20_pybot_larynx.multilingual.renderer.get_coherent_phasor_for_base", lambda *a, **kw: coh),
            patch("exp_20_pybot_larynx.clone.xling_profile.load_base_source_profile", lambda *a, **kw: src_prof),
        ]
        if cfg_ov is not None:
            def _wrapped_apply(*args, **kwargs):
                if kwargs.get("cfg") is None:
                    kwargs["cfg"] = cfg_ov
                return real_apply(*args, **kwargs)
            ctx_patches.append(patch("exp_20_pybot_larynx.clone.xling_profile.apply_xling_clone_to_control", _wrapped_apply))

    real_native = _kn.build_multilingual_native_control
    real_synth_v2 = _mr.synthesize_larynx_v2
    pre_taper_trace: dict[str, Any] = {}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    agg_dyn: dict[str, list[dict[str, Any]]] = {"clb_dev10": [], "clb_r1_20": [], "slt_dev10": []}

    from contextlib import ExitStack
    with ExitStack() as stack:
        for cm in ctx_patches:
            stack.enter_context(cm)

        if system_name != "studio_base":
            for tk in ("bdl_a0051", "bdl_a0286"):
                box: dict[str, Any] = {}
                def _cap_pre(*args, **kwargs):
                    c0, _ = real_native(*args, **{**kwargs, "taper_vec": np.zeros(24, dtype=np.float64)})
                    box["pre_taper"] = band_stats_ctrl(c0)
                    return real_native(*args, **kwargs)
                with patch("exp_20_pybot_larynx.multilingual.renderer.build_multilingual_native_control", _cap_pre):
                    rec = _run_synth(str(by_key[tk]["text"]), profile_id="p5_eval_clb")
                pre_taper_trace[tk] = {"0_pre_taper_medoid": box["pre_taper"], "post_render": _band_stats_wav(rec.samples)}

        for k, txt in dev_texts:
            rec_c = _run_synth(txt, profile_id="p5_eval_clb")
            if not check_wav_sanity(rec_c.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed: {system_name}/clb_dev10/{k}")
            agg_dyn["clb_dev10"].append(_band_stats_wav(rec_c.samples))
            judge_jobs.append(("clb_dev10", k, txt, _to_16k(rec_c.samples)))

            rec_s = _run_synth(txt, profile_id="p5_eval_slt")
            if not check_wav_sanity(rec_s.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed: {system_name}/slt_dev10/{k}")
            agg_dyn["slt_dev10"].append(_band_stats_wav(rec_s.samples))
            judge_jobs.append(("slt_dev10", k, txt, _to_16k(rec_s.samples)))

        for c in r1_cases:
            txt = str(c["text"])
            rec = _run_synth(txt, profile_id="p5_eval_clb")
            if not check_wav_sanity(rec.samples, SR)["ok"]:
                raise RuntimeError(f"WAV sanity failed: {system_name}/clb_r1_20/{c['id']}")
            agg_dyn["clb_r1_20"].append(_band_stats_wav(rec.samples))
            judge_jobs.append(("clb_r1_20", str(c["id"]), txt, _to_16k(rec.samples)))

        controls: dict[str, Any] = {"all_ok": True}
        if system_name != "studio_base":
            p_txt = str(by_key["bdl_a0051"]["text"])
            ctrl_box: list[Any] = []
            def _cap_v2(ctrl, *a, **kw):
                ctrl_box.append(ctrl)
                return real_synth_v2(ctrl, *a, **kw)
            with patch("exp_20_pybot_larynx.multilingual.renderer.synthesize_larynx_v2", _cap_v2):
                sp_d = {s: _run_synth(p_txt, profile_id="p5_eval_clb", speed=s).duration_s for s in (0.85, 1.0, 1.20)}
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_eval_clb", pitch_shift_st=-3.0); f_m3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_eval_clb", pitch_shift_st=3.0); f_p3 = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_eval_clb", pitch_range=0.7); pr_l = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_eval_clb", pitch_range=1.3); pr_h = _voiced_f0_stats(ctrl_box[-1])["f0_p90_p10_st"]
                ctrl_box.clear(); rp06 = _run_synth(p_txt, profile_id="p5_eval_clb", pause_scale=0.6); g06 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
                ctrl_box.clear(); rp16 = _run_synth(p_txt, profile_id="p5_eval_clb", pause_scale=1.6); g16 = _longest_internal_unvoiced_gap_frames(ctrl_box[-1])
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_f0_lo", clone_f0=False); cf0_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_f0_hi", clone_f0=False); cf0_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_f0_lo", clone_f0=True); cf1_l = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
                ctrl_box.clear(); _run_synth(p_txt, profile_id="p5_f0_hi", clone_f0=True); cf1_h = _voiced_f0_stats(ctrl_box[-1])["f0_med_hz"]
                cr0_l = _run_synth(p_txt, profile_id="p5_rate_slow", clone_rate=False).duration_s
                cr0_h = _run_synth(p_txt, profile_id="p5_rate_fast", clone_rate=False).duration_s
                cr1_l = _run_synth(p_txt, profile_id="p5_rate_slow", clone_rate=True).duration_s
                cr1_h = _run_synth(p_txt, profile_id="p5_rate_fast", clone_rate=True).duration_s

            controls = {
                "speed_ok": bool(sp_d[0.85] > sp_d[1.0] > sp_d[1.20]),
                "pitch_ok": bool(abs(12.0 * math.log2(f_p3 / f_m3) - 6.0) < 0.1),
                "range_ok": bool(pr_h > pr_l + 2.0),
                "pause_ok": bool(g16 > g06 and rp16.duration_s > rp06.duration_s),
                "clone_f0_off_ok": bool(abs(12.0 * math.log2(cf0_h / cf0_l)) < 0.05),
                "clone_f0_on_ok": bool(12.0 * math.log2(cf1_h / cf1_l) > 2.5),
                "clone_rate_off_ok": bool(abs(cr0_l - cr0_h) < 1e-3),
                "clone_rate_on_ok": bool(cr1_l > cr1_h * 1.15),
            }
            controls["all_ok"] = bool(all(controls.values()))

    dyn_mean = {
        split: {
            "q8_24": round(float(np.mean([r["q8_24"] for r in rs])), 3),
            "c1_7": {k: round(float(np.mean([r["c1_7"][k] for r in rs])), 3) for k in ("temporal_std_db", "frame_flux_db")},
            "c8_23": {k: round(float(np.mean([r["c8_23"][k] for r in rs])), 3) for k in ("temporal_std_db", "frame_flux_db")},
        }
        for split, rs in agg_dyn.items()
    }

    judge_summary: dict[str, Any] = {}
    per_utt_r1_20: list[dict[str, Any]] = []
    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono, normalize_for_wer

        log(f"[P5-Judge] Scoring {len(judge_jobs)} WAVs for {system_name} (mode={xling_mode})...", flush=True)
        jm = JudgeModels(load_asr=True)
        clb_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in clb_enroll], axis=0), axis=0))
        slt_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in slt_enroll], axis=0), axis=0))

        embs = {(sp_k, uid): jm.embed(w16) for sp_k, uid, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), judge_jobs))

        for split in ("clb_dev10", "clb_r1_20", "slt_dev10"):
            tot_ed, tot_ref, s_clb, s_slt = 0, 0, [], []
            for sp_k, uid, ref_txt, _ in judge_jobs:
                if sp_k != split:
                    continue
                hyp_txt = asrs[(sp_k, uid)]
                rw = normalize_for_wer(ref_txt)
                ed = _edit_distance(rw, normalize_for_wer(hyp_txt))
                tot_ed += ed
                tot_ref += len(rw)
                sc = float(np.dot(embs[(sp_k, uid)], clb_cent))
                ss = float(np.dot(embs[(sp_k, uid)], slt_cent))
                s_clb.append(sc)
                s_slt.append(ss)
                if split == "clb_r1_20":
                    per_utt_r1_20.append({
                        "id": uid,
                        "ref": ref_txt,
                        "hyp": hyp_txt,
                        "edits": int(ed),
                        "ref_words": int(len(rw)),
                        "sim_clb": round(sc, 4),
                        "sim_slt": round(ss, 4),
                    })
            mc, ms = float(np.mean(s_clb)), float(np.mean(s_slt))
            margin = (ms - mc) if split == "slt_dev10" else (mc - ms)
            judge_summary[split] = {
                "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_words": int(tot_ref),
                "sim_clb": round(mc, 4),
                "sim_slt": round(ms, 4),
                "target_vs_foil_margin": round(margin, 4),
            }

    rep = {
        "schema": "en-nat-p5-female-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system": system_name,
        "xling_mode": "-" if system_name == "studio_base" else xling_mode,
        "runtime_neural_weights_mb": 0.0,
        "pre_taper_trace": pre_taper_trace,
        "cepstral_dynamics": dyn_mean,
        "controls": controls,
        "judge": judge_summary,
        "per_utt_r1_20": per_utt_r1_20,
    }
    write_json(sys_dir / report_name, rep)
    return rep


def _row_summary_from_report(er: dict[str, Any], *, default_mode: str = "raw_sf") -> dict[str, Any]:
    pt = er.get("pre_taper_trace", {}).get("bdl_a0051", {}).get("0_pre_taper_medoid", {}).get("c1_7")
    sys_name = str(er.get("system", ""))
    mode = er.get("xling_mode") or ("-" if sys_name == "studio_base" else default_mode)
    return {
        "xling_mode": str(mode),
        "pre_taper_a0051": f"{pt['temporal_std_db']}/{pt['frame_flux_db']}" if pt else "-",
        "clb_dev10": {**er["judge"]["clb_dev10"], **er["cepstral_dynamics"]["clb_dev10"]},
        "clb_r1_20": {**er["judge"]["clb_r1_20"], **er["cepstral_dynamics"]["clb_r1_20"]},
        "slt_dev10": {**er["judge"]["slt_dev10"], **er["cepstral_dynamics"]["slt_dev10"]},
        "controls_ok": er["controls"]["all_ok"],
    }


def _format_comparison_markdown(title: str, rows: dict[str, dict[str, Any]]) -> str:
    md = [
        title,
        "",
        "| System | Xling Mode | PreTaper `c1..7` | CLB DEV10 WER (ed) | CLB R1-20 WER (ed) | CLB R1 `c1..7` | CLB R1 `sim_clb/mar` | SLT DEV10 WER (ed) | SLT `sim_slt/mar` | Ctrl |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in rows.items():
        cd, cr, sd = r["clb_dev10"], r["clb_r1_20"], r["slt_dev10"]
        md.append(
            f"| `{name}` | `{r['xling_mode']}` | {r['pre_taper_a0051']} | {cd['corpus_wer']} ({cd['total_edits']}) | "
            f"{cr['corpus_wer']} ({cr['total_edits']}) | {cr['c1_7']['temporal_std_db']}/{cr['c1_7']['frame_flux_db']} | "
            f"{cr['sim_clb']} / {cr['target_vs_foil_margin']} | {sd['corpus_wer']} ({sd['total_edits']}) | "
            f"{sd['sim_slt']} / {sd['target_vs_foil_margin']} | {r['controls_ok']} |"
        )
    return "\n".join(md) + "\n"


def compare_p5_systems(*, out_root: Path = OUT_ROOT) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for s in SYSTEMS:
        ep = out_root / s / "eval_report.json"
        if not ep.is_file():
            continue
        rows[s] = _row_summary_from_report(read_json(ep))
    comp = {"schema": "en-nat-p5-female-comparison-v1", "generated_at": datetime.now(timezone.utc).isoformat(), "systems": rows}
    write_json(out_root / "comparison.json", comp)
    (out_root / "comparison.md").write_text(
        _format_comparison_markdown("# P5 Pure-English Female Bank Comparison (`clb` + `slt`)", rows),
        encoding="utf-8",
    )
    return comp


def diagnose_p5_wer(*, out_root: Path = OUT_ROOT, log=print) -> dict[str, Any]:
    """Run controlled `sf`-branch ablation isolating `CLB R1-20` WER root causes without editing production code."""
    studio_p = out_root / "studio_base" / "eval_report.json"
    if studio_p.is_file() and read_json(studio_p).get("per_utt_r1_20"):
        studio_rep = read_json(studio_p)
    else:
        studio_rep = eval_p5_system("studio_base", out_root=out_root, log=log)

    sf_hq_p = out_root / "stage15_sf_hq" / "eval_report.json"
    sf_hq_rep = read_json(sf_hq_p) if sf_hq_p.is_file() else eval_p5_system("stage15_sf_hq", out_root=out_root, log=log)

    real_raw_p = out_root / "real_lnh_500" / "eval_report.json"
    real_raw_rep = read_json(real_raw_p) if real_raw_p.is_file() else eval_p5_system("real_lnh_500", out_root=out_root, xling_mode="raw_sf", log=log)
    real_par_rep = eval_p5_system(
        "real_lnh_500", out_root=out_root, xling_mode="male_parity", report_name="eval_report_male_parity.json", log=log
    )

    f5_arms: dict[str, dict[str, Any]] = {}
    for mode in XLING_MODES:
        f5_arms[mode] = eval_p5_system(
            "f5_lnh_500", out_root=out_root, xling_mode=mode, report_name=f"eval_report_{mode}.json", log=log
        )

    valid_f5 = [r for r in f5_arms.values() if r["controls"]["all_ok"]]
    best_f5 = min(
        valid_f5 or list(f5_arms.values()),
        key=lambda r: (r["judge"]["clb_r1_20"]["corpus_wer"], r["judge"]["clb_dev10"]["corpus_wer"]),
    )
    write_json(out_root / "f5_lnh_500" / "eval_report.json", best_f5)
    compare_p5_systems(out_root=out_root)

    diag_entries: list[tuple[str, dict[str, Any]]] = [
        ("studio_base", studio_rep),
        ("stage15_sf_hq", sf_hq_rep),
        ("real_lnh_500 [raw_sf]", real_raw_rep),
        ("real_lnh_500 [male_parity]", real_par_rep),
        ("f5_lnh_500 [raw_sf]", f5_arms["raw_sf"]),
        ("f5_lnh_500 [src_only]", f5_arms["src_only"]),
        ("f5_lnh_500 [male_parity]", f5_arms["male_parity"]),
    ]
    rows = {lbl: _row_summary_from_report(rep) for lbl, rep in diag_entries}

    studio_by_id = {u["id"]: u for u in studio_rep.get("per_utt_r1_20", [])}
    best_by_id = {u["id"]: u for u in best_f5.get("per_utt_r1_20", [])}
    r1_diffs: list[dict[str, Any]] = []
    for uid, u in best_by_id.items():
        su = studio_by_id.get(uid, {})
        r1_diffs.append({
            "id": uid,
            "ref": u["ref"],
            "best_hyp": u["hyp"],
            "best_edits": int(u["edits"]),
            "studio_hyp": su.get("hyp", ""),
            "studio_edits": int(su.get("edits", 0)),
            "delta_edits": int(u["edits"]) - int(su.get("edits", 0)),
            "ref_words": int(u["ref_words"]),
        })
    r1_diffs.sort(key=lambda d: (-d["best_edits"], -d["delta_edits"], d["id"]))

    f5_sum = read_json(out_root / "f5_lnh_500" / "build_summary.json") if (out_root / "f5_lnh_500" / "build_summary.json").is_file() else {}
    diag_doc = {
        "schema": "en-nat-p5-female-wer-diagnosis-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "f5_lnh_500_n_utts_used": f5_sum.get("n_utts_used"),
        "winning_f5_mode": best_f5["xling_mode"],
        "arms": rows,
        "clb_r1_20_per_utt_diffs": r1_diffs,
    }
    write_json(out_root / "wer_diagnosis.json", diag_doc)

    md_lines = [
        _format_comparison_markdown(
            f"# P5 Female (`lnh`) WER Root-Cause Diagnosis (`f5_lnh_500` utts={f5_sum.get('n_utts_used', '?')}, best=`{best_f5['xling_mode']}`)",
            rows,
        ).rstrip(),
        "",
        f"## Top `CLB R1-20` Per-Sentence Edits (`f5_lnh_500 [{best_f5['xling_mode']}]` vs `studio_base`)",
        "",
        "| ID | Ref | Best Hyp (`edits`) | Studio Hyp (`edits`) | Delta |",
        "|---|---|---|---:|---:|",
    ]
    for d in r1_diffs[:10]:
        md_lines.append(
            f"| `{d['id']}` | {d['ref']} | {d['best_hyp']} (`{d['best_edits']}/{d['ref_words']}`) | "
            f"{d['studio_hyp']} (`{d['studio_edits']}/{d['ref_words']}`) | `{d['delta_edits']:+d}` |"
        )
    (out_root / "wer_diagnosis.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return diag_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P5 pure-English female bank builder & evaluator.")
    ap.add_argument("action", choices=("prepare-inputs", "build", "eval", "compare", "diagnose"))
    ap.add_argument("--n-utts", type=int, default=500)
    ap.add_argument("--bank", choices=SYSTEMS, default="real_lnh_500")
    ap.add_argument("--xling-mode", choices=XLING_MODES, default="raw_sf")
    ap.add_argument("--upload-dir", type=Path, default=DEFAULT_UPLOAD_DIR)
    ap.add_argument("--f5-dir", type=Path, default=DEFAULT_F5_DIR)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    if args.action == "prepare-inputs":
        res = prepare_p5_inputs(n_utts=args.n_utts, upload_dir=args.upload_dir, out_root=args.out_root)
        print(f"[P5-Prepare] {res}", flush=True)
    elif args.action == "build":
        build_p5_bank(args.bank, upload_dir=args.upload_dir, f5_dir=args.f5_dir, out_root=args.out_root, workers=args.workers)
    elif args.action == "eval":
        res = eval_p5_system(args.bank, out_root=args.out_root, skip_judge=args.skip_judge, xling_mode=args.xling_mode)
        print(f"[P5-Eval-Done] {args.bank} ({args.xling_mode}) controls={res['controls']['all_ok']} judge={res['judge']}", flush=True)
    elif args.action == "diagnose":
        diagnose_p5_wer(out_root=args.out_root)
        print((args.out_root / "wer_diagnosis.md").read_text(encoding="utf-8"), flush=True)
    else:
        compare_p5_systems(out_root=args.out_root)
        print((args.out_root / "comparison.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
