#!/usr/bin/env python3
"""M12 200+ Speaker ZH+EN Scaling Curve Probe: Global Ridge (M8) vs Piecewise Local Experts (M12).

Supports both:
- Stage-2 external multi-speaker ZH+EN corpora in `--corpora-dir` (e.g. `aishell3`, `vctk`,
  `libritts_r` in `D:\\ZaWu\\PyBotTTS\\.cache\\scaling_corpora`)
- Local 33 non-locked donors (`31` trainable + `2` enroll-only) for immediate CPU smoke sweeps

Hard-asserts zero overlap with frozen eval speakers (`ascend_17`, `ascend_2`, `bdl`, `rms`,
`sparkle`, `JVNV`, `Zeroth test`, etc.) and locked transcripts before any training or evaluation.
Evaluates non-locked Dev targets (`ahw`, `slp`, `ascend_1`, `ascend_15`, `ascend_24`, `ssb0073`)
across `N_spk = 15 -> 30 -> 80 -> 160 -> 250+` (all `N_spk <= avail_speakers` plus full `avail`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence
import zlib

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.clone.local_expert_field import (  # noqa: E402
    LocalExpertConfig,
    PiecewiseTimbreExperts,
)
from exp_20_pybot_larynx.clone.paired_timbre_carrier import (  # noqa: E402
    Carrier,
    align_reference,
    mel_shape,
    set_mel_shape,
)
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score  # noqa: E402
from exp_20_pybot_larynx.clone.probe_m8_scaling_curve import (  # noqa: E402
    _build_carrier_and_baseline,
    _load_donor_waves,
    _render_ctrl_wav,
    _visible_wave,
    assert_zero_leakage,
    discover_nonlocked_donors_and_dev,
    load_locked_exclusions,
)
from exp_20_pybot_larynx.clone.probe_p3_dev import EVAL_PYTHON_ENV  # noqa: E402
from exp_20_pybot_larynx.clone.profile import _dequantize_cep_int8, extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.scaled_timbre_field import (  # noqa: E402
    ScaledTimbreConfig,
    ScaledTimbreField,
    ScaledTrainingUtterance,
)
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import (  # noqa: E402
    _decode_audio_24k,
    discover_corpus_dir_speakers,
    load_locked_exclusions as load_stage2_exclusions,
)
from exp_20_pybot_larynx.multilingual.renderer import register_default_frontends  # noqa: E402
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent  # noqa: E402

M12_ROOT = EXP_DIR / "samples" / "m12_local_experts"
DEFAULT_CORPORA_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\scaling_corpora")


def _encode_events(events: Sequence[PhoneEvent] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    non_p = [e for e in (events or ()) if not getattr(e, "is_pause", False)]
    if not non_p:
        return np.zeros(0, dtype="U16"), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    ipas = np.array([str(getattr(e, "ipa", "") or "")[:16] for e in non_p], dtype="U16")
    starts = np.array([int(getattr(e, "start_fr", 0)) for e in non_p], dtype=np.int32)
    ends = np.array([int(getattr(e, "end_fr", 0)) for e in non_p], dtype=np.int32)
    return ipas, starts, ends


def _decode_events(ipas: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[PhoneEvent, ...]:
    return tuple(
        PhoneEvent(
            ipa=str(ipa),
            allophone=str(ipa),
            lang="zh",
            phone_key=f"zh:{ipa}",
            prosody_tag=0,
            start_fr=int(s),
            end_fr=int(e),
            is_pause=False,
        )
        for ipa, s, e in zip(ipas.tolist(), starts.tolist(), ends.tolist())
    )


def _scan_corpora_dir_donors(
    corpora_dir: Path,
    exclusions: dict[str, set[str]],
    *,
    max_per_spk: int = 12,
) -> list[dict[str, Any]]:
    """Scan optional Stage-2 ZH+EN corpora (`aishell3`, `vctk`, `libritts_r`) with zero-leakage checks."""
    if not corpora_dir.is_dir():
        return []
    s2_excl = load_stage2_exclusions()
    extra_specs: list[dict[str, Any]] = []
    seen: set[str] = set()

    for corpus_id in ("aishell3", "vctk", "libritts_r"):
        c_dir = corpora_dir / corpus_id
        if not c_dir.is_dir():
            continue
        try:
            admitted = discover_corpus_dir_speakers(corpus_id, c_dir, s2_excl)
        except Exception:
            continue

        # Build optional AISHELL-3 transcript lookup once if content.txt exists
        aishell_txt: dict[str, str] = {}
        if corpus_id == "aishell3":
            for ct in c_dir.rglob("content.txt"):
                for line in ct.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        uid_k = Path(parts[0]).stem
                        # AISHELL-3 content format: filename\tpin yin / hanzi mix or tokens; keep hanzi chars if present
                        aishell_txt[uid_k] = "".join(parts[1].split()[::2]) or parts[1].strip()

        for adm in admitted:
            canon = adm.canonical_id
            if canon in seen or canon in exclusions["locked_speakers"]:
                continue
            wavs = adm.wav_paths
            if len(wavs) < 6:
                continue
            seen.add(canon)
            enr_paths = [str(w) for w in wavs[:4]]
            trn_utts = []
            for wp in wavs[4 : 4 + max_per_spk]:
                txt = ""
                if corpus_id == "aishell3":
                    txt = aishell_txt.get(wp.stem, "")
                elif corpus_id == "vctk":
                    base_uid = wp.stem.split("_mic")[0]
                    for base_dir in (wp.parents[2], wp.parents[3] if len(wp.parents) > 3 else wp.parents[2]):
                        txt_cand = base_dir / "txt" / wp.parent.name / f"{base_uid}.txt"
                        if txt_cand.is_file():
                            txt = txt_cand.read_text(encoding="utf-8", errors="ignore").strip()
                            break
                elif corpus_id == "libritts_r":
                    for ext in (".normalized.txt", ".original.txt"):
                        txt_cand = wp.with_suffix(ext)
                        if txt_cand.is_file():
                            txt = txt_cand.read_text(encoding="utf-8", errors="ignore").strip()
                            break
                if not txt:
                    continue
                trn_utts.append({"uid": wp.stem, "text": txt, "wav": str(wp), "lang": adm.lang})
            if len(trn_utts) < 2:
                continue
            extra_specs.append(
                {
                    "speaker": canon,
                    "lang": adm.lang,
                    "source_kind": "stage2_wav",
                    "enroll_utts": [{"uid": Path(p).stem, "text": "", "wav": p, "lang": adm.lang} for p in enr_paths],
                    "train_utts": trn_utts,
                }
            )
    return extra_specs


def _load_any_waves(spec: dict[str, Any], key: str) -> list[tuple[dict[str, Any], np.ndarray]]:
    if spec.get("source_kind") != "stage2_wav":
        return _load_donor_waves(spec, key)
    out = []
    for u in spec.get(f"{key}_utts", []):
        p = Path(u["wav"])
        if not p.is_file():
            continue
        try:
            out.append((u, _decode_audio_24k(path=p)))
        except Exception:
            continue
    return out


def _prepare_m12_donor_cache_job(job: tuple[dict[str, Any], Path]) -> str:
    spec, cache_dir = job
    spk = spec["speaker"]
    out_npz = cache_dir / f"{spk}.npz"
    if out_npz.is_file():
        return spk

    register_default_frontends()
    enr_pairs = _load_any_waves(spec, "enroll")
    enr_wavs = [w for _, w in enr_pairs]
    if not enr_wavs:
        return f"{spk}:skip_noenr"
    try:
        prof = extract_clone_profile(enr_wavs, name=spk, profile_id=spk, orig_sr_hint=SR)
    except Exception as exc:
        return f"{spk}:skip_prof:{type(exc).__name__}"
    pool = prof.voiced_pool
    if pool is None:
        return f"{spk}:skip_nopool"
    enr_mel = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"]).astype(np.float32)

    arrays: dict[str, Any] = {
        "enrollment": enr_mel,
        "f0_med": np.array([float(prof.f0_median_hz or 0.0)], dtype=np.float64),
    }
    trn_pairs = _load_any_waves(spec, "train")
    n_kept = 0
    for u, real_wav in trn_pairs:
        txt = str(u.get("text") or "").strip()
        if not txt:
            continue
        seed = int(zlib.crc32(f"m12:{spk}:{u['uid']}".encode("utf-8")) % 1_000_000)
        try:
            carrier, baseline = _build_carrier_and_baseline(
                txt,
                prof,
                source_kind="arctic" if spec["source_kind"] == "arctic" else "multilingual",
                enroll_lang=spec["lang"],
                seed=seed,
            )
            env, valid = align_reference(carrier, real_wav)
        except Exception:
            continue
        if int(np.count_nonzero(valid)) < 8:
            continue
        ipas, st, en = _encode_events(carrier.events)
        arrays[f"x{n_kept}"] = mel_shape(baseline).astype(np.float32)
        arrays[f"y{n_kept}"] = mel_shape(env).astype(np.float32)
        arrays[f"m{n_kept}"] = np.asarray(valid, dtype=bool)
        arrays[f"f0_{n_kept}"] = np.asarray(baseline.f0_hz, dtype=np.float32)
        arrays[f"ev_ipa_{n_kept}"] = ipas
        arrays[f"ev_s_{n_kept}"] = st
        arrays[f"ev_e_{n_kept}"] = en
        n_kept += 1

    arrays["n_utts"] = np.array([n_kept], dtype=np.int32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_npz.with_suffix(".tmp.npz")
    with open(tmp_p, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp_p, out_npz)
    return spk


def run_m12_scaling_sweep(
    donors: list[dict[str, Any]],
    dev_targets: list[dict[str, Any]],
    *,
    n_spk_steps: tuple[int, ...] = (15, 30, 80, 160, 250),
    n_experts: int = 24,
    workers: int = 4,
    out_root: Path = M12_ROOT,
    score_judge: bool = False,
    save_best_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run Global Ridge (M8) vs Piecewise Local Experts (M12) scaling curve on Dev targets."""
    cache_dir = out_root / "donor_cache"
    trainable = [d for d in donors if d.get("train_utts")]
    jobs = [(d, cache_dir) for d in trainable]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_prepare_m12_donor_cache_job, jobs))
    else:
        for j in jobs:
            _prepare_m12_donor_cache_job(j)

    donor_records: dict[str, tuple[np.ndarray, float, list[ScaledTrainingUtterance]]] = {}
    for d in trainable:
        spk = d["speaker"]
        p = cache_dir / f"{spk}.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as arc:
            n_u = int(arc["n_utts"][0])
            if n_u < 1:
                continue
            f0_med = float(arc["f0_med"][0]) if "f0_med" in arc else 0.0
            utts = [
                ScaledTrainingUtterance(
                    speaker=spk,
                    baseline=arc[f"x{i}"].astype(np.float64),
                    target=arc[f"y{i}"].astype(np.float64),
                    mask=arc[f"m{i}"].astype(bool),
                    f0_hz=arc[f"f0_{i}"].astype(np.float64),
                    events=_decode_events(arc[f"ev_ipa_{i}"], arc[f"ev_s_{i}"], arc[f"ev_e_{i}"])
                    if f"ev_ipa_{i}" in arc
                    else None,
                )
                for i in range(n_u)
            ]
            donor_records[spk] = (arc["enrollment"].astype(np.float64), f0_med, utts)

    avail = [d["speaker"] for d in trainable if d["speaker"] in donor_records]
    print(f"[m12_scaling] Prepared {len(avail)} trainable ZH+EN donors", flush=True)
    register_default_frontends()

    # Build cached Dev carriers & enrollment references
    refs_map: dict[str, list[str]] = {}
    dev_cases: list[dict[str, Any]] = []
    for ds_spec in dev_targets:
        spk = ds_spec["speaker"]
        enr_pairs = _load_donor_waves(ds_spec, "enroll")
        enr_wavs = [w for _, w in enr_pairs]
        prof = extract_clone_profile(enr_wavs, name=spk, profile_id=spk, orig_sr_hint=SR)
        if prof.voiced_pool is None:
            continue
        enr_mel = _dequantize_cep_int8(
            prof.voiced_pool["mel48_mid"], prof.voiced_pool["mel48_half"], prof.voiced_pool["mel48_q"]
        )
        ref_paths: list[str] = []
        for idx_r, (_, rw) in enumerate(enr_pairs[:8]):
            rp = out_root / "refs" / spk / f"enroll_{idx_r:02d}.wav"
            if not rp.is_file():
                rp.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(rp), rw, SR, subtype="PCM_16")
            ref_paths.append(str(rp))
        refs_map[spk] = ref_paths

        eval_pairs = _load_donor_waves({**ds_spec, "train_utts": ds_spec["eval_utts"]}, "train")
        items_cached = []
        for uid_idx, (u, real_wav) in enumerate(eval_pairs):
            txt = str(u["text"]).strip()
            seed = int(zlib.crc32(f"dev:{spk}:{u['uid']}".encode("utf-8")) % 1_000_000)
            carrier, base_ctrl = _build_carrier_and_baseline(
                txt, prof, source_kind=ds_spec["source_kind"], enroll_lang=ds_spec["lang"], seed=seed
            )
            items_cached.append(
                {
                    "uid": str(u["uid"]),
                    "idx": uid_idx,
                    "lang": str(u.get("lang", ds_spec["lang"])),
                    "text": txt,
                    "carrier": carrier,
                    "base_ctrl": base_ctrl,
                    "base_mel_x": mel_shape(base_ctrl),
                    "ref_mel": mel_frames(_visible_wave(real_wav), SR),
                }
            )
        dev_cases.append(
            {
                "speaker": spk,
                "source_kind": ds_spec["source_kind"],
                "f0_med": float(prof.f0_median_hz or 0.0),
                "enr_mel": enr_mel,
                "items": items_cached,
            }
        )

    effective_n = sorted({n for n in n_spk_steps if 1 <= n <= len(avail)})
    if avail and (not effective_n or max(effective_n) < len(avail)):
        effective_n.append(len(avail))

    arms: list[tuple[str, str, int]] = [("p3c_base", "base", 0)]
    for n_spk in effective_n:
        arms.append((f"m8_global_n{n_spk}", "m8", n_spk))
        arms.append((f"m12_k{n_experts}_n{n_spk}", "m12", n_spk))

    m8_cfg = ScaledTimbreConfig(n_states=32, rff_dim=48, k_donors=8, donor_contrast_weight=0.75, gain_lo=0.15, gain_mid=0.75, gain_hi=0.40)
    m12_cfg = LocalExpertConfig(n_experts=int(n_experts))

    rows_by_tag: dict[str, dict[str, Any]] = {}
    man_items: list[dict[str, Any]] = []
    best_m12_model: PiecewiseTimbreExperts | None = None
    best_m12_lsd = float("inf")

    for tag, kind, n_spk in arms:
        fit_s = 0.0
        npz_mb = 0.0
        model: Any = None
        if kind != "base":
            sub_spks = avail[:n_spk]
            sub_pairs = [u for spk in sub_spks for u in donor_records[spk][2]]
            sub_enr = {spk: donor_records[spk][0] for spk in sub_spks}
            sub_f0 = {spk: donor_records[spk][1] for spk in sub_spks}
            t_fit = time.perf_counter()
            if kind == "m8":
                model = ScaledTimbreField.fit(sub_pairs, sub_enr, cfg=m8_cfg)
            else:
                model = PiecewiseTimbreExperts.fit(sub_pairs, sub_enr, cfg=m12_cfg, donor_f0_meds=sub_f0)
            fit_s = time.perf_counter() - t_fit
            mp = out_root / "models" / f"{tag}.npz"
            model.save_npz(mp)
            npz_mb = mp.stat().st_size / (1024.0 * 1024.0)

        lsds: list[float] = []
        field_rtfs: list[float] = []
        total_rtfs: list[float] = []
        for dc in dev_cases:
            spk = dc["speaker"]
            desc = model.describe(dc["enr_mel"]) if model is not None else None
            for it in dc["items"]:
                t_start = time.perf_counter()
                if kind == "m8" and model is not None and desc is not None:
                    pred_x = model.predict_contrastive(
                        it["base_mel_x"], desc, it["base_ctrl"].voiced, f0_hz=it["base_ctrl"].f0_hz, events=it["carrier"].events
                    )
                    field_s = time.perf_counter() - t_start
                    ctrl_out = set_mel_shape(it["base_ctrl"], pred_x)
                elif kind == "m12" and model is not None and desc is not None:
                    pred_x = model.predict_contrastive(
                        it["base_mel_x"],
                        desc,
                        it["base_ctrl"].voiced,
                        f0_hz=it["base_ctrl"].f0_hz,
                        events=it["carrier"].events,
                        target_f0_hz=dc["f0_med"],
                    )
                    field_s = time.perf_counter() - t_start
                    ctrl_out = set_mel_shape(it["base_ctrl"], pred_x)
                else:
                    field_s = 0.0
                    ctrl_out = it["base_ctrl"]
                wav_out = _render_ctrl_wav(it["carrier"], ctrl_out, dc["source_kind"])
                dur_s = max(1e-4, len(wav_out) / float(SR))
                field_rtfs.append(field_s / dur_s)
                total_rtfs.append((time.perf_counter() - t_start) / dur_s)
                lsds.append(score(it["ref_mel"], _visible_wave(wav_out)))
                if score_judge:
                    wp = out_root / "wavs" / tag / spk / f"{it['uid']}.wav"
                    wp.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(wp), np.asarray(wav_out, dtype=np.float32), SR, subtype="PCM_16")
                    man_items.append(
                        {
                            "id": f"{tag}__{spk}__{it['idx']}",
                            "wav": str(wp),
                            "lang": it["lang"],
                            "text": it["text"],
                            "speaker": spk,
                            "kind": "synth",
                            "pipeline": tag,
                        }
                    )

        mean_lsd = round(float(np.mean(lsds)), 4) if lsds else 99.0
        if kind == "m12" and isinstance(model, PiecewiseTimbreExperts) and mean_lsd < best_m12_lsd:
            best_m12_lsd = mean_lsd
            best_m12_model = model
        rows_by_tag[tag] = {
            "tag": tag,
            "kind": kind,
            "n_spk": n_spk,
            "n_experts": int(n_experts) if kind == "m12" else (32 if kind == "m8" else 0),
            "fit_s": round(fit_s, 3),
            "npz_mb": round(npz_mb, 3),
            "mel_lsd_db": mean_lsd,
            "ecapa_sim": None,
            "asr_err": None,
            "field_med_rtf": round(float(np.median(field_rtfs)), 5) if field_rtfs else 0.0,
            "total_med_rtf": round(float(np.median(total_rtfs)), 4) if total_rtfs else 0.0,
        }
        print(f"[m12_scaling:synth] {rows_by_tag[tag]}", flush=True)

    if save_best_path is not None and best_m12_model is not None:
        best_m12_model.save_npz(save_best_path)
        print(f"[m12_scaling] Saved best M12 expert model -> {save_best_path}", flush=True)

    if score_judge and man_items:
        man_p = out_root / "runs" / "m12_manifest.json"
        j_p = out_root / "runs" / "m12_judge.json"
        man_p.parent.mkdir(parents=True, exist_ok=True)
        man_p.write_text(json.dumps({"schema": 1, "references": refs_map, "items": man_items}, ensure_ascii=False, indent=2), encoding="utf-8")
        subprocess.check_call(
            [sys.executable, "-B", str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"), "--manifest", str(man_p), "--out", str(j_p)],
            cwd=str(REPO_ROOT),
            env={**os.environ, **EVAL_PYTHON_ENV},
        )
        jdoc = json.loads(j_p.read_text(encoding="utf-8"))
        by_pipe: dict[str, list[dict[str, Any]]] = {}
        for a in jdoc["aggregates"]:
            by_pipe.setdefault(a["pipeline"], []).append(a)
        for tag, row in rows_by_tag.items():
            aggs = by_pipe.get(tag, [])
            sims = [float(a["spk_sim_mean"]) for a in aggs if a.get("spk_sim_mean") is not None]
            errs = [float(a["asr_error_mean"]) for a in aggs if a.get("asr_error_mean") is not None]
            row["ecapa_sim"] = round(float(np.mean(sims)), 4) if sims else None
            row["asr_err"] = round(float(np.mean(errs)), 4) if errs else None

    rows = list(rows_by_tag.values())
    print("\n| tag | kind | N_spk | K | npz_mb | Mel-LSD | ECAPA | ASR | field_rtf | total_rtf |", flush=True)
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for r in rows:
        print(
            f"| {r['tag']} | {r['kind']} | {r['n_spk']} | {r['n_experts']} | {r['npz_mb']} | "
            f"{r['mel_lsd_db']} | {r['ecapa_sim']} | {r['asr_err']} | {r['field_med_rtf']} | {r['total_med_rtf']} |",
            flush=True,
        )
    return rows


def run_dry_run_smoke(donors: list[dict[str, Any]], dev_targets: list[dict[str, Any]], n_experts: int = 24) -> None:
    """Fast CPU-only dry-run: zero-leakage assertion + M8 vs M12 synthetic fit/save/load check."""
    print(
        f"[m12_scaling:dry-run] Zero-leakage OK: {len(donors)} non-locked donors, {len(dev_targets)} Dev targets",
        flush=True,
    )
    rng = np.random.default_rng(12)
    base = rng.normal(0.0, 0.45, size=(64, 48))
    tgt = base.copy()
    tgt[:, 1:8] += 0.20
    tgt[:, 8:24] += 0.40
    mask = np.ones(64, dtype=bool)
    evs = [
        PhoneEvent("i", "i", "zh", "zh:i", True, 0, 24),
        PhoneEvent("a", "a", "zh", "zh:a", True, 24, 48),
        PhoneEvent("m", "m", "en", "en:m", False, 48, 64),
    ]
    pairs = [
        ScaledTrainingUtterance(speaker="syn_a", baseline=base, target=tgt, mask=mask, events=evs),
        ScaledTrainingUtterance(speaker="syn_b", baseline=base, target=tgt * 0.9, mask=mask, events=evs),
    ]
    enr = {"syn_a": [tgt], "syn_b": [tgt * 0.9]}
    exp = PiecewiseTimbreExperts.fit(pairs, enr, cfg=LocalExpertConfig(n_experts=n_experts, rff_dim=32))
    out = exp.predict_contrastive(base, exp.describe([tgt]), mask, events=evs)
    assert out.shape == base.shape and np.all(np.isfinite(out))
    print(f"[m12_scaling:dry-run] PiecewiseTimbreExperts (K={len(exp.centers)}) smoke OK", flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="M12 Piecewise Local Experts non-locked ZH+EN scaling probe")
    ap.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    ap.add_argument("--n-spk", type=int, nargs="+", default=[15, 30, 80, 160, 250])
    ap.add_argument("--n-experts", type=int, default=24, choices=(16, 24, 32))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--save-best", type=Path, default=None)
    args = ap.parse_args()

    exclusions = load_locked_exclusions()
    donors, dev_targets = discover_nonlocked_donors_and_dev(exclusions)
    extra = _scan_corpora_dir_donors(args.corpora_dir, exclusions)
    if extra:
        existing = {d["speaker"] for d in donors}
        donors.extend([d for d in extra if d["speaker"] not in existing])
    assert_zero_leakage(donors, dev_targets, exclusions)

    if args.dry_run:
        run_dry_run_smoke(donors, dev_targets, n_experts=args.n_experts)
        return

    rows = run_m12_scaling_sweep(
        donors,
        dev_targets,
        n_spk_steps=tuple(args.n_spk),
        n_experts=args.n_experts,
        workers=args.workers,
        score_judge=not args.no_judge,
        save_best_path=args.save_best,
    )
    out_json = M12_ROOT / "m12_scaling_curve.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
