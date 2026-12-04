#!/usr/bin/env python3
"""Zero-leakage M8 ScaledTimbreField scaling curve probe (`samples/m8_scaling/`).

Assembles strictly non-locked multi-speaker donors across:
- CMU-ARCTIC non-locked readers (`aew, clb, jmk, ksp, lnh, slt, aup, awb, axb, eey, fem, gka, ljm, rxr`)
- ASCEND non-locked bilingual speakers (`crossling_data/ascend/parquet/train-00000..00001`)
- Manifest-backed non-locked speakers (`ssb0139`, `zh_male_broadcast`, `ljspeech` train split)
- Extra non-locked enrollment donors (`ssb0005`, `zh_welt_studio`)

Hard-asserts zero overlap with locked `xling_v1.json`, `ja_v1.json`, `ko_v1.json`, and
`paired_timbre_arctic_v1` speakers (`ascend_17`, `ascend_2`, `bdl`, `rms`, `sparkle`,
`JVNV F1/F2/M1/M2`, `Zeroth test`) and locked transcripts.

Evaluates on non-locked Dev targets (`ahw`, `slp`, `ascend_1`, `ascend_15`, `ascend_24`, `ssb0073`)
across `N_spk` (`6 -> 15 -> 30`), `n_states` (`16 -> 32 -> 64`), `rff_dim` (`0 -> 48`), and
contrastive residual scales (`beta` / `gain_mid` / `gain_lo`), scoring `Mel-LSD`, `ECAPA`, `ASR`, and `RTF`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.clone.bilingual_id_common import active_region  # noqa: E402
from exp_20_pybot_larynx.clone.build_bdl_rms_split import (  # noqa: E402
    CACHE as ARCTIC_CACHE,
    EXCLUDED_IDX_MAX,
    arctic_index,
)
from exp_20_pybot_larynx.clone.hq_refine import HQRefineConfig  # noqa: E402
from exp_20_pybot_larynx.clone.paired_timbre_carrier import (  # noqa: E402
    Carrier,
    align_reference,
    make_carrier,
    mel_shape,
    p3c_baseline,
    render_locked,
    set_mel_shape,
)
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score  # noqa: E402
from exp_20_pybot_larynx.clone.probe_p3_dev import EVAL_PYTHON_ENV  # noqa: E402
from exp_20_pybot_larynx.clone.profile import _dequantize_cep_int8, extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.scaled_timbre_field import (  # noqa: E402
    ScaledTimbreConfig,
    ScaledTimbreField,
    ScaledTrainingUtterance,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm  # noqa: E402
from exp_20_pybot_larynx.clone.xling_profile import (  # noqa: E402
    DEFAULT_XLING_CLONE_CONFIG,
    apply_xling_clone_to_control,
)
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2  # noqa: E402
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    build_multilingual_native_utterance,
    get_sf_coherent_phasor,
    register_default_frontends,
    synthesize_multilingual_native,
)

M8_ROOT = EXP_DIR / "samples" / "m8_scaling"
ASCEND_DIR = EXP_DIR / "crossling_data" / "ascend" / "parquet"
XLING_V1_JSON = EXP_DIR / "eval_sets" / "xling_v1.json"
JA_V1_JSON = EXP_DIR / "eval_sets" / "ja_v1.json"
KO_V1_JSON = EXP_DIR / "eval_sets" / "ko_v1.json"

LOCKED_SPEAKERS: frozenset[str] = frozenset(
    {
        "ascend_2",
        "ascend_17",
        "ascend_spk_2",
        "ascend_spk_17",
        "bdl",
        "rms",
        "sparkle",
        "jvnv_f1",
        "jvnv_f2",
        "jvnv_m1",
        "jvnv_m2",
        "f1",
        "f2",
        "m1",
        "m2",
        "zeroth_test",
        "neuvillette",
        "zh_male_neuvillette",
    }
)
LOCKED_ASCEND_IDS: frozenset[int] = frozenset({2, 17})
DEV_TARGET_SPEAKERS: frozenset[str] = frozenset(
    {"ahw", "slp", "ascend_1", "ascend_15", "ascend_24", "spk_1", "spk_15", "spk_24", "ssb0073"}
)
DEV_ASCEND_IDS: frozenset[int] = frozenset({1, 15, 24})

ARCTIC_DONOR_TIERS: tuple[str, ...] = (
    "aew", "clb", "jmk", "ksp", "lnh", "slt",
    "aup", "awb", "axb", "eey", "fem", "gka", "ljm", "rxr",
)
ARCTIC_DEV_TARGETS: tuple[str, ...] = ("ahw", "slp")

ZH_EXTRA_DONORS: tuple[tuple[str, Path], ...] = (
    ("ssb0005", REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "zh" / "SSB0005"),
    ("zh_welt_studio", EXP_DIR / "crossling_data" / "zh_welt_studio"),
)

MANIFEST_TRAINABLE_DONORS: tuple[tuple[str, str, Path], ...] = (
    ("ssb0139", "zh", EXP_DIR / "crossling_data" / "zh_male_ssb0139" / "manifest_ssb0139.json"),
    ("zh_male_broadcast", "zh", EXP_DIR / "crossling_data" / "zh_male_broadcast" / "manifest_broadcast.json"),
    ("ljspeech", "en", EXP_DIR / "crossling_data" / "ljspeech_s11" / "manifest.json"),
)


def _norm_en(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def _norm_any(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).casefold()


def _visible_wave(x: np.ndarray) -> np.ndarray:
    return _rms_norm(active_region(np.asarray(x, dtype=np.float64)), target_dbfs=-20.0)


def _decode_24k(audio_bytes: bytes | None = None, path: Path | None = None) -> np.ndarray:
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


def load_locked_exclusions() -> dict[str, set[Any]]:
    """Load all locked speakers, IDs, and transcripts from frozen eval_sets."""
    locked_spk = set(LOCKED_SPEAKERS)
    locked_texts_norm: set[str] = set()
    locked_texts_raw: set[str] = set()
    locked_ja_ids: set[str] = set()
    locked_ko_ids: set[str] = set()

    def _add_locked_text(t: str) -> None:
        nr = _norm_any(t)
        if nr:
            locked_texts_raw.add(nr)
        ne = _norm_en(t)
        if ne:
            locked_texts_norm.add(ne)

    if XLING_V1_JSON.is_file():
        xd = json.loads(XLING_V1_JSON.read_text(encoding="utf-8"))
        for k in ("fixed_texts_zh", "fixed_texts_en"):
            for t in xd.get(k, []):
                _add_locked_text(t)
        for spk, sdoc in xd.get("targets", {}).items():
            locked_spk.add(str(spk).lower())
            for grp in sdoc.values():
                if isinstance(grp, list):
                    for it in grp:
                        if isinstance(it, dict) and "text" in it:
                            _add_locked_text(it["text"])

    if JA_V1_JSON.is_file():
        jd = json.loads(JA_V1_JSON.read_text(encoding="utf-8"))
        locked_ja_ids.update(str(i) for i in jd.get("excluded_train_ids", []))
        for u in jd.get("jsut_heldout", []):
            locked_ja_ids.add(str(u.get("id", "")))
            _add_locked_text(u.get("text", ""))
        for t in jd.get("xling_zh_to_ja", {}).get("texts_ja", []):
            _add_locked_text(t)
        for k in jd.get("multi_ja_targets", {}):
            locked_spk.add(str(k).lower())

    if KO_V1_JSON.is_file():
        kd = json.loads(KO_V1_JSON.read_text(encoding="utf-8"))
        locked_ko_ids.update(str(i) for i in kd.get("excluded_train_ids", []))
        for u in kd.get("kss_heldout", []):
            locked_ko_ids.add(str(u.get("id", "")))
            _add_locked_text(u.get("text", ""))
        for t in kd.get("xling_zh_to_ko", {}).get("texts_ko", []):
            _add_locked_text(t)
        for k in kd.get("multi_ko_targets", {}):
            locked_spk.add(str(k).lower())

    return {
        "speakers": locked_spk,
        "texts_raw": locked_texts_raw,
        "texts_en": locked_texts_norm,
        "ja_ids": locked_ja_ids,
        "ko_ids": locked_ko_ids,
    }


def assert_zero_leakage(
    donor_specs: list[dict[str, Any]],
    dev_specs: list[dict[str, Any]],
    exclusions: dict[str, set[Any]],
) -> None:
    """Hard-assert zero speaker or prompt leakage against locked eval_sets and dev targets."""
    locked_spk = exclusions["speakers"]
    locked_raw = exclusions["texts_raw"]
    locked_en = exclusions["texts_en"]

    donor_ids = {d["speaker"] for d in donor_specs}
    dev_ids = {d["speaker"] for d in dev_specs}
    assert not (donor_ids & locked_spk), f"Locked speaker leakage in donors: {donor_ids & locked_spk}"
    assert not (dev_ids & locked_spk), f"Locked speaker leakage in dev: {dev_ids & locked_spk}"
    assert not (donor_ids & dev_ids), f"Donor/Dev overlap: {donor_ids & dev_ids}"
    assert not (donor_ids & DEV_TARGET_SPEAKERS), f"Dev speaker in donor pool: {donor_ids & DEV_TARGET_SPEAKERS}"

    dev_texts = {_norm_any(u["text"]) for d in dev_specs for u in d.get("eval_utts", [])}
    for d in donor_specs:
        spk = d["speaker"]
        assert spk.lower() not in locked_spk
        if d["source_kind"] == "ascend":
            assert int(d["ascend_spk_id"]) not in LOCKED_ASCEND_IDS
            assert int(d["ascend_spk_id"]) not in DEV_ASCEND_IDS
        for u in d.get("train_utts", []):
            tr = _norm_any(u["text"])
            te = _norm_en(u["text"])
            assert tr not in locked_raw, f"Locked raw text leakage in {spk}: {tr}"
            if te:
                assert te not in locked_en, f"Locked EN text leakage in {spk}: {te}"
            assert tr not in dev_texts, f"Dev text leakage in donor {spk}: {tr}"


def discover_nonlocked_donors_and_dev(
    exclusions: dict[str, set[Any]],
    *,
    max_train_utts_per_donor: int = 8,
    max_enroll_utts: int = 12,
    max_dev_eval_utts: int = 5,
    arctic_cache: Path = ARCTIC_CACHE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover all non-locked ARCTIC, ASCEND, and local ZH/EN donors + non-locked Dev targets."""
    donors: list[dict[str, Any]] = []
    dev_targets: list[dict[str, Any]] = []

    locked_raw = exclusions["texts_raw"]
    locked_en = exclusions["texts_en"]

    # 1. CMU-ARCTIC donors + Dev targets (`ahw`, `slp`, using disjoint prompt ranges for eval)
    def _load_arctic_rows(spk: str, *, is_dev: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pq_path = next(arctic_cache.glob(f"{spk}-*.parquet"))
        tbl = pq.read_table(pq_path, columns=["file", "text"])
        enroll_rows, body_rows = [], []
        for f, t in zip(tbl["file"].to_pylist(), tbl["text"].to_pylist()):
            sid = arctic_index(str(f))
            txt = str(t or "").strip()
            tn = _norm_en(txt)
            if not txt or not tn or tn in locked_en or _norm_any(txt) in locked_raw:
                continue
            if sid.startswith("a") and int(sid[1:]) <= EXCLUDED_IDX_MAX + 1:
                continue
            rec = {"uid": sid, "lang": "en", "text": txt, "parquet": str(pq_path), "file": str(f)}
            if is_dev:
                if len(enroll_rows) < max_enroll_utts:
                    if len(body_rows) >= 60:
                        enroll_rows.append(rec)
                    else:
                        body_rows.append(rec)
                else:
                    body_rows.append(rec)
            else:
                if len(enroll_rows) < max_enroll_utts:
                    enroll_rows.append(rec)
                elif len(body_rows) < max_train_utts_per_donor:
                    body_rows.append(rec)
        if is_dev:
            return enroll_rows, body_rows[60 : 60 + max_dev_eval_utts]
        return enroll_rows, body_rows

    for spk in ARCTIC_DONOR_TIERS:
        if list(arctic_cache.glob(f"{spk}-*.parquet")):
            enr, trn = _load_arctic_rows(spk, is_dev=False)
            if len(enr) >= 4 and len(trn) >= 2:
                donors.append(
                    {
                        "speaker": spk,
                        "lang": "en",
                        "source_kind": "arctic",
                        "enroll_utts": enr,
                        "train_utts": trn,
                    }
                )

    for spk in ARCTIC_DEV_TARGETS:
        if list(arctic_cache.glob(f"{spk}-*.parquet")):
            enr, evl = _load_arctic_rows(spk, is_dev=True)
            if len(enr) >= 4 and len(evl) >= 2:
                dev_targets.append(
                    {
                        "speaker": spk,
                        "lang": "en",
                        "source_kind": "arctic",
                        "enroll_utts": enr,
                        "eval_utts": evl,
                    }
                )

    # 2. ASCEND bilingual donors (`train-00000` & `train-00001`) + Dev targets (`1, 15, 24`)
    asc_by_spk: dict[int, list[dict[str, Any]]] = {}
    for shard_name in ("train-00000-of-00003.parquet", "train-00001-of-00003.parquet"):
        shard_p = ASCEND_DIR / shard_name
        if not shard_p.is_file():
            continue
        tbl = pq.read_table(shard_p, columns=["id", "original_speaker_id", "language", "transcription", "duration"])
        for uid, spk_id, lang, txt, dur in zip(
            tbl["id"].to_pylist(),
            tbl["original_speaker_id"].to_pylist(),
            tbl["language"].to_pylist(),
            tbl["transcription"].to_pylist(),
            tbl["duration"].to_pylist(),
        ):
            sid_int = int(spk_id)
            if sid_int in LOCKED_ASCEND_IDS:
                continue
            l_str = str(lang).lower()
            t_clean = str(txt or "").strip()
            d_s = float(dur or 0.0)
            if l_str not in ("zh", "en") or not t_clean or d_s < 1.8 or d_s > 6.5:
                continue
            t_en = _norm_en(t_clean)
            if _norm_any(t_clean) in locked_raw or (t_en and t_en in locked_en):
                continue
            asc_by_spk.setdefault(sid_int, []).append(
                {
                    "uid": str(uid),
                    "lang": l_str,
                    "text": t_clean,
                    "parquet": str(shard_p),
                }
            )

    for sid_int in sorted(asc_by_spk):
        rows = sorted(asc_by_spk[sid_int], key=lambda r: r["uid"])
        zh_rows = [r for r in rows if r["lang"] == "zh"]
        en_rows = [r for r in rows if r["lang"] == "en"]
        enr = zh_rows[:max_enroll_utts]
        trn = [r for r in rows if r["uid"] not in {x["uid"] for x in enr}]
        if sid_int in DEV_ASCEND_IDS:
            if len(enr) >= 4 and len(en_rows) >= 3:
                n_zh = min(2, max(1, max_dev_eval_utts // 2))
                n_en = max_dev_eval_utts - n_zh
                dev_targets.append(
                    {
                        "speaker": f"ascend_{sid_int}",
                        "ascend_spk_id": sid_int,
                        "lang": "zh",
                        "source_kind": "ascend",
                        "enroll_utts": enr,
                        "eval_utts": (zh_rows[max_enroll_utts : max_enroll_utts + n_zh] + en_rows[:n_en]),
                    }
                )
        else:
            if len(enr) >= 4 and len(trn) >= 4:
                donors.append(
                    {
                        "speaker": f"ascend_{sid_int}",
                        "ascend_spk_id": sid_int,
                        "lang": "zh",
                        "source_kind": "ascend",
                        "enroll_utts": enr,
                        "train_utts": trn[:max_train_utts_per_donor],
                    }
                )

    # 3. Non-locked local ZH Dev target (`ssb0073`) + manifest trainable donors + extra ZH donors
    ssb_manifest = EXP_DIR / "crossling_data" / "zh_male_ssb0073" / "manifest_ssb0073.json"
    if ssb_manifest.is_file():
        ssb_doc = json.loads(ssb_manifest.read_text(encoding="utf-8"))
        ssb_rows = [
            {"uid": str(u["id"]), "lang": "zh", "text": str(u.get("text", "")).strip(), "wav": str(u["path"])}
            for u in ssb_doc.get("utterances", [])
            if Path(u["path"]).is_file()
            and str(u.get("text", "")).strip()
            and _norm_any(u.get("text", "")) not in locked_raw
        ]
        if len(ssb_rows) >= max_enroll_utts + max_dev_eval_utts:
            dev_targets.append(
                {
                    "speaker": "ssb0073",
                    "lang": "zh",
                    "source_kind": "zh_wav_dir",
                    "enroll_utts": ssb_rows[:max_enroll_utts],
                    "eval_utts": ssb_rows[-max_dev_eval_utts:],
                }
            )

    dev_eval_texts = {_norm_any(u["text"]) for d in dev_targets for u in d.get("eval_utts", [])}

    for spk_name, m_lang, man_path in MANIFEST_TRAINABLE_DONORS:
        if not man_path.is_file():
            continue
        mdoc = json.loads(man_path.read_text(encoding="utf-8"))
        train_id_set = set(mdoc.get("train_ids", []))
        rows = []
        for u in mdoc.get("utterances", []):
            uid = str(u.get("id", ""))
            if train_id_set and uid not in train_id_set:
                continue
            raw_p = Path(str(u.get("path") or u.get("wav_path") or ""))
            abs_p = raw_p if raw_p.is_absolute() else (REPO_ROOT / raw_p)
            txt = str(u.get("text") or "").strip()
            if not abs_p.is_file() or not txt:
                continue
            te = _norm_en(txt)
            if _norm_any(txt) in locked_raw or _norm_any(txt) in dev_eval_texts or (te and te in locked_en):
                continue
            rows.append({"uid": uid, "lang": m_lang, "text": txt, "wav": str(abs_p)})
        if len(rows) >= max_enroll_utts + 4:
            donors.append(
                {
                    "speaker": spk_name,
                    "lang": m_lang,
                    "source_kind": "zh_wav_dir",
                    "enroll_utts": rows[:max_enroll_utts],
                    "train_utts": rows[max_enroll_utts : max_enroll_utts + max_train_utts_per_donor],
                }
            )

    for spk_name, folder in ZH_EXTRA_DONORS:
        if not folder.is_dir():
            continue
        wavs = sorted(folder.rglob("*.wav"))
        if len(wavs) < 8:
            continue
        donors.append(
            {
                "speaker": spk_name,
                "lang": "zh",
                "source_kind": "zh_wav_dir",
                "enroll_utts": [{"uid": w.stem, "text": "", "wav": str(w)} for w in wavs[:max_enroll_utts]],
                "train_utts": [],
            }
        )

    assert_zero_leakage(donors, dev_targets, exclusions)
    return donors, dev_targets


def _load_donor_waves(spec: dict[str, Any], role: str) -> list[tuple[dict[str, Any], np.ndarray]]:
    utts = spec["enroll_utts"] if role == "enroll" else spec["train_utts"]
    if not utts:
        return []
    kind = spec["source_kind"]
    if kind == "zh_wav_dir":
        return [(u, _decode_24k(path=Path(u["wav"]))) for u in utts]
    if kind == "arctic":
        pq_path = Path(utts[0]["parquet"])
        want = {u["file"]: u for u in utts}
        tbl = pq.read_table(pq_path, columns=["file", "audio"])
        out: list[tuple[dict[str, Any], np.ndarray]] = []
        for f, aud in zip(tbl["file"].to_pylist(), tbl["audio"].to_pylist()):
            if str(f) in want:
                out.append((want[str(f)], _decode_24k(audio_bytes=aud["bytes"])))
        return out
    if kind == "ascend":
        by_pq: dict[str, dict[str, dict[str, Any]]] = {}
        for u in utts:
            by_pq.setdefault(u["parquet"], {})[u["uid"]] = u
        out = []
        for pq_str, want in by_pq.items():
            tbl = pq.read_table(pq_str, columns=["id", "audio"])
            for uid, aud in zip(tbl["id"].to_pylist(), tbl["audio"].to_pylist()):
                if str(uid) in want:
                    out.append((want[str(uid)], _decode_24k(audio_bytes=aud["bytes"])))
        return out
    raise ValueError(f"Unknown source_kind={kind!r}")


def _build_carrier_and_baseline(
    txt: str,
    prof: Any,
    *,
    source_kind: str,
    enroll_lang: str,
    seed: int,
) -> tuple[Carrier, Any]:
    if source_kind == "arctic":
        carrier = make_carrier(txt, seed=seed, pitch_hz=120.0)
        baseline = p3c_baseline(carrier, prof)
        return carrier, baseline

    nat_ctrl, meta = build_multilingual_native_utterance(txt, return_events=True, seed=seed)
    baseline, _, _ = apply_xling_clone_to_control(
        nat_ctrl,
        meta["events"],
        prof,
        strength=0.90,
        target_enroll_lang=enroll_lang,
        base_coherent_phasor=get_sf_coherent_phasor(),
        seam_params=DEFAULT_SEAM_PARAMS,
        cfg=DEFAULT_XLING_CLONE_CONFIG,
    )
    carrier = Carrier(nat_ctrl, baseline, tuple(meta["events"]), seed, float(meta.get("subharm_strength", 0.0)))
    return carrier, baseline


def _prepare_donor_cache_job(job: tuple[dict[str, Any], Path]) -> str:
    spec, cache_dir = job
    spk = spec["speaker"]
    out_npz = cache_dir / f"{spk}.npz"
    if out_npz.is_file():
        return spk

    register_default_frontends()
    enr_pairs = _load_donor_waves(spec, "enroll")
    enr_wavs = [w for _, w in enr_pairs]
    prof = extract_clone_profile(enr_wavs, name=spk, profile_id=spk, orig_sr_hint=SR)
    pool = prof.voiced_pool
    if pool is None:
        return f"{spk}:skip_nopool"
    enr_mel = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"]).astype(np.float32)

    arrays: dict[str, Any] = {"enrollment": enr_mel}
    trn_pairs = _load_donor_waves(spec, "train")
    n_kept = 0
    for u, real_wav in trn_pairs:
        txt = str(u.get("text") or "").strip()
        if not txt:
            continue
        seed = int(zlib.crc32(f"{spk}:{u['uid']}".encode("utf-8")) % 1_000_000)
        try:
            carrier, baseline = _build_carrier_and_baseline(
                txt,
                prof,
                source_kind=spec["source_kind"],
                enroll_lang=spec["lang"],
                seed=seed,
            )
            env, valid = align_reference(carrier, real_wav)
        except Exception:
            continue
        if int(np.count_nonzero(valid)) < 8:
            continue
        arrays[f"x{n_kept}"] = mel_shape(baseline).astype(np.float32)
        arrays[f"y{n_kept}"] = mel_shape(env).astype(np.float32)
        arrays[f"m{n_kept}"] = np.asarray(valid, dtype=bool)
        arrays[f"f0_{n_kept}"] = np.asarray(baseline.f0_hz, dtype=np.float32)
        n_kept += 1

    arrays["n_utts"] = np.array([n_kept], dtype=np.int32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_p, **arrays)
    os.replace(tmp_p, out_npz)
    return spk


def _render_ctrl_wav(carrier: Carrier, ctrl_out: Any, source_kind: str) -> np.ndarray:
    if source_kind == "arctic":
        return render_locked(carrier, ctrl_out)
    wav = np.asarray(
        synthesize_larynx_v2(
            ctrl_out,
            glottal_mode="dynamic_coherent",
            coherent_phasor=get_sf_coherent_phasor(),
            uv_level_boost_db=0.35,
            subharm_strength=carrier.subharm_strength,
            seed=carrier.seed,
        ),
        dtype=np.float64,
    )
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-18))
    if rms > 1e-7:
        wav *= (10.0 ** (-19.5 / 20.0)) / rms
        pk = float(np.max(np.abs(wav)))
        if pk > 0.96:
            wav *= 0.96 / pk
    return wav


def run_scaling_grid(
    donors: list[dict[str, Any]],
    dev_targets: list[dict[str, Any]],
    *,
    configs: list[tuple[str, int, ScaledTimbreConfig | None]],
    workers: int = 4,
    out_root: Path = M8_ROOT,
    score_judge: bool = True,
) -> list[dict[str, Any]]:
    """Run baseline + M8 scaling configs with cached Dev carriers & single-batch judge scoring."""
    cache_dir = out_root / "donor_cache"
    trainable_donors = [d for d in donors if d.get("train_utts")]
    jobs = [(d, cache_dir) for d in trainable_donors]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_prepare_donor_cache_job, jobs))
    else:
        for j in jobs:
            _prepare_donor_cache_job(j)

    donor_records: dict[str, tuple[np.ndarray, list[ScaledTrainingUtterance]]] = {}
    for d in trainable_donors:
        spk = d["speaker"]
        p = cache_dir / f"{spk}.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as arc:
            n_u = int(arc["n_utts"][0])
            if n_u < 1:
                continue
            utts = [
                ScaledTrainingUtterance(
                    speaker=spk,
                    baseline=arc[f"x{i}"].astype(np.float64),
                    target=arc[f"y{i}"].astype(np.float64),
                    mask=arc[f"m{i}"].astype(bool),
                    f0_hz=arc[f"f0_{i}"].astype(np.float64),
                )
                for i in range(n_u)
            ]
            donor_records[spk] = (arc["enrollment"].astype(np.float64), utts)

    avail_speakers = [d["speaker"] for d in trainable_donors if d["speaker"] in donor_records]
    print(f"[m8_scaling] Prepared {len(avail_speakers)} trainable donors: {avail_speakers}", flush=True)
    register_default_frontends()

    # Pre-enroll Dev targets, cache disjoint ECAPA reference WAVs, and build shared carriers once
    refs_map: dict[str, list[str]] = {}
    dev_cases: list[dict[str, Any]] = []
    for ds_spec in dev_targets:
        spk = ds_spec["speaker"]
        enr_pairs = _load_donor_waves(ds_spec, "enroll")
        enr_wavs = [w for _, w in enr_pairs]
        prof = extract_clone_profile(enr_wavs, name=spk, profile_id=spk, orig_sr_hint=SR)
        pool = prof.voiced_pool
        if pool is None:
            continue
        enr_mel = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"])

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
                txt,
                prof,
                source_kind=ds_spec["source_kind"],
                enroll_lang=ds_spec["lang"],
                seed=seed,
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
                "spec": ds_spec,
                "speaker": spk,
                "source_kind": ds_spec["source_kind"],
                "enr_mel": enr_mel,
                "items": items_cached,
            }
        )

    results_by_tag: dict[str, dict[str, Any]] = {}
    all_man_items: list[dict[str, Any]] = []

    for tag, n_spk, cfg in configs:
        if cfg is not None and n_spk > len(avail_speakers):
            print(f"[m8_scaling:{tag}] Skipping (requested n_spk={n_spk} > avail={len(avail_speakers)})", flush=True)
            continue

        fit_s = 0.0
        npz_bytes = 0
        field: ScaledTimbreField | None = None
        if cfg is not None:
            sub_spks = avail_speakers[:n_spk]
            sub_pairs = [u for spk in sub_spks for u in donor_records[spk][1]]
            sub_enr = {spk: donor_records[spk][0] for spk in sub_spks}
            t_fit = time.perf_counter()
            field = ScaledTimbreField.fit(sub_pairs, sub_enr, cfg=cfg)
            fit_s = time.perf_counter() - t_fit
            model_path = out_root / "models" / f"{tag}.npz"
            field.save_npz(model_path)
            npz_bytes = int(model_path.stat().st_size)

        lsds: list[float] = []
        rtfs: list[float] = []
        for dc in dev_cases:
            spk = dc["speaker"]
            desc = field.describe(dc["enr_mel"]) if field is not None else None
            for it in dc["items"]:
                t0 = time.perf_counter()
                if field is not None and desc is not None:
                    pred_x = field.predict_contrastive(
                        it["base_mel_x"],
                        desc,
                        it["base_ctrl"].voiced,
                        f0_hz=it["base_ctrl"].f0_hz,
                        events=it["carrier"].events,
                    )
                    ctrl_out = set_mel_shape(it["base_ctrl"], pred_x)
                else:
                    ctrl_out = it["base_ctrl"]
                wav_out = _render_ctrl_wav(it["carrier"], ctrl_out, dc["source_kind"])
                rtfs.append((time.perf_counter() - t0) / max(1e-4, len(wav_out) / float(SR)))

                lsds.append(score(it["ref_mel"], _visible_wave(wav_out)))
                wp = out_root / "wavs" / tag / spk / f"{it['uid']}.wav"
                wp.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(wp), np.asarray(wav_out, dtype=np.float32), SR, subtype="PCM_16")
                all_man_items.append(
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

        results_by_tag[tag] = {
            "tag": tag,
            "n_spk": n_spk if cfg is not None else 0,
            "n_states": int(cfg.n_states) if cfg is not None else 0,
            "rff_dim": int(cfg.rff_dim) if cfg is not None else 0,
            "gain_lo": round(float(cfg.gain_lo), 3) if cfg is not None else None,
            "gain_mid": round(float(cfg.gain_mid), 3) if cfg is not None else None,
            "contrast_w": round(float(cfg.donor_contrast_weight), 3) if cfg is not None else None,
            "fit_s": round(fit_s, 3),
            "npz_kb": round(npz_bytes / 1024.0, 1),
            "mel_lsd_db": round(float(np.mean(lsds)), 4) if lsds else None,
            "ecapa_sim": None,
            "asr_err": None,
            "med_rtf": round(float(np.median(rtfs)), 4) if rtfs else None,
        }
        print(f"[m8_scaling:synth] {results_by_tag[tag]}", flush=True)

    if score_judge and all_man_items:
        man_p = out_root / "runs" / "batched_manifest.json"
        j_p = out_root / "runs" / "batched_judge.json"
        man_p.parent.mkdir(parents=True, exist_ok=True)
        man_p.write_text(
            json.dumps({"schema": 1, "references": refs_map, "items": all_man_items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        env = {**os.environ, **EVAL_PYTHON_ENV}
        subprocess.check_call(
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
                "--manifest",
                str(man_p),
                "--out",
                str(j_p),
            ],
            cwd=str(REPO_ROOT),
            env=env,
        )
        jdoc = json.loads(j_p.read_text(encoding="utf-8"))
        by_pipe: dict[str, list[dict[str, Any]]] = {}
        for a in jdoc["aggregates"]:
            by_pipe.setdefault(a["pipeline"], []).append(a)
        for tag, row in results_by_tag.items():
            aggs = by_pipe.get(tag, [])
            sims = [float(a["spk_sim_mean"]) for a in aggs if a.get("spk_sim_mean") is not None]
            errs = [float(a["asr_error_mean"]) for a in aggs if a.get("asr_error_mean") is not None]
            row["ecapa_sim"] = round(float(np.mean(sims)), 4) if sims else None
            row["asr_err"] = round(float(np.mean(errs)), 4) if errs else None

    rows = list(results_by_tag.values())
    print("\n| tag | N_spk | n_states | rff | beta/gain | npz_kb | Mel-LSD | ECAPA | ASR | med_rtf |", flush=True)
    print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|", flush=True)
    for r in rows:
        bg = f"{r['contrast_w']}/{r['gain_mid']}/{r['gain_lo']}" if r["gain_mid"] is not None else "P3c/M7"
        print(
            f"| {r['tag']} | {r['n_spk']} | {r['n_states']} | {r['rff_dim']} | {bg} | "
            f"{r['npz_kb']} | {r['mel_lsd_db']} | {r['ecapa_sim']} | {r['asr_err']} | {r['med_rtf']} |",
            flush=True,
        )
    return rows


def build_grid_configs(
    *,
    mode: str,
    n_spk_grid: tuple[int, ...],
    n_states_grid: tuple[int, ...],
    rff_dims: tuple[int, ...],
) -> list[tuple[str, int, ScaledTimbreConfig | None]]:
    configs: list[tuple[str, int, ScaledTimbreConfig | None]] = [("p3c_base", 0, None)]
    if mode == "tune":
        n_max = max(n_spk_grid)
        return [
            (
                f"n{n_max}_cw065_g020_085",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=0.65, gain_lo=0.20, gain_mid=0.85, gain_hi=0.40),
            ),
            (
                f"n{n_max}_cw075_g015_075",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=0.75, gain_lo=0.15, gain_mid=0.75, gain_hi=0.40),
            ),
            (
                f"n{n_max}_cw085_g010_080",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=0.85, gain_lo=0.10, gain_mid=0.80, gain_hi=0.40),
            ),
            (
                f"n{n_max}_cw100_g000_070",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=1.00, gain_lo=0.00, gain_mid=0.70, gain_hi=0.35),
            ),
            (
                "n15_cw075_g015_075",
                15,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=0.75, gain_lo=0.15, gain_mid=0.75, gain_hi=0.40),
            ),
            (
                f"n{n_max}_cw075_g015_075_k8",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, k_donors=8, donor_contrast_weight=0.75, gain_lo=0.15, gain_mid=0.75, gain_hi=0.40),
            ),
        ]
    if mode == "focused":
        # 1. N_spk scaling (6 -> 15 -> 30) at n_states=32, rff_dim=48
        for n_spk in n_spk_grid:
            configs.append((f"n{n_spk}_k32_rff48", n_spk, ScaledTimbreConfig(n_states=32, rff_dim=48)))
        # 2. n_states scaling (16, 64) & rff_dim=0 ablation at max N_spk
        n_max = max(n_spk_grid)
        for k in n_states_grid:
            if k != 32:
                configs.append((f"n{n_max}_k{k}_rff48", n_max, ScaledTimbreConfig(n_states=k, rff_dim=48)))
        if 0 in rff_dims:
            configs.append((f"n{n_max}_k32_rff0", n_max, ScaledTimbreConfig(n_states=32, rff_dim=0)))
        # 3. Contrastive beta / band gain tuning at (n_max, k=32, rff=48)
        configs.append(
            (
                f"n{n_max}_k32_rff48_beta05",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=0.50, gain_lo=0.35, gain_mid=0.65, gain_hi=0.45),
            )
        )
        configs.append(
            (
                f"n{n_max}_k32_rff48_half",
                n_max,
                ScaledTimbreConfig(n_states=32, rff_dim=48, donor_contrast_weight=1.0, gain_lo=0.25, gain_mid=0.55, gain_hi=0.35),
            )
        )
        return configs

    for n_spk in n_spk_grid:
        for n_st in n_states_grid:
            for rff_d in rff_dims:
                configs.append((f"n{n_spk}_k{n_st}_rff{rff_d}", n_spk, ScaledTimbreConfig(n_states=n_st, rff_dim=rff_d)))
    return configs


def run_dry_run_smoke(donors: list[dict[str, Any]], dev_targets: list[dict[str, Any]]) -> None:
    """Tiny 1-speaker dry-run smoke check (CPU-friendly): leakage assertions + fit/predict + NPZ check."""
    print(
        f"[m8_scaling:dry-run] Zero-leakage check passed: {len(donors)} non-locked donors "
        f"({[d['speaker'] for d in donors]}), {len(dev_targets)} dev targets ({[d['speaker'] for d in dev_targets]})",
        flush=True,
    )
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 0.5, size=(48, 48))
    tgt = base.copy()
    tgt[:, 8:24] += 0.35
    mask = np.ones(48, dtype=bool)
    pairs = [ScaledTrainingUtterance(speaker=donors[0]["speaker"], baseline=base, target=tgt, mask=mask)]
    enr = {donors[0]["speaker"]: [tgt]}
    field = ScaledTimbreField.fit(pairs, enr, cfg=ScaledTimbreConfig(n_states=16, rff_dim=32))
    desc = field.describe([tgt])
    out = field.predict_contrastive(base, desc, mask)
    assert np.all(np.isfinite(out))
    print("[m8_scaling:dry-run] ScaledTimbreField 1-speaker fit/predict_contrastive smoke OK", flush=True)


def run_composed_dev_check(
    dev_targets: list[dict[str, Any]],
    *,
    out_root: Path = M8_ROOT / "composed_dev",
    score_judge: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate composed M8 Dev arms (`realtime`, `hq_beam_only`, `hq_field_only`, `hq_full`)."""
    register_default_frontends()
    arms: list[tuple[str, dict[str, Any]]] = [
        ("realtime", {"quality_tier": "realtime"}),
        ("hq_beam_only", {"quality_tier": "hq", "timbre_field": False, "hq_refine_cfg": HQRefineConfig(max_iters=0)}),
        ("hq_field_only", {"quality_tier": "hq", "prior_weight": 0.0, "hq_refine_cfg": HQRefineConfig(max_iters=0)}),
        ("hq_full", {"quality_tier": "hq"}),
    ]

    refs_map: dict[str, list[str]] = {}
    cases: list[dict[str, Any]] = []
    for ds_spec in dev_targets:
        spk = ds_spec["speaker"]
        enr_pairs = _load_donor_waves(ds_spec, "enroll")
        enr_wavs = [w for _, w in enr_pairs]
        prof = extract_clone_profile(enr_wavs, name=spk, profile_id=spk, orig_sr_hint=SR)
        if prof.voiced_pool is None:
            continue
        ref_paths: list[str] = []
        for idx_r, (_, rw) in enumerate(enr_pairs[:8]):
            rp = out_root / "refs" / spk / f"enroll_{idx_r:02d}.wav"
            if not rp.is_file():
                rp.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(rp), rw, SR, subtype="PCM_16")
            ref_paths.append(str(rp))
        refs_map[spk] = ref_paths
        eval_pairs = _load_donor_waves({**ds_spec, "train_utts": ds_spec["eval_utts"]}, "train")
        items = [
            {
                "uid": str(u["uid"]),
                "idx": uid_idx,
                "lang": str(u.get("lang", ds_spec["lang"])),
                "text": str(u["text"]).strip(),
                "ref_mel": mel_frames(_visible_wave(rw), SR),
            }
            for uid_idx, (u, rw) in enumerate(eval_pairs)
        ]
        cases.append({"speaker": spk, "lang": ds_spec["lang"], "prof": prof, "items": items})

    results_by_arm: dict[str, dict[str, Any]] = {}
    man_items: list[dict[str, Any]] = []
    for arm_name, arm_kw in arms:
        lsds: list[float] = []
        rtfs: list[float] = []
        for dc in cases:
            spk = dc["speaker"]
            for it in dc["items"]:
                seed = int(zlib.crc32(f"composed:{spk}:{it['uid']}".encode("utf-8")) % 1_000_000)
                t0 = time.perf_counter()
                wav_out, _, _ = synthesize_multilingual_native(
                    it["text"],
                    target_profile=dc["prof"],
                    clone_strength=0.90,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_clone=True,
                    target_enroll_lang=dc["lang"],
                    xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
                    base_policy="auto",
                    habit_strength=0.35,
                    seed=seed,
                    **arm_kw,
                )
                rtfs.append((time.perf_counter() - t0) / max(1e-4, len(wav_out) / float(SR)))
                lsds.append(score(it["ref_mel"], _visible_wave(wav_out)))
                wp = out_root / "wavs" / arm_name / spk / f"{it['uid']}.wav"
                wp.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(wp), np.asarray(wav_out, dtype=np.float32), SR, subtype="PCM_16")
                man_items.append(
                    {
                        "id": f"{arm_name}__{spk}__{it['idx']}",
                        "wav": str(wp),
                        "lang": it["lang"],
                        "text": it["text"],
                        "speaker": spk,
                        "kind": "synth",
                        "pipeline": arm_name,
                    }
                )
        results_by_arm[arm_name] = {
            "arm": arm_name,
            "mel_lsd_db": round(float(np.mean(lsds)), 4) if lsds else None,
            "ecapa_sim": None,
            "asr_err": None,
            "med_rtf": round(float(np.median(rtfs)), 4) if rtfs else None,
            "p95_rtf": round(float(np.percentile(rtfs, 95)), 4) if rtfs else None,
        }
        print(f"[m8_composed:synth] {results_by_arm[arm_name]}", flush=True)

    if score_judge and man_items:
        man_p = out_root / "runs" / "composed_manifest.json"
        j_p = out_root / "runs" / "composed_judge.json"
        man_p.parent.mkdir(parents=True, exist_ok=True)
        man_p.write_text(
            json.dumps({"schema": 1, "references": refs_map, "items": man_items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        env = {**os.environ, **EVAL_PYTHON_ENV}
        subprocess.check_call(
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "tools" / "judge" / "judge_cli.py"),
                "--manifest",
                str(man_p),
                "--out",
                str(j_p),
            ],
            cwd=str(REPO_ROOT),
            env=env,
        )
        jdoc = json.loads(j_p.read_text(encoding="utf-8"))
        by_pipe: dict[str, list[dict[str, Any]]] = {}
        for a in jdoc["aggregates"]:
            by_pipe.setdefault(a["pipeline"], []).append(a)
        for arm_name, row in results_by_arm.items():
            aggs = by_pipe.get(arm_name, [])
            sims = [float(a["spk_sim_mean"]) for a in aggs if a.get("spk_sim_mean") is not None]
            errs = [float(a["asr_error_mean"]) for a in aggs if a.get("asr_error_mean") is not None]
            row["ecapa_sim"] = round(float(np.mean(sims)), 4) if sims else None
            row["asr_err"] = round(float(np.mean(errs)), 4) if errs else None

    rows = list(results_by_arm.values())
    print("\n| arm | Mel-LSD | ECAPA | ASR | med_rtf | p95_rtf |", flush=True)
    print("|---|---:|---:|---:|---:|---:|", flush=True)
    for r in rows:
        print(f"| {r['arm']} | {r['mel_lsd_db']} | {r['ecapa_sim']} | {r['asr_err']} | {r['med_rtf']} | {r['p95_rtf']} |", flush=True)
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="M8 ScaledTimbreField non-locked scaling curve probe")
    ap.add_argument("--dry-run", action="store_true", help="Run zero-leakage assertions and tiny 1-speaker smoke test only")
    ap.add_argument("--mode", type=str, default="focused", choices=("focused", "full", "tune", "composed"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-spk", type=int, nargs="+", default=[6, 15, 30])
    ap.add_argument("--n-states", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--rff-dims", type=int, nargs="+", default=[0, 48])
    ap.add_argument("--no-judge", action="store_true", help="Skip offline ECAPA/ASR scoring")
    args = ap.parse_args()

    exclusions = load_locked_exclusions()
    donors, dev_targets = discover_nonlocked_donors_and_dev(exclusions)
    if args.dry_run:
        run_dry_run_smoke(donors, dev_targets)
        return

    if args.mode == "composed":
        rows = run_composed_dev_check(dev_targets, score_judge=not args.no_judge)
        out_json = M8_ROOT / "composed_dev" / "composed_dev.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    configs = build_grid_configs(
        mode=args.mode,
        n_spk_grid=tuple(args.n_spk),
        n_states_grid=tuple(args.n_states),
        rff_dims=tuple(args.rff_dims),
    )
    rows = run_scaling_grid(
        donors,
        dev_targets,
        configs=configs,
        workers=args.workers,
        score_judge=not args.no_judge,
    )
    out_json = M8_ROOT / ("scaling_curve_tune.json" if args.mode == "tune" else "scaling_curve.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
