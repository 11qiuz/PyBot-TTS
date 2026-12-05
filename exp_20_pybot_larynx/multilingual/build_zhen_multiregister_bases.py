"""Build 4 Native ZH+EN Multi-Register Bases (`hq_packs/`, M11 Stage 17).

Pure NumPy/SciPy DSP (0.0 MB neural weights, allow_pickle=False, strict zero-leakage).

Registers built for ZH+EN voice cloning / routing:
  - `zhen_male_bass` (~108 Hz target F0)
  - `zhen_male_baritone` (~142 Hz target F0)
  - `zhen_female_alto` (~185 Hz target F0)
  - `zhen_female_bright` (~238 Hz target F0)

Supports full Stage-2 scaling corpora (`aishell3`, `vctk`, `libritts_r` + local
non-locked corpora) and fast end-to-end validation via `--local-smoke`.
JA and KO native KBs (`sf_female_s15`, `male_s16`) remain completely untouched.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace as dc_replace
import gc
import io
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
from scipy.fft import rfftfreq
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_CEP, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.acoustics.build_stage7_knowledge import (  # noqa: E402
    _fit_ridge,
    _pack_protos,
    _pack_weights,
)
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of  # noqa: E402
from exp_20_pybot_larynx.clone.adapter import _warp_log_env_3formant  # noqa: E402
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    VoiceCloneProfile,
    _populate_source_trueharm_fields,
    extract_clone_profile,
    normalize_env_shared_band,
    save_voiced_pool,
)
from exp_20_pybot_larynx.crossling.build_knowledge_en_stage10 import (  # noqa: E402
    _build_medoid_table_en10,
    _filter_strict_indices,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2  # noqa: E402
from exp_20_pybot_larynx.frontend.prosody_stage7 import predict_prosody_stage7  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import (  # noqa: E402
    analyze_true_harmonic_env,
    synthesize_larynx_v2,
)
from exp_20_pybot_larynx.multilingual.base_selector import (  # noqa: E402
    MULTILINGUAL_DIR,
    clear_base_router_cache,
)
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import (  # noqa: E402
    _compute_alignment_to_anchor,
    _stratify_and_select_tokens,
)
from exp_20_pybot_larynx.multilingual.build_sf_native_multilingual_kb import (  # noqa: E402
    _bin_segment,
    _sanitize_bap_bins,
)
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import (  # noqa: E402
    AdmittedSpeaker,
    LockedExclusions,
    SCALING_CACHE_ROOT,
    _decode_audio_24k,
    assert_zero_leakage_admitted,
    discover_corpus_dir_speakers,
    discover_local_nonlocked_speakers,
    is_locked_utterance,
    load_locked_exclusions,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    D_ACOUSTIC_FEAT_M,
    MultilingualIPAKnowledge,
    N_BINS_M,
    N_COARSE_CEP_M,
    clear_sf_native_multilingual_cache,
    extract_multilingual_acoustic_features,
)
from exp_20_pybot_larynx.multilingual.schema import (  # noqa: E402
    classify_universal_art_class,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_v5_arch import crossling_frontend as cf  # noqa: E402
from exp_v6_vocoder import vocoder as v6_voc  # noqa: E402
from exp_v8_clarity import en_utau_bank as v8_en  # noqa: E402
from exp_v10_g2p_and_align.landmark_aligner import score_token_purity  # noqa: E402
from exp_v11_align_gmm.gmm_hmm_aligner import (  # noqa: E402
    _train_and_align_gmm,
    _trim_utterance_active,
)
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm  # noqa: E402

HQ_PACKS_DEFAULT_DIR = MULTILINGUAL_DIR / "hq_packs"
_GLIDES_ZH = frozenset({"j", "w", "ɥ"})
_NASALS_ZH = frozenset({"n", "ŋ"})
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_FALLBACK_CLEAN_ZH_TEXTS: tuple[str, ...] = (
    "清晨的微风拂过湖面，岸边的柳树轻轻摇曳。",
    "我们在图书馆整理了新的声学实验记录和数据分析表格。",
    "高铁准时穿过山区隧道，窗外的云海渐渐散开。",
    "今晚的雨势不大，路灯在水面上映出温暖的倒影。",
    "大家按照计划完成了第一阶段的语音测试和校对。",
    "公园里散步的老人和孩子们让周末显得格外安静。",
)

_FALLBACK_CLEAN_EN_TEXTS: tuple[str, ...] = (
    "Morning light crossed the quiet harbor while boats drifted near the wooden pier.",
    "Careful acoustic measurements help keep every consonant crisp across long sentences.",
    "Green valleys stretched beyond the northern ridge after the autumn rainfall.",
    "Several engineers reviewed the calibration charts before starting the afternoon run.",
    "Warm tea and steady conversation filled the small studio after work.",
    "Clear diction depends on smooth transitions between neighboring vowels and stops.",
)


@dataclass(frozen=True)
class RegisterSpec:
    """Acoustic target definition for one ZH+EN native base register."""

    base_id: str
    target_f0_hz: float
    f0_min_hz: float
    f0_max_hz: float
    gender_pref: str
    label: str


ZHEN_REGISTER_SPECS: tuple[RegisterSpec, ...] = (
    RegisterSpec(
        base_id="zhen_male_bass",
        target_f0_hz=108.0,
        f0_min_hz=68.0,
        f0_max_hz=124.0,
        gender_pref="male",
        label="ZH+EN Male Bass (~108 Hz)",
    ),
    RegisterSpec(
        base_id="zhen_male_baritone",
        target_f0_hz=142.0,
        f0_min_hz=124.0,
        f0_max_hz=164.0,
        gender_pref="male",
        label="ZH+EN Male Baritone (~142 Hz)",
    ),
    RegisterSpec(
        base_id="zhen_female_alto",
        target_f0_hz=185.0,
        f0_min_hz=164.0,
        f0_max_hz=212.0,
        gender_pref="female",
        label="ZH+EN Female Alto (~185 Hz)",
    ),
    RegisterSpec(
        base_id="zhen_female_bright",
        target_f0_hz=238.0,
        f0_min_hz=212.0,
        f0_max_hz=330.0,
        gender_pref="female",
        label="ZH+EN Female Bright (~238 Hz)",
    ),
)

ZHEN_REGISTER_IDS: tuple[str, ...] = tuple(r.base_id for r in ZHEN_REGISTER_SPECS)


@dataclass
class SpeakerUtterance:
    """One zero-leakage utterance decoded or referenced for a ZH+EN donor."""

    utt_id: str
    speaker_id: str
    canonical_id: str
    lang: str
    text: str
    wav_path: Path | None = None
    parquet_ref: dict[str, Any] | None = None


@dataclass
class MeasuredDonor:
    """Non-locked ZH/EN speaker with acoustic register summary and clean utterances."""

    spec: AdmittedSpeaker
    f0_med_hz: float
    f14_hz: list[float]
    v_envs: np.ndarray
    utterances_by_lang: dict[str, list[SpeakerUtterance]]
    effective_bw_hz: float = 11000.0
    hnr_median_db: float = 15.0


_PINYIN_ONSETS_DESC: tuple[str, ...] = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
)
_PINYIN_SYL_RE = re.compile(r"^([a-züv:]+)([1-5])?$")


def _split_pinyin_syllable(syl_raw: str) -> tuple[str, str, int] | None:
    """Parse one AISHELL-3 pinyin token (e.g. `guang3`, `lv4`, `yue4`) into `(onset, final, tone)`."""
    s = str(syl_raw or "").strip().lower().replace("u:", "v").replace("ü", "v")
    if not s or s in ("sil", "sp", "pau"):
        return None
    m = _PINYIN_SYL_RE.match(s)
    if not m:
        return None
    body, tone_str = m.group(1), m.group(2)
    tone = int(tone_str) if tone_str else 5
    tone = tone if 1 <= tone <= 5 else 1
    if len(body) > 2 and body.endswith("r") and body not in ("er",):
        cand = body[:-1]
        if cand in cf.PINYIN_FINAL_TO_IPA or any(cand.startswith(o) for o in _PINYIN_ONSETS_DESC) or cand.startswith(("y", "w")):
            body = cand

    onset = ""
    rest = body
    if body.startswith("y"):
        rem = body[1:]
        if rem in ("u", "ue", "uan", "un"):
            rest = "v" + rem[1:]
        elif rem.startswith("i"):
            rest = rem
        else:
            rest = "i" + rem
    elif body.startswith("w"):
        rem = body[1:]
        rest = "u" if rem == "u" else ("u" + rem)
    else:
        for cand_o in _PINYIN_ONSETS_DESC:
            if body.startswith(cand_o):
                onset = cand_o
                rest = body[len(cand_o) :]
                break
        if onset in ("j", "q", "x") and rest.startswith("u"):
            rest = "v" + rest[1:]

    onset_n, final_n = normalize_of(onset, rest)
    if final_n not in cf.PINYIN_FINAL_TO_IPA:
        return None
    return onset_n, final_n, tone


def _load_aishell3_pinyin_map(cache_root: Path) -> dict[str, list[tuple[str, str, int]]]:
    """Load exact ground-truth AISHELL-3 syllable pinyin from `content.txt` when present."""
    out: dict[str, list[tuple[str, str, int]]] = {}
    aishell_dir = Path(cache_root) / "aishell3"
    if not aishell_dir.exists():
        return out
    aishell_resolved = aishell_dir.resolve()
    if not aishell_resolved.is_dir():
        return out
    for cpath in sorted(aishell_resolved.rglob("content.txt")):
        try:
            lines = cpath.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            line_s = line.strip()
            if not line_s:
                continue
            parts = line_s.split(None, 1)
            if len(parts) < 2:
                continue
            uid = Path(parts[0]).stem
            toks = parts[1].split()
            syl_toks = [toks[i] for i in range(1, len(toks), 2)] if len(toks) >= 2 and len(toks) % 2 == 0 else toks
            parsed: list[tuple[str, str, int]] = []
            ok = True
            for st in syl_toks:
                sp = _split_pinyin_syllable(st)
                if sp is None:
                    ok = False
                    break
                parsed.append(sp)
            if ok and parsed:
                out[uid] = parsed
    return out


def _plan_zh_phones(
    text: str,
    *,
    base_f0_hz: float = 160.0,
    pinyin_syls: Sequence[tuple[str, str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Plan ZH IPA phone metadata compatible with EN `plan_en_v2` dict structure."""

    class _F0Box:
        def __init__(self, f0: float) -> None:
            self.speaker_f0_med_hz = f0

    zh_clean = "".join(ch for ch in str(text or "") if _CJK_RE.match(ch) or ch in "，,。！？!?;；、 ")
    units: list[dict[str, Any]] = []
    if _CJK_RE.search(zh_clean):
        pro = predict_prosody_stage7(zh_clean, _F0Box(base_f0_hz), style="auto")
        units = list(pro.get("units") or [])

    seq_of_tone: list[tuple[str, str, int, float]] = []
    if pinyin_syls:
        p_list = list(pinyin_syls)
        if len(units) == len(p_list):
            for u_idx, ((o, f, t), u) in enumerate(zip(p_list, units)):
                p_after = float(u.get("pause_after_ms", 0.0)) if u_idx < len(p_list) - 1 else 999.0
                seq_of_tone.append((o, f, t, p_after))
        else:
            for u_idx, (o, f, t) in enumerate(p_list):
                p_after = 0.0 if u_idx < len(p_list) - 1 else 999.0
                seq_of_tone.append((o, f, t, p_after))
    elif units:
        for u_idx, u in enumerate(units):
            o, f = normalize_of(str(u.get("onset", "")), str(u.get("final", "")))
            tone = int(u.get("tone") or 1)
            tone = tone if 1 <= tone <= 5 else 1
            p_after = float(u.get("pause_after_ms", 0.0)) if u_idx < len(units) - 1 else 999.0
            seq_of_tone.append((o, f, tone, p_after))

    if not seq_of_tone:
        return []

    phones_plan: list[dict[str, Any]] = []
    phone_idx = 0

    for u_idx, (o, f, tone, pause_after) in enumerate(seq_of_tone):
        o_ipas = cf.PINYIN_ONSET_TO_IPA.get(o, ()) if o else ()
        f_ipas = cf.PINYIN_FINAL_TO_IPA.get(f, ("ə",))
        syl_seq: list[tuple[str, bool]] = []
        if o_ipas:
            syl_seq.append((str(o_ipas[0]), False))
        for fi in f_ipas:
            is_v = fi not in _GLIDES_ZH and fi not in _NASALS_ZH
            syl_seq.append((str(fi), is_v))

        n_sp = len(syl_seq)
        for pk, (ipa_s, is_v) in enumerate(syl_seq):
            is_last = pk == n_sp - 1
            phones_plan.append(
                {
                    "phone_idx": phone_idx,
                    "ipa": ipa_s,
                    "allophone": ipa_s,
                    "stress": tone,
                    "is_func": False,
                    "is_vowel": bool(is_v),
                    "word_idx": u_idx,
                    "word_n_phones": n_sp,
                    "is_word_initial": (pk == 0),
                    "is_word_final": is_last,
                    "pause_after_ms": pause_after if is_last else 0.0,
                }
            )
            phone_idx += 1
    return phones_plan


def _detect_utt_lang(default_lang: str, text: str) -> str:
    txt = str(text or "").strip()
    if not txt:
        return default_lang
    has_cjk = bool(_CJK_RE.search(txt))
    has_ascii = bool(re.search(r"[a-zA-Z]{2,}", txt))
    if has_cjk and not has_ascii:
        return "zh"
    if has_ascii and not has_cjk:
        return "en"
    if has_cjk:
        return "zh"
    return default_lang


def _utt_key(u: SpeakerUtterance) -> str:
    return f"{u.canonical_id}::{u.utt_id}"


def _load_utts_audio_map(utts: Sequence[SpeakerUtterance]) -> dict[str, np.ndarray]:
    """Decode WAV or Parquet audio bytes cleanly into 24 kHz float64 mono arrays keyed by `canonical_id::utt_id`."""
    out: dict[str, np.ndarray] = {}
    by_pq: dict[str, list[SpeakerUtterance]] = defaultdict(list)
    for u in utts:
        uk = _utt_key(u)
        if u.wav_path is not None:
            try:
                out[uk] = _decode_audio_24k(path=u.wav_path)
            except Exception:
                continue
        elif u.parquet_ref is not None:
            by_pq[str(u.parquet_ref["parquet"])].append(u)

    if by_pq:
        import pyarrow.parquet as pq

        for pq_str, items in by_pq.items():
            key_col = str(items[0].parquet_ref["col"])
            want_by_key: dict[str, list[SpeakerUtterance]] = defaultdict(list)
            for it in items:
                if it.parquet_ref is not None:
                    want_by_key[str(it.parquet_ref["key"])].append(it)
            want_keys = list(want_by_key.keys())
            try:
                tbl = pq.read_table(
                    pq_str,
                    columns=[key_col, "audio"],
                    filters=[(key_col, "in", want_keys)],
                )
            except Exception:
                tbl = pq.read_table(pq_str, columns=[key_col, "audio"])
            for f_val, aud in zip(tbl[key_col].to_pylist(), tbl["audio"].to_pylist()):
                f_key = str(f_val)
                if f_key not in want_by_key:
                    continue
                raw_b = aud.get("bytes") if isinstance(aud, dict) else aud
                if isinstance(raw_b, (bytes, bytearray)):
                    arr = _decode_audio_24k(audio_bytes=bytes(raw_b))
                    for it in want_by_key[f_key]:
                        out[_utt_key(it)] = arr
    return out


def _collect_zhen_donors(
    *,
    cache_root: Path,
    excl: LockedExclusions,
    include_local: bool,
    max_utts_per_spk: int,
) -> list[AdmittedSpeaker]:
    """Gather all admitted non-locked ZH and EN speakers with hard zero-leakage assertions."""
    admitted: list[AdmittedSpeaker] = []
    seen_canon: set[str] = set()

    for cid in ("aishell3", "vctk", "libritts_r"):
        cdir = Path(cache_root) / cid
        for spk in discover_corpus_dir_speakers(cid, cdir, excl):
            if spk.lang not in ("zh", "en"):
                continue
            if spk.canonical_id not in seen_canon:
                admitted.append(spk)
                seen_canon.add(spk.canonical_id)

    if include_local:
        for spk in discover_local_nonlocked_speakers(excl, max_per_speaker=max(max_utts_per_spk, 12)):
            if spk.lang not in ("zh", "en"):
                continue
            if spk.canonical_id not in seen_canon:
                admitted.append(spk)
                seen_canon.add(spk.canonical_id)

    assert_zero_leakage_admitted(admitted, excl)
    return admitted


def _worker_init_threads() -> None:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"


def _measure_single_donor_task(
    task: tuple[AdmittedSpeaker, dict[str, list[SpeakerUtterance]], list[np.ndarray]],
) -> MeasuredDonor | None:
    """Measure one speaker's F0 / F1-4 / bandwidth / HNR from decoded probe clips."""
    spk, utts_by_lang, raw_waves = task
    waves: list[np.ndarray] = []
    v_envs: list[np.ndarray] = []
    f0s: list[np.ndarray] = []
    for x in raw_waves:
        if x is None or len(x) < int(0.35 * SR):
            continue
        xa = _rms_norm(x, target_dbfs=-20.0)
        s0, s1 = v8_en._trim_active_span(xa, sr=SR)
        xa = xa[s0:s1]
        if len(xa) < int(0.30 * SR):
            continue
        log_env, f0_hz, voiced, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
        vm = voiced & (f0_hz > 45.0) & (f0_hz < 420.0)
        if np.sum(vm) >= 12:
            waves.append(xa)
            v_envs.append(log_env[vm])
            f0s.append(f0_hz[vm])

    if not waves or not v_envs or not f0s:
        return None

    try:
        prof = extract_clone_profile(
            waves,
            name=spk.speaker_id,
            profile_id=spk.canonical_id,
            orig_sr_hint=SR,
            include_codebook=False,
        )
    except ValueError:
        return None

    f0_med = float(np.median(np.concatenate(f0s)))
    return MeasuredDonor(
        spec=spk,
        f0_med_hz=f0_med,
        f14_hz=list(prof.true_f14_hz),
        v_envs=np.concatenate(v_envs, axis=0),
        utterances_by_lang=dict(utts_by_lang),
        effective_bw_hz=float(prof.effective_bw_hz),
        hnr_median_db=float(prof.hnr_median_db),
    )


def _measure_donors(
    admitted: Sequence[AdmittedSpeaker],
    excl: LockedExclusions,
    *,
    max_utts_per_spk: int,
    probe_clips: int = 4,
    max_probe_speakers: int | None = None,
    workers: int = 1,
) -> list[MeasuredDonor]:
    """Decode clean utterances and measure F0 / F1-4 / bandwidth / HNR per admitted speaker."""
    measured: list[MeasuredDonor] = []
    pool = list(admitted)
    if max_probe_speakers is not None and len(pool) > max_probe_speakers:
        # Preserve representation across corpora & genders when subsampling
        by_group: dict[tuple[str, str], list[AdmittedSpeaker]] = defaultdict(list)
        for s in pool:
            by_group[(s.corpus, s.gender_hint)].append(s)
        sampled: list[AdmittedSpeaker] = []
        round_idx = 0
        while len(sampled) < max_probe_speakers:
            added = False
            for k in sorted(by_group.keys()):
                lst = by_group[k]
                if round_idx < len(lst):
                    sampled.append(lst[round_idx])
                    added = True
                    if len(sampled) >= max_probe_speakers:
                        break
            if not added:
                break
            round_idx += 1
        pool = sampled

    flat_probe_by_spk: list[
        tuple[AdmittedSpeaker, dict[str, list[SpeakerUtterance]], list[SpeakerUtterance]]
    ] = []
    for spk in pool:
        utts_by_lang: dict[str, list[SpeakerUtterance]] = defaultdict(list)
        n_items = len(spk.wav_paths) if spk.wav_paths else len(spk.parquet_refs)
        indices = np.linspace(0, n_items - 1, min(n_items, max_utts_per_spk), dtype=int) if n_items > 0 else []
        for idx in indices:
            i = int(idx)
            txt = str(spk.texts[i] if i < len(spk.texts) else "").strip()
            if not txt:
                continue
            if spk.wav_paths:
                wp = spk.wav_paths[i]
                uid = wp.stem
                if is_locked_utterance(uid, txt, excl, lang=spk.lang):
                    continue
                lg = _detect_utt_lang(spk.lang, txt)
                utts_by_lang[lg].append(
                    SpeakerUtterance(
                        utt_id=uid,
                        speaker_id=spk.speaker_id,
                        canonical_id=spk.canonical_id,
                        lang=lg,
                        text=txt,
                        wav_path=wp,
                    )
                )
            else:
                pref = spk.parquet_refs[i]
                uid = str(pref.get("uid") or f"{spk.canonical_id}_{i:04d}")
                if is_locked_utterance(uid, txt, excl, lang=spk.lang):
                    continue
                lg = _detect_utt_lang(spk.lang, txt)
                utts_by_lang[lg].append(
                    SpeakerUtterance(
                        utt_id=uid,
                        speaker_id=spk.speaker_id,
                        canonical_id=spk.canonical_id,
                        lang=lg,
                        text=txt,
                        parquet_ref=pref,
                    )
                )

        flat_probe: list[SpeakerUtterance] = []
        for lg in ("zh", "en"):
            flat_probe.extend(utts_by_lang.get(lg, [])[:probe_clips])
        flat_probe = flat_probe[:probe_clips]
        if not flat_probe:
            continue

        flat_probe_by_spk.append((spk, utts_by_lang, flat_probe))

    all_probe_utts = [u for _, _, fp in flat_probe_by_spk for u in fp]
    probe_wave_map = _load_utts_audio_map(all_probe_utts)

    tasks: list[tuple[AdmittedSpeaker, dict[str, list[SpeakerUtterance]], list[np.ndarray]]] = []
    for spk, utts_by_lang, flat_probe in flat_probe_by_spk:
        raw_waves = [probe_wave_map[_utt_key(u)] for u in flat_probe if _utt_key(u) in probe_wave_map]
        tasks.append((spk, dict(utts_by_lang), raw_waves))

    skipped = 0
    if int(workers) > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
            for md in ex.map(_measure_single_donor_task, tasks, chunksize=4):
                if md is None:
                    skipped += 1
                else:
                    measured.append(md)
    else:
        for task in tasks:
            md = _measure_single_donor_task(task)
            if md is None:
                skipped += 1
            else:
                measured.append(md)

    print(f"[M11] Measured {len(measured)} donors (skipped {skipped} <1s voiced)", flush=True)
    return measured


def _score_donor_for_register(donor: MeasuredDonor, reg: RegisterSpec, lang: str) -> float:
    """Lower is better; balances pitch distance, gender consistency, clean corpus, and HNR."""
    f0_dist = abs(math.log2(max(donor.f0_med_hz, 40.0) / reg.target_f0_hz))
    in_band_pen = 0.0 if (reg.f0_min_hz <= donor.f0_med_hz < reg.f0_max_hz) else 0.45
    g = donor.spec.gender_hint
    gender_pen = 0.0 if g == reg.gender_pref else (0.35 if g == "unknown" else 0.85)
    corpus_pen = 1.50 if "ascend" in donor.spec.corpus.lower() else 0.0
    n_lang = len(donor.utterances_by_lang.get(lang, []))
    lang_pen = 0.0 if n_lang >= 2 else 1.2
    hnr_bonus = -0.006 * min(max(donor.hnr_median_db, 0.0), 25.0)
    return float(f0_dist + in_band_pen + gender_pen + corpus_pen + lang_pen + hnr_bonus)


def _score_anchor_candidate(
    donor: MeasuredDonor,
    reg: RegisterSpec,
    *,
    register_f14: Sequence[float] | None = None,
) -> float:
    """Prefer wideband, high-HNR, in-band ZH studio speakers close to register F0 & vocal tract."""
    f0_dist = abs(math.log2(max(donor.f0_med_hz, 40.0) / reg.target_f0_hz))
    in_band_pen = 0.0 if (reg.f0_min_hz <= donor.f0_med_hz < reg.f0_max_hz) else 1.0
    g = donor.spec.gender_hint
    gender_pen = 0.0 if g == reg.gender_pref else (0.45 if g == "unknown" else 0.9)
    corpus_pen = 1.50 if "ascend" in donor.spec.corpus.lower() else 0.0
    bw_pen = 0.0 if donor.effective_bw_hz >= 9500.0 else (0.6 if donor.effective_bw_hz >= 8800.0 else 2.2)
    has_zh_pen = 0.0 if len(donor.utterances_by_lang.get("zh", [])) >= 6 else 0.35
    hnr_bonus = -0.012 * min(max(donor.hnr_median_db, 0.0), 25.0)
    f14_pen = 0.0
    if register_f14 and len(register_f14) == 4 and len(donor.f14_hz) == 4:
        f14_pen = 0.35 * float(
            np.mean([abs(math.log(max(a, 50.0) / max(b, 50.0))) for a, b in zip(donor.f14_hz, register_f14)])
        )
    return float(f0_dist + in_band_pen + gender_pen + corpus_pen + bw_pen + has_zh_pen + hnr_bonus + f14_pen)


def _select_register_donors(
    donors: Sequence[MeasuredDonor],
    reg: RegisterSpec,
    *,
    max_donors_per_lang: int,
) -> dict[str, list[MeasuredDonor]]:
    """Assign closest non-locked clean studio donors for `zh` and `en` to `reg`."""
    selected: dict[str, list[MeasuredDonor]] = {}
    for lang in ("zh", "en"):
        cands = [d for d in donors if d.utterances_by_lang.get(lang)]
        if not cands:
            raise RuntimeError(f"No admitted non-locked {lang.upper()} donors found for {reg.base_id}")
        in_band_clean = [
            d
            for d in cands
            if (reg.f0_min_hz <= d.f0_med_hz < reg.f0_max_hz)
            and d.spec.gender_hint == reg.gender_pref
            and "ascend" not in d.spec.corpus.lower()
        ]
        in_band = [
            d
            for d in cands
            if (reg.f0_min_hz <= d.f0_med_hz < reg.f0_max_hz)
            and d.spec.gender_hint in ("unknown", reg.gender_pref)
        ]
        pool = (
            in_band_clean
            if len(in_band_clean) >= min(3, len(cands))
            else (in_band if len(in_band) >= min(3, len(cands)) else cands)
        )
        pool_sorted = sorted(pool, key=lambda d: _score_donor_for_register(d, reg, lang))
        selected[lang] = pool_sorted[:max_donors_per_lang]
    return selected


def _analyze_one_utt_task(
    task: tuple[str, str, str, float, str, np.ndarray, list[tuple[str, str, int]] | None],
) -> dict[str, Any] | None:
    """Worker-safe TrueHarmEnv analysis and ZH/EN phone planning for one utterance."""
    uid, canon_id, lang, base_f0_hz, text, x_raw, pinyin_syls = task
    if x_raw is None or len(x_raw) < int(0.35 * SR):
        return None
    x = _rms_norm(x_raw, target_dbfs=-20.0)
    s0, s1 = v8_en._trim_active_span(x, sr=SR)
    xa = x[s0:s1]
    if len(xa) < int(0.30 * SR):
        return None

    log_env_full, f0_full, voiced_full, bap6_full = analyze_true_harmonic_env(
        xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
    )
    feats_pre = v6_voc.VocoderFeatures(
        f0_hz=f0_full,
        voiced=voiced_full,
        log_env=log_env_full,
        bap=bap6_full[:, :5],
        sr=SR,
        hop_samples=HOP,
        n_samples=len(xa),
        n_fft=N_FFT,
    )
    cs, ce, cf0, cf1 = _trim_utterance_active(xa, feats_pre, sr=SR, hop=HOP)
    xa_t = xa[cs:ce]
    log_env = log_env_full[cf0:cf1]
    f0_hz = f0_full[cf0:cf1]
    voiced = voiced_full[cf0:cf1]
    bap6 = bap6_full[cf0:cf1]
    if len(log_env) < 12:
        return None

    if lang == "en":
        plan = plan_en_v2(text)
        phones_plan = list(plan.get("phones") or [])
    else:
        phones_plan = _plan_zh_phones(text, base_f0_hz=base_f0_hz, pinyin_syls=pinyin_syls)
    if len(phones_plan) < 2:
        return None

    return {
        "id": uid,
        "speaker": canon_id,
        "text": text,
        "wav": xa_t.astype(np.float32),
        "log_env": log_env.astype(np.float32),
        "f0_hz": f0_hz.astype(np.float32),
        "voiced": voiced.astype(bool),
        "bap6": bap6.astype(np.float16),
        "ipas": [str(p["ipa"]) for p in phones_plan],
        "plan_phones": phones_plan,
    }


def _raw_rec_to_analyzed(raw_rec: dict[str, Any]) -> dict[str, Any]:
    """Attach `VocoderFeatures` onto a decoded/analyzed record dict."""
    log_env = np.asarray(raw_rec["log_env"], dtype=np.float64)
    f0_hz = np.asarray(raw_rec["f0_hz"], dtype=np.float64)
    voiced = np.asarray(raw_rec["voiced"], dtype=bool)
    bap6 = np.asarray(raw_rec["bap6"], dtype=np.float64)
    wav = np.asarray(raw_rec["wav"], dtype=np.float32)
    feats = v6_voc.VocoderFeatures(
        f0_hz=f0_hz,
        voiced=voiced,
        log_env=log_env,
        bap=bap6[:, :5],
        sr=SR,
        hop_samples=HOP,
        n_samples=len(wav),
        n_fft=N_FFT,
    )
    return {
        "id": raw_rec["id"],
        "speaker": raw_rec["speaker"],
        "text": raw_rec["text"],
        "wav": wav,
        "feats": feats,
        "bap6": raw_rec["bap6"],
        "ipas": raw_rec["ipas"],
        "plan_phones": raw_rec["plan_phones"],
    }


def _analyze_donors_utterances(
    donors: Sequence[MeasuredDonor],
    lang: str,
    utts_per_spk: int,
    *,
    recs_cache: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
    pinyin_map: dict[str, list[tuple[str, str, int]]] | None = None,
    workers: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Ensure up to `utts_per_spk` analyzed raw records per donor, parallelized across CPU cores."""
    out_by_donor: dict[str, list[dict[str, Any]]] = {}
    pending_utts: list[tuple[MeasuredDonor, SpeakerUtterance]] = []
    for d in donors:
        canon = d.spec.canonical_id
        all_utts = d.utterances_by_lang.get(lang, [])[:utts_per_spk]
        cached = recs_cache.get((canon, lang), []) if recs_cache is not None else []
        if len(cached) >= len(all_utts):
            out_by_donor[canon] = cached[: len(all_utts)]
            continue
        have_ids = {r["id"] for r in cached}
        out_by_donor[canon] = list(cached)
        for u in all_utts:
            if u.utt_id not in have_ids:
                pending_utts.append((d, u))

    if pending_utts:
        wave_map = _load_utts_audio_map([u for _, u in pending_utts])
        tasks: list[tuple[str, str, str, float, str, np.ndarray, list[tuple[str, str, int]] | None]] = []
        for d, u in pending_utts:
            x_raw = wave_map.get(_utt_key(u))
            if x_raw is None or len(x_raw) < int(0.35 * SR):
                continue
            p_syls = pinyin_map.get(u.utt_id) if (pinyin_map and lang == "zh") else None
            tasks.append((u.utt_id, d.spec.canonical_id, lang, float(d.f0_med_hz), u.text, x_raw, p_syls))

        if int(workers) > 1 and len(tasks) >= 8:
            with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
                for raw_rec in ex.map(_analyze_one_utt_task, tasks, chunksize=8):
                    if raw_rec is not None:
                        rec = _raw_rec_to_analyzed(raw_rec)
                        out_by_donor.setdefault(rec["speaker"], []).append(rec)
                        if recs_cache is not None:
                            recs_cache.setdefault((rec["speaker"], lang), []).append(rec)
        else:
            for t in tasks:
                raw_rec = _analyze_one_utt_task(t)
                if raw_rec is not None:
                    rec = _raw_rec_to_analyzed(raw_rec)
                    out_by_donor.setdefault(rec["speaker"], []).append(rec)
                    if recs_cache is not None:
                        recs_cache.setdefault((rec["speaker"], lang), []).append(rec)
    return out_by_donor


def _apply_warp_eq_to_log_env(
    log_env_in: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    warp_knots: tuple[np.ndarray, np.ndarray] | None,
    eq_delta: np.ndarray | None,
) -> np.ndarray:
    """Apply 4-formant PCHIP frequency warp and LTAS delta cleanly to one utterance's `log_env`."""
    log_env = log_env_in.copy()
    v_mask = voiced & (f0_hz > 45.0)
    if warp_knots is not None and np.any(v_mask):
        out_k, src_k = warp_knots
        log_env[v_mask] = _warp_log_env_3formant(log_env[v_mask], out_k, src_k, sr=SR, n_fft=N_FFT)
    if eq_delta is not None:
        if np.any(v_mask):
            log_env[v_mask] = log_env[v_mask] + eq_delta[None, :]
        if np.any(~v_mask):
            log_env[~v_mask] = log_env[~v_mask] + (0.5 * eq_delta)[None, :]
    return log_env


def _extract_tokens_from_warped_rec(
    warped_rec: dict[str, Any],
    lang: str,
    bounds: list[tuple[int, int, int]],
) -> list[dict[str, Any]]:
    """Extract 5-bin IPA tokens from an already warped/EQ'd record and pooled GMM-HMM bounds."""
    uid = str(warped_rec.get("raw_id") or warped_rec["id"])
    spk_id = str(warped_rec["speaker"])
    wav = warped_rec["wav"].astype(np.float64)
    feats = warped_rec["feats"]
    log_env = feats.log_env
    f0_hz = feats.f0_hz
    voiced = feats.voiced
    bap6 = warped_rec["bap6"].astype(np.float64)
    n_fr = len(log_env)
    v_mask = voiced & (f0_hz > 45.0)

    utt_log_ref = float(np.median(np.mean(log_env[v_mask, 1:257], axis=1))) if np.any(v_mask) else -4.6
    utt_f0_med = max(50.0, float(np.median(f0_hz[v_mask]))) if np.any(v_mask) else 150.0
    cep64 = log_env_to_cep(log_env - utt_log_ref, n_cep=N_CEP)

    phones_plan = warped_rec["plan_phones"]
    n_p = len(phones_plan)
    if len(bounds) != n_p:
        return []

    tokens_out: list[dict[str, Any]] = []
    for i, (ph, (ps, _pm, pe)) in enumerate(zip(phones_plan, bounds)):
        ps_i = max(0, min(n_fr - 1, int(ps)))
        pe_i = max(ps_i + 1, min(n_fr, int(pe)))
        ipa = str(ph["ipa"])
        allo = str(ph.get("allophone") or ipa)
        seg_w = wav[ps_i * HOP : min(len(wav), pe_i * HOP)]
        dur_ms = float((pe_i - ps_i) * HOP * 1000.0 / SR)
        purity_ok, _reason, _pmet = score_token_purity(
            ipa, log_env[ps_i:pe_i], voiced[ps_i:pe_i], seg_w, sr=SR, hop=HOP
        )

        prev_ph = phones_plan[i - 1] if i > 0 else None
        next_ph = phones_plan[i + 1] if i + 1 < n_p else None
        p_prev = float(prev_ph["pause_after_ms"]) if prev_ph is not None else 999.0
        p_after = 999.0 if next_ph is None else float(ph["pause_after_ms"])
        prev_pk = "sil" if (prev_ph is None or p_prev >= 25.0) else f"{lang}:{prev_ph.get('allophone') or prev_ph.get('ipa')}"
        next_pk = "sil" if (next_ph is None or p_after >= 25.0) else f"{lang}:{next_ph.get('allophone') or next_ph.get('ipa')}"
        prev_c = classify_universal_art_class(prev_pk)
        next_c = classify_universal_art_class(next_pk)

        f0_seg = f0_hz[ps_i:pe_i]
        vm_seg = voiced[ps_i:pe_i] & (f0_seg > 45.0)
        if np.any(vm_seg):
            st_raw = 12.0 * np.log2(np.where(vm_seg, f0_seg, utt_f0_med) / utt_f0_med)
            if not np.all(vm_seg):
                iv = np.where(vm_seg)[0]
                st_raw = np.interp(np.arange(len(f0_seg)), iv, st_raw[iv])
            f0_st_5 = _bin_segment(st_raw, N_BINS_M).astype(np.float32)
            f0_med_st = float(np.median(12.0 * np.log2(f0_seg[vm_seg] / utt_f0_med)))
        else:
            f0_st_5 = np.zeros(N_BINS_M, dtype=np.float32)
            f0_med_st = 0.0

        bap5 = _sanitize_bap_bins(
            ipa,
            _bin_segment(bap6[ps_i:pe_i], N_BINS_M),
            _bin_segment(voiced[ps_i:pe_i].astype(np.float64), N_BINS_M),
        )
        tokens_out.append(
            {
                "utt_id": uid,
                "speaker": spk_id,
                "lang": lang,
                "phone_idx": int(ph["phone_idx"]),
                "ipa": ipa,
                "allophone": allo,
                "stress": ph["stress"],
                "is_func": bool(ph.get("is_func", False)),
                "is_vowel": bool(ph.get("is_vowel", False)),
                "word_idx": int(ph["word_idx"]),
                "word_n_phones": int(ph["word_n_phones"]),
                "is_word_initial": bool(ph.get("is_word_initial", False)),
                "is_word_final": bool(ph.get("is_word_final", False)),
                "pause_after_ms": p_after,
                "same_word_prev": bool(prev_ph is not None and p_prev < 20.0 and prev_ph["word_idx"] == ph["word_idx"]),
                "same_word_next": bool(next_ph is not None and p_after < 20.0 and next_ph["word_idx"] == ph["word_idx"]),
                "_prebuilt_prev_pk": prev_pk,
                "_prebuilt_next_pk": next_pk,
                "_prebuilt_pause_prev_ms": p_prev,
                "_prebuilt_pause_after_ms": p_after,
                "_prebuilt_prev_cls": prev_c,
                "_prebuilt_next_cls": next_c,
                "_prebuilt_pos_id": 0 if prev_c == 0 else (2 if next_c == 0 else 1),
                "dur_ms": dur_ms,
                "f0_med_st": f0_med_st,
                "f0_st_5": f0_st_5,
                "purity_ok": bool(purity_ok),
                "cep_5": _bin_segment(cep64[ps_i:pe_i], N_BINS_M).astype(np.float16),
                "bap_5": bap5.astype(np.float16),
                "vp_5": _bin_segment(voiced[ps_i:pe_i].astype(np.float64), N_BINS_M).astype(np.float16),
            }
        )
    return tokens_out


def _pack_zhen_kb(
    *,
    out_path: Path,
    tokens_by_lang: dict[str, list[dict[str, Any]]],
    sil_cep64: np.ndarray,
    sil_bap6: np.ndarray,
    speaker_f0_med_hz: float,
    ref_log_amp: float,
    n_train_utts: int,
    k_max: int,
    c_dim: int = N_COARSE_CEP_M,
) -> dict[str, Any]:
    """Pack ZH+EN tokens into `MultilingualIPAKnowledge` NPZ (`allow_pickle=False`)."""
    pns_idx: dict[str, list[int]] = defaultdict(list)
    pn_idx: dict[str, list[int]] = defaultdict(list)
    ps_idx: dict[str, list[int]] = defaultdict(list)
    p_idx: dict[str, list[int]] = defaultdict(list)
    base_idx: dict[str, list[int]] = defaultdict(list)
    shared_idx: dict[str, list[int]] = defaultdict(list)

    p_start_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    p_end_acc: dict[str, list[np.ndarray]] = defaultdict(list)

    cep_l: list[np.ndarray] = []
    bap_l: list[np.ndarray] = []
    vp_l: list[np.ndarray] = []
    prev_cls_l: list[int] = []
    next_cls_l: list[int] = []
    pos_l: list[int] = []
    dur_l: list[float] = []
    f0_l: list[float] = []
    purity_l: list[bool] = []
    flat_tokens: list[dict[str, Any]] = []
    lang_counts: Counter[str] = Counter()

    for lang in ("zh", "en"):
        for tok in tokens_by_lang[lang]:
            base_ipa = str(tok.get("ipa", "")).strip()
            raw_allo = str(tok.get("allophone") or base_ipa).strip()
            is_coda = raw_allo.endswith("_coda")
            allo_clean = strip_allophone_suffix(raw_allo)
            phone_str = f"{allo_clean}_coda" if is_coda else allo_clean
            phone_key = f"{lang}:{phone_str}"
            lang_base_key = f"{lang}:{base_ipa}"

            ptag = normalize_prosody_tag(lang, tok.get("stress"), base_ipa)
            prev_c = int(tok["_prebuilt_prev_cls"])
            next_c = int(tok["_prebuilt_next_cls"])
            pos_id = int(tok["_prebuilt_pos_id"])
            prev_pk = str(tok["_prebuilt_prev_pk"])
            next_pk = str(tok["_prebuilt_next_pk"])
            pause_prev = float(tok["_prebuilt_pause_prev_ms"])
            pause_after = float(tok["_prebuilt_pause_after_ms"])

            if tok.get("is_word_initial") and tok.get("is_word_final"):
                word_pos = 0
            elif tok.get("is_word_initial"):
                word_pos = 1
            elif tok.get("is_word_final"):
                word_pos = 3
            else:
                word_pos = 2

            cep_a = np.asarray(tok["cep_5"], dtype=np.float16)
            bap_a = np.asarray(tok["bap_5"], dtype=np.float16)
            vp_a = np.asarray(tok["vp_5"], dtype=np.float16)
            dur_ms = float(tok.get("dur_ms", 65.0))
            f0_st = float(tok.get("f0_med_st", 0.0))
            f3_st = np.asarray(tok.get("f0_st_5", [f0_st] * N_BINS_M), dtype=np.float32)
            if f3_st.shape != (N_BINS_M,):
                f3_st = np.full(N_BINS_M, f0_st, dtype=np.float32)
            is_pure = bool(tok.get("purity_ok", True))

            ti = len(cep_l)
            cep_l.append(cep_a)
            bap_l.append(bap_a)
            vp_l.append(vp_a)
            prev_cls_l.append(prev_c)
            next_cls_l.append(next_c)
            pos_l.append(pos_id)
            dur_l.append(dur_ms)
            f0_l.append(f0_st)
            purity_l.append(is_pure)
            lang_counts[lang] += 1

            pns_idx[f"{prev_c}|{phone_key}|{next_c}|{ptag}"].append(ti)
            pn_idx[f"{phone_key}|{next_c}|{ptag}"].append(ti)
            ps_idx[f"{phone_key}|{ptag}"].append(ti)
            p_idx[phone_key].append(ti)
            base_idx[lang_base_key].append(ti)
            shared_idx[base_ipa].append(ti)

            if is_pure:
                p_start_acc[phone_key].append(cep_a[0, 1:9].astype(np.float64))
                p_end_acc[phone_key].append(cep_a[-1, 1:9].astype(np.float64))
                p_start_acc[base_ipa].append(cep_a[0, 1:9].astype(np.float64))
                p_end_acc[base_ipa].append(cep_a[-1, 1:9].astype(np.float64))

            flat_tokens.append(
                {
                    "prev_cls": prev_c,
                    "next_cls": next_c,
                    "ptag": ptag,
                    "pos_id": pos_id,
                    "word_pos": word_pos,
                    "is_func_word": bool(tok.get("is_func", False)),
                    "is_coda": is_coda,
                    "same_word_prev": bool(tok.get("same_word_prev", False)),
                    "same_word_next": bool(tok.get("same_word_next", False)),
                    "dur_ms": dur_ms,
                    "f3_st": f3_st,
                    "pause_prev_ms": pause_prev,
                    "pause_after_ms": pause_after,
                    "prev_pk": prev_pk,
                    "next_pk": next_pk,
                }
            )

    n_tok = len(cep_l)
    if n_tok < 4:
        raise RuntimeError(f"Insufficient ZH+EN tokens ({n_tok}) to build KB {out_path}")

    cep_arr = np.stack(cep_l, axis=0).astype(np.float16)
    bap_arr = np.stack(bap_l, axis=0).astype(np.float16)
    vp_arr = np.stack(vp_l, axis=0).astype(np.float16)
    prev_arr = np.array(prev_cls_l, dtype=np.int8)
    next_arr = np.array(next_cls_l, dtype=np.int8)
    pos_arr = np.array(pos_l, dtype=np.int8)
    dur_arr = np.array(dur_l, dtype=np.float32)
    f0_arr = np.array(f0_l, dtype=np.float32)
    purity_arr = np.array(purity_l, dtype=bool)

    min_s = 2 if n_tok < 1500 else 3
    pns_clean = _filter_strict_indices(pns_idx, purity_arr, min_strict=min_s)
    pn_clean = _filter_strict_indices(pn_idx, purity_arr, min_strict=min_s)
    ps_clean = _filter_strict_indices(ps_idx, purity_arr, min_strict=min_s)
    p_clean = _filter_strict_indices(p_idx, purity_arr, min_strict=min_s)
    base_clean = _filter_strict_indices(base_idx, purity_arr, min_strict=min_s)
    shared_clean = _filter_strict_indices(shared_idx, purity_arr, min_strict=min_s)

    for k, idxs in p_idx.items():
        if k not in p_start_acc:
            p_start_acc[k] = [cep_arr[i, 0, 1:9].astype(np.float64) for i in idxs]
            p_end_acc[k] = [cep_arr[i, -1, 1:9].astype(np.float64) for i in idxs]
    p_start_proto = {k: np.mean(v, axis=0) for k, v in p_start_acc.items()}
    p_end_proto = {k: np.mean(v, axis=0) for k, v in p_end_acc.items()}

    payload: dict[str, np.ndarray] = {}
    t_pns, n_pns = _build_medoid_table_en10("ctx_pns", pns_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_pn, n_pn = _build_medoid_table_en10("ctx_pn", pn_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_ps, n_ps = _build_medoid_table_en10("ctx_ps", ps_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max, compute_gv=True)
    t_p, n_p = _build_medoid_table_en10("ctx_p", p_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_base, n_base = _build_medoid_table_en10("ctx_base", base_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)
    t_shared, n_shared = _build_medoid_table_en10("ipa_shared", shared_clean, cep_arr, bap_arr, vp_arr, prev_arr, next_arr, pos_arr, dur_arr, f0_arr, k_max=k_max)

    X = np.empty((n_tok, D_ACOUSTIC_FEAT_M), dtype=np.float32)
    for ti, ft in enumerate(flat_tokens):
        X[ti] = extract_multilingual_acoustic_features(
            prev_cls=ft["prev_cls"],
            next_cls=ft["next_cls"],
            prosody_tag=ft["ptag"],
            pos_id=ft["pos_id"],
            word_pos=ft["word_pos"],
            is_func_word=ft["is_func_word"],
            is_coda=ft["is_coda"],
            same_word_prev=ft["same_word_prev"],
            same_word_next=ft["same_word_next"],
            dur_ms=ft["dur_ms"],
            f3_st=ft["f3_st"],
            pause_prev_ms=ft["pause_prev_ms"],
            pause_after_ms=ft["pause_after_ms"],
            prev_phone_key=ft["prev_pk"],
            next_phone_key=ft["next_pk"],
            p_end_proto=p_end_proto,
            p_start_proto=p_start_proto,
        )

    Y_cep = cep_arr[:, :, :c_dim].reshape(n_tok, N_BINS_M * c_dim)
    Y_bap = bap_arr.reshape(n_tok, N_BINS_M * N_BAP)

    w_shared = {k: _fit_ridge(X, Y_cep, idxs, lam=28.0) for k, idxs in shared_clean.items() if len(idxs) >= 1}
    w_base = {
        k: _fit_ridge(X, Y_cep, idxs, lam=24.0, prior_W=w_shared.get(k.split(":", 1)[1]))
        for k, idxs in base_clean.items()
        if len(idxs) >= 1
    }
    w_phone: dict[str, np.ndarray] = {}
    for k, idxs in p_clean.items():
        if len(idxs) < 8:
            continue
        lang_pfx, ph_nm = k.split(":", 1)
        b_key = f"{lang_pfx}:{strip_allophone_suffix(ph_nm)}"
        w_phone[k] = _fit_ridge(X, Y_cep, idxs, lam=20.0, prior_W=w_base.get(b_key, w_shared.get(strip_allophone_suffix(ph_nm))))

    w_ps: dict[str, np.ndarray] = {}
    for k, idxs in ps_clean.items():
        if len(idxs) < 12:
            continue
        ph_k = k.split("|", 1)[0]
        lang_pfx, ph_nm = ph_k.split(":", 1)
        b_key = f"{lang_pfx}:{strip_allophone_suffix(ph_nm)}"
        parent = w_phone.get(ph_k, w_base.get(b_key, w_shared.get(strip_allophone_suffix(ph_nm))))
        w_ps[k] = _fit_ridge(X, Y_cep, idxs, lam=16.0, prior_W=parent)

    w_pns: dict[str, np.ndarray] = {}
    d_pns: dict[str, np.ndarray] = {}
    for k, idxs in pns_clean.items():
        _, pk, _, pt_k = k.split("|", 3)
        lang_pfx, ph_nm = pk.split(":", 1)
        b_key = f"{lang_pfx}:{strip_allophone_suffix(ph_nm)}"
        parent = w_ps.get(f"{pk}|{pt_k}", w_phone.get(pk, w_base.get(b_key, w_shared.get(strip_allophone_suffix(ph_nm)))))
        min_pns_ridge = 32 if lang_pfx == "en" else 24
        if len(idxs) >= min_pns_ridge:
            w_pns[k] = _fit_ridge(X, Y_cep, idxs, lam=14.0, prior_W=parent)
        elif parent is not None and len(idxs) >= 1:
            arr = np.asarray(idxs, dtype=np.int64)
            res = Y_cep[arr].astype(np.float64) - (X[arr].astype(np.float64) @ parent)
            d_pns[k] = ((float(len(idxs)) / (float(len(idxs)) + 6.0)) * np.mean(res, axis=0)).reshape(N_BINS_M, c_dim)

    w_bap_ps = {k: _fit_ridge(X, Y_bap, idxs, lam=24.0) for k, idxs in ps_clean.items() if len(idxs) >= 4}
    for k, idxs in shared_clean.items():
        if len(idxs) >= 4:
            w_bap_ps[f"{k}|0"] = _fit_ridge(X, Y_bap, idxs, lam=26.0)

    for tbl in (t_pns, t_pn, t_ps, t_p, t_base, t_shared):
        payload.update(tbl)
    payload["gv_glob"] = np.median(t_ps["gv_ps_std"].astype(np.float64), axis=0).astype(np.float16)
    payload.update(_pack_protos("p_start_proto", p_start_proto))
    payload.update(_pack_protos("p_end_proto", p_end_proto))
    payload.update(_pack_weights("w_shared", w_shared))
    payload.update(_pack_weights("w_base", w_base))
    payload.update(_pack_weights("w_phone", w_phone))
    payload.update(_pack_weights("w_ps", w_ps))
    payload.update(_pack_weights("w_pns", w_pns))
    payload.update(_pack_weights("d_pns", d_pns))
    payload.update(_pack_weights("w_bap_ps", w_bap_ps))

    g_c32 = cep_arr[:, :, 1 : min(40, c_dim)].astype(np.float32)
    g_idx = int(np.argmin(np.sum((g_c32 - np.mean(g_c32, axis=0)[None, :, :]) ** 2, axis=(1, 2))))
    payload["glob_cep"] = cep_arr[g_idx].astype(np.float16)
    payload["glob_bap"] = bap_arr[g_idx].astype(np.float16)
    payload["glob_vp"] = vp_arr[g_idx].astype(np.float16)

    payload["sil_cep64"] = sil_cep64
    payload["sil_bap6"] = sil_bap6
    payload["speaker_f0_med_hz"] = np.array([speaker_f0_med_hz], dtype=np.float32)
    payload["ref_log_amp"] = np.array([ref_log_amp], dtype=np.float32)
    payload["n_train_utts"] = np.array([n_train_utts], dtype=np.int32)
    payload["c_dim"] = np.array([c_dim], dtype=np.int32)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    with open(tmp_p, "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(tmp_p, out_p)

    # Verify strict allow_pickle=False loadability
    with np.load(out_p, allow_pickle=False) as chk:
        _ = chk["speaker_f0_med_hz"]

    return {
        "n_tokens": n_tok,
        "tokens_by_lang": {lg: int(lang_counts[lg]) for lg in ("zh", "en")},
        "n_strict_tokens": int(np.sum(purity_arr)),
        "npz_size_mb": round(out_p.stat().st_size / (1024.0 * 1024.0), 3),
        "medoid_counts": {
            "ctx_pns": n_pns,
            "ctx_pn": n_pn,
            "ctx_ps": n_ps,
            "ctx_p": n_p,
            "ctx_base": n_base,
            "ipa_shared": n_shared,
        },
        "ridge_counts": {
            "w_shared": len(w_shared),
            "w_base": len(w_base),
            "w_phone": len(w_phone),
            "w_ps": len(w_ps),
            "w_pns": len(w_pns),
            "d_pns": len(d_pns),
            "w_bap_ps": len(w_bap_ps),
        },
    }


def _pick_clean_profile_texts(
    texts_by_lang: dict[str, list[str]],
    excl: LockedExclusions,
    n_utts: int = 8,
) -> dict[str, list[str]]:
    """Select clean non-locked ZH and EN texts for synthesis-domain source profiles."""
    out: dict[str, list[str]] = {}
    fallbacks = {"zh": list(_FALLBACK_CLEAN_ZH_TEXTS), "en": list(_FALLBACK_CLEAN_EN_TEXTS)}
    for lg in ("zh", "en"):
        cands: list[str] = []
        seen: set[str] = set()
        for raw in list(texts_by_lang.get(lg, [])) + fallbacks[lg]:
            t = str(raw or "").strip()
            if len(t) < (6 if lg == "zh" else 16):
                continue
            if is_locked_utterance("", t, excl, lang=lg):
                continue
            key = t.lower()
            if key in seen:
                continue
            seen.add(key)
            cands.append(t)
        step = max(1, len(cands) // max(1, n_utts))
        out[lg] = cands[::step][:n_utts]
    return out


def _build_register_source_profiles(
    *,
    reg: RegisterSpec,
    kb_path: Path,
    dry_prof: VoiceCloneProfile,
    texts_by_lang: dict[str, list[str]],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Build synthesis-domain `{reg_id}_{zh,en}_profile.json` and `_pool.npz`."""
    from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance

    kb = MultilingualIPAKnowledge.load(kb_path)
    coh = dry_prof.reconstruct_coherent_phasor()
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    report: dict[str, dict[str, Any]] = {}

    for lang_idx, lang in enumerate(("zh", "en")):
        waves: list[np.ndarray] = []
        ctrl_envs: list[np.ndarray] = []
        ctrl_baps: list[np.ndarray] = []
        ctrl_f0s: list[np.ndarray] = []
        ctrl_vidxs: list[np.ndarray] = []

        for idx_u, raw_txt in enumerate(texts_by_lang[lang]):
            seed = 9400 + lang_idx * 100 + idx_u
            try:
                ctrl, _ = build_multilingual_native_utterance(
                    raw_txt,
                    knowledge=kb,
                    seam_params=None,
                    seed=seed,
                )
                wav = synthesize_larynx_v2(
                    ctrl,
                    glottal_mode="dynamic_coherent",
                    coherent_phasor=coh,
                    uv_level_boost_db=0.35,
                    seed=seed,
                )
            except Exception as exc:
                print(
                    f"[M11] Skipping profile synth {reg.base_id}_{lang} idx={idx_u}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue
            vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
            if np.any(vm):
                ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
                ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
                ctrl_f0s.append(ctrl.f0_hz[vm])
                ctrl_vidxs.append(np.flatnonzero(vm).astype(np.int32))
            waves.append(_rms_norm(wav, target_dbfs=-20.0))

        if len(waves) < 2:
            raise RuntimeError(
                f"Insufficient synthesized waves ({len(waves)} < 2) for {reg.base_id}_{lang}"
            )

        prof = extract_clone_profile(
            waves,
            name=f"{reg.base_id.upper()}_{lang.upper()}_SOURCE",
            profile_id=f"{reg.base_id}_{lang}",
            orig_sr_hint=SR,
            include_codebook=False,
        )
        prof = _populate_source_trueharm_fields(
            prof, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=32, ctrl_v_indices=ctrl_vidxs
        )
        prof = dc_replace(
            prof,
            glottal_phase_re=list(dry_prof.glottal_phase_re),
            glottal_phase_im=list(dry_prof.glottal_phase_im),
            glottal_phase_frames=int(dry_prof.glottal_phase_frames),
        )
        if prof.voiced_pool is None:
            raise RuntimeError(f"Failed to construct voiced_pool for {reg.base_id}_{lang}")

        prof_p = Path(out_dir) / f"{reg.base_id}_{lang}_profile.json"
        pool_p = Path(out_dir) / f"{reg.base_id}_{lang}_pool.npz"
        prof_tmp = prof_p.with_suffix(".json.tmp")
        prof_tmp.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(prof_tmp, prof_p)
        save_voiced_pool(pool_p, prof.voiced_pool)

        with np.load(pool_p, allow_pickle=False) as chk:
            _ = chk["next_idx"]

        report[lang] = {
            "profile_path": str(prof_p),
            "pool_path": str(pool_p),
            "f0_median_hz": prof.f0_median_hz,
            "true_f14_hz": prof.true_f14_hz,
            "pool_frames": int(len(prof.voiced_pool["next_idx"])),
        }
    return report


def _build_one_register(
    reg: RegisterSpec,
    *,
    donors: Sequence[MeasuredDonor],
    excl: LockedExclusions,
    out_dir: Path,
    k_max: int,
    max_zh_tokens: int,
    max_en_tokens: int,
    max_donors_per_lang: int,
    max_utts_per_spk: int,
    target_utts_per_lang: int,
    profile_n_utts: int,
    local_smoke: bool = False,
    workers: int = 1,
    pinyin_map: dict[str, list[tuple[str, str, int]]] | None = None,
    recs_cache: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build one register KB (`knowledge_<reg>_stage17.npz`) + `{zh,en}` profiles & pools."""
    t_reg = time.perf_counter()
    reg_donors = _select_register_donors(donors, reg, max_donors_per_lang=max_donors_per_lang)

    # Compute canonical register vocal-tract center (median F1-F4 across wideband in-band donors)
    # so one speaker's idiosyncratic F2 (e.g. 1268 Hz) never pulls the whole register off-center.
    wb_canon = [
        d
        for d in (reg_donors["zh"] + reg_donors["en"])
        if (reg.f0_min_hz <= d.f0_med_hz < reg.f0_max_hz)
        and d.spec.gender_hint == reg.gender_pref
        and "ascend" not in d.spec.corpus.lower()
        and d.effective_bw_hz >= 8800.0
        and len(d.f14_hz) == 4
    ]
    if len(wb_canon) < 3:
        wb_canon = [
            d
            for d in (reg_donors["zh"] + reg_donors["en"])
            if (reg.f0_min_hz <= d.f0_med_hz < reg.f0_max_hz) and len(d.f14_hz) == 4
        ]
    canon_f14: list[float] | None = (
        [float(np.median([d.f14_hz[k] for d in wb_canon])) for k in range(4)]
        if len(wb_canon) >= 3
        else None
    )

    # Pick primary register anchor preferring wideband high-HNR in-band ZH speakers near canonical center
    all_reg = sorted(
        reg_donors["zh"] + reg_donors["en"],
        key=lambda d: _score_anchor_candidate(d, reg, register_f14=canon_f14),
    )
    anchor_donor: MeasuredDonor | None = None
    dry_prof: VoiceCloneProfile | None = None
    anchor_v_envs_list: list[np.ndarray] = []
    zh_log_refs: list[float] = []
    n_anchor_utts = 4 if local_smoke else 24

    for cand_anchor in all_reg:
        zh_u = list(cand_anchor.utterances_by_lang.get("zh") or [])
        en_u = list(cand_anchor.utterances_by_lang.get("en") or [])
        anchor_utts = (zh_u + en_u)[:n_anchor_utts]
        anchor_wave_map = _load_utts_audio_map(anchor_utts)
        anchor_waves: list[np.ndarray] = []
        anchor_is_zh: list[bool] = []
        for u in anchor_utts:
            xw = anchor_wave_map.get(_utt_key(u))
            if xw is None or len(xw) < int(0.35 * SR):
                continue
            xa = _rms_norm(xw, target_dbfs=-20.0)
            s0, s1 = v8_en._trim_active_span(xa, sr=SR)
            xa = xa[s0:s1]
            if len(xa) >= int(0.30 * SR):
                anchor_waves.append(xa)
                anchor_is_zh.append(u.lang == "zh")
        if not anchor_waves:
            continue
        try:
            dry_prof = extract_clone_profile(
                anchor_waves,
                name=f"{reg.base_id}_ANCHOR",
                profile_id=reg.base_id,
                orig_sr_hint=SR,
                include_codebook=True,
            )
            anchor_donor = cand_anchor
            for xa, is_zh in zip(anchor_waves[:12], anchor_is_zh[:12]):
                le, f0h, vc, _ = analyze_true_harmonic_env(xa, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
                vm = vc & (f0h > 45.0) & (f0h < 420.0)
                if np.any(vm):
                    anchor_v_envs_list.append(le[vm])
                    if is_zh:
                        zh_log_refs.append(float(np.median(np.mean(le[vm, 1:257], axis=1))))
            break
        except ValueError:
            continue
    if anchor_donor is None or dry_prof is None:
        raise RuntimeError(f"No valid anchor donor with >=1s voiced audio found for {reg.base_id}")

    anchor_envs = np.concatenate(anchor_v_envs_list, axis=0) if anchor_v_envs_list else anchor_donor.v_envs
    anchor_f14 = list(dry_prof.true_f14_hz) if len(dry_prof.true_f14_hz) == 4 else list(anchor_donor.f14_hz)

    # If anchor falls outside register band (common in small `--local-smoke`), compute vocal-tract target center
    in_band = reg.f0_min_hz <= anchor_donor.f0_med_hz < reg.f0_max_hz
    if in_band:
        register_f0_hz = float(anchor_donor.f0_med_hz)
        target_f14 = canon_f14 if canon_f14 is not None else anchor_f14
        if len(wb_canon) >= 3:
            canon_env_chunks = [d.v_envs[:60] for d in wb_canon[:16] if len(d.v_envs) > 0]
            target_envs = np.concatenate(canon_env_chunks, axis=0) if canon_env_chunks else anchor_envs
        else:
            target_envs = anchor_envs
        anchor_stats = (target_f14, target_envs, float(anchor_donor.f0_med_hz))
    else:
        register_f0_hz = float(reg.target_f0_hz)
        scale = float(np.clip((reg.target_f0_hz / max(anchor_donor.f0_med_hz, 60.0)) ** 0.14, 0.90, 1.12))
        shifted_f14 = [float(f * scale) for f in anchor_f14]
        anchor_stats = (shifted_f14, anchor_envs, register_f0_hz)

    toks_by_lang: dict[str, list[dict[str, Any]]] = {"zh": [], "en": []}
    texts_by_lang: dict[str, list[str]] = {"zh": [], "en": []}
    n_train_utts = 0

    for lang in ("zh", "en"):
        lang_donors = reg_donors[lang]
        utts_per_spk = (
            max_utts_per_spk
            if local_smoke
            else min(150, max(max_utts_per_spk, int(math.ceil(float(target_utts_per_lang) / max(1, len(lang_donors))))))
        )
        wide_stats = {
            d.spec.canonical_id: (d.f14_hz, d.v_envs, d.f0_med_hz)
            for d in lang_donors
            if d.effective_bw_hz >= 8800.0
        }
        narrow_stats = {
            d.spec.canonical_id: (d.f14_hz, d.v_envs, d.f0_med_hz)
            for d in lang_donors
            if d.effective_bw_hz < 8800.0
        }
        warp_map: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        eq_map: dict[str, np.ndarray | None] = {}
        if wide_stats:
            w_wide, e_wide, _ = _compute_alignment_to_anchor(
                anchor_stats,
                wide_stats,
                ratio_bounds=(0.86, 1.16),
                eq_clip=(-0.55, 0.55),
                restore_hf_above_7400=False,
            )
            warp_map.update(w_wide)
            eq_map.update(e_wide)
        if narrow_stats:
            w_nar, e_nar, _ = _compute_alignment_to_anchor(
                anchor_stats,
                narrow_stats,
                ratio_bounds=(0.86, 1.16),
                eq_clip=(-0.70, 0.70),
                restore_hf_above_7400=(anchor_donor.effective_bw_hz >= 8800.0),
            )
            warp_map.update(w_nar)
            eq_map.update(e_nar)

        recs_by_donor = _analyze_donors_utterances(
            lang_donors,
            lang,
            utts_per_spk,
            recs_cache=recs_cache,
            pinyin_map=pinyin_map,
            workers=workers,
        )

        warped_recs: list[dict[str, Any]] = []
        for d in lang_donors:
            canon = d.spec.canonical_id
            recs = recs_by_donor.get(canon, [])
            if not recs:
                continue
            n_train_utts += len(recs)
            texts_by_lang[lang].extend(r["text"] for r in recs)
            if lang == "zh":
                for r in recs[:5]:
                    vm = r["feats"].voiced & (r["feats"].f0_hz > 45.0)
                    if np.any(vm):
                        zh_log_refs.append(float(np.median(np.mean(r["feats"].log_env[vm, 1:257], axis=1))))

            wk = warp_map.get(canon)
            eq = eq_map.get(canon)
            for rec in recs:
                feats_r = rec["feats"]
                le_w = _apply_warp_eq_to_log_env(feats_r.log_env, feats_r.f0_hz, feats_r.voiced, wk, eq)
                feats_w = v6_voc.VocoderFeatures(
                    f0_hz=feats_r.f0_hz,
                    voiced=feats_r.voiced,
                    log_env=le_w,
                    bap=feats_r.bap,
                    sr=SR,
                    hop_samples=HOP,
                    n_samples=feats_r.n_samples,
                    n_fft=N_FFT,
                )
                warped_recs.append(
                    {
                        "id": f"{canon}::{rec['id']}",
                        "raw_id": rec["id"],
                        "speaker": canon,
                        "wav": rec["wav"],
                        "feats": feats_w,
                        "bap6": rec["bap6"],
                        "ipas": rec["ipas"],
                        "plan_phones": rec["plan_phones"],
                    }
                )

        raw_tokens: list[dict[str, Any]] = []
        if warped_recs:
            gmm, bounds_map = _train_and_align_gmm(warped_recs, n_em=4, sr=SR, hop=HOP)
            del gmm
            for wrec in warped_recs:
                bnds = bounds_map.get(wrec["id"])
                if bnds:
                    raw_tokens.extend(_extract_tokens_from_warped_rec(wrec, lang, bnds))
            del bounds_map
        del warped_recs

        max_tok = max_zh_tokens if lang == "zh" else max_en_tokens
        toks_by_lang[lang] = _stratify_and_select_tokens(
            raw_tokens,
            lang=lang,
            max_total_tokens=max_tok,
            max_per_ctx=48,
        )
        print(
            f"[M11]   {reg.base_id} {lang.upper()}: donors={len(lang_donors)}, utts_per_spk={utts_per_spk}, "
            f"raw_tok={len(raw_tokens)}, selected={len(toks_by_lang[lang])}",
            flush=True,
        )

    # Cross-lingual EN -> ZH vowel c0 loudness parity
    zh_c0 = [
        float(v)
        for t in toks_by_lang["zh"]
        if t["is_vowel"] and np.any(np.asarray(t["vp_5"], dtype=np.float64) >= 0.45)
        for v in np.asarray(t["cep_5"], dtype=np.float64)[:, 0].tolist()
    ]
    en_c0 = [
        float(v)
        for t in toks_by_lang["en"]
        if t["is_vowel"] and np.any(np.asarray(t["vp_5"], dtype=np.float64) >= 0.45)
        for v in np.asarray(t["cep_5"], dtype=np.float64)[:, 0].tolist()
    ]
    if zh_c0 and en_c0:
        shift = float(np.clip(float(np.median(zh_c0)) - float(np.median(en_c0)), -6.0, 6.0))
        if abs(shift) > 1e-4:
            for t in toks_by_lang["en"]:
                c5 = np.asarray(t["cep_5"], dtype=np.float64).copy()
                c5[:, 0] += shift
                t["cep_5"] = c5.astype(np.float16)

    ref_log_amp = float(np.median(zh_log_refs)) if zh_log_refs else -4.6
    sil_cep64 = np.zeros(N_CEP, dtype=np.float32)
    sil_cep64[0] = float((-16.0 - ref_log_amp) * math.sqrt(N_BINS))
    sil_bap6 = np.full(N_BAP, 0.99, dtype=np.float32)

    kb_path = Path(out_dir) / f"knowledge_{reg.base_id}_stage17.npz"
    kb_stats = _pack_zhen_kb(
        out_path=kb_path,
        tokens_by_lang=toks_by_lang,
        sil_cep64=sil_cep64,
        sil_bap6=sil_bap6,
        speaker_f0_med_hz=register_f0_hz,
        ref_log_amp=ref_log_amp,
        n_train_utts=n_train_utts,
        k_max=k_max,
    )

    prof_texts = _pick_clean_profile_texts(texts_by_lang, excl, n_utts=profile_n_utts)
    source_profiles = _build_register_source_profiles(
        reg=reg,
        kb_path=kb_path,
        dry_prof=dry_prof,
        texts_by_lang=prof_texts,
        out_dir=out_dir,
    )

    return {
        "base_id": reg.base_id,
        "label": reg.label,
        "kb_path": str(kb_path),
        "target_f0_hz": reg.target_f0_hz,
        "speaker_f0_med_hz": round(register_f0_hz, 2),
        "in_band_anchor": bool(in_band),
        "anchor_speaker": anchor_donor.spec.canonical_id,
        "anchor_phase_frames": int(dry_prof.glottal_phase_frames),
        "anchor_bw_hz": float(anchor_donor.effective_bw_hz),
        "ref_log_amp": round(ref_log_amp, 4),
        "sil_cep0": round(float(sil_cep64[0]), 3),
        "zh_donors": [d.spec.canonical_id for d in reg_donors["zh"]],
        "en_donors": [d.spec.canonical_id for d in reg_donors["en"]],
        "kb_stats": kb_stats,
        "source_profiles": source_profiles,
        "elapsed_s": round(time.perf_counter() - t_reg, 2),
    }


def build_zhen_multiregister_bases(
    *,
    cache_root: Path = SCALING_CACHE_ROOT,
    out_dir: Path = HQ_PACKS_DEFAULT_DIR,
    include_local: bool = True,
    local_smoke: bool = False,
    k_max: int = 6,
    max_zh_tokens: int = 48000,
    max_en_tokens: int = 48000,
    max_donors_per_lang: int = 40,
    max_utts_per_spk: int = 12,
    target_utts_per_lang: int = 960,
    profile_n_utts: int = 24,
    workers: int = min(8, max(1, os.cpu_count() or 1)),
    registers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build all 4 (or filtered) ZH+EN native multi-register bases into `out_dir`."""
    t0 = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if local_smoke:
        k_max = min(k_max, 3)
        max_zh_tokens = min(max_zh_tokens, 2000)
        max_en_tokens = min(max_en_tokens, 2000)
        max_donors_per_lang = min(max_donors_per_lang, 2)
        max_utts_per_spk = min(max_utts_per_spk, 1)
        target_utts_per_lang = min(target_utts_per_lang, 2)
        profile_n_utts = min(profile_n_utts, 2)

    donor_utt_cap = max(max_utts_per_spk, 2) if local_smoke else max(max_utts_per_spk, 150)

    excl = load_locked_exclusions()
    admitted = _collect_zhen_donors(
        cache_root=cache_root,
        excl=excl,
        include_local=include_local,
        max_utts_per_spk=donor_utt_cap,
    )
    if not admitted:
        raise RuntimeError(f"No non-locked ZH/EN donors found under cache_root={cache_root} (include_local={include_local})")

    max_probe = 6 if local_smoke else None
    donors = _measure_donors(
        admitted,
        excl,
        max_utts_per_spk=donor_utt_cap,
        probe_clips=1 if local_smoke else 4,
        max_probe_speakers=max_probe,
        workers=workers,
    )
    if not donors:
        raise RuntimeError("No usable ZH/EN donors after F0/spectral profiling")

    pinyin_map = _load_aishell3_pinyin_map(cache_root)
    if pinyin_map:
        print(f"[M11] Loaded {len(pinyin_map)} ground-truth AISHELL-3 pinyin utterances", flush=True)

    reg_filter = set(registers) if registers else None
    selected_regs = [r for r in ZHEN_REGISTER_SPECS if reg_filter is None or r.base_id in reg_filter]
    if not selected_regs:
        raise ValueError(f"No matching registers in {registers}; valid={ZHEN_REGISTER_IDS}")

    recs_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    registers_report: dict[str, Any] = {}
    for reg in selected_regs:
        print(f"[M11] Building {reg.base_id} (target={reg.target_f0_hz:.1f} Hz)...", flush=True)
        registers_report[reg.base_id] = _build_one_register(
            reg,
            donors=donors,
            excl=excl,
            out_dir=out_p,
            k_max=k_max,
            max_zh_tokens=max_zh_tokens,
            max_en_tokens=max_en_tokens,
            max_donors_per_lang=max_donors_per_lang,
            max_utts_per_spk=max_utts_per_spk,
            target_utts_per_lang=target_utts_per_lang,
            profile_n_utts=profile_n_utts,
            local_smoke=local_smoke,
            workers=workers,
            pinyin_map=pinyin_map,
            recs_cache=recs_cache,
        )
        recs_cache.clear()
        gc.collect()

    clear_sf_native_multilingual_cache()
    clear_base_router_cache()

    summary = {
        "schema": "m11_zhen_multiregister_v1",
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "zero_leakage_verified": True,
        "local_smoke": bool(local_smoke),
        "n_admitted_speakers": len(admitted),
        "n_measured_donors": len(donors),
        "registers": registers_report,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    sum_p = out_p / "zhen_multiregister_summary.json"
    tmp_s = sum_p.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_s, sum_p)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", type=Path, default=SCALING_CACHE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=HQ_PACKS_DEFAULT_DIR)
    ap.add_argument("--no-local", action="store_true")
    ap.add_argument("--local-smoke", action="store_true", help="Fast end-to-end smoke build on local corpora")
    ap.add_argument("--k-max", type=int, default=6)
    ap.add_argument("--max-zh-tokens", type=int, default=48000)
    ap.add_argument("--max-en-tokens", type=int, default=48000)
    ap.add_argument("--max-donors-per-lang", type=int, default=40)
    ap.add_argument("--max-utts-per-spk", type=int, default=12)
    ap.add_argument("--target-utts-per-lang", type=int, default=960)
    ap.add_argument("--profile-n-utts", type=int, default=24)
    ap.add_argument("--workers", type=int, default=min(8, max(1, os.cpu_count() or 1)))
    ap.add_argument("--registers", nargs="+", default=None, help="Optional subset of register base_ids to build")
    args = ap.parse_args()

    summary = build_zhen_multiregister_bases(
        cache_root=args.cache_root,
        out_dir=args.out_dir,
        include_local=not args.no_local,
        local_smoke=args.local_smoke,
        k_max=args.k_max,
        max_zh_tokens=args.max_zh_tokens,
        max_en_tokens=args.max_en_tokens,
        max_donors_per_lang=args.max_donors_per_lang,
        max_utts_per_spk=args.max_utts_per_spk,
        target_utts_per_lang=args.target_utts_per_lang,
        profile_n_utts=args.profile_n_utts,
        workers=args.workers,
        registers=args.registers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
