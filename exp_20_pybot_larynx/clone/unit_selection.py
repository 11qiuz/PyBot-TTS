"""Zero-ML Phase-1 full-band TrueHarmEnv Viterbi Unit-Selection voice bank.

No neural networks or learned weights (`0.0 MB`); stores DTW-aligned,
purity-filtered real target-speaker spectral units (`513`-bin normalized
TrueHarmEnv + `6`-band BAP) for English Stage-10 phones and Mandarin Stage-7
onset/final sub-syllables. All `.npz` files use dense arrays (`allow_pickle=False`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Sequence
import zlib

import numpy as np
from numpy.fft import rfftfreq

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import STAGE7_KNOWLEDGE_PATH, AcousticKnowledgeStage7
from exp_20_pybot_larynx.arbiter import (
    OBSTRUENT_MANNERS,
    Arbiter,
    SyllableSpan,
    classify_final_group,
    classify_onset_manner,
)
from exp_20_pybot_larynx.clone.adapter import apply_clone_to_control
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile,
    load_base_speaker_profile,
    load_en_source_profile,
)
from exp_20_pybot_larynx.clone.calibration_utils import read_wav_24k as _read_wav, rms_norm as _rms_norm
from exp_20_pybot_larynx.crossling.en_articulation import (
    VOICELESS_OBSTRUENTS,
    resolve_en_allophone,
)
from exp_20_pybot_larynx.crossling.en_donor_eigenvoice import (
    apply_en_donor_transport,
    get_en_donor_basis,
)
from exp_20_pybot_larynx.crossling.en_stage10_renderer import (
    _NATIVE_LJSPEECH_TAPER_24,
    _predict_en_prosody_stage10_or_fallback,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    AcousticKnowledgeEnStage10,
    build_en_stage10_control,
    get_en_stage10_knowledge,
    normalize_stress,
)
from exp_20_pybot_larynx.expressive.zh_direction import ZhDirection, apply_zh_direction
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.rules import default_stage5_rules
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band
from pybot_webui.crossling import build_zh_run_control
from pybot_webui.presets import VoiceParams

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_LVL_BAND = (_FREQS >= 120.0) & (_FREQS <= 4500.0)
_UV_1_10K_BAND = (_FREQS >= 1000.0) & (_FREQS <= 10000.0)
_UV_1_10K_WIN = (
    np.clip((_FREQS - 700.0) / 300.0, 0.0, 1.0)
    * np.where(_FREQS > 7600.0, np.clip(1.0 - (_FREQS - 7600.0) / 2400.0, 0.0, 1.0), 1.0)
)
_VOICED_HF_TAPER = np.where(_FREQS > 5800.0, np.clip((_FREQS - 5800.0) / 2400.0, 0.0, 0.82), 0.0)
_CMED_DIM = 16
_SEAM_CEP_DIM = 24
_ENV_MIN = -16.0
_ENV_MAX = 5.0

_ZH_MANNER_CODE = {
    "zero": 0,
    "stop_unasp": 1,
    "stop_asp": 2,
    "affr_unasp": 3,
    "affr_asp": 4,
    "fric": 5,
    "nasal": 6,
    "liquid": 7,
}
_ZH_FINAL_CODE = {
    "a_open_central": 10,
    "i_front": 11,
    "u_round": 12,
    "v_front_round": 13,
}


@dataclass(frozen=True)
class QuerySpan:
    """Target TTS unit span queued for Viterbi unit selection."""

    unit_key: str
    start_fr: int
    end_fr: int
    is_unvoiced: bool
    stress_or_tone: int
    prev_cls: int
    next_cls: int
    same_prev: bool = False
    same_next: bool = False
    dur_ms: float = 0.0
    f0_med_hz: float = 0.0
    lookup_keys: tuple[str, ...] = field(default=())

    def resolved_keys(self) -> tuple[str, ...]:
        """Return prioritized backoff keys ending with primary `unit_key`."""
        return self.lookup_keys if self.lookup_keys else (self.unit_key,)


@dataclass(frozen=True)
class UnitRecord:
    """Single real target-speaker unit slice backed by dense `env_pool` and `bap_pool`."""

    unit_key: str
    utt_idx: int
    span_idx: int
    stress_or_tone: int
    prev_cls: int
    next_cls: int
    is_unvoiced: bool
    env_offset: int
    env_len: int
    dur_ms: float
    f0_med_hz: float
    voiced_frac: float
    purity_err: float
    c_med: np.ndarray
    entry_cep: np.ndarray
    exit_cep: np.ndarray
    lookup_keys: tuple[str, ...] = field(default=())


class UnitSelectionVoiceBank:
    """Zero-ML dense unit inventory and `.npz` (`allow_pickle=False`) persistence."""

    def __init__(
        self,
        speaker_id: str,
        lang: str,
        records: list[UnitRecord],
        env_pool: np.ndarray,
        bap_pool: np.ndarray,
        utt_ids: list[str],
        buckets: dict[str, list[int]] | None = None,
    ) -> None:
        self.speaker_id = str(speaker_id)
        self.lang = str(lang)
        self.records = list(records)
        ep = np.asarray(env_pool, dtype=np.float32)
        if ep.size == 0:
            ep = np.zeros((0, N_BINS), dtype=np.float32)
        elif ep.ndim != 2 or ep.shape[1] != N_BINS:
            raise ValueError(f"Expected env_pool (*, {N_BINS}), got {ep.shape}")
        bp = np.asarray(bap_pool, dtype=np.float32)
        if bp.size == 0:
            bp = np.zeros((ep.shape[0], N_BAP), dtype=np.float32)
        elif bp.shape != (ep.shape[0], N_BAP):
            raise ValueError(f"Expected bap_pool ({ep.shape[0]}, {N_BAP}), got {bp.shape}")
        self.env_pool = np.ascontiguousarray(ep, dtype=np.float32)
        self.bap_pool = np.ascontiguousarray(bp, dtype=np.float32)
        self.utt_ids = list(utt_ids)
        if buckets is not None:
            self._by_key = {str(k): list(v) for k, v in buckets.items() if v}
        else:
            self._by_key = {}
            for idx, rec in enumerate(self.records):
                for k in (rec.lookup_keys or (rec.unit_key,)):
                    self._by_key.setdefault(k, []).append(idx)

    def unit_env(self, rec: UnitRecord) -> np.ndarray:
        """Return `(rec.env_len, 513)` float64 shared-band-normalized log-envelope."""
        return np.asarray(
            self.env_pool[rec.env_offset : rec.env_offset + rec.env_len],
            dtype=np.float64,
        )

    def unit_bap(self, rec: UnitRecord) -> np.ndarray:
        """Return `(rec.env_len, 6)` float64 real target BAP."""
        return np.asarray(
            self.bap_pool[rec.env_offset : rec.env_offset + rec.env_len],
            dtype=np.float64,
        )

    def candidates(self, unit_keys: str | Sequence[str]) -> list[int]:
        """Return candidate indices for the first non-empty key in `unit_keys`."""
        keys = (unit_keys,) if isinstance(unit_keys, str) else unit_keys
        for k in keys:
            cands = self._by_key.get(k)
            if cands:
                return cands
        return []

    def summary(self) -> dict[str, Any]:
        """Return compact inventory diagnostics (`ml_weights_mb=0.0`)."""
        return {
            "speaker_id": self.speaker_id,
            "lang": self.lang,
            "n_units": len(self.records),
            "n_unique_keys": len(self._by_key),
            "n_frames": int(self.env_pool.shape[0]),
            "duration_s": round(float(self.env_pool.shape[0] * HOP / SR), 3),
            "n_utterances": len(self.utt_ids),
            "ml_weights_mb": 0.0,
        }

    def save_npz(self, path: Path | str) -> Path:
        """Persist bank strictly without pickle (`allow_pickle=False` compatible)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.records)
        unit_int = np.zeros((n, 8), dtype=np.int32)
        unit_float = np.zeros((n, 4), dtype=np.float32)
        c_med = np.zeros((n, _CMED_DIM), dtype=np.float32)
        entry_cep = np.zeros((n, _SEAM_CEP_DIM), dtype=np.float32)
        exit_cep = np.zeros((n, _SEAM_CEP_DIM), dtype=np.float32)
        keys_list: list[str] = []
        lookup_list: list[list[str]] = []

        for i, rec in enumerate(self.records):
            keys_list.append(rec.unit_key)
            lookup_list.append(list(rec.lookup_keys or (rec.unit_key,)))
            unit_int[i] = (
                rec.utt_idx,
                rec.span_idx,
                rec.stress_or_tone,
                rec.prev_cls,
                rec.next_cls,
                1 if rec.is_unvoiced else 0,
                rec.env_offset,
                rec.env_len,
            )
            unit_float[i] = (rec.dur_ms, rec.f0_med_hz, rec.voiced_frac, rec.purity_err)
            c_med[i] = np.asarray(rec.c_med, dtype=np.float32)
            entry_cep[i] = np.asarray(rec.entry_cep, dtype=np.float32)
            exit_cep[i] = np.asarray(rec.exit_cep, dtype=np.float32)

        meta = {
            "version": 2,
            "speaker_id": self.speaker_id,
            "lang": self.lang,
            "utt_ids": self.utt_ids,
            "unit_keys": keys_list,
            "lookup_keys": lookup_list,
            "buckets": self._by_key,
        }
        meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(
            out_path,
            meta_utf8=meta_bytes,
            env_pool=self.env_pool,
            bap_pool=self.bap_pool,
            unit_int=unit_int,
            unit_float=unit_float,
            c_med=c_med,
            entry_cep=entry_cep,
            exit_cep=exit_cep,
        )
        return out_path

    @classmethod
    def load_npz(cls, path: Path | str) -> UnitSelectionVoiceBank:
        """Load a voice bank with `allow_pickle=False`."""
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_utf8"]).decode("utf-8"))
            env_pool = np.asarray(z["env_pool"], dtype=np.float32)
            bap_pool = np.asarray(z["bap_pool"], dtype=np.float32)
            unit_int = np.asarray(z["unit_int"], dtype=np.int32)
            unit_float = np.asarray(z["unit_float"], dtype=np.float32)
            c_med = np.asarray(z["c_med"], dtype=np.float32)
            entry_cep = np.asarray(z["entry_cep"], dtype=np.float32)
            exit_cep = np.asarray(z["exit_cep"], dtype=np.float32)

        keys_list: list[str] = list(meta["unit_keys"])
        lookup_list = meta.get("lookup_keys")
        records: list[UnitRecord] = []
        for i, key in enumerate(keys_list):
            ui = unit_int[i]
            uf = unit_float[i]
            lk = tuple(lookup_list[i]) if lookup_list is not None else (str(key),)
            records.append(
                UnitRecord(
                    unit_key=str(key),
                    utt_idx=int(ui[0]),
                    span_idx=int(ui[1]),
                    stress_or_tone=int(ui[2]),
                    prev_cls=int(ui[3]),
                    next_cls=int(ui[4]),
                    is_unvoiced=bool(int(ui[5])),
                    env_offset=int(ui[6]),
                    env_len=int(ui[7]),
                    dur_ms=float(uf[0]),
                    f0_med_hz=float(uf[1]),
                    voiced_frac=float(uf[2]),
                    purity_err=float(uf[3]),
                    c_med=c_med[i].copy(),
                    entry_cep=entry_cep[i].copy(),
                    exit_cep=exit_cep[i].copy(),
                    lookup_keys=lk,
                )
            )
        return cls(
            speaker_id=str(meta["speaker_id"]),
            lang=str(meta["lang"]),
            records=records,
            env_pool=env_pool,
            bap_pool=bap_pool,
            utt_ids=list(meta["utt_ids"]),
            buckets=meta.get("buckets"),
        )


def dtw_align_real_to_tts(
    ref_env: np.ndarray,
    ref_vm: np.ndarray,
    tts_env: np.ndarray,
    tts_vm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align real TrueHarmEnv frames to TTS LarynxControl with voicing-gated DTW."""
    cr = log_env_to_cep(normalize_env_shared_band(np.asarray(ref_env, dtype=np.float64), _FREQS), n_cep=16)[:, 1:16]
    ct = log_env_to_cep(normalize_env_shared_band(np.asarray(tts_env, dtype=np.float64), _FREQS), n_cep=16)[:, 1:16]
    fr = np.hstack([cr, (np.asarray(ref_vm, dtype=np.float64) * 3.5)[:, None]])
    ft = np.hstack([ct, (np.asarray(tts_vm, dtype=np.float64) * 3.5)[:, None]])
    return _dtw_align_path(fr, ft)


def en_plans_to_query_spans(
    phone_plans: Sequence[dict[str, Any]],
    f0_hz: np.ndarray,
) -> list[QuerySpan]:
    """Convert Stage-10 EN phone plans into hierarchical Viterbi `QuerySpan` entries."""
    spans: list[QuerySpan] = []
    for sp in phone_plans:
        if sp.get("is_pause", False):
            continue
        a = int(sp["start_fr"])
        b = int(sp["end_fr"])
        if b <= a:
            continue
        ipa = str(sp.get("ipa", "ə"))
        allo = str(sp.get("phone") or resolve_en_allophone(ipa))
        stress = int(normalize_stress(sp.get("stress"), allo))
        lkeys = tuple(dict.fromkeys((f"en:{allo}|s{stress}", f"en:{allo}", f"en:{ipa}")))
        seg_f0 = f0_hz[a:b]
        vf = seg_f0[seg_f0 > 40.0]
        spans.append(
            QuerySpan(
                unit_key=lkeys[0],
                start_fr=a,
                end_fr=b,
                is_unvoiced=ipa in VOICELESS_OBSTRUENTS,
                stress_or_tone=stress,
                prev_cls=int(sp.get("prev_cls", 0)),
                next_cls=int(sp.get("next_cls", 0)),
                same_prev=bool(sp.get("same_word_prev", False)),
                same_next=bool(sp.get("same_word_next", False)),
                dur_ms=float((b - a) * (HOP * 1000.0 / SR)),
                f0_med_hz=float(np.median(vf)) if vf.size else 0.0,
                lookup_keys=lkeys,
            )
        )
    return spans


def zh_spans_to_query_spans(
    syllable_spans: Sequence[SyllableSpan],
    f0_hz: np.ndarray,
) -> list[QuerySpan]:
    """Split Stage-7 ZH syllables into onset/final sub-syllable `QuerySpan` entries."""
    spans: list[QuerySpan] = []
    n_syl = len(syllable_spans)
    for i, sp in enumerate(syllable_spans):
        prev_sp = syllable_spans[i - 1] if i > 0 else None
        nxt_sp = syllable_spans[i + 1] if i + 1 < n_syl else None
        has_pause_prev = bool(prev_sp is not None and (prev_sp.pause_after_ms >= 25.0 or prev_sp.prosodic_break > 0))
        has_pause_next = bool(sp.pause_after_ms >= 25.0 or sp.prosodic_break > 0)

        fi_code = _ZH_FINAL_CODE.get(classify_final_group(sp.final), 10)
        on_manner = classify_onset_manner(sp.onset) if sp.onset else "zero"
        on_code = _ZH_MANNER_CODE.get(on_manner, 0)
        prev_fi_code = 0 if (prev_sp is None or has_pause_prev) else _ZH_FINAL_CODE.get(classify_final_group(prev_sp.final), 10)
        nxt_on_code = 0 if (nxt_sp is None or has_pause_next) else _ZH_MANNER_CODE.get(
            classify_onset_manner(nxt_sp.onset) if nxt_sp.onset else "zero",
            0,
        )

        has_on = bool(sp.onset) and sp.split_fr > sp.start_fr
        if has_on:
            seg_f0 = f0_hz[sp.start_fr : sp.split_fr]
            vf = seg_f0[seg_f0 > 40.0]
            k_on = (f"zh:on:{sp.onset}",)
            spans.append(
                QuerySpan(
                    unit_key=k_on[0],
                    start_fr=int(sp.start_fr),
                    end_fr=int(sp.split_fr),
                    is_unvoiced=on_manner in OBSTRUENT_MANNERS,
                    stress_or_tone=int(sp.tone),
                    prev_cls=prev_fi_code,
                    next_cls=fi_code,
                    same_prev=False,
                    same_next=True,
                    dur_ms=float((sp.split_fr - sp.start_fr) * (HOP * 1000.0 / SR)),
                    f0_med_hz=float(np.median(vf)) if vf.size else 0.0,
                    lookup_keys=k_on,
                )
            )

        if sp.end_fr > sp.split_fr:
            seg_f0 = f0_hz[sp.split_fr : sp.end_fr]
            vf = seg_f0[seg_f0 > 40.0]
            # Primary bucket is zh:fi:{final} (never isolate into tiny tone buckets; tone is carried by F0 + soft cost).
            k_fi = (f"zh:fi:{sp.final}",)
            spans.append(
                QuerySpan(
                    unit_key=k_fi[0],
                    start_fr=int(sp.split_fr),
                    end_fr=int(sp.end_fr),
                    is_unvoiced=False,
                    stress_or_tone=int(sp.tone),
                    prev_cls=on_code if has_on else prev_fi_code,
                    next_cls=nxt_on_code,
                    same_prev=has_on,
                    same_next=False,
                    dur_ms=float((sp.end_fr - sp.split_fr) * (HOP * 1000.0 / SR)),
                    f0_med_hz=float(np.median(vf)) if vf.size else 0.0,
                    lookup_keys=k_fi,
                )
            )
    return spans


def plan_en_spans_and_control(
    text: str,
    *,
    kb10: AcousticKnowledgeEnStage10 | None = None,
    params: VoiceParams | None = None,
    clone_profile: VoiceCloneProfile | None = None,
    en_src_profile: VoiceCloneProfile | None = None,
    base_coh_phasor: np.ndarray | None = None,
    ceiling: str = "release",
    clone_diag_out: dict[str, Any] | None = None,
) -> tuple[LarynxControl, np.ndarray | None, list[dict[str, Any]]]:
    """Synthesize native Stage-10 EN LarynxControl (+ cloned V10) alongside exact phone spans."""
    kb = kb10 if kb10 is not None else get_en_stage10_knowledge()
    if kb is None:
        raise FileNotFoundError("Missing Stage 10 EN acoustic knowledge")
    vp = params if params is not None else VoiceParams(seed=zlib.crc32(text.encode("utf-8")) % 1000000)
    speed = max(0.60, min(1.60, float(vp.speed)))
    pause_scale = max(0.40, min(2.00, float(vp.pause_scale)))
    phone_plans, f0_hz, voiced, gain_fr, _ = _predict_en_prosody_stage10_or_fallback(
        text,
        base_f0_hz=float(kb.speaker_f0_med_hz),
        speed=speed,
        pause_scale=pause_scale,
        range_sc=1.0,
        clause_pos=(0.0, 1.0),
        is_clause_final=True,
        is_question=None,
        focus_spans=None,
        seed=int(vp.seed),
        embedded_in_zh=False,
        expressive_drive=None,
    )
    ctrl, _ = build_en_stage10_control(
        phone_plans,
        f0_hz,
        voiced,
        kb,
        taper_vec=_NATIVE_LJSPEECH_TAPER_24,
        contrast_bell_peak=0.0,
        gv_strength=0.0,
        gain_scale=0.14,
        gain_db_frames=gain_fr,
        continues_after=False,
        next_boundary_cls=None,
    )
    eff_ph = base_coh_phasor
    if eff_ph is None:
        eff_ph = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)

    if clone_profile is not None and len(ctrl.f0_hz) > 0:
        basis = get_en_donor_basis() if ceiling not in ("baseline", "v8") else None
        if basis is not None:
            ctrl, donor_prof, donor_ph, _ = apply_en_donor_transport(
                ctrl,
                phone_plans,
                clone_profile,
                basis,
                strength=float(vp.imitation_strength),
            )
            src_p = donor_prof
            eff_ph = donor_ph if donor_ph is not None else eff_ph
        else:
            src_p = en_src_profile if en_src_profile is not None else load_en_source_profile()
        if src_p is not None:
            ctrl, eff_ph, cdiag = apply_clone_to_control(
                ctrl,
                src_p,
                clone_profile,
                strength=float(vp.imitation_strength),
                clone_f0=bool(vp.clone_f0),
                clone_glottal=True,
                base_coherent_phasor=eff_ph,
                ceiling=ceiling,
            )
            if clone_diag_out is not None:
                clone_diag_out.update(cdiag)
    return ctrl, eff_ph, phone_plans


def plan_zh_spans_and_control(
    text: str,
    *,
    kb7: AcousticKnowledgeStage7 | None = None,
    arbiter: Arbiter | None = None,
    rules5: list[Any] | None = None,
    params: VoiceParams | None = None,
    utt_id: str = "zh_us",
    clone_profile: VoiceCloneProfile | None = None,
    base_profile: VoiceCloneProfile | None = None,
    base_coh_phasor: np.ndarray | None = None,
    ceiling: str = "release",
    clone_diag_out: dict[str, Any] | None = None,
    direction: ZhDirection | None = None,
) -> tuple[LarynxControl, np.ndarray | None, list[SyllableSpan]]:
    """Synthesize Stage-7 ZH LarynxControl (+ cloned V10) alongside exact `SyllableSpan`s."""
    kb = kb7 if kb7 is not None else AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    arb = arbiter if arbiter is not None else Arbiter()
    r5 = rules5 if rules5 is not None else default_stage5_rules()
    vp = params if params is not None else VoiceParams(seed=zlib.crc32(text.encode("utf-8")) % 1000000)

    spans: list[SyllableSpan] = []
    ctrl, _ = build_zh_run_control(text, utt_id, kb, arb, r5, vp, spans_out=spans)
    eff_ph = base_coh_phasor
    if eff_ph is None:
        eff_ph = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)
    if clone_profile is not None and len(ctrl.f0_hz) > 0:
        b_prof = base_profile if base_profile is not None else load_base_speaker_profile()
        ctrl, eff_ph, cdiag = apply_clone_to_control(
            ctrl,
            b_prof,
            clone_profile,
            strength=float(vp.imitation_strength),
            clone_f0=bool(vp.clone_f0),
            clone_glottal=True,
            base_coherent_phasor=eff_ph,
            ceiling=ceiling,
        )
        if clone_diag_out is not None:
            clone_diag_out.update(cdiag)
    ctrl, spans = apply_zh_direction(ctrl, spans, direction)
    return ctrl, eff_ph, spans


def _extract_aligned_records(
    items: Sequence[tuple[str, np.ndarray, str]],
    *,
    plan_fn: Any,
    purity_pct: float = 85.0,
    min_unit_frames: int = 2,
    dur_ratio_bounds: tuple[float, float] = (0.65, 1.65),
) -> tuple[list[UnitRecord], np.ndarray, np.ndarray, list[str], dict[str, list[int]]]:
    records: list[UnitRecord] = []
    env_chunks: list[np.ndarray] = []
    bap_chunks: list[np.ndarray] = []
    raw_buckets: dict[str, list[int]] = {}
    utt_ids: list[str] = []
    offset = 0
    per_utt_data: list[tuple[int, list[Any], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]] = []
    all_v_diffs: list[np.ndarray] = []

    for u_idx, (uid, wav, text) in enumerate(items):
        utt_ids.append(str(uid))
        wav_n = _rms_norm(np.asarray(wav, dtype=np.float64), target_dbfs=-20.0)
        ref_env, ref_f0, ref_voi, ref_bap = analyze_true_harmonic_env(
            wav_n, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
        )
        r_vm = ref_voi & (ref_f0 > 40.0)
        tts_ctrl, query_spans = plan_fn(uid, text)
        t_vm = tts_ctrl.voiced & (tts_ctrl.f0_hz > 40.0)
        if len(ref_env) < 4 or len(tts_ctrl.log_env) < 4 or not query_spans:
            continue
        dur_ratio = float(len(ref_env)) / float(max(1, len(tts_ctrl.log_env)))
        if dur_ratio < dur_ratio_bounds[0] or dur_ratio > dur_ratio_bounds[1]:
            continue

        ir, it = dtw_align_real_to_tts(ref_env, r_vm, tts_ctrl.log_env, t_vm)
        n_ref = len(ref_env)
        utt_cands: list[tuple[int, QuerySpan, int, int, int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        v_diffs: list[np.ndarray] = []
        for s_idx, q in enumerate(query_spans):
            t_len = max(1, q.end_fr - q.start_fr)
            if t_len < min_unit_frames:
                continue
            mask = (it >= q.start_fr) & (it < q.end_fr)
            if not np.any(mask):
                continue
            r_lo = max(0, int(np.min(ir[mask])))
            r_hi = min(n_ref, int(np.max(ir[mask])) + 1)
            r_len = r_hi - r_lo
            if r_len < min_unit_frames or r_len > max(35, int(3.2 * t_len)):
                continue

            seg_e = ref_env[r_lo:r_hi]
            seg_vm = r_vm[r_lo:r_hi]
            v_frac = float(np.mean(seg_vm))
            if (not q.is_unvoiced and v_frac < 0.65) or (q.is_unvoiced and v_frac > 0.35):
                continue
            if (not q.is_unvoiced) and float(np.median(np.mean(seg_e[:, _LVL_BAND], axis=1))) < -9.5:
                continue

            sn = normalize_env_shared_band(seg_e, _FREQS)
            cep = log_env_to_cep(sn, n_cep=26)
            c_med = np.median(cep[:, 1 : 1 + _CMED_DIM], axis=0).astype(np.float32)
            sn_tts = normalize_env_shared_band(tts_ctrl.log_env[q.start_fr : q.end_fr], _FREQS)
            c_tts = np.median(log_env_to_cep(sn_tts, n_cep=26)[:, 1 : 1 + _CMED_DIM], axis=0).astype(np.float64)
            diff_v = c_med.astype(np.float64) - c_tts
            if not q.is_unvoiced:
                v_diffs.append(diff_v)
                all_v_diffs.append(diff_v)
            utt_cands.append((s_idx, q, r_lo, r_hi, r_len, v_frac, sn, cep, c_med, diff_v))
        per_utt_data.append((u_idx, utt_cands, v_diffs, ref_f0, r_vm, ref_bap))

    delta_spk_global = np.median(np.stack(all_v_diffs, axis=0), axis=0) if all_v_diffs else None
    global_thr = float("inf")
    if delta_spk_global is not None and len(all_v_diffs) >= 4:
        g_res = [float(np.linalg.norm(d - delta_spk_global)) for d in all_v_diffs]
        global_thr = max(12.0, min(float(np.percentile(g_res, 85.0)), 1.55 * float(np.median(g_res))))

    for u_idx, utt_cands, v_diffs, ref_f0, r_vm, ref_bap in per_utt_data:
        # Per-utterance speaker-shift-invariant phonetic purity filter to reject weak-form/mislabeled vowels.
        if len(v_diffs) >= 3:
            delta_spk = np.median(np.stack(v_diffs, axis=0), axis=0)
            res_vals = [float(np.linalg.norm(d - delta_spk)) for d in v_diffs]
            med_res = float(np.median(res_vals))
            p85_res = float(np.percentile(res_vals, 85.0))
            shift_thr = max(12.0, min(p85_res, 1.55 * med_res))
        else:
            delta_spk = delta_spk_global
            shift_thr = global_thr

        for s_idx, q, r_lo, r_hi, r_len, v_frac, sn, cep, c_med, diff_v in utt_cands:
            if (not q.is_unvoiced) and delta_spk is not None:
                res = float(np.linalg.norm(diff_v - delta_spk))
                if res > shift_thr:
                    continue
            else:
                res = 0.0

            entry_cep = cep[0, 1 : 1 + _SEAM_CEP_DIM].astype(np.float32)
            exit_cep = cep[-1, 1 : 1 + _SEAM_CEP_DIM].astype(np.float32)
            seg_f0 = ref_f0[r_lo:r_hi][r_vm[r_lo:r_hi]]
            f0_med = float(np.median(seg_f0)) if seg_f0.size else 0.0
            rec_idx = len(records)
            lkeys = q.resolved_keys()
            records.append(
                UnitRecord(
                    unit_key=q.unit_key,
                    utt_idx=u_idx,
                    span_idx=s_idx,
                    stress_or_tone=q.stress_or_tone,
                    prev_cls=q.prev_cls,
                    next_cls=q.next_cls,
                    is_unvoiced=q.is_unvoiced,
                    env_offset=offset,
                    env_len=r_len,
                    dur_ms=float(r_len * (HOP * 1000.0 / SR)),
                    f0_med_hz=f0_med,
                    voiced_frac=v_frac,
                    purity_err=res,
                    c_med=c_med,
                    entry_cep=entry_cep,
                    exit_cep=exit_cep,
                    lookup_keys=lkeys,
                )
            )
            env_chunks.append(np.asarray(sn, dtype=np.float32))
            bap_chunks.append(np.asarray(ref_bap[r_lo:r_hi], dtype=np.float32))
            for k in lkeys:
                raw_buckets.setdefault(k, []).append(rec_idx)
            offset += r_len

    # Per-bucket centroid outlier pruning (keep < 5 buckets intact).
    pct = float(np.clip(purity_pct, 50.0, 100.0))
    buckets: dict[str, list[int]] = {}
    for k, idxs in raw_buckets.items():
        if len(idxs) >= 5:
            med = np.median(np.stack([records[i].c_med for i in idxs], axis=0), axis=0)
            ds = [float(np.linalg.norm(records[i].c_med - med)) for i in idxs]
            thr = float(np.percentile(ds, pct))
            kept = [i for i, d in zip(idxs, ds) if d <= thr]
            buckets[k] = kept if kept else [idxs[int(np.argmin(ds))]]
        else:
            buckets[k] = idxs

    env_pool = np.vstack(env_chunks) if env_chunks else np.zeros((0, N_BINS), dtype=np.float32)
    bap_pool = np.vstack(bap_chunks) if bap_chunks else np.zeros((0, N_BAP), dtype=np.float32)
    return records, env_pool, bap_pool, utt_ids, buckets


def _prepare_rate_matched_clone(
    items: Sequence[tuple[str, np.ndarray, str]],
    speaker_id: str,
    clone_profile: VoiceCloneProfile | None,
) -> tuple[VoiceCloneProfile | None, np.ndarray]:
    coh = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)
    if clone_profile is not None:
        return clone_profile, coh
    wavs = [_rms_norm(np.asarray(w, dtype=np.float64), target_dbfs=-20.0) for _, w, _ in items if len(w) > 0]
    if not wavs:
        return None, coh
    prof = extract_clone_profile(wavs, name=speaker_id, profile_id=f"us_{speaker_id}", orig_sr_hint=SR)
    return prof, coh


def build_en_unit_bank(
    speaker_id: str,
    items: Sequence[tuple[str, np.ndarray, str]],
    *,
    kb10: AcousticKnowledgeEnStage10 | None = None,
    clone_profile: VoiceCloneProfile | None = None,
    purity_pct: float = 85.0,
    min_unit_frames: int = 2,
) -> UnitSelectionVoiceBank:
    """Build an English Stage-10 phone unit-selection bank from `(uid, wav, text)` items."""
    kb = kb10 if kb10 is not None else get_en_stage10_knowledge()
    c_prof, coh = _prepare_rate_matched_clone(items, speaker_id, clone_profile)
    en_src = load_en_source_profile()

    def _plan(uid: str, txt: str) -> tuple[LarynxControl, list[QuerySpan]]:
        vp = VoiceParams(seed=zlib.crc32(f"{uid}|{txt}".encode("utf-8")) % 1000000, imitation_strength=0.90)
        ctrl, _, plans = plan_en_spans_and_control(
            txt,
            kb10=kb,
            params=vp,
            clone_profile=c_prof,
            en_src_profile=en_src,
            base_coh_phasor=coh,
            ceiling="release",
        )
        return ctrl, en_plans_to_query_spans(plans, ctrl.f0_hz)

    records, env_pool, bap_pool, utt_ids, buckets = _extract_aligned_records(
        items,
        plan_fn=_plan,
        purity_pct=purity_pct,
        min_unit_frames=min_unit_frames,
    )
    return UnitSelectionVoiceBank(speaker_id, "en", records, env_pool, bap_pool, utt_ids, buckets)


def build_zh_unit_bank(
    speaker_id: str,
    items: Sequence[tuple[str, np.ndarray, str]],
    *,
    kb7: AcousticKnowledgeStage7 | None = None,
    arbiter: Arbiter | None = None,
    rules5: list[Any] | None = None,
    clone_profile: VoiceCloneProfile | None = None,
    purity_pct: float = 85.0,
    min_unit_frames: int = 2,
) -> UnitSelectionVoiceBank:
    """Build a Mandarin Stage-7 onset/final unit-selection bank from `(uid, wav, text)` items."""
    kb = kb7 if kb7 is not None else AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    arb = arbiter if arbiter is not None else Arbiter()
    r5 = rules5 if rules5 is not None else default_stage5_rules()
    c_prof, coh = _prepare_rate_matched_clone(items, speaker_id, clone_profile)
    b_prof = load_base_speaker_profile()

    def _plan(uid: str, txt: str) -> tuple[LarynxControl, list[QuerySpan]]:
        vp = VoiceParams(seed=zlib.crc32(f"{uid}|{txt}".encode("utf-8")) % 1000000, imitation_strength=0.90)
        ctrl, _, spans = plan_zh_spans_and_control(
            txt,
            kb7=kb,
            arbiter=arb,
            rules5=r5,
            params=vp,
            utt_id=uid,
            clone_profile=c_prof,
            base_profile=b_prof,
            base_coh_phasor=coh,
            ceiling="release",
        )
        return ctrl, zh_spans_to_query_spans(spans, ctrl.f0_hz)

    records, env_pool, bap_pool, utt_ids, buckets = _extract_aligned_records(
        items,
        plan_fn=_plan,
        purity_pct=purity_pct,
        min_unit_frames=min_unit_frames,
    )
    return UnitSelectionVoiceBank(speaker_id, "zh", records, env_pool, bap_pool, utt_ids, buckets)


def build_bank_from_manifest(
    manifest_path: Path | str,
    *,
    speaker_id: str | None = None,
    lang: str | None = None,
    clone_profile: VoiceCloneProfile | None = None,
    purity_pct: float = 85.0,
) -> UnitSelectionVoiceBank:
    """Build an EN or ZH `UnitSelectionVoiceBank` from a JSON manifest of `(wav_path, text)` pairs."""
    m_path = Path(manifest_path)
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        rows = list(raw.get("utterances") or [])
        spk = speaker_id or str(raw.get("speaker_id") or raw.get("speaker") or m_path.stem)
        lng = (lang or str(raw.get("lang") or "zh")).lower()
    else:
        rows = list(raw)
        spk = speaker_id or m_path.stem
        lng = (lang or "zh").lower()

    items: list[tuple[str, np.ndarray, str]] = []
    for idx, row in enumerate(rows):
        wp = Path(str(row["wav_path"]))
        if not wp.is_absolute():
            wp = m_path.parent / wp
        uid = str(row.get("id") or wp.stem or f"u_{idx}")
        txt = str(row["text"]).strip()
        if not txt or not wp.exists():
            continue
        wav = _read_wav(wp)
        if "start_s" in row or "end_s" in row:
            s0 = max(0, int(round(float(row.get("start_s", 0.0)) * SR)))
            s1 = min(len(wav), int(round(float(row["end_s"]) * SR))) if row.get("end_s") is not None else len(wav)
            if s1 <= s0:
                continue
            wav = wav[s0:s1]
        items.append((uid, wav, txt))

    if lng.startswith("en"):
        return build_en_unit_bank(spk, items, clone_profile=clone_profile, purity_pct=purity_pct)
    return build_zh_unit_bank(spk, items, clone_profile=clone_profile, purity_pct=purity_pct)


def _target_costs_for_pool(
    q: QuerySpan,
    n_seg: int,
    cq: np.ndarray,
    pool_idxs: Sequence[int],
    records: Sequence[UnitRecord],
) -> np.ndarray:
    costs = np.empty(len(pool_idxs), dtype=np.float64)
    tone_w = 0.20 if q.unit_key.startswith("zh:") else 0.50
    for k, rec_idx in enumerate(pool_idxs):
        u = records[rec_idx]
        c = 0.0 if u.prev_cls == q.prev_cls else 1.0
        c += 0.0 if u.next_cls == q.next_cls else 1.0
        c += 0.0 if u.stress_or_tone == q.stress_or_tone else tone_w
        c += 1.0 * abs(math.log(max(1.0, float(n_seg)) / max(1.0, float(u.env_len))))
        c += 0.25 * float(np.linalg.norm(cq - u.c_med))
        costs[k] = c
    return costs


def _concat_matrix(
    records: Sequence[UnitRecord],
    prev_idxs: Sequence[int],
    cur_idxs: Sequence[int],
) -> np.ndarray:
    exit_c = np.vstack([records[i].exit_cep for i in prev_idxs]).astype(np.float64)
    entry_c = np.vstack([records[j].entry_cep for j in cur_idxs]).astype(np.float64)
    diff = exit_c[:, None, :] - entry_c[None, :, :]
    mat = 0.40 * np.sqrt(np.mean(diff * diff, axis=2))

    prev_u = np.asarray([records[i].utt_idx for i in prev_idxs], dtype=np.int32)[:, None]
    prev_s = np.asarray([records[i].span_idx for i in prev_idxs], dtype=np.int32)[:, None]
    cur_u = np.asarray([records[j].utt_idx for j in cur_idxs], dtype=np.int32)[None, :]
    cur_s = np.asarray([records[j].span_idx for j in cur_idxs], dtype=np.int32)[None, :]
    diphone = (cur_u == prev_u) & (cur_s == prev_s + 1)
    mat[diphone] = 0.0
    return mat


def _viterbi_chain_winners(
    records: Sequence[UnitRecord],
    chain_cands: Sequence[list[int]],
    t_costs: Sequence[np.ndarray],
) -> list[int]:
    n_s = len(chain_cands)
    dp: list[np.ndarray] = [t_costs[0].copy()]
    bps: list[np.ndarray] = []
    for t in range(1, n_s):
        jm = _concat_matrix(records, chain_cands[t - 1], chain_cands[t])
        scores = dp[t - 1][:, None] + jm
        bp = np.argmin(scores, axis=0)
        bps.append(bp)
        dp.append(t_costs[t] + scores[bp, np.arange(len(chain_cands[t]))])

    win_pos = [0] * n_s
    win_pos[-1] = int(np.argmin(dp[-1]))
    for t in range(n_s - 2, -1, -1):
        win_pos[t] = int(bps[t][win_pos[t + 1]])
    return win_pos


def _warp_array(arr: np.ndarray, n_tgt: int) -> np.ndarray:
    n_src = int(arr.shape[0])
    if n_tgt <= 0:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    if n_src == 1:
        return np.repeat(arr.astype(np.float64), n_tgt, axis=0)
    if n_src == n_tgt:
        return np.asarray(arr, dtype=np.float64).copy()
    grid = np.linspace(0.0, float(n_src - 1), n_tgt, dtype=np.float64)
    lo = np.floor(grid).astype(np.int32)
    hi = np.minimum(n_src - 1, lo + 1)
    w = (grid - lo)[:, None]
    return (1.0 - w) * arr[lo] + w * arr[hi]


def _cepstral_lifter_env(env: np.ndarray, n_cep: int) -> np.ndarray:
    """Suppress high-quefrency comb ripples via half-cosine cepstral liftering."""
    if n_cep <= 0 or env.shape[0] == 0:
        return env
    c = log_env_to_cep(env, n_cep=n_cep)
    taper = np.ones(n_cep, dtype=np.float64)
    k = min(14, max(4, n_cep // 4))
    taper[-k:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, k)))
    return cep_to_log_env(c * taper[None, :], n_bins=N_BINS)


def _smooth_masked_runs(arr: np.ndarray, mask: np.ndarray, w_side: float) -> np.ndarray:
    """Apply 3-tap symmetric smoothing across contiguous `True` runs of length >= 5."""
    if w_side <= 0.0 or arr.shape[0] < 5:
        return arr
    out = arr.copy()
    mi = mask.astype(np.int8)
    dv = np.diff(np.pad(mi, (1, 1)))
    for s, e in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
        if e - s >= 5:
            p = np.pad(out[s:e], ((1, 1), (0, 0)), mode="edge")
            out[s:e] = w_side * p[:-2] + (1.0 - 2.0 * w_side) * p[1:-1] + w_side * p[2:]
    return out


def _restore_ksoft_q8(re: np.ndarray, target_q8: float, max_ratio: float = 1.15) -> np.ndarray:
    """Restore power-preserving `q8_24` formant sharpness lost during `k_soft` envelope blending."""
    if re.shape[0] == 0 or target_q8 <= 1.0 or max_ratio <= 1.0:
        return re
    cep = log_env_to_cep(re, n_cep=32)
    q_med = float(np.median(np.sqrt(np.sum(cep[:, 8:24] ** 2, axis=1))))
    if q_med >= target_q8 or q_med < 1.0:
        return re
    ratio = float(np.clip(target_q8 / q_med, 1.0, max_ratio))
    cep[:, 8:24] *= ratio
    out = cep_to_log_env(cep, n_bins=N_BINS)
    pre_p = np.sum(np.exp(2.0 * re), axis=1)
    post_p = np.sum(np.exp(2.0 * out), axis=1)
    return out + (0.5 * np.log(np.maximum(pre_p, 1e-18) / np.maximum(post_p, 1e-18)))[:, None]


def apply_unit_selection_to_control(
    ctrl: LarynxControl,
    query_spans: Sequence[QuerySpan],
    bank: UnitSelectionVoiceBank,
    *,
    k_soft: int = 3,
    preserve_tts_energy: bool = True,
    seam_smooth: bool = True,
    replace_unvoiced: bool | None = None,
    bap_blend: float = 0.15,
    voiced_cep_lifter: int = 88,
    unvoiced_cep_lifter: int = 14,
    voiced_smooth_w: float = 0.04,
    max_cep_dist: float | None = 9.5,
    max_dur_stretch: float | None = 1.68,
    uv_transfer_blend: float = 0.25,
    uv_delta_cap: float = 0.16,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Replace `ctrl.log_env` (and V10-guarded `bap`) via phone-constrained Viterbi."""
    out = ctrl.copy()
    n_fr = int(out.log_env.shape[0])
    eff_replace_uv = (bank.lang != "zh") if replace_unvoiced is None else bool(replace_unvoiced)
    total_speech_fr = sum(max(0, min(n_fr, q.end_fr) - max(0, q.start_fr)) for q in query_spans)
    eligible_speech_fr = sum(
        max(0, min(n_fr, q.end_fr) - max(0, q.start_fr))
        for q in query_spans
        if (eff_replace_uv or not q.is_unvoiced)
    )
    if n_fr == 0 or not query_spans or not bank.records:
        return out, {
            "covered_units": 0,
            "total_units": len(query_spans),
            "covered_frames": 0,
            "total_speech_frames": total_speech_fr,
            "eligible_speech_frames": eligible_speech_fr,
            "coverage_ratio": 0.0,
            "diphone_joins": 0,
            "total_joins": 0,
            "k_soft": int(k_soft),
        }

    covered_units = 0
    covered_frames = 0
    diphone_joins = 0
    total_joins = 0
    seam_bounds: list[tuple[int, int, int]] = []

    idx = 0
    n_q = len(query_spans)
    while idx < n_q:
        q0 = query_spans[idx]
        if q0.is_unvoiced and not eff_replace_uv:
            # Gentle smooth 8-order cepstral brightness transfer on ZH unvoiced bursts (1-10 kHz matched, capped delta).
            a0, b0 = max(0, min(n_fr, q0.start_fr)), max(0, min(n_fr, q0.end_fr))
            c0 = bank.candidates(q0.resolved_keys())
            if c0 and b0 > a0 and uv_transfer_blend > 0.0:
                n_seg = b0 - a0
                tts_uv = out.log_env[a0:b0]
                cq = np.median(
                    log_env_to_cep(normalize_env_shared_band(tts_uv, _FREQS), n_cep=26)[:, 1 : 1 + _CMED_DIM],
                    axis=0,
                )
                tc = _target_costs_for_pool(q0, n_seg, cq, c0, bank.records)
                order = np.argsort(tc)[: min(max(1, int(k_soft)), len(c0))]
                ws = np.exp(-0.7 * (tc[order] - np.min(tc[order])))
                ws /= np.sum(ws)
                re_uv = sum(w * _warp_array(bank.unit_env(bank.records[c0[p]]), n_seg) for w, p in zip(ws, order))
                tts_m = np.mean(tts_uv[:, _UV_1_10K_BAND], axis=1, keepdims=True)
                re_m = np.mean(re_uv[:, _UV_1_10K_BAND], axis=1, keepdims=True)
                burst_diff = np.mean((re_uv - re_m) - (tts_uv - tts_m), axis=0, keepdims=True)
                delta_sm = cep_to_log_env(log_env_to_cep(burst_diff, n_cep=8), n_bins=N_BINS)
                delta_sm = (delta_sm - float(np.mean(delta_sm[:, _UV_1_10K_BAND]))) * _UV_1_10K_WIN[None, :]
                delta_sm = np.clip(float(uv_transfer_blend) * delta_sm, -float(uv_delta_cap), float(uv_delta_cap))
                if n_seg >= 4:
                    ramp = np.ones((n_seg, 1), dtype=np.float64)
                    ramp[0, 0] = 0.0
                    ramp[1, 0] = 0.4
                    ramp[-2, 0] = 0.4
                    ramp[-1, 0] = 0.0
                    u_cand = tts_uv + ramp * delta_sm
                elif n_seg >= 2:
                    u_cand = tts_uv + 0.30 * delta_sm
                else:
                    u_cand = tts_uv
                if preserve_tts_energy:
                    pre_pu = np.sum(np.exp(2.0 * tts_uv), axis=1)
                    post_pu = np.sum(np.exp(2.0 * u_cand), axis=1)
                    u_cand = u_cand + (0.5 * np.log(np.maximum(pre_pu, 1e-18) / np.maximum(post_pu, 1e-18)))[:, None]
                out.log_env[a0:b0] = np.clip(u_cand, _ENV_MIN, _ENV_MAX)
            idx += 1
            continue
        c0 = bank.candidates(q0.resolved_keys())
        a0, b0 = max(0, min(n_fr, q0.start_fr)), max(0, min(n_fr, q0.end_fr))
        if not c0 or b0 <= a0:
            idx += 1
            continue

        chain_q: list[QuerySpan] = [q0]
        chain_c: list[list[int]] = [c0]
        j = idx + 1
        while j < n_q:
            q_prev = query_spans[j - 1]
            q_cur = query_spans[j]
            if q_cur.is_unvoiced and not eff_replace_uv:
                break
            c_cur = bank.candidates(q_cur.resolved_keys())
            a_c, b_c = max(0, min(n_fr, q_cur.start_fr)), max(0, min(n_fr, q_cur.end_fr))
            if not c_cur or b_c <= a_c or q_cur.start_fr > q_prev.end_fr:
                break
            chain_q.append(q_cur)
            chain_c.append(c_cur)
            j += 1

        t_costs: list[np.ndarray] = []
        cq_list: list[np.ndarray] = []
        for q, cands in zip(chain_q, chain_c):
            a, b = max(0, min(n_fr, q.start_fr)), max(0, min(n_fr, q.end_fr))
            cq = np.median(
                log_env_to_cep(normalize_env_shared_band(out.log_env[a:b], _FREQS), n_cep=26)[:, 1 : 1 + _CMED_DIM],
                axis=0,
            )
            cq_list.append(cq)
            t_costs.append(_target_costs_for_pool(q, b - a, cq, cands, bank.records))

        win_pos = _viterbi_chain_winners(bank.records, chain_c, t_costs)
        top1_recs = [chain_c[t][win_pos[t]] for t in range(len(chain_q))]

        for pos, (q, cands, tc, wp) in enumerate(zip(chain_q, chain_c, t_costs, win_pos)):
            a, b = max(0, min(n_fr, q.start_fr)), max(0, min(n_fr, q.end_fr))
            n_seg = b - a
            win_rec_idx = cands[wp]

            if k_soft <= 1 or len(cands) == 1:
                rec = bank.records[win_rec_idx]
                re = _warp_array(bank.unit_env(rec), n_seg)
                rb = _warp_array(bank.unit_bap(rec), n_seg)
            else:
                order = np.argsort(tc)[: min(int(k_soft), len(cands))]
                sel_pos = [wp] + [int(p) for p in order if int(p) != wp][: int(k_soft) - 1]
                sel_tc = tc[sel_pos]
                ws = np.exp(-1.1 * (sel_tc - np.min(sel_tc)))
                ws[0] *= 2.2
                ws /= np.sum(ws)
                warped_es = [_warp_array(bank.unit_env(bank.records[cands[p]]), n_seg) for p in sel_pos]
                re = sum(w * we for w, we in zip(ws, warped_es))
                rb = sum(w * _warp_array(bank.unit_bap(bank.records[cands[p]]), n_seg) for w, p in zip(ws, sel_pos))
                if not q.is_unvoiced:
                    q8_ref = float(
                        sum(
                            w * np.median(np.linalg.norm(log_env_to_cep(we, n_cep=26)[:, 8:24], axis=1))
                            for w, we in zip(ws, warped_es)
                        )
                    )
                    re = _restore_ksoft_q8(re, min(11.6, q8_ref), max_ratio=1.12)

            lifter_n = unvoiced_cep_lifter if q.is_unvoiced else voiced_cep_lifter
            re = _cepstral_lifter_env(re, lifter_n)

            if preserve_tts_energy:
                pre_p = np.sum(np.exp(2.0 * out.log_env[a:b]), axis=1)
                post_p = np.sum(np.exp(2.0 * re), axis=1)
                re = re + (0.5 * np.log(np.maximum(pre_p, 1e-18) / np.maximum(post_p, 1e-18)))[:, None]

            if q.is_unvoiced:
                out.log_env[a:b] = np.clip(0.35 * out.log_env[a:b] + 0.65 * re, _ENV_MIN, _ENV_MAX)
            else:
                # Gently tame excess >5.8 kHz voiced harmonic spikes back toward TTS to prevent click_gt8
                re = (1.0 - _VOICED_HF_TAPER[None, :]) * re + _VOICED_HF_TAPER[None, :] * np.minimum(
                    re, out.log_env[a:b] + 0.18
                )
                rec_win = bank.records[win_rec_idx]
                alpha = 1.0
                if max_cep_dist is not None:
                    d_ac = float(np.linalg.norm(cq_list[pos] - rec_win.c_med))
                    if d_ac > max_cep_dist:
                        alpha = min(alpha, float(np.clip(1.0 - (d_ac - max_cep_dist) / 4.0, 0.45, 1.0)))
                if max_dur_stretch is not None:
                    stretch = max(
                        float(n_seg) / max(1.0, float(rec_win.env_len)),
                        float(rec_win.env_len) / max(1.0, float(n_seg)),
                    )
                    if stretch > max_dur_stretch:
                        alpha = min(alpha, float(np.clip(1.0 - (stretch - max_dur_stretch) / 0.9, 0.45, 1.0)))
                out.log_env[a:b] = np.clip((1.0 - alpha) * out.log_env[a:b] + alpha * re, _ENV_MIN, _ENV_MAX)
                if not rec_win.is_unvoiced and bap_blend > 0.0:
                    w_b = float(np.clip(bap_blend, 0.0, 1.0))
                    b_new = (1.0 - w_b) * out.bap[a:b] + w_b * rb
                    # Never lower V7/V10's low-band anti-buzz BAP0 floor.
                    b_new[:, 0] = np.maximum(b_new[:, 0], out.bap[a:b, 0])
                    out.bap[a:b] = np.clip(b_new, 0.005, 0.985)

            covered_units += 1
            covered_frames += n_seg
            if pos > 0:
                total_joins += 1
                prev_r = bank.records[top1_recs[pos - 1]]
                cur_r = bank.records[top1_recs[pos]]
                is_diphone = cur_r.utt_idx == prev_r.utt_idx and cur_r.span_idx == prev_r.span_idx + 1
                if is_diphone:
                    diphone_joins += 1
                else:
                    prev_len = max(0, min(n_fr, chain_q[pos - 1].end_fr) - max(0, chain_q[pos - 1].start_fr))
                    if prev_len >= 2 and n_seg >= 2 and a > 0 and out.voiced[a - 1] == out.voiced[a]:
                        seam_bounds.append((a, prev_len, n_seg))
        idx = j

    if seam_smooth:
        for a_b, prev_len, cur_len in seam_bounds:
            l1, r1 = out.log_env[a_b - 1].copy(), out.log_env[a_b].copy()
            out.log_env[a_b - 1] = 0.68 * l1 + 0.32 * r1
            out.log_env[a_b] = 0.32 * l1 + 0.68 * r1
            if prev_len >= 3 and cur_len >= 3 and a_b >= 2 and a_b + 1 < n_fr:
                l2, r2 = out.log_env[a_b - 2].copy(), out.log_env[a_b + 1].copy()
                out.log_env[a_b - 2] = 0.87 * l2 + 0.13 * r2
                out.log_env[a_b + 1] = 0.13 * l2 + 0.87 * r2

    v_mask = out.voiced & (out.f0_hz > 40.0)
    if voiced_smooth_w > 0.0:
        out.log_env = np.clip(_smooth_masked_runs(out.log_env, v_mask, voiced_smooth_w), _ENV_MIN, _ENV_MAX)
    out.bap = np.clip(_smooth_masked_runs(out.bap, v_mask, 0.20), 0.005, 0.985)

    cov_ratio = float(covered_frames / max(1, eligible_speech_fr))
    return out, {
        "covered_units": covered_units,
        "total_units": n_q,
        "covered_frames": covered_frames,
        "total_speech_frames": total_speech_fr,
        "eligible_speech_frames": eligible_speech_fr,
        "coverage_ratio": round(cov_ratio, 4),
        "diphone_joins": diphone_joins,
        "total_joins": total_joins,
        "k_soft": int(k_soft),
    }


__all__ = [
    "QuerySpan",
    "UnitRecord",
    "UnitSelectionVoiceBank",
    "apply_unit_selection_to_control",
    "build_bank_from_manifest",
    "build_en_unit_bank",
    "build_zh_unit_bank",
    "dtw_align_real_to_tts",
    "en_plans_to_query_spans",
    "plan_en_spans_and_control",
    "plan_zh_spans_and_control",
    "zh_spans_to_query_spans",
]
