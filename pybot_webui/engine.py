"""Physical voice parameter transforms, synthesis engine, and WAV export manager."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
import io
import json
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid
import wave

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx.acoustics.knowledge_stage2 import AcousticKnowledgeStage2
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import (
    STAGE5_KNOWLEDGE_PATH,
    AcousticKnowledgeStage5,
)
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    DEFAULT_UV_LEVEL_BOOST_DB_S7,
    STAGE7_KNOWLEDGE_PATH,
    STAGE7_MALE_KNOWLEDGE_PATH,
    AcousticKnowledgeStage7,
)
from exp_20_pybot_larynx.arbiter import Arbiter, SyllableSpan
from exp_20_pybot_larynx.crossling import get_en_articulation_table, get_speaker_donor_bank
from exp_20_pybot_larynx.crossling.en_frontend_v2 import load_cmudict
from exp_20_pybot_larynx.crossling.en_stage10_renderer import (
    PROSODY_EN_STAGE10_PATH,
    is_stage10_en_ready,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge
from exp_20_pybot_larynx.clone import (
    VoiceCloneProfile,
    apply_clone_to_control,
    decode_wav_bytes_to_24k_mono,
    extract_clone_profile,
    load_base_male_speaker_profile,
    load_base_speaker_profile,
    load_en_source_profile,
)
from exp_20_pybot_larynx.clone.profile import (
    load_voiced_pool,
    save_voiced_pool,
    voiced_pool_path_for,
)
from exp_20_pybot_larynx.clone.zh_p7_runtime import (
    enroll_zh_p7_speaker,
    is_zh_p7_ready,
    load_zh_p7_sidecar,
    p7_sidecar_path_for,
    save_zh_p7_sidecar,
)
from exp_20_pybot_larynx.clone.zh_output_calibration import ZhOutputCalibrator
from exp_20_pybot_larynx.larynx.synth import LarynxControl, synthesize_larynx
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.larynx.timbre_synth import (
    TimbreSynthParams,
    apply_timbre_synth,
    extract_spectral_profile_preview,
)
from exp_20_pybot_larynx.rules import default_stage0_rules, default_stage5_rules
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15
from pybot_webui import DEFAULT_SAVE_DIR, HOP, N_BINS, N_FFT, SR
from pybot_webui.crossling import EnglishPhoneSpan, build_utterance_control, soften_mixed_onset_levels
from pybot_webui.presets import (
    BASE_VOICE_POLICY_CHOICES,
    BASE_VOICE_POLICY_METADATA,
    CLONE_DEFAULT_PRESET,
    CLONE_PRESET_CHOICES,
    CLONE_PRESET_METADATA,
    EMOTION_METADATA,
    INLINE_TAG_CHIPS,
    KNOB_SCHEMA,
    PRESET_MAP,
    QUALITY_TIER_CHOICES,
    QUALITY_TIER_METADATA,
    RULE_METADATA,
    RULE_NAMES,
    SYNTH_KNOB_SCHEMA,
    TIMBRE_PATCHES,
    VOICE_PRESETS,
    VoiceParams,
)
from pybot_webui.splitter import detect_lang_tag

logger = logging.getLogger(__name__)

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_NYQ = 0.5 * SR
_VTLN_PIVOT_HZ = 7500.0
_BREATH_BAND_WEIGHTS = np.array([0.55, 0.85, 1.00, 1.00, 0.90, 0.80], dtype=np.float64)
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\s]+')
DEFAULT_CLONE_DIR = Path(__file__).resolve().parent / "clone_profiles"
NATIVE_ZH_MALE_CAL_PATH = (
    Path(__file__).resolve().parents[1]
    / "exp_20_pybot_larynx"
    / "acoustics"
    / "native_zh_male_calibration.npz"
)
_SAFE_PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _probe_hq_packs_status(
    hq_packs_dir: Path | None = None,
    expert_path: Path | None = None,
) -> dict[str, Any]:
    """Probe M11 4-register Stage-17 packs and M12 local expert availability gracefully."""
    from exp_20_pybot_larynx.clone.local_expert_field import _HQ_EXPERT_PATH
    from exp_20_pybot_larynx.multilingual.base_selector import (
        HQ_PACKS_DIR,
        ZHEN_REGISTER_BASE_IDS,
    )

    packs_dir = Path(hq_packs_dir) if hq_packs_dir is not None else HQ_PACKS_DIR
    exp_file = Path(expert_path) if expert_path is not None else _HQ_EXPERT_PATH

    registers_present: list[str] = []
    if packs_dir.is_dir():
        for reg_id in ZHEN_REGISTER_BASE_IDS:
            s17 = packs_dir / f"knowledge_{reg_id}_stage17.npz"
            alt = packs_dir / f"{reg_id}.npz"
            if s17.is_file() or alt.is_file():
                registers_present.append(reg_id)

    local_experts_ready = False
    local_experts_count = 0
    local_expert_donors = 0
    if exp_file.is_file():
        local_experts_ready = True
        try:
            with np.load(exp_file, allow_pickle=False) as d:
                if "donor_ids" in d:
                    local_expert_donors = int(len(d["donor_ids"]))
                if "cfg_ints" in d and len(d["cfg_ints"]) >= 1:
                    local_experts_count = int(d["cfg_ints"][0])
        except Exception:
            local_experts_ready = False

    return {
        "packs_dir_exists": bool(packs_dir.is_dir()),
        "local_experts_ready": bool(local_experts_ready),
        "local_experts_count": int(local_experts_count),
        "local_expert_donors": int(local_expert_donors),
        "registers_total": int(len(ZHEN_REGISTER_BASE_IDS)),
        "registers_ready": int(len(registers_present)),
        "registers": registers_present,
        "multiregister_ready": bool(len(registers_present) > 0),
    }


def _warp_log_env(log_env: np.ndarray, mask: np.ndarray, vtln_scale: float) -> None:
    """Apply vectorized piecewise-linear VTLN spectral envelope warping in-place."""
    if not np.any(mask) or abs(vtln_scale - 1.0) < 1e-4:
        return
    scale = max(0.75, min(1.30, float(vtln_scale)))
    if scale <= 1.0:
        f_out_mid = _VTLN_PIVOT_HZ * scale
        f_src_mid = _VTLN_PIVOT_HZ
    else:
        f_out_mid = _VTLN_PIVOT_HZ
        f_src_mid = _VTLN_PIVOT_HZ / scale

    f_src = np.interp(
        _FREQS,
        (0.0, f_out_mid, _NYQ),
        (0.0, f_src_mid, _NYQ),
    )
    bin_pos = np.clip(f_src * (N_FFT / SR), 0.0, float(N_BINS - 1))
    i0 = np.floor(bin_pos).astype(np.intp)
    i1 = np.minimum(N_BINS - 1, i0 + 1)
    alpha = (bin_pos - i0)[None, :]
    sub = log_env[mask]
    log_env[mask] = (1.0 - alpha) * sub[:, i0] + alpha * sub[:, i1]


def apply_voice_params(ctrl: LarynxControl, params: VoiceParams, seed: int) -> LarynxControl:
    """Apply physical vocal-tract, F0, glottal LF, breathiness, tilt, and aging transforms."""
    out = ctrl.copy()
    n_fr = len(out.f0_hz)
    if n_fr == 0:
        return out

    v_mask = out.voiced & (out.f0_hz > 40.0)
    if np.any(v_mask):
        log_f0 = np.log2(out.f0_hz[v_mask])
        med_log = float(np.median(log_f0))
        shifted_log = (
            med_log
            + float(params.pitch_range) * (log_f0 - med_log)
            + (float(params.pitch_shift_st) / 12.0)
        )
        out.f0_hz[v_mask] = np.clip(2.0 ** shifted_log, 55.0, 520.0)

    # VTLN vocal-tract warping (softened on unvoiced frames to keep sibilants crisp)
    vtln = float(params.vtln_scale)
    if abs(vtln - 1.0) >= 1e-4:
        _warp_log_env(out.log_env, v_mask, vtln)
        uv_scale = 1.0 + 0.45 * (vtln - 1.0)
        _warp_log_env(out.log_env, ~v_mask, uv_scale)

    # Glottal LF waveshape parameter rd
    if out.rd is not None and abs(float(params.rd_offset)) >= 1e-4:
        out.rd = np.clip(out.rd + float(params.rd_offset), 0.50, 2.20)

    # Voiced breathiness (BAP shift)
    breath = float(params.breathiness)
    if abs(breath) >= 1e-4 and np.any(v_mask):
        out.bap[v_mask] = np.clip(
            out.bap[v_mask] + breath * _BREATH_BAND_WEIGHTS[None, :],
            0.005,
            0.995,
        )

    # Spectral tilt modulation
    tilt = float(params.tilt_db_per_oct)
    if abs(tilt) >= 1e-4 and out.glottal_tilt_db_per_oct is not None:
        out.glottal_tilt_db_per_oct = np.clip(
            out.glottal_tilt_db_per_oct + tilt,
            -8.0,
            8.0,
        )

    # Aging / hoarseness (jitter, shimmer, subtle 4.8 Hz tremor, low-band roughness)
    hoarse = max(0.0, min(1.0, float(params.hoarseness)))
    if hoarse >= 1e-4:
        if out.jitter_frac is not None:
            out.jitter_frac = np.clip(out.jitter_frac + 0.018 * hoarse, 0.0, 0.03)
        if out.shimmer_frac is not None:
            out.shimmer_frac = np.clip(out.shimmer_frac + 0.070 * hoarse, 0.0, 0.12)
        if hoarse > 0.15 and np.any(v_mask):
            rng = np.random.default_rng(int(seed) + 7919)
            phi0 = float(rng.uniform(0.0, math.tau))
            t_fr = np.arange(n_fr, dtype=np.float64) * (HOP / SR)
            tremor_st = (0.26 * hoarse) * np.sin(math.tau * 4.8 * t_fr + phi0)
            out.f0_hz[v_mask] = np.clip(
                out.f0_hz[v_mask] * (2.0 ** (tremor_st[v_mask] / 12.0)),
                55.0,
                520.0,
            )
            out.bap[v_mask, :3] = np.clip(out.bap[v_mask, :3] + 0.08 * hoarse, 0.005, 0.995)

    return out


def normalize_audio(y: np.ndarray, target_dbfs: float = -18.0, max_peak: float = 0.95) -> np.ndarray:
    """Normalize active speech RMS to target_dbfs with soft peak cap."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-9:
        return np.zeros_like(arr)
    act = arr[np.abs(arr) > 0.01 * peak]
    rms = float(np.sqrt(np.mean(act * act))) if act.size else float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-12:
        return arr.copy()
    gain = (10.0 ** (float(target_dbfs) / 20.0)) / rms
    scaled = arr * gain
    new_peak = float(np.max(np.abs(scaled)))
    if new_peak > max_peak:
        scaled = scaled * (max_peak / new_peak)
    return scaled


def encode_wav_bytes(samples: np.ndarray, sr: int = SR) -> bytes:
    """Encode float64 [-1, 1] mono audio into 16-bit PCM WAV bytes."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    pcm = np.round(np.clip(arr, -0.9999, 0.9999) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def sanitize_filename_stem(text: str, max_len: int = 24) -> str:
    """Build a Windows-safe filename stem from utterance text."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", text.strip()).strip("._")
    if not cleaned:
        cleaned = "clip"
    return cleaned[:max_len].rstrip("._") or "clip"


def _unique_wav_path(directory: Path, base_stem: str) -> Path:
    candidate = directory / f"{base_stem}.wav"
    if not candidate.exists():
        return candidate
    idx = 2
    while True:
        cand = directory / f"{base_stem}_{idx}.wav"
        if not cand.exists():
            return cand
        idx += 1


@dataclass
class ClipRecord:
    """Synthesized clip metadata + audio payload."""

    clip_id: str
    text: str
    normalized_text: str
    lang_tag: str
    params: dict[str, Any]
    preset_name: str
    samples: np.ndarray
    wav_bytes: bytes
    duration_s: float
    rtf: float
    f0_median_hz: float
    n_zh: int
    n_en: int
    version: int = 1
    saved_path: str | None = None
    created_at: str = ""
    detected_emotions: list[str] = field(default_factory=list)
    spectral_preview: dict[str, Any] = field(default_factory=dict)
    base_id: str | None = None
    base_fallback_reason: str | None = None
    quality_tier: str | None = None
    quality_tier_forced: str | None = None
    deep_habit: bool = False
    clone_bank: str | None = None
    clone_preset: str | None = None
    clone_stage: str | None = None

    @property
    def zh_p7_bank(self) -> str | None:
        """Backward-compatible alias for `clone_bank`."""
        return self.clone_bank

    @property
    def zh_p7_preset(self) -> str | None:
        """Backward-compatible alias for `clone_preset`."""
        return self.clone_preset

    def to_meta_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metadata (excluding raw audio buffers)."""
        return {
            "clip_id": self.clip_id,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "lang_tag": self.lang_tag,
            "params": self.params,
            "preset_name": self.preset_name,
            "duration_s": round(self.duration_s, 3),
            "rtf": round(self.rtf, 4),
            "f0_median_hz": round(self.f0_median_hz, 1),
            "n_zh": self.n_zh,
            "n_en": self.n_en,
            "version": self.version,
            "audio_url": f"/api/audio/{self.clip_id}.wav?v={self.version}",
            "saved_path": self.saved_path,
            "created_at": self.created_at,
            "detected_emotions": self.detected_emotions,
            "spectral_preview": self.spectral_preview,
            "base_id": self.base_id,
            "base_fallback_reason": self.base_fallback_reason,
            "quality_tier": self.quality_tier,
            "quality_tier_forced": self.quality_tier_forced,
            "deep_habit": self.deep_habit,
            "clone_bank": self.clone_bank,
            "clone_preset": self.clone_preset,
            "clone_stage": self.clone_stage,
            "zh_p7_bank": self.clone_bank,
            "zh_p7_preset": self.clone_preset,
        }


class LarynxStudioEngine:
    """Thread-safe PyBot-Larynx Stage 4 synthesis engine with in-memory clip management."""

    def _render_larynx_v2(self, control: LarynxControl, **kwargs: Any) -> np.ndarray:
        """Render a Stage 7 control trajectory with the resolved Studio settings."""
        return synthesize_larynx_v2(control, **kwargs)

    def __init__(
        self,
        *,
        max_clips: int = 500,
        default_save_dir: Path | str | None = None,
        clone_dir: Path | str | None = None,
    ) -> None:
        self.max_clips = max(20, int(max_clips))
        self.default_save_dir = Path(default_save_dir) if default_save_dir else DEFAULT_SAVE_DIR
        self._clone_dir = Path(clone_dir) if clone_dir else DEFAULT_CLONE_DIR

        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._clips_lock = threading.Lock()
        self._clone_lock = threading.Lock()
        self._clips: OrderedDict[str, ClipRecord] = OrderedDict()
        self._clone_profiles: OrderedDict[str, VoiceCloneProfile] = OrderedDict()

        self._ready = False
        self._loading = False
        self._loading_error: str | None = None
        self._clone_last_error: str | None = None
        self._kb: AcousticKnowledgeStage2 | AcousticKnowledgeStage5 | AcousticKnowledgeStage7 | None = None
        self._coh_phasor: np.ndarray | None = None
        self._kb_male: AcousticKnowledgeStage7 | None = None
        self._base_profile_male: VoiceCloneProfile | None = None
        self._coh_phasor_male: np.ndarray | None = None
        self._arbiter: Arbiter | None = None
        self._all_rules: dict[str, Any] = {}
        self._base_profile: VoiceCloneProfile | None = None
        self._en_source_profile: VoiceCloneProfile | None = None
        self._zh_calibrators: dict[str, ZhOutputCalibrator | None] = {}

    def clear_zh_calibrator_cache(self) -> None:
        """Clear cached Mandarin output-calibration models."""
        with self._clone_lock:
            self._zh_calibrators.clear()

    def _resolve_zh_calibrator(
        self,
        *,
        active_kb: AcousticKnowledgeStage2 | AcousticKnowledgeStage5 | AcousticKnowledgeStage7,
        tgt_prof: VoiceCloneProfile | None,
        clone_ceiling: str | None,
    ) -> ZhOutputCalibrator | None:
        """Disable automatic disk-based L2 Ridge calibration (caused B2 formant blur).

        Explicit `zh_calibrator` passed to `synthesize_segment(..., apply_zh_calibration=True)`
        is still honored for testing/experimentation.
        """
        return None

    def start_loading_async(self) -> None:
        """Start loading knowledge base and assets in a background thread."""
        with self._load_lock:
            if self._ready or self._loading:
                return
            self._loading = True

        def _worker() -> None:
            try:
                self.ensure_ready()
            except Exception:
                pass

        t = threading.Thread(target=_worker, name="pybot-larynx-loader", daemon=True)
        t.start()

    def ensure_ready(self) -> None:
        """Synchronously load Stage 7 (or Stage 5 / Stage 4 fallback) acoustic knowledge, phasor, and rules."""
        if self._ready:
            return
        with self._load_lock:
            if self._ready:
                return
            self._loading = True
            self._loading_error = None
            try:
                if STAGE7_KNOWLEDGE_PATH.exists():
                    kb: AcousticKnowledgeStage2 | AcousticKnowledgeStage5 | AcousticKnowledgeStage7 = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
                    rules_list = default_stage5_rules()
                elif STAGE5_KNOWLEDGE_PATH.exists():
                    kb = AcousticKnowledgeStage5.load(STAGE5_KNOWLEDGE_PATH)
                    rules_list = default_stage5_rules()
                else:
                    kb = AcousticKnowledgeStage2.load()
                    rules_list = default_stage0_rules()
                assets = load_speaker_assets_v15()
                coh = np.asarray(assets["glottal_bank"].coherent_phasor, dtype=np.complex128)
                arb = Arbiter()
                rules_map = {getattr(r, "name", r.__class__.__name__): r for r in rules_list}
                get_speaker_donor_bank(kb)
                get_en_articulation_table()
                load_cmudict()
                get_en_stage10_knowledge()
                if PROSODY_EN_STAGE10_PATH.exists():
                    try:
                        from exp_20_pybot_larynx.crossling.en_prosody_stage10 import get_en_prosody_stage10_model

                        get_en_prosody_stage10_model()
                    except Exception:
                        pass

                # Warm up the full ZH+EN frontend (jieba/lexicons) + acoustic + larynx pipeline once
                warm_vp = VoiceParams()
                warm_ctrl, _ = build_utterance_control(
                    "今天测试一下电子声带和 Hello World，二零二六年一切顺利。",
                    "warmup",
                    kb,
                    arb,
                    rules_list,
                    warm_vp,
                )
                warm_mod = apply_voice_params(warm_ctrl, warm_vp, warm_vp.seed)
                if isinstance(kb, AcousticKnowledgeStage7):
                    synthesize_larynx_v2(
                        warm_mod,
                        glottal_mode="dynamic_coherent",
                        coherent_phasor=coh,
                        uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                        seed=warm_vp.seed,
                    )
                else:
                    synthesize_larynx(
                        warm_mod,
                        glottal_mode="parametric_lf",
                        coherent_phasor=coh,
                        seed=warm_vp.seed,
                    )

                self._kb = kb
                self._coh_phasor = coh
                self._arbiter = arb
                self._all_rules = rules_map
                base_prof = load_base_speaker_profile()
                self._base_profile = base_prof
                self._en_source_profile = load_en_source_profile()
                if STAGE7_MALE_KNOWLEDGE_PATH.exists():
                    try:
                        male_prof = load_base_male_speaker_profile()
                        if male_prof is not None:
                            self._kb_male = AcousticKnowledgeStage7.load(STAGE7_MALE_KNOWLEDGE_PATH)
                            self._base_profile_male = male_prof
                            self._coh_phasor_male = male_prof.reconstruct_coherent_phasor()
                    except Exception:
                        self._kb_male = None
                        self._base_profile_male = None
                        self._coh_phasor_male = None
                self._load_saved_clone_profiles()
                self._ready = True
            except Exception as exc:
                self._loading_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self._loading = False

    def _load_saved_clone_profiles(self) -> None:
        """Load persisted JSON voice clone profiles from disk (best-effort)."""
        if not self._clone_dir.exists():
            return
        loaded: list[VoiceCloneProfile] = []
        for path in sorted(self._clone_dir.glob("*.json")):
            try:
                raw = path.read_text(encoding="utf-8")
                prof = VoiceCloneProfile.from_json(raw)
                prof.voiced_pool = load_voiced_pool(voiced_pool_path_for(path))
                prof.p7_data = load_zh_p7_sidecar(p7_sidecar_path_for(path), prof)
                loaded.append(prof)
            except Exception as exc:
                logger.warning("Failed to load clone profile %s: %s: %s", path.name, type(exc).__name__, exc)
                self._clone_last_error = f"load:{path.name}: {type(exc).__name__}: {exc}"
                continue
        with self._clone_lock:
            for prof in loaded:
                self._clone_profiles[prof.profile_id] = prof

    def list_clone_profiles(self) -> list[dict[str, Any]]:
        """Return summary dicts for all loaded voice clone profiles."""
        with self._clone_lock:
            return [p.summary_dict() for p in self._clone_profiles.values()]

    def get_clone_profile(self, profile_id: str | None) -> VoiceCloneProfile | None:
        """Fetch a loaded voice clone profile by ID."""
        if not profile_id:
            return None
        with self._clone_lock:
            return self._clone_profiles.get(str(profile_id))

    def extract_and_save_clone_profile(
        self,
        name: str,
        wav_bytes_list: list[bytes],
        *,
        save_to_disk: bool = True,
        profile_id: str | None = None,
    ) -> VoiceCloneProfile:
        """Extract a voice clone profile from WAV payloads and optionally persist to JSON."""
        self.ensure_ready()
        if not wav_bytes_list:
            raise ValueError("请提供至少一段参考 WAV 音频。")
        if profile_id is not None:
            pid_clean = str(profile_id).strip()
            if not _SAFE_PROFILE_ID_RE.match(pid_clean):
                raise ValueError(f"非法的 profile_id: {profile_id}")
            profile_id = pid_clean

        waves: list[np.ndarray] = []
        orig_srs: list[int] = []
        for blob in wav_bytes_list:
            w, info = decode_wav_bytes_to_24k_mono(blob)
            waves.append(w)
            orig_srs.append(int(info.get("orig_sr", SR)))

        clean_name = str(name or "自定义音色").strip() or "自定义音色"
        prof = extract_clone_profile(
            waves,
            name=clean_name,
            profile_id=profile_id,
            orig_sr_hint=min(orig_srs) if orig_srs else SR,
        )
        self._clone_last_error = None
        if is_zh_p7_ready():
            try:
                prof.p7_data = enroll_zh_p7_speaker(waves, prof)
            except Exception as exc:
                logger.warning("Stage P7/P8 clone enrollment failed for %s: %s: %s", prof.profile_id, type(exc).__name__, exc)
                self._clone_last_error = f"enroll:{prof.profile_id}: {type(exc).__name__}: {exc}"
                prof.p7_data = None

        if save_to_disk:
            if not _SAFE_PROFILE_ID_RE.match(prof.profile_id):
                raise ValueError(f"生成的 profile_id 不安全: {prof.profile_id}")
            self._clone_dir.mkdir(parents=True, exist_ok=True)
            out_path = (self._clone_dir / f"{prof.profile_id}.json").resolve()
            if out_path.parent != self._clone_dir.resolve():
                raise ValueError("非法的保存路径")
            out_path.write_text(prof.to_json(), encoding="utf-8")
            pool_path = voiced_pool_path_for(out_path)
            if prof.voiced_pool is not None:
                save_voiced_pool(pool_path, prof.voiced_pool)
            elif pool_path.exists():
                pool_path.unlink()
            p7_path = p7_sidecar_path_for(out_path)
            if prof.p7_data is not None:
                save_zh_p7_sidecar(p7_path, prof.p7_data)
            elif p7_path.exists():
                p7_path.unlink()

        with self._clone_lock:
            self._clone_profiles[prof.profile_id] = prof
            self._clone_profiles.move_to_end(prof.profile_id)
            self._zh_calibrators.pop(f"clone:{prof.profile_id}", None)

        return prof

    def delete_clone_profile(self, profile_id: str) -> bool:
        """Delete a voice clone profile from memory and disk."""
        pid = str(profile_id or "").strip()
        if not pid:
            return False
        with self._clone_lock:
            removed = self._clone_profiles.pop(pid, None) is not None
            self._zh_calibrators.pop(f"clone:{pid}", None)
        if _SAFE_PROFILE_ID_RE.match(pid) and self._clone_dir.exists():
            cand = (self._clone_dir / f"{pid}.json").resolve()
            if cand.parent == self._clone_dir.resolve() and cand.exists():
                cand.unlink()
                removed = True
            cand_pool = voiced_pool_path_for(cand).resolve()
            if cand_pool.parent == self._clone_dir.resolve() and cand_pool.exists():
                cand_pool.unlink()
            cand_p7 = p7_sidecar_path_for(cand).resolve()
            if cand_p7.parent == self._clone_dir.resolve() and cand_p7.exists():
                cand_p7.unlink()
        return removed

    def status_dict(self) -> dict[str, Any]:
        """Return engine readiness, presets, knob schema, emotion & synth metadata."""
        from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import SF_NATIVE_KB_PATH

        return {
            "ready": self._ready,
            "loading": self._loading,
            "loading_error": self._loading_error,
            "engine_stage": "stage8" if isinstance(self._kb, AcousticKnowledgeStage7) else ("stage5" if isinstance(self._kb, AcousticKnowledgeStage5) else "stage4"),
            "crossling_engine": "stage9_donor_transfer",
            "multilingual_s13_ready": bool(SF_NATIVE_KB_PATH.is_file()),
            "clone_ready": bool(is_zh_p7_ready()),
            "clone_default_preset": CLONE_DEFAULT_PRESET,
            "clone_presets": list(CLONE_PRESET_CHOICES),
            "clone_preset_metadata": CLONE_PRESET_METADATA,
            "clone_last_error": self._clone_last_error,
            "zh_p7_ready": bool(is_zh_p7_ready()),
            "zh_p7_presets": list(CLONE_PRESET_CHOICES),
            "zh_p7_preset_metadata": CLONE_PRESET_METADATA,
            "engine_modes": ["studio", "multilingual_s13"],
            "primary_langs": ["auto", "zh", "en", "ja", "ko"],
            "quality_tiers": list(QUALITY_TIER_CHOICES),
            "quality_tier_metadata": QUALITY_TIER_METADATA,
            "base_voice_policies": list(BASE_VOICE_POLICY_CHOICES),
            "base_voice_policy_metadata": BASE_VOICE_POLICY_METADATA,
            "hq_packs": _probe_hq_packs_status(),
            "en_articulation_loaded": bool(get_en_articulation_table() is not None),
            "en_stage10_loaded": bool(is_stage10_en_ready()),
            "default_save_dir": str(self.default_save_dir),
            "presets": VOICE_PRESETS,
            "knobs": KNOB_SCHEMA,
            "synth_knobs": SYNTH_KNOB_SCHEMA,
            "timbre_patches": TIMBRE_PATCHES,
            "emotions": EMOTION_METADATA,
            "inline_tags": INLINE_TAG_CHIPS,
            "rules": RULE_METADATA,
            "clone_profiles": self.list_clone_profiles(),
            "clip_count": len(self._clips),
        }

    def synthesize_segment(
        self,
        text: str,
        params: VoiceParams | dict[str, Any] | None = None,
        *,
        clip_id: str | None = None,
        clone_ceiling: str | None = None,
        spectral_envelope_transform: Callable[[LarynxControl], np.ndarray] | None = None,
        english_phone_transform: Callable[[LarynxControl, list[EnglishPhoneSpan]], LarynxControl] | None = None,
        apply_zh_calibration: bool = True,
        zh_calibrator: ZhOutputCalibrator | None = None,
    ) -> ClipRecord:
        """Synthesize one text segment and store/update it in the in-memory clip store."""
        self.ensure_ready()
        assert self._kb is not None and self._arbiter is not None

        vp = params if isinstance(params, VoiceParams) else VoiceParams.from_dict(params)
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("合成文本不能为空")

        tgt_prof: VoiceCloneProfile | None = None
        if vp.clone_profile_id:
            tgt_prof = self.get_clone_profile(vp.clone_profile_id)
            if tgt_prof is None:
                raise ValueError(f"找不到音色模仿档案: {vp.clone_profile_id}")

        if vp.engine_mode == "multilingual_s13":
            from exp_20_pybot_larynx.multilingual.renderer import (
                DEFAULT_SEAM_PARAMS,
                register_default_frontends,
                synthesize_multilingual_native,
            )
            from exp_20_pybot_larynx.multilingual.schema import get_language_frontend

            register_default_frontends()
            synth_text = clean_text
            if vp.primary_lang != "auto" and "[lang:" not in clean_text:
                if vp.primary_lang == "ja" and get_language_frontend("ja") is None:
                    raise ValueError("日语前端尚未安装（计划在 P2 引入）")
                if vp.primary_lang == "ko" and get_language_frontend("ko") is None:
                    raise ValueError("韩语前端尚未安装（计划在 P4 引入）")
                synth_text = f"[lang:{vp.primary_lang}]{clean_text}[/lang]"

            cid = str(clip_id).strip() if clip_id else uuid.uuid4().hex[:12]
            policy_map = {
                "female_sf": "sf",
                "male_s16": "male",
                "auto": "auto",
                "auto_multiregister": "auto_multiregister",
                "bass": "bass",
                "baritone": "baritone",
                "alto": "alto",
                "bright": "bright",
            }
            mapped_base_policy = policy_map.get(vp.base_voice_policy, "auto")
            t0 = time.perf_counter()
            with self._synth_lock:
                wav_s13, mod_ctrl, meta = synthesize_multilingual_native(
                    synth_text,
                    params=vp,
                    target_profile=tgt_prof,
                    clone_strength=vp.imitation_strength,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_clone=(tgt_prof is not None),
                    base_policy=mapped_base_policy,
                    habit_strength=float(vp.habit_imitation_strength),
                    deep_habit=bool(vp.deep_habit),
                    quality_tier=str(vp.quality_tier),
                    seed=vp.seed,
                    rms_target_db=vp.target_dbfs,
                    clone_f0=bool(vp.clone_f0),
                    clone_rate=bool(vp.clone_rate),
                    clone_preset=str(vp.clone_preset),
                )
                spectral_preview = extract_spectral_profile_preview(mod_ctrl, max_frames=16)
            elapsed = time.perf_counter() - t0
            wav_norm = normalize_audio(wav_s13, target_dbfs=vp.target_dbfs, max_peak=0.95)
            wav_bytes = encode_wav_bytes(wav_norm, sr=SR)
            dur_s = len(wav_norm) / float(SR)
            rtf = elapsed / max(1e-6, dur_s)
            v_mask = mod_ctrl.voiced & (mod_ctrl.f0_hz > 40.0)
            f0_med = float(np.median(mod_ctrl.f0_hz[v_mask])) if np.any(v_mask) else 0.0
            preset_info = PRESET_MAP.get(vp.preset_id)
            preset_name = f"模仿:{tgt_prof.name}" if tgt_prof is not None else (preset_info["name"] if preset_info else vp.preset_id)
            n_by_lang = meta.get("n_phones_by_lang", {}) or {}
            applied_base_id = str(meta.get("base_id") or mapped_base_policy)
            applied_quality_tier = str(meta.get("quality_tier") or vp.quality_tier)
            applied_deep_habit = bool(meta.get("deep_habit", False))
            with self._clips_lock:
                old = self._clips.get(cid)
                version = (old.version + 1) if old is not None else 1
                rec = ClipRecord(
                    clip_id=cid,
                    text=clean_text,
                    normalized_text=clean_text,
                    lang_tag=detect_lang_tag(clean_text),
                    params=vp.to_dict(),
                    preset_name=preset_name,
                    samples=wav_norm,
                    wav_bytes=wav_bytes,
                    duration_s=dur_s,
                    rtf=rtf,
                    f0_median_hz=f0_med,
                    n_zh=int(n_by_lang.get("zh", 0)),
                    n_en=int(n_by_lang.get("en", 0)),
                    version=version,
                    saved_path=None,
                    created_at=datetime.now().strftime("%H:%M:%S"),
                    detected_emotions=list(meta.get("detected_emotions", ["neutral"])),
                    spectral_preview=spectral_preview,
                    base_id=applied_base_id,
                    base_fallback_reason=meta.get("base_fallback_reason"),
                    quality_tier=applied_quality_tier,
                    quality_tier_forced=meta.get("quality_tier_forced"),
                    deep_habit=applied_deep_habit,
                    clone_bank=meta.get("clone_bank") or meta.get("zh_p7_bank"),
                    clone_preset=meta.get("clone_preset") or meta.get("zh_p7_preset"),
                    clone_stage=meta.get("clone_stage"),
                )
                if cid in self._clips:
                    self._clips.move_to_end(cid)
                self._clips[cid] = rec
                while len(self._clips) > self.max_clips:
                    self._clips.popitem(last=False)
            return rec

        use_native_en_clone = bool(
            tgt_prof is not None
            and self._en_source_profile is not None
            and clone_ceiling not in ("baseline", "v8")
        )
        is_pure_en_text = detect_lang_tag(clean_text) == "en"
        use_zh_male_base = bool(
            tgt_prof is not None
            and not (is_pure_en_text and use_native_en_clone)
            and self._kb_male is not None
            and self._base_profile_male is not None
            and clone_ceiling not in ("baseline", "v8")
            and float(tgt_prof.f0_median_hz) < 175.0
        )
        active_kb = self._kb_male if use_zh_male_base else self._kb
        zh_src_prof = self._base_profile_male if use_zh_male_base else self._base_profile
        zh_base_ph = (
            self._coh_phasor_male
            if (use_zh_male_base and self._coh_phasor_male is not None)
            else self._coh_phasor
        )
        assert active_kb is not None

        vp_for_ctrl = vp
        if tgt_prof is not None and vp.clone_rate and zh_src_prof is not None:
            rate_ref_prof = (
                self._en_source_profile
                if (is_pure_en_text and use_native_en_clone and self._en_source_profile is not None)
                else zh_src_prof
            )
            rate_ratio = float(
                np.clip(
                    tgt_prof.syllable_rate_hz / max(1.0, rate_ref_prof.syllable_rate_hz),
                    0.80,
                    1.25,
                )
            )
            eff_speed = float(np.clip(vp.speed * rate_ratio, 0.60, 1.60))
            base_pause = max(40.0, float(getattr(rate_ref_prof, "mean_pause_ms", 120.0) or 120.0))
            tgt_pause = float(getattr(tgt_prof, "mean_pause_ms", base_pause) or base_pause)
            pause_ratio = float(np.clip(tgt_pause / base_pause, 0.72, 1.45)) if tgt_pause > 10.0 else 1.0
            eff_pause = float(np.clip(vp.pause_scale * pause_ratio, 0.60, 1.80))
            vp_for_ctrl = replace(vp, speed=eff_speed, pause_scale=eff_pause)

        if (
            tgt_prof is not None
            and zh_src_prof is not None
            and not (is_pure_en_text and use_native_en_clone)
            and float(tgt_prof.f0_median_hz) < 165.0
            and float(zh_src_prof.f0_median_hz) > 210.0
            and vp_for_ctrl.emotion_mode == "auto"
            and vp_for_ctrl.emotion_intensity > 0.45
        ):
            vp_for_ctrl = replace(vp_for_ctrl, emotion_intensity=0.45)

        active_rules = [
            self._all_rules[name]
            for name in RULE_NAMES
            if vp.rules_enabled.get(name, True) and name in self._all_rules
        ]

        cid = str(clip_id).strip() if clip_id else uuid.uuid4().hex[:12]
        t0 = time.perf_counter()

        with self._synth_lock:
            phone_spans = [] if english_phone_transform is not None else None
            zh_spans: list[SyllableSpan] = []
            base_ctrl, meta = build_utterance_control(
                clean_text,
                cid,
                active_kb,
                self._arbiter,
                active_rules,
                vp_for_ctrl,
                project_pure_en_to_zh=not use_native_en_clone,
                clone_target_profile=tgt_prof if use_native_en_clone else None,
                phone_spans=phone_spans,
                zh_spans=zh_spans,
            )
            eff_phasor = zh_base_ph
            clone_diag: dict[str, Any] = {}
            if tgt_prof is not None and zh_src_prof is not None:
                if use_native_en_clone and meta.get("en_native_source"):
                    d_prof = meta.get("en_donor_source_profile")
                    d_ph = meta.get("en_donor_phasor")
                    src_prof = d_prof if d_prof is not None else self._en_source_profile
                    base_ph = d_ph if d_ph is not None else self._coh_phasor
                else:
                    src_prof = zh_src_prof
                    base_ph = zh_base_ph
                cloned_ctrl, eff_phasor, clone_diag = apply_clone_to_control(
                    base_ctrl,
                    src_prof,
                    tgt_prof,
                    strength=vp.imitation_strength,
                    clone_f0=vp.clone_f0,
                    clone_glottal=True,
                    base_coherent_phasor=base_ph,
                    ceiling=clone_ceiling,
                )
            else:
                cloned_ctrl = base_ctrl
            mod_ctrl = apply_voice_params(cloned_ctrl, vp, vp.seed)
            synth_params = TimbreSynthParams.from_dict(vp.to_dict())
            mod_ctrl, synth_info = apply_timbre_synth(mod_ctrl, synth_params, seed=vp.seed)
            if apply_zh_calibration and zh_spans:
                resolved_cal = (
                    zh_calibrator
                    if zh_calibrator is not None
                    else self._resolve_zh_calibrator(
                        active_kb=active_kb, tgt_prof=tgt_prof, clone_ceiling=clone_ceiling
                    )
                )
                if resolved_cal is not None:
                    cal_scale = float(np.clip(vp.imitation_strength, 0.0, 1.0)) if tgt_prof is not None else 1.0
                    if cal_scale > 0.0:
                        mod_ctrl = resolved_cal.apply(mod_ctrl, zh_spans, scale=cal_scale)
            if english_phone_transform is not None:
                if meta["n_zh"] or not phone_spans:
                    raise ValueError("Phone calibration requires English text and a Stage 10 phone plan")
                mod_ctrl = english_phone_transform(mod_ctrl, phone_spans)
            if spectral_envelope_transform is not None:
                # Expose a snapshot. Only the returned envelope can affect this render.
                envelope = np.asarray(spectral_envelope_transform(mod_ctrl.copy()), dtype=np.float64)
                if envelope.shape != mod_ctrl.log_env.shape or not np.all(np.isfinite(envelope)):
                    raise ValueError("Spectral envelope must be finite and match the original frame and frequency dimensions")
                mod_ctrl.log_env = envelope.copy()
            spectral_preview = extract_spectral_profile_preview(mod_ctrl, max_frames=16)

            hoarse_fry = min(0.15, 0.18 * max(0.0, float(vp.hoarseness) - 0.15)) if float(vp.hoarseness) > 0.15 else 0.0
            subh = float(
                np.clip(
                    max(
                        hoarse_fry,
                        float(meta.get("subharm_strength", 0.0)),
                        float(synth_info.get("subharm_strength", 0.0)),
                        float(clone_diag.get("recommended_subharm_strength", 0.0)),
                    ),
                    0.0,
                    0.30,
                )
            )
            if isinstance(self._kb, AcousticKnowledgeStage7):
                eff_gmode = "dynamic_coherent" if vp.glottal_mode == "speaker_coherent" else vp.glottal_mode
                wav_raw = self._render_larynx_v2(
                    mod_ctrl,
                    glottal_mode=eff_gmode,
                    coherent_phasor=eff_phasor,
                    subharm_strength=subh,
                    uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                    seed=vp.seed,
                )
            else:
                wav_raw = synthesize_larynx(
                    mod_ctrl,
                    glottal_mode=vp.glottal_mode,
                    coherent_phasor=eff_phasor,
                    seed=vp.seed,
                )

            soften_mixed_onset_levels(wav_raw, mod_ctrl, meta["level_onsets"])

        elapsed = time.perf_counter() - t0
        wav_norm = normalize_audio(wav_raw, target_dbfs=vp.target_dbfs, max_peak=0.95)
        wav_bytes = encode_wav_bytes(wav_norm, sr=SR)
        dur_s = len(wav_norm) / float(SR)
        rtf = elapsed / max(1e-6, dur_s)

        v_mask = mod_ctrl.voiced & (mod_ctrl.f0_hz > 40.0)
        f0_med = float(np.median(mod_ctrl.f0_hz[v_mask])) if np.any(v_mask) else 0.0

        if tgt_prof is not None:
            preset_name = f"模仿:{tgt_prof.name}"
        else:
            preset_info = PRESET_MAP.get(vp.preset_id)
            preset_name = preset_info["name"] if preset_info else vp.preset_id

        with self._clips_lock:
            old = self._clips.get(cid)
            version = (old.version + 1) if old is not None else 1
            rec = ClipRecord(
                clip_id=cid,
                text=clean_text,
                normalized_text=str(meta.get("normalized_text", clean_text)),
                lang_tag=detect_lang_tag(clean_text),
                params=vp.to_dict(),
                preset_name=preset_name,
                samples=wav_norm,
                wav_bytes=wav_bytes,
                duration_s=dur_s,
                rtf=rtf,
                f0_median_hz=f0_med,
                n_zh=int(meta.get("n_zh", 0)),
                n_en=int(meta.get("n_en", 0)),
                version=version,
                saved_path=None,
                created_at=datetime.now().strftime("%H:%M:%S"),
                detected_emotions=list(meta.get("detected_emotions", ["neutral"])),
                spectral_preview=spectral_preview,
            )
            if cid in self._clips:
                self._clips.move_to_end(cid)
            self._clips[cid] = rec
            while len(self._clips) > self.max_clips:
                self._clips.popitem(last=False)

        return rec

    def get_clip(self, clip_id: str) -> ClipRecord | None:
        with self._clips_lock:
            return self._clips.get(clip_id)

    def delete_clip(self, clip_id: str) -> bool:
        with self._clips_lock:
            return self._clips.pop(clip_id, None) is not None

    def clear_clips(self) -> int:
        with self._clips_lock:
            n = len(self._clips)
            self._clips.clear()
            return n

    def save_clips(
        self,
        clip_ids: list[str],
        save_dir: str | Path,
        *,
        merge: bool = False,
        merge_gap_ms: float = 280.0,
        merge_name: str = "",
    ) -> dict[str, Any]:
        """Save selected clips individually and/or merged into one WAV file."""
        if not clip_ids:
            raise ValueError("请先勾选至少一条要保存的音频")

        out_dir = Path(save_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)

        records: list[ClipRecord] = []
        with self._clips_lock:
            for cid in clip_ids:
                rec = self._clips.get(cid)
                if rec is None:
                    raise KeyError(f"音频片段不存在或已过期: {cid}")
                records.append(rec)

        saved_files: list[dict[str, str]] = []
        if not merge:
            for idx, rec in enumerate(records, start=1):
                stem = f"{idx:03d}_{sanitize_filename_stem(rec.text)}"
                target = _unique_wav_path(out_dir, stem)
                target.write_bytes(rec.wav_bytes)
                rec.saved_path = str(target)
                saved_files.append({"clip_id": rec.clip_id, "path": str(target)})
            return {"save_dir": str(out_dir), "saved_files": saved_files, "merged_path": None}

        gap_n = max(0, int(round(max(0.0, float(merge_gap_ms)) * SR / 1000.0)))
        gap_arr = np.zeros(gap_n, dtype=np.float64)
        chunks: list[np.ndarray] = []
        for idx, rec in enumerate(records):
            chunks.append(rec.samples)
            if idx < len(records) - 1 and gap_n > 0:
                chunks.append(gap_arr)
        merged_audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
        merged_bytes = encode_wav_bytes(merged_audio, sr=SR)

        raw_name = str(merge_name or "").strip()
        if raw_name:
            if raw_name.lower().endswith(".wav"):
                raw_name = raw_name[:-4]
            base_stem = sanitize_filename_stem(raw_name, max_len=48)
        else:
            base_stem = f"merged_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        merged_path = _unique_wav_path(out_dir, base_stem)
        merged_path.write_bytes(merged_bytes)
        return {
            "save_dir": str(out_dir),
            "saved_files": [{"clip_id": "merged", "path": str(merged_path)}],
            "merged_path": str(merged_path),
        }
