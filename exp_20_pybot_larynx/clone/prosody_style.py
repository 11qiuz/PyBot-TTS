"""Zero-ML speaker prosody style extraction & smooth trajectory transfer (`0.0 MB` weights).

Captures per-speaker Mandarin tone 5-point F0 prototypes, intra-syllable pitch-span
ratios, phrase-level declination/initial/final F0 statistics, syllable-level loudness
dynamics, and duration ratios using pure classical statistics over DTW-aligned
`(uid, wav, text)` items. All `.npz` persistence uses dense arrays (`allow_pickle=False`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Sequence
import zlib

import numpy as np
from scipy.interpolate import PchipInterpolator

from exp_20_pybot_larynx import HOP, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    STAGE7_KNOWLEDGE_PATH,
    AcousticKnowledgeStage7,
)
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB, Arbiter, SyllableSpan
from exp_20_pybot_larynx.clone.unit_selection import (
    dtw_align_real_to_tts,
    plan_zh_spans_and_control,
)
from exp_20_pybot_larynx.clone.calibration_utils import read_wav_24k as _read_wav, rms_norm as _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.rules import default_stage5_rules
from pybot_webui.presets import VoiceParams

_TONE_U5 = np.array([0.10, 0.30, 0.50, 0.70, 0.90], dtype=np.float64)
_Q_PARTICLES = frozenset("吗呢啊吧么嘛")
_DEFAULT_TONES_5PT: dict[int, list[float]] = {
    1: [1.5, 1.5, 1.5, 1.5, 1.5],
    2: [-0.8, -1.2, -0.8, 0.2, 1.2],
    3: [-0.2, -1.2, -2.0, -2.4, -2.2],
    4: [2.4, 1.6, 0.6, -0.4, -1.2],
    5: [-0.4, -0.5, -0.5, -0.5, -0.6],
}


def _default_tone_5pt() -> dict[int, list[float]]:
    return {t: list(v) for t, v in _DEFAULT_TONES_5PT.items()}


def _default_tone_counts() -> dict[int, int]:
    return {t: 0 for t in range(1, 6)}


def _default_tone_ratios() -> dict[int, float]:
    return {t: 1.0 for t in range(1, 6)}


def _default_final_exc() -> dict[str, float]:
    return {".": -1.5, "?": -0.5, "!": 0.5, ",": -1.5}


def _classify_punct(text: str) -> str:
    txt = str(text or "").strip()
    if not txt:
        return "."
    for ch in reversed(txt):
        if ch in "？?":
            return "?"
        if ch in "！!":
            return "!"
        if ch in "。.":
            return "."
        if ch in "，,、；;":
            return ","
        if "\u3400" <= ch <= "\u9fff" or ch.isalnum():
            break
    return "."


def _frame_energy_db(log_env: np.ndarray) -> np.ndarray:
    """Compute per-frame log-RMS energy in dB from natural-log amplitude spectrum."""
    pwr = np.mean(np.exp(2.0 * np.clip(log_env, -16.0, 6.0)), axis=1)
    return 0.5 * NEPER_TO_DB * np.log(np.maximum(pwr, 1e-18))


@dataclass
class SpeakerProsodyStyle:
    """Zero-ML speaker prosodic style statistics extracted from real speech."""

    speaker_id: str
    lang: str = "zh"
    n_utterances: int = 0
    n_syllables: int = 0

    # Global F0 quantiles (Hz) and pitch-span ratio
    f0_median_hz: float = 247.86
    f0_p05_hz: float = 175.0
    f0_p10_hz: float = 185.0
    f0_p25_hz: float = 212.0
    f0_p75_hz: float = 282.0
    f0_p90_hz: float = 310.0
    f0_p95_hz: float = 330.0
    f0_iqr_st: float = 4.94
    base_f0_iqr_st: float = 4.94
    f0_iqr_ratio: float = 1.0

    # Per-tone (1..5) 5-point normalized log-F0 contour prototypes (st re utterance median)
    tone_f0_5pt_st: dict[int, list[float]] = field(default_factory=_default_tone_5pt)
    base_tone_f0_5pt_st: dict[int, list[float]] = field(default_factory=_default_tone_5pt)
    tone_counts: dict[int, int] = field(default_factory=_default_tone_counts)
    tone_f0_iqr_st: dict[int, float] = field(default_factory=_default_tone_ratios)
    tone_f0_iqr_ratio: dict[int, float] = field(default_factory=_default_tone_ratios)

    # Phrase-position F0 statistics (st, st/s)
    initial_lift_st: float = 0.0
    base_initial_lift_st: float = 0.0
    declination_st_per_s: float = -1.2
    base_declination_st_per_s: float = -1.2
    final_excursion_st: dict[str, float] = field(default_factory=_default_final_exc)
    base_final_excursion_st: dict[str, float] = field(default_factory=_default_final_exc)

    # Syllable-level relative loudness dynamics (dB) and duration ratios
    syl_energy_std_db: float = 2.5
    base_syl_energy_std_db: float = 2.5
    syl_energy_range_db: float = 6.5
    base_syl_energy_range_db: float = 6.5
    stressed_unstressed_contrast_db: float = 0.2
    base_stressed_unstressed_contrast_db: float = 0.2
    dur_ratio_median: float = 1.0
    dur_ratio_by_tone: dict[int, float] = field(default_factory=_default_tone_ratios)
    dur_ratio_final_stretch: float = 1.0

    ml_weights_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize style to a JSON-compatible dictionary."""
        return {
            "version": 1,
            "speaker_id": self.speaker_id,
            "lang": self.lang,
            "n_utterances": int(self.n_utterances),
            "n_syllables": int(self.n_syllables),
            "f0_median_hz": round(float(self.f0_median_hz), 3),
            "f0_p05_hz": round(float(self.f0_p05_hz), 3),
            "f0_p10_hz": round(float(self.f0_p10_hz), 3),
            "f0_p25_hz": round(float(self.f0_p25_hz), 3),
            "f0_p75_hz": round(float(self.f0_p75_hz), 3),
            "f0_p90_hz": round(float(self.f0_p90_hz), 3),
            "f0_p95_hz": round(float(self.f0_p95_hz), 3),
            "f0_iqr_st": round(float(self.f0_iqr_st), 4),
            "base_f0_iqr_st": round(float(self.base_f0_iqr_st), 4),
            "f0_iqr_ratio": round(float(self.f0_iqr_ratio), 4),
            "tone_f0_5pt_st": {str(k): [round(float(x), 4) for x in v] for k, v in self.tone_f0_5pt_st.items()},
            "base_tone_f0_5pt_st": {str(k): [round(float(x), 4) for x in v] for k, v in self.base_tone_f0_5pt_st.items()},
            "tone_counts": {str(k): int(v) for k, v in self.tone_counts.items()},
            "tone_f0_iqr_st": {str(k): round(float(v), 4) for k, v in self.tone_f0_iqr_st.items()},
            "tone_f0_iqr_ratio": {str(k): round(float(v), 4) for k, v in self.tone_f0_iqr_ratio.items()},
            "initial_lift_st": round(float(self.initial_lift_st), 4),
            "base_initial_lift_st": round(float(self.base_initial_lift_st), 4),
            "declination_st_per_s": round(float(self.declination_st_per_s), 4),
            "base_declination_st_per_s": round(float(self.base_declination_st_per_s), 4),
            "final_excursion_st": {str(k): round(float(v), 4) for k, v in self.final_excursion_st.items()},
            "base_final_excursion_st": {str(k): round(float(v), 4) for k, v in self.base_final_excursion_st.items()},
            "syl_energy_std_db": round(float(self.syl_energy_std_db), 4),
            "base_syl_energy_std_db": round(float(self.base_syl_energy_std_db), 4),
            "syl_energy_range_db": round(float(self.syl_energy_range_db), 4),
            "base_syl_energy_range_db": round(float(self.base_syl_energy_range_db), 4),
            "stressed_unstressed_contrast_db": round(float(self.stressed_unstressed_contrast_db), 4),
            "base_stressed_unstressed_contrast_db": round(float(self.base_stressed_unstressed_contrast_db), 4),
            "dur_ratio_median": round(float(self.dur_ratio_median), 4),
            "dur_ratio_by_tone": {str(k): round(float(v), 4) for k, v in self.dur_ratio_by_tone.items()},
            "dur_ratio_final_stretch": round(float(self.dur_ratio_final_stretch), 4),
            "ml_weights_mb": 0.0,
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> SpeakerProsodyStyle:
        """Reconstruct style from a dictionary produced by `to_dict`."""
        def _int_map_vec(raw: dict[str, Any] | None, fallback: dict[int, list[float]]) -> dict[int, list[float]]:
            out = {t: list(fallback[t]) for t in range(1, 6)}
            if raw:
                for k, v in raw.items():
                    ti = int(k)
                    if 1 <= ti <= 5 and len(v) == 5:
                        out[ti] = [float(x) for x in v]
            return out

        def _int_map_flt(raw: dict[str, Any] | None, default_val: float = 1.0) -> dict[int, float]:
            out = {t: float(default_val) for t in range(1, 6)}
            if raw:
                for k, v in raw.items():
                    ti = int(k)
                    if 1 <= ti <= 5:
                        out[ti] = float(v)
            return out

        def _int_map_int(raw: dict[str, Any] | None) -> dict[int, int]:
            out = {t: 0 for t in range(1, 6)}
            if raw:
                for k, v in raw.items():
                    ti = int(k)
                    if 1 <= ti <= 5:
                        out[ti] = int(v)
            return out

        def _str_map_flt(raw: dict[str, Any] | None, fallback: dict[str, float]) -> dict[str, float]:
            out = dict(fallback)
            if raw:
                for k, v in raw.items():
                    out[str(k)] = float(v)
            return out

        return cls(
            speaker_id=str(doc.get("speaker_id", "unknown")),
            lang=str(doc.get("lang", "zh")),
            n_utterances=int(doc.get("n_utterances", 0)),
            n_syllables=int(doc.get("n_syllables", 0)),
            f0_median_hz=float(doc.get("f0_median_hz", 247.86)),
            f0_p05_hz=float(doc.get("f0_p05_hz", 175.0)),
            f0_p10_hz=float(doc.get("f0_p10_hz", 185.0)),
            f0_p25_hz=float(doc.get("f0_p25_hz", 212.0)),
            f0_p75_hz=float(doc.get("f0_p75_hz", 282.0)),
            f0_p90_hz=float(doc.get("f0_p90_hz", 310.0)),
            f0_p95_hz=float(doc.get("f0_p95_hz", 330.0)),
            f0_iqr_st=float(doc.get("f0_iqr_st", 4.94)),
            base_f0_iqr_st=float(doc.get("base_f0_iqr_st", 4.94)),
            f0_iqr_ratio=float(doc.get("f0_iqr_ratio", 1.0)),
            tone_f0_5pt_st=_int_map_vec(doc.get("tone_f0_5pt_st"), _DEFAULT_TONES_5PT),
            base_tone_f0_5pt_st=_int_map_vec(doc.get("base_tone_f0_5pt_st"), _DEFAULT_TONES_5PT),
            tone_counts=_int_map_int(doc.get("tone_counts")),
            tone_f0_iqr_st=_int_map_flt(doc.get("tone_f0_iqr_st"), 1.0),
            tone_f0_iqr_ratio=_int_map_flt(doc.get("tone_f0_iqr_ratio"), 1.0),
            initial_lift_st=float(doc.get("initial_lift_st", 0.0)),
            base_initial_lift_st=float(doc.get("base_initial_lift_st", 0.0)),
            declination_st_per_s=float(doc.get("declination_st_per_s", -1.2)),
            base_declination_st_per_s=float(doc.get("base_declination_st_per_s", -1.2)),
            final_excursion_st=_str_map_flt(doc.get("final_excursion_st"), _default_final_exc()),
            base_final_excursion_st=_str_map_flt(doc.get("base_final_excursion_st"), _default_final_exc()),
            syl_energy_std_db=float(doc.get("syl_energy_std_db", 2.5)),
            base_syl_energy_std_db=float(doc.get("base_syl_energy_std_db", 2.5)),
            syl_energy_range_db=float(doc.get("syl_energy_range_db", 6.5)),
            base_syl_energy_range_db=float(doc.get("base_syl_energy_range_db", 6.5)),
            stressed_unstressed_contrast_db=float(doc.get("stressed_unstressed_contrast_db", 0.2)),
            base_stressed_unstressed_contrast_db=float(doc.get("base_stressed_unstressed_contrast_db", 0.2)),
            dur_ratio_median=float(doc.get("dur_ratio_median", 1.0)),
            dur_ratio_by_tone=_int_map_flt(doc.get("dur_ratio_by_tone"), 1.0),
            dur_ratio_final_stretch=float(doc.get("dur_ratio_final_stretch", 1.0)),
            ml_weights_mb=0.0,
        )

    def to_json(self) -> str:
        """Serialize to formatted JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> SpeakerProsodyStyle:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(text))

    def save_json(self, path: Path | str) -> Path:
        """Write JSON representation to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json() + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: Path | str) -> SpeakerProsodyStyle:
        """Read style from JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save_npz(self, path: Path | str) -> Path:
        """Persist style strictly without pickle (`allow_pickle=False` compatible)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = np.frombuffer(json.dumps(self.to_dict(), ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        tone_5pt = np.asarray([self.tone_f0_5pt_st[t] for t in range(1, 6)], dtype=np.float32)
        base_tone_5pt = np.asarray([self.base_tone_f0_5pt_st[t] for t in range(1, 6)], dtype=np.float32)
        tone_cnt = np.asarray([self.tone_counts[t] for t in range(1, 6)], dtype=np.int32)
        tone_ratio = np.asarray([self.tone_f0_iqr_ratio[t] for t in range(1, 6)], dtype=np.float32)
        f0_q = np.asarray(
            [
                self.f0_p05_hz,
                self.f0_p10_hz,
                self.f0_p25_hz,
                self.f0_median_hz,
                self.f0_p75_hz,
                self.f0_p90_hz,
                self.f0_p95_hz,
            ],
            dtype=np.float32,
        )
        np.savez_compressed(
            out_path,
            meta_utf8=meta_bytes,
            tone_f0_5pt_st=tone_5pt,
            base_tone_f0_5pt_st=base_tone_5pt,
            tone_counts=tone_cnt,
            tone_f0_iqr_ratio=tone_ratio,
            f0_quantiles_hz=f0_q,
        )
        return out_path

    @classmethod
    def load_npz(cls, path: Path | str) -> SpeakerProsodyStyle:
        """Load style from `.npz` strictly with `allow_pickle=False`."""
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_utf8"]).decode("utf-8"))
        return cls.from_dict(meta)

    def summary(self) -> dict[str, Any]:
        """Return compact human-readable diagnostics (`ml_weights_mb=0.0`)."""
        return {
            "speaker_id": self.speaker_id,
            "n_utterances": self.n_utterances,
            "n_syllables": self.n_syllables,
            "f0_range_hz": [round(self.f0_p05_hz, 1), round(self.f0_median_hz, 1), round(self.f0_p95_hz, 1)],
            "f0_iqr_ratio": round(self.f0_iqr_ratio, 3),
            "declination_st_per_s": [round(self.declination_st_per_s, 3), round(self.base_declination_st_per_s, 3)],
            "syl_energy_std_db": [round(self.syl_energy_std_db, 3), round(self.base_syl_energy_std_db, 3)],
            "ml_weights_mb": 0.0,
        }


def extract_prosody_style(
    speaker_id: str,
    items: Sequence[tuple[str, np.ndarray, str]],
    *,
    kb7: AcousticKnowledgeStage7 | None = None,
    arbiter: Arbiter | None = None,
    rules5: list[Any] | None = None,
    lang: str = "zh",
) -> SpeakerProsodyStyle:
    """Extract zero-ML `SpeakerProsodyStyle` from DTW-aligned `(uid, wav, text)` items."""
    kb = kb7 if kb7 is not None else AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    arb = arbiter if arbiter is not None else Arbiter()
    r5 = rules5 if rules5 is not None else default_stage5_rules()

    tone_real_5pt: dict[int, list[np.ndarray]] = {t: [] for t in range(1, 6)}
    tone_base_5pt: dict[int, list[np.ndarray]] = {t: [] for t in range(1, 6)}
    tone_iqr_real: dict[int, list[float]] = {t: [] for t in range(1, 6)}
    tone_iqr_base: dict[int, list[float]] = {t: [] for t in range(1, 6)}
    tone_dur_ratios: dict[int, list[float]] = {t: [] for t in range(1, 6)}

    all_real_f0: list[np.ndarray] = []
    all_base_f0: list[np.ndarray] = []
    init_real: list[float] = []
    init_base: list[float] = []
    declin_real: list[float] = []
    declin_base: list[float] = []
    fin_real: dict[str, list[float]] = {".": [], "?": [], "!": [], ",": []}
    fin_base: dict[str, list[float]] = {".": [], "?": [], "!": [], ",": []}

    syl_db_real: list[float] = []
    syl_db_base: list[float] = []
    stressed_db_real: list[float] = []
    unstressed_db_real: list[float] = []
    stressed_db_base: list[float] = []
    unstressed_db_base: list[float] = []
    dur_ratios_all: list[float] = []
    dur_ratios_fin: list[float] = []
    dur_ratios_nonfin: list[float] = []

    n_used_utts = 0
    n_used_syls = 0

    for uid, wav, text in items:
        txt = str(text or "").strip()
        if not txt or len(wav) < int(0.15 * SR):
            continue
        wav_n = _rms_norm(np.asarray(wav, dtype=np.float64), target_dbfs=-20.0)
        ref_env, ref_f0, ref_voi, _ = analyze_true_harmonic_env(
            wav_n, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50
        )
        vp = VoiceParams(seed=zlib.crc32(f"{uid}|{txt}".encode("utf-8")) % 1000000)
        base_ctrl, _, spans = plan_zh_spans_and_control(
            txt,
            kb7=kb,
            arbiter=arb,
            rules5=r5,
            params=vp,
            utt_id=str(uid),
            clone_profile=None,
        )
        r_vm = ref_voi & (ref_f0 > 40.0)
        b_vm = base_ctrl.voiced & (base_ctrl.f0_hz > 40.0)
        if int(np.sum(r_vm)) < 5 or int(np.sum(b_vm)) < 5 or not spans:
            continue

        utt_dur_ratio = float(len(ref_env) / max(1, len(base_ctrl.log_env)))
        if not (0.55 <= utt_dur_ratio <= 1.85):
            continue

        ir, it = dtw_align_real_to_tts(ref_env, r_vm, base_ctrl.log_env, b_vm)
        n_used_utts += 1
        all_real_f0.append(ref_f0[r_vm])
        all_base_f0.append(base_ctrl.f0_hz[b_vm])

        r_med_f0 = float(np.median(ref_f0[r_vm]))
        b_med_f0 = float(np.median(base_ctrl.f0_hz[b_vm]))
        r_db = _frame_energy_db(ref_env)
        b_db = _frame_energy_db(base_ctrl.log_env)
        r_db_med = float(np.median(r_db[r_vm]))
        b_db_med = float(np.median(b_db[b_vm]))

        syl_times_s: list[float] = []
        syl_r_st: list[float] = []
        syl_b_st: list[float] = []

        for s_idx, sp in enumerate(spans):
            fmask = (it >= sp.split_fr) & (it < sp.end_fr)
            if not np.any(fmask):
                continue
            rf_lo = max(0, int(np.min(ir[fmask])))
            rf_hi = min(len(ref_env), int(np.max(ir[fmask])) + 1)
            t_len = max(1, sp.end_fr - sp.split_fr)
            dur_r = float((rf_hi - rf_lo) / t_len)
            if not (0.50 <= dur_r <= 1.90):
                continue

            rf_vm = r_vm[rf_lo:rf_hi]
            bf_vm = b_vm[sp.split_fr : sp.end_fr]
            if int(np.sum(rf_vm)) < 3 or int(np.sum(bf_vm)) < 3:
                continue

            tone = int(np.clip(int(sp.tone), 1, 5))
            rf_st = 12.0 * np.log2(ref_f0[rf_lo:rf_hi][rf_vm] / r_med_f0)
            bf_st = 12.0 * np.log2(base_ctrl.f0_hz[sp.split_fr : sp.end_fr][bf_vm] / b_med_f0)

            r_5 = np.interp(_TONE_U5, np.linspace(0.0, 1.0, len(rf_st)), rf_st)
            b_5 = np.interp(_TONE_U5, np.linspace(0.0, 1.0, len(bf_st)), bf_st)
            tone_real_5pt[tone].append(r_5)
            tone_base_5pt[tone].append(b_5)

            tone_iqr_real[tone].append(float(np.percentile(rf_st, 75) - np.percentile(rf_st, 25)))
            tone_iqr_base[tone].append(float(np.percentile(bf_st, 75) - np.percentile(bf_st, 25)))

            # Full-syllable duration ratio (onset+final) when available
            smask = (it >= sp.start_fr) & (it < sp.end_fr)
            if np.any(smask):
                rs_lo = max(0, int(np.min(ir[smask])))
                rs_hi = min(len(ref_env), int(np.max(ir[smask])) + 1)
                syl_dr = float((rs_hi - rs_lo) / max(1, sp.end_fr - sp.start_fr))
                if 0.50 <= syl_dr <= 1.90:
                    tone_dur_ratios[tone].append(syl_dr)
                    dur_ratios_all.append(syl_dr)
                    if sp.prosodic_break >= 3 or s_idx == len(spans) - 1:
                        dur_ratios_fin.append(syl_dr)
                    else:
                        dur_ratios_nonfin.append(syl_dr)

            syl_times_s.append(0.5 * (rf_lo + rf_hi) * HOP / SR)
            syl_r_st.append(float(np.median(rf_st)))
            syl_b_st.append(float(np.median(bf_st)))

            r_rel_db = float(np.median(r_db[rf_lo:rf_hi][rf_vm]) - r_db_med)
            b_rel_db = float(np.median(b_db[sp.split_fr : sp.end_fr][bf_vm]) - b_db_med)
            syl_db_real.append(r_rel_db)
            syl_db_base.append(b_rel_db)
            if tone == 5 or sp.prosodic_break == 0:
                unstressed_db_real.append(r_rel_db)
                unstressed_db_base.append(b_rel_db)
            else:
                stressed_db_real.append(r_rel_db)
                stressed_db_base.append(b_rel_db)
            n_used_syls += 1

        if len(syl_r_st) >= 3:
            init_real.append(syl_r_st[0])
            init_base.append(syl_b_st[0])
            ts = np.asarray(syl_times_s, dtype=np.float64)
            ta = ts - float(np.mean(ts))
            denom = float(np.sum(ta * ta))
            if denom > 1e-4:
                rs = np.asarray(syl_r_st, dtype=np.float64)
                bs = np.asarray(syl_b_st, dtype=np.float64)
                declin_real.append(float(np.sum(ta * (rs - float(np.mean(rs)))) / denom))
                declin_base.append(float(np.sum(ta * (bs - float(np.mean(bs)))) / denom))
            pk = _classify_punct(txt)
            fin_real[pk].append(syl_r_st[-1])
            fin_base[pk].append(syl_b_st[-1])

    if not all_real_f0:
        raise ValueError(f"No valid voiced utterances aligned for prosody style {speaker_id!r}")

    r_f0_cat = np.concatenate(all_real_f0)
    b_f0_cat = np.concatenate(all_base_f0)
    p05, p10, p25, p50, p75, p90, p95 = [
        float(x) for x in np.percentile(r_f0_cat, [5, 10, 25, 50, 75, 90, 95])
    ]
    r_iqr_st = float(12.0 * math.log2(max(p75, 45.0) / max(p25, 40.0)))
    b_p25, b_p75 = [float(x) for x in np.percentile(b_f0_cat, [25, 75])]
    b_iqr_st = float(12.0 * math.log2(max(b_p75, 45.0) / max(b_p25, 40.0)))

    out_tone_r: dict[int, list[float]] = {}
    out_tone_b: dict[int, list[float]] = {}
    out_counts: dict[int, int] = {}
    out_iqr_st: dict[int, float] = {}
    out_iqr_ratio: dict[int, float] = {}
    out_dur_tone: dict[int, float] = {}

    for t in range(1, 6):
        cnt = len(tone_real_5pt[t])
        out_counts[t] = cnt
        if cnt >= 1:
            out_tone_r[t] = [float(x) for x in np.median(np.vstack(tone_real_5pt[t]), axis=0)]
            out_tone_b[t] = [float(x) for x in np.median(np.vstack(tone_base_5pt[t]), axis=0)]
            r_tiqr = float(np.median(tone_iqr_real[t]))
            b_tiqr = float(np.median(tone_iqr_base[t]))
            out_iqr_st[t] = r_tiqr
            out_iqr_ratio[t] = float(np.clip(r_tiqr / max(0.25, b_tiqr), 0.35, 2.20))
        else:
            out_tone_r[t] = list(_DEFAULT_TONES_5PT[t])
            out_tone_b[t] = list(_DEFAULT_TONES_5PT[t])
            out_iqr_st[t] = 1.0
            out_iqr_ratio[t] = 1.0
        out_dur_tone[t] = float(np.median(tone_dur_ratios[t])) if tone_dur_ratios[t] else 1.0

    fin_r_med: dict[str, float] = {}
    fin_b_med: dict[str, float] = {}
    def_fin = _default_final_exc()
    for pk in (".", "?", "!", ","):
        fin_r_med[pk] = float(np.median(fin_real[pk])) if fin_real[pk] else def_fin[pk]
        fin_b_med[pk] = float(np.median(fin_base[pk])) if fin_base[pk] else def_fin[pk]

    e_std_r = float(np.std(syl_db_real)) if len(syl_db_real) >= 2 else 2.5
    e_std_b = float(np.std(syl_db_base)) if len(syl_db_base) >= 2 else 2.5
    e_rng_r = float(np.percentile(syl_db_real, 90) - np.percentile(syl_db_real, 10)) if len(syl_db_real) >= 4 else 6.5
    e_rng_b = float(np.percentile(syl_db_base, 90) - np.percentile(syl_db_base, 10)) if len(syl_db_base) >= 4 else 6.5
    c_r = (
        float(np.median(stressed_db_real) - np.median(unstressed_db_real))
        if (stressed_db_real and unstressed_db_real)
        else 0.2
    )
    c_b = (
        float(np.median(stressed_db_base) - np.median(unstressed_db_base))
        if (stressed_db_base and unstressed_db_base)
        else 0.2
    )

    dur_med = float(np.median(dur_ratios_all)) if dur_ratios_all else 1.0
    fin_stretch = (
        float(np.median(dur_ratios_fin) / max(0.3, float(np.median(dur_ratios_nonfin))))
        if (dur_ratios_fin and dur_ratios_nonfin)
        else 1.0
    )

    return SpeakerProsodyStyle(
        speaker_id=str(speaker_id),
        lang=str(lang),
        n_utterances=n_used_utts,
        n_syllables=n_used_syls,
        f0_median_hz=p50,
        f0_p05_hz=p05,
        f0_p10_hz=p10,
        f0_p25_hz=p25,
        f0_p75_hz=p75,
        f0_p90_hz=p90,
        f0_p95_hz=p95,
        f0_iqr_st=r_iqr_st,
        base_f0_iqr_st=b_iqr_st,
        f0_iqr_ratio=float(np.clip(r_iqr_st / max(0.5, b_iqr_st), 0.45, 2.20)),
        tone_f0_5pt_st=out_tone_r,
        base_tone_f0_5pt_st=out_tone_b,
        tone_counts=out_counts,
        tone_f0_iqr_st=out_iqr_st,
        tone_f0_iqr_ratio=out_iqr_ratio,
        initial_lift_st=float(np.median(init_real)) if init_real else 0.0,
        base_initial_lift_st=float(np.median(init_base)) if init_base else 0.0,
        declination_st_per_s=float(np.median(declin_real)) if declin_real else -1.2,
        base_declination_st_per_s=float(np.median(declin_base)) if declin_base else -1.2,
        final_excursion_st=fin_r_med,
        base_final_excursion_st=fin_b_med,
        syl_energy_std_db=e_std_r,
        base_syl_energy_std_db=e_std_b,
        syl_energy_range_db=e_rng_r,
        base_syl_energy_range_db=e_rng_b,
        stressed_unstressed_contrast_db=c_r,
        base_stressed_unstressed_contrast_db=c_b,
        dur_ratio_median=dur_med,
        dur_ratio_by_tone=out_dur_tone,
        dur_ratio_final_stretch=fin_stretch,
        ml_weights_mb=0.0,
    )


def extract_prosody_style_from_manifest(
    manifest_path: Path | str,
    *,
    speaker_id: str | None = None,
    exclude_ids: Sequence[str] | set[str] | None = None,
    kb7: AcousticKnowledgeStage7 | None = None,
    arbiter: Arbiter | None = None,
    rules5: list[Any] | None = None,
) -> SpeakerProsodyStyle:
    """Extract `SpeakerProsodyStyle` from a JSON manifest of `(wav_path, text)` entries."""
    m_path = Path(manifest_path)
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        rows = list(raw.get("utterances") or [])
        spk = speaker_id or str(raw.get("speaker_id") or raw.get("speaker") or m_path.stem)
        lng = str(raw.get("lang") or "zh").lower()
    else:
        rows = list(raw)
        spk = speaker_id or m_path.stem
        lng = "zh"

    excluded = {str(x) for x in exclude_ids} if exclude_ids else set()
    items: list[tuple[str, np.ndarray, str]] = []
    for idx, row in enumerate(rows):
        wp = Path(str(row["wav_path"]))
        if not wp.is_absolute():
            wp = m_path.parent / wp
        uid = str(row.get("id") or wp.stem or f"u_{idx}")
        if uid in excluded:
            continue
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

    return extract_prosody_style(spk, items, kb7=kb7, arbiter=arbiter, rules5=rules5, lang=lng)


def _smooth_contiguous_1d(arr: np.ndarray, mask: np.ndarray, mix: float) -> np.ndarray:
    """Apply 5-tap symmetric smoothing over contiguous voiced runs of length >= 5."""
    if mix <= 1e-4 or arr.size < 5:
        return arr
    out = arr.copy()
    dv = np.diff(np.pad(mask.astype(np.int8), (1, 1)))
    for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
        if e_i - s_i >= 5:
            p = np.pad(out[s_i:e_i], (2, 2), mode="edge")
            sm = 0.10 * p[:-4] + 0.22 * p[1:-3] + 0.36 * p[2:-2] + 0.22 * p[3:-1] + 0.10 * p[4:]
            out[s_i:e_i] = (1.0 - mix) * out[s_i:e_i] + mix * sm
    return out


def apply_prosody_style_to_control(
    ctrl: LarynxControl,
    spans: Sequence[SyllableSpan],
    style: SpeakerProsodyStyle,
    *,
    strength: float = 0.75,
    f0_bounds_hz: tuple[float, float] | None = None,
    utterance_punct: str | None = None,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Morph voiced F0 contours and syllable loudness dynamics toward `SpeakerProsodyStyle`.

    Preserves frame count, voicing mask, and smooth inter-syllable transitions while
    strictly bounding F0 inside `[f0_p05_hz, f0_p95_hz]` (or `f0_bounds_hz`).
    """
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    n_fr = len(out.f0_hz)
    v_mask = out.voiced & (out.f0_hz > 40.0)
    if s <= 1e-4 or n_fr == 0 or not np.any(v_mask) or not spans:
        return out, {
            "strength": s,
            "syllables_styled": 0,
            "f0_bounds_hz": list(f0_bounds_hz) if f0_bounds_hz is not None else [style.f0_p05_hz, style.f0_p95_hz],
            "energy_scale": 1.0,
        }

    if f0_bounds_hz is not None:
        f0_lo = max(45.0, float(f0_bounds_hz[0]))
        f0_hi = max(f0_lo + 10.0, float(f0_bounds_hz[1]))
    elif style.f0_p05_hz > 40.0 and style.f0_p95_hz > style.f0_p05_hz + 5.0:
        f0_lo = max(45.0, float(style.f0_p05_hz))
        f0_hi = max(f0_lo + 10.0, float(style.f0_p95_hz))
    else:
        f0_lo, f0_hi = 55.0, 480.0

    ctrl_med = float(np.median(out.f0_hz[v_mask]))
    if (
        style.f0_median_hz > 40.0
        and (ctrl_med < f0_lo or ctrl_med > f0_hi or abs(12.0 * math.log2(ctrl_med / style.f0_median_hz)) > 3.0)
    ):
        utt_med = float(np.exp(math.log(ctrl_med) + s * (math.log(style.f0_median_hz) - math.log(ctrl_med))))
    else:
        utt_med = ctrl_med
    utt_med = float(np.clip(utt_med, f0_lo, f0_hi))

    f0_st = np.zeros(n_fr, dtype=np.float64)
    f0_st[v_mask] = 12.0 * np.log2(out.f0_hz[v_mask] / ctrl_med)
    new_st = f0_st.copy()

    # Segment spans into clauses for phrase-level declination and boundary excursions
    n_syl = len(spans)
    clauses: list[list[int]] = []
    cur_cl: list[int] = []
    for idx, sp in enumerate(spans):
        cur_cl.append(idx)
        if sp.prosodic_break >= 3 or sp.pause_after_ms >= 25.0 or idx == n_syl - 1:
            clauses.append(cur_cl)
            cur_cl = []

    if utterance_punct is not None:
        utt_pk = _classify_punct(utterance_punct)
    else:
        last_hz = str(spans[-1].hanzi or "")
        utt_pk = "?" if last_hz in _Q_PARTICLES else "."

    dec_delta = float(style.declination_st_per_s - style.base_declination_st_per_s)
    init_delta = float(style.initial_lift_st - style.base_initial_lift_st)
    styled_syls = 0

    for cl_idx, cl in enumerate(clauses):
        cl_t = [0.5 * (spans[idx].start_fr + spans[idx].end_fr) * HOP / float(out.sr) for idx in cl]
        t_mid = float(np.mean(cl_t))
        prev_voiced_end_st: float | None = None

        for k_in_cl, idx in enumerate(cl):
            sp = spans[idx]
            a = max(0, min(n_fr, int(sp.start_fr)))
            sp_fr = max(a, min(n_fr, int(sp.split_fr)))
            b = max(sp_fr, min(n_fr, int(sp.end_fr)))
            if b <= a:
                prev_voiced_end_st = None
                continue

            sv = np.where(v_mask[a:b])[0] + a
            if sv.size < 2:
                prev_voiced_end_st = None
                continue

            # Prefer voiced final nucleus for tone contour morphing; bridge voiced onset smoothly
            fv = np.where(v_mask[sp_fr:b])[0] + sp_fr
            tgt_idx = fv if fv.size >= 2 else sv

            tone = int(np.clip(int(sp.tone), 1, 5))
            conf = min(1.0, float(style.tone_counts.get(tone, 0)) / 5.0)
            p_spk_5 = np.asarray(style.tone_f0_5pt_st.get(tone, _DEFAULT_TONES_5PT[tone]), dtype=np.float64)
            p_base_5 = np.asarray(style.base_tone_f0_5pt_st.get(tone, _DEFAULT_TONES_5PT[tone]), dtype=np.float64)

            u_grid = np.linspace(0.0, 1.0, tgt_idx.size, dtype=np.float64)
            p_spk = PchipInterpolator(_TONE_U5, p_spk_5, extrapolate=True)(u_grid)
            p_base = PchipInterpolator(_TONE_U5, p_base_5, extrapolate=True)(u_grid)
            spk_mean = float(np.mean(p_spk))
            base_mean = float(np.mean(p_base))
            spk_dev = p_spk - spk_mean

            cur_seg = f0_st[tgt_idx]
            cur_mean = float(np.mean(cur_seg))
            cur_dev = cur_seg - cur_mean

            r_t = float(np.clip(style.tone_f0_iqr_ratio.get(tone, 1.0), 0.40, 1.80))
            w_shape = 0.80 * s * conf
            w_span = 0.80 * s * conf
            scaled_dev = cur_dev * (1.0 + w_span * (r_t - 1.0))
            morphed_dev = (1.0 - w_shape) * scaled_dev + w_shape * spk_dev

            t_syl = 0.5 * (a + b) * HOP / float(out.sr)
            declin_shift = float(np.clip(0.22 * s * dec_delta * (t_syl - t_mid), -1.2, 1.2))
            tone_lvl_shift = 0.12 * s * conf * (spk_mean - base_mean)
            init_shift = (0.15 * s * init_delta) if (cl_idx == 0 and k_in_cl == 0) else 0.0
            fin_shift = 0.0
            if k_in_cl == len(cl) - 1:
                pk = utt_pk if cl_idx == len(clauses) - 1 else ","
                f_delta = float(
                    style.final_excursion_st.get(pk, 0.0) - style.base_final_excursion_st.get(pk, 0.0)
                )
                w_fin = 0.50 * s if pk in ("?", "!") else 0.10 * s
                fin_shift = float(np.clip(w_fin * f_delta, -2.5, 2.5))

            new_tgt = cur_mean + tone_lvl_shift + declin_shift + init_shift + fin_shift + morphed_dev
            new_st[tgt_idx] = new_tgt

            # Bridge voiced onset frames smoothly toward target nucleus start
            if fv.size >= 2 and sp_fr > a:
                ov = np.where(v_mask[a:sp_fr])[0] + a
                if ov.size >= 1:
                    start_st = prev_voiced_end_st if prev_voiced_end_st is not None else float(new_tgt[0])
                    anchor_st = 0.55 * start_st + 0.45 * float(new_tgt[0])
                    new_st[ov] = np.linspace(anchor_st, float(new_tgt[0]), ov.size, endpoint=False)

            prev_voiced_end_st = float(new_tgt[-1]) if (b - 1 in tgt_idx or v_mask[b - 1]) else None
            if k_in_cl < len(cl) - 1 and sp.pause_after_ms >= 20.0:
                prev_voiced_end_st = None
            styled_syls += 1

    new_st = _smooth_contiguous_1d(new_st, v_mask, mix=0.55 * s)
    f0_styled = utt_med * (2.0 ** (new_st[v_mask] / 12.0))
    out.f0_hz[v_mask] = np.clip(f0_styled, f0_lo, f0_hi)

    # Smooth per-syllable energy dynamic expansion without clipping or step artifacts
    e_fr_db = _frame_energy_db(out.log_env)
    e_med_db = float(np.median(e_fr_db[v_mask]))
    syl_centers: list[float] = []
    syl_levels_db: list[float] = []
    syl_stressed: list[bool] = []

    for sp in spans:
        a = max(0, min(n_fr, int(sp.start_fr)))
        b = max(a, min(n_fr, int(sp.end_fr)))
        sv = np.where(v_mask[a:b])[0] + a
        if sv.size >= 2:
            syl_centers.append(0.5 * float(a + b))
            syl_levels_db.append(float(np.median(e_fr_db[sv]) - e_med_db))
            syl_stressed.append(int(sp.tone) != 5 and int(sp.prosodic_break) >= 1)

    e_scale = float(np.clip(style.syl_energy_std_db / max(0.5, style.base_syl_energy_std_db), 0.80, 1.55))
    c_delta = float(
        np.clip(style.stressed_unstressed_contrast_db - style.base_stressed_unstressed_contrast_db, -1.5, 2.0)
    )
    if len(syl_levels_db) >= 2:
        lvl_arr = np.asarray(syl_levels_db, dtype=np.float64)
        lvl_mu = float(np.mean(lvl_arr))
        str_arr = np.asarray(syl_stressed, dtype=bool)
        c_raw = np.where(str_arr, 0.5 * c_delta, -0.5 * c_delta)
        c_raw -= float(np.mean(c_raw))
        syl_deltas = np.clip(s * ((e_scale - 1.0) * (lvl_arr - lvl_mu) + c_raw), -3.5, 3.5)

        # Piece-wise linear interpolation across syllable centers + silence fade avoids seam clicks
        delta_fr_db = np.interp(np.arange(n_fr, dtype=np.float64), np.asarray(syl_centers, dtype=np.float64), syl_deltas)
        if n_fr >= 9:
            win = np.hanning(9)
            win /= np.sum(win)
            delta_fr_db = np.convolve(np.pad(delta_fr_db, (4, 4), mode="edge"), win, mode="valid")
        active = np.max(out.log_env, axis=1) > -13.5
        out.log_env[active] = np.clip(
            out.log_env[active] + (delta_fr_db[active] / NEPER_TO_DB)[:, None],
            -16.0,
            4.5,
        )

    return out, {
        "strength": s,
        "syllables_styled": styled_syls,
        "utt_f0_median_hz": round(utt_med, 2),
        "f0_bounds_hz": [round(f0_lo, 2), round(f0_hi, 2)],
        "energy_scale": round(1.0 + s * (e_scale - 1.0), 4),
        "energy_contrast_delta_db": round(s * c_delta, 4),
        "utterance_punct": utt_pk,
    }


__all__ = [
    "SpeakerProsodyStyle",
    "apply_prosody_style_to_control",
    "extract_prosody_style",
    "extract_prosody_style_from_manifest",
]
