"""Common-clock controls for measuring English speaker-dependent envelope changes.

The carrier and all predictions require only text and an enrollment profile.
align_reference and measured_oracle are for supervised donor data or evaluation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cached_property

import numpy as np

from exp_20_pybot_larynx import N_FFT, SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    FrameMap, alignment_features, exchange_envelope, frame_map,
)
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, log_env_to_mel_dct, mel_dct_to_log_env
from exp_20_pybot_larynx.clone.xling_profile import apply_xling_clone_to_control
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import SF_NATIVE_JA_KB_PATH
from exp_20_pybot_larynx.multilingual.renderer import (
    DEFAULT_SEAM_PARAMS, build_multilingual_native_utterance, get_sf_coherent_phasor,
)
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band


FREQUENCIES = np.fft.rfftfreq(N_FFT, 1.0 / SR)


@dataclass
class Carrier:
    native_control: LarynxControl
    control: LarynxControl
    events: tuple[PhoneEvent, ...]
    seed: int
    subharm_strength: float

    @cached_property
    def wav(self) -> np.ndarray:
        return render_locked(self, self.control)

    @cached_property
    def alignment(self) -> tuple[np.ndarray, np.ndarray]:
        return alignment_features(self.wav, self.control)


def make_carrier(text: str, seed: int = 2026, *, pitch_hz: float | None = 120.0) -> Carrier:
    """Use the P3 benchmark's SF Stage 14 English source and the same clock for all targets."""
    native, meta = build_multilingual_native_utterance(
        text, kb_path=SF_NATIVE_JA_KB_PATH, seam_params=DEFAULT_SEAM_PARAMS,
        return_events=True, seed=seed,
    )
    events = tuple(meta["events"])
    if {e.lang for e in events if not e.is_pause} != {"en"}:
        raise ValueError("The paired speaker experiment requires English speech")
    common = native.copy()
    voiced = common.voiced & (common.f0_hz > 40)
    if pitch_hz is not None:
        if not np.isfinite(pitch_hz) or pitch_hz <= 40 or not np.any(voiced):
            raise ValueError("A voiced carrier and a pitch above 40 Hz are required")
        common.f0_hz[voiced] *= pitch_hz / np.median(common.f0_hz[voiced])
    return Carrier(native, common, events, seed, float(meta["subharm_strength"]))


def p3c_baseline(carrier: Carrier, profile: VoiceCloneProfile) -> LarynxControl:
    """Use only the default EN→EN P3c clone's voiced shape on the common carrier."""
    cloned, _, _ = apply_xling_clone_to_control(
        carrier.native_control, carrier.events, profile, strength=0.90,
        target_enroll_lang="en", base_coherent_phasor=get_sf_coherent_phasor(),
        seam_params=DEFAULT_SEAM_PARAMS,
    )
    return exchange_envelope(carrier.control, cloned.log_env, carrier.control.voiced)


def render_locked(carrier: Carrier, control: LarynxControl) -> np.ndarray:
    """Render with shared excitation and seed, using the production RMS/peak normalization."""
    assert_matched(carrier.control, control, carrier.control.voiced)
    wav = np.asarray(synthesize_larynx_v2(
        control, glottal_mode="dynamic_coherent", coherent_phasor=get_sf_coherent_phasor(),
        uv_level_boost_db=0.35, subharm_strength=carrier.subharm_strength, seed=carrier.seed,
    ), dtype=np.float64)
    rms = np.sqrt(np.mean(wav * wav) + 1e-18)
    if rms > 1e-7:
        wav *= 10.0 ** (-19.5 / 20) / rms
        peak = np.max(np.abs(wav))
        if peak > 0.96:
            wav *= 0.96 / peak
    return wav


def mel_shape(control_or_env: LarynxControl | np.ndarray) -> np.ndarray:
    """48 Mel-600 DCT coefficients after per-frame shared-band centering (250–7200 Hz)."""
    env = control_or_env.log_env if isinstance(control_or_env, LarynxControl) else np.asarray(control_or_env)
    return log_env_to_mel_dct(normalize_env_shared_band(env, FREQUENCIES), n_dim=48)


def set_mel_shape(baseline: LarynxControl, predicted_mel48: np.ndarray) -> LarynxControl:
    """Add decoded Mel differences at voiced frames, retaining baseline fine detail and frame energy."""
    predicted = np.asarray(predicted_mel48)
    if predicted.shape != (len(baseline.voiced), 48) or not np.isfinite(predicted).all():
        raise ValueError("Expected a finite 48-dimensional prediction on every carrier frame")
    voiced = baseline.voiced
    shape = baseline.log_env.copy()
    delta = predicted[voiced] - mel_shape(shape[voiced])
    shape[voiced] += mel_dct_to_log_env(delta, n_bins=shape.shape[1])
    return exchange_envelope(baseline, shape, voiced)


def _label_map(carrier: Carrier, reference: LarynxControl, labels: Sequence[tuple[str, int, int]]) -> FrameMap:
    """Map only matching IPA occurrences; bounds are absolute 5 ms frames, end exclusive."""
    from exp_20_pybot_larynx.clone.probe_arctic_label_bank import category

    speech = [e for e in carrier.events if not e.is_pause]
    matches = SequenceMatcher(a=[category(e.ipa) for e in speech],
                              b=[category(p) for p, _, _ in labels], autojunk=False)
    positions = np.zeros(len(carrier.control.voiced))
    matched = np.zeros(len(positions), dtype=bool)
    for a, b, n in matches.get_matching_blocks():
        for event, (_, start, end) in zip(speech[a:a+n], labels[b:b+n], strict=True):
            if not 0 <= start < end <= len(reference.voiced):
                continue
            frames = np.arange(event.start_fr, event.end_fr)
            phase = (frames - event.start_fr + 0.5) / max(1, len(frames))
            positions[frames] = np.clip(start + phase * (end - start) - 0.5, start, end - 1)
            matched[frames] = True
    lo, hi = np.floor(positions).astype(int), np.ceil(positions).astype(int)
    valid = matched & reference.voiced[lo] & reference.voiced[hi]
    return FrameMap(lo, hi, positions - lo, valid)


def align_reference(
    carrier: Carrier, wav_24k: np.ndarray, labels: Sequence[tuple[str, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluation-only same-take log envelope on the carrier clock and its valid voiced mask.

    With no released labels we align the unmodified source render to the real WAV
    by the project's existing normalized MFCC/voicing/energy DTW. The path and
    active-frame mask are identical across candidate methods for this speaker.
    """
    natural = measured_controls(np.asarray(wav_24k, dtype=np.float64))
    expected, active = carrier.alignment
    observed, real_active = alignment_features(wav_24k, natural)
    if labels is None:
        destination, source = _dtw_align_path(expected, observed)
        mapping = frame_map(carrier.control, natural, destination, source)
    else:
        mapping = _label_map(carrier, natural, labels)
    valid = carrier.control.voiced & active & mapping.valid & real_active[mapping.lo] & real_active[mapping.hi]
    return mapping.sample(natural.log_env), valid


def measured_oracle(baseline: LarynxControl, env: np.ndarray, valid: np.ndarray) -> LarynxControl:
    """Insert aligned measured shape at valid voiced frames only; preserve baseline energy and excitation."""
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != baseline.voiced.shape or np.shape(env) != baseline.log_env.shape:
        raise ValueError("Aligned envelope and validity mask must follow the common carrier clock")
    return exchange_envelope(baseline, env, valid & baseline.voiced)
