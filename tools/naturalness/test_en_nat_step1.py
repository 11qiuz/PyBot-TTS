"""Unit tests for English Naturalness Step 1 diagnostics and blind pack generation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from tools.naturalness.en_nat_step1 import (
    OPTION_LETTERS,
    apply_delivery_controls,
    apply_stop_vowel_transitions,
    build_blind_html,
)


def _dummy_ctrl(n_fr: int, f0_base: float = 120.0) -> LarynxControl:
    f0 = np.full(n_fr, f0_base, dtype=np.float64)
    f0[:4] = 0.0
    voiced = f0 > 40.0
    env = np.full((n_fr, N_BINS), -5.0, dtype=np.float64)
    bap = np.full((n_fr, N_BAP), 0.35, dtype=np.float64)
    return LarynxControl(f0_hz=f0, voiced=voiced, log_env=env, bap=bap, n_samples=n_fr * HOP)


def _event(ipa: str, a: int, b: int, *, is_vowel: bool) -> PhoneEvent:
    return PhoneEvent(
        ipa=ipa, allophone=ipa, lang="en", phone_key=f"en:{ipa}",
        prosody_tag=0, start_fr=a, end_fr=b, word_id="w0", word_pos=0,
        is_vowel=is_vowel, is_coda=False, is_func_word=False, is_phrase_final=False, is_pause=False,
    )


def test_stop_vowel_transition_is_localized_and_relative() -> None:
    events = [
        _event("sil", 0, 4, is_vowel=False),
        _event("t", 4, 12, is_vowel=False),
        _event("æ", 12, 30, is_vowel=True),
        _event("n", 30, 42, is_vowel=False),
    ]
    own_spans = np.array([[0, 4], [4, 12], [12, 30], [30, 42]], dtype=int)
    f5_spans = np.array([[0, 5], [5, 14], [14, 34], [34, 46]], dtype=int)

    py_ctrl = _dummy_ctrl(42, f0_base=115.0)
    py_ctrl.voiced[4:12] = False
    py_ctrl.f0_hz[4:12] = 0.0

    f5_ctrl = _dummy_ctrl(46, f0_base=160.0)
    f5_ctrl.voiced[5:14] = False
    f5_ctrl.f0_hz[5:14] = 0.0
    # Offset F5 overall level by +2.0 Np relative to PyBot, and give stop release +1.2 Np contrast
    f5_ctrl.log_env[:, :] += 2.0
    f5_ctrl.log_env[10:14, :] += 1.2
    f5_ctrl.log_env[14:18, :] += 0.6

    out, meta = apply_stop_vowel_transitions(py_ctrl, events, own_spans, f5_ctrl, f5_spans)
    assert meta["n_applied"] == 1
    assert meta["outside_env_max_abs_diff"] == 0.0
    assert meta["inside_env_rms_db"] > 1.0
    # Release stays anchored near PyBot's core (-5.0), NOT F5's absolute level (-3.0)
    assert abs(float(np.mean(out.log_env[10:12])) - (-5.0 + 1.2)) < 0.5


def test_delivery_preserves_pybot_median_f0_while_transferring_contour() -> None:
    base_ctrl = _dummy_ctrl(40, f0_base=115.0)
    f5_ctrl = _dummy_ctrl(50, f0_base=190.0)
    # Give F5 an expressive rise/fall contour
    f5_ctrl.f0_hz[4:25] = np.linspace(160.0, 230.0, 21)
    f5_ctrl.f0_hz[25:50] = np.linspace(230.0, 150.0, 25)
    base_sp = np.array([[4, 16], [16, 28], [28, 38]], dtype=int)
    f5_sp = np.array([[4, 18], [22, 36], [36, 48]], dtype=int)

    out, meta = apply_delivery_controls(base_ctrl, base_sp, f5_ctrl, f5_sp)
    assert len(out.voiced) == 50
    v = out.voiced & (out.f0_hz > 40.0)
    # Median anchored near PyBot (~115 Hz), not F5 (~190 Hz)
    assert abs(float(np.median(out.f0_hz[v])) - 115.0) < 6.0
    assert meta["f0_corr_after_vs_f5"] > 0.90


def test_blind_html_has_no_condition_label_leakage(tmp_path: Path) -> None:
    dummy_wav = tmp_path / "x.wav"
    dummy_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    items = [
        {
            "blind_id": "s01",
            "key": "bdl_a0523",
            "text": "Sample sentence.",
            "wav_paths": {opt: str(dummy_wav) for opt in OPTION_LETTERS},
        }
    ]
    out_html = tmp_path / "listen_blind.html"
    build_blind_html(items, out_html)
    raw = out_html.read_text(encoding="utf-8")
    for leaked in ("G0_base", "G1_delivery", "G2_transition", "G3_both", "bdl_a0523"):
        assert leaked not in raw
    assert '"options": ["A", "B", "C", "D"]' in raw
    assert "版本 ${opt}" in raw
