"""Small synthetic tests for the experimental postfilter and paired evaluation."""
from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from tools.naturalness.zh_p9_phase2c import _pcm16, _reference_wave
from tools.naturalness.zh_p9_phase2c_eval import ROOT, _independent_references, _references, _speakers
from tools.naturalness.zh_p9_phase2c_listen import schedule
from tools.naturalness.zh_p9_transport import SR, correct_timbre, reference_shapes
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm


def _voice(f0, n=SR):
    t = np.arange(n) / SR
    phase = 2 * np.pi * f0 * (t + .002 * np.sin(9*t))
    return .1 * (np.sin(phase) + .37 * np.sin(3*phase) + .2 * np.sin(8*phase))


def test_transport_preserves_timing_and_silence():
    pool = reference_shapes([_voice(136), _voice(145)])
    x = np.r_[np.zeros(3600), _voice(120), np.zeros(3600)]
    x0, pool0 = x.copy(), pool.copy()
    y = correct_timbre(x, pool, amount=.45)
    assert y.shape == x.shape and np.isfinite(y).all()
    assert np.max(abs(y)) <= .991
    assert np.max(abs(y - x)) > 1e-4
    assert np.max(abs(y[:2000])) < 1e-8 and np.max(abs(y[-2000:])) < 1e-8
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(pool, pool0)
    np.testing.assert_array_equal(correct_timbre(x, pool, amount=0), x)
    np.testing.assert_allclose(correct_timbre(x, pool[::-1], amount=.45), y, atol=1e-10)
    np.testing.assert_allclose(reference_shapes([_voice(136)*.5, _voice(145)*.5]), pool, atol=1e-9)


def test_short_silent_and_invalid_inputs():
    ref = reference_shapes([_voice(175)])
    for x in [np.zeros(0), _voice(265, 500), np.zeros(SR)]:
        np.testing.assert_array_equal(correct_timbre(x, ref), x)
    for bad in [np.zeros(SR), np.array([np.nan]), np.ones((SR, 2))]:
        with pytest.raises(ValueError):
            reference_shapes([bad])
    with pytest.raises(ValueError):
        correct_timbre(_voice(160), np.zeros((32, 4)))
    with pytest.raises(ValueError):
        correct_timbre(_voice(160), ref, amount=1.2)


def test_long_form_and_wave_encoding():
    pool = reference_shapes([_voice(150, SR // 2)])
    x = _voice(143, 6 * SR + 23)
    y = correct_timbre(x, pool)
    assert len(y) == len(x)
    np.testing.assert_allclose(y, correct_timbre(x, pool), atol=1e-10)
    assert np.max(np.abs(np.diff(y))) < .06
    buffer = io.BytesIO()
    sf.write(buffer, _rms_norm(y, -20).astype(np.float32), SR, subtype="PCM_16", format="WAV")
    buffer.seek(0)
    np.testing.assert_array_equal(_pcm16(y), sf.read(buffer, dtype="int16")[0])


def test_replay_local_light_filter_if_present():
    fixture = ROOT / "r1" / "ssb0139"
    expected = fixture / "p8_s65_light" / "SSB09660449.wav"
    if not expected.is_file():
        pytest.skip("P9 Phase 2C waveform fixtures are local only")
    refs = _references(_speakers("heldout")["ssb0139"])
    pool = reference_shapes(_reference_wave(p) for p in refs)
    x, rate = sf.read(fixture / "p8_s65" / expected.name)
    assert rate == SR
    y = _pcm16(correct_timbre(x, pool, amount=.45))
    np.testing.assert_allclose(y, sf.read(expected, dtype="int16")[0], atol=1, rtol=0)


def test_reference_disjointness():
    ref = {"wav": "ref.wav", "sha256": "a", "text": "你好"}
    other = dict(ref, wav="other.wav", sha256="b", text="下午好")
    speakers = {"target": {"ref_tiers": {"30s": {"clips": [ref]}}, "eval_real": [other]}}
    assert len(_independent_references(speakers, [("u", "再见")])["target"]) == 1
    with pytest.raises(ValueError):
        _independent_references(speakers, [("u", "下午好。")])
    other["sha256"] = "a"
    with pytest.raises(ValueError):
        _independent_references(speakers, [("u", "再见")])


def test_blind_schedule_is_balanced_and_metric_free():
    prompts = [(str(i), str(i)) for i in range(20)]
    names = list("abcdef")
    rows = schedule(prompts, names)
    assert rows == schedule(prompts, names[::-1])
    assert sum(row[-1] == "A" for row in rows) == 10
    assert len(set(row[0] for row in rows)) == 20
    assert all(3 <= sum(row[2] == sp for row in rows) <= 4 for sp in names)
    assert all(a[2] != b[2] for a, b in zip(rows, rows[1:]))
