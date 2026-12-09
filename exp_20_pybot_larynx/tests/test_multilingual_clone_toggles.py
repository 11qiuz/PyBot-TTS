"""Regression tests for multilingual_s13 clone_f0 and clone_rate toggles."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest

from exp_20_pybot_larynx import REPO_ROOT
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native
from pybot_webui.engine import LarynxStudioEngine


@pytest.fixture(scope="module")
def studio_and_bdl():
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    manifest_path = REPO_ROOT / "exp_20_pybot_larynx/samples/m14_naturalness/ruler/manifest.json"
    refs: list[Path] = []
    if manifest_path.is_file():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        refs = [REPO_ROOT / p for p in mf.get("enrollment", {}).get("bdl", [])]
    if refs and all(p.is_file() for p in refs):
        prof = extract_clone_profile_from_wavs(refs, name="bdl_toggle_test", profile_id="test_bdl_toggle")
    else:
        r1 = eng.synthesize_segment(
            "今天天气真不错，我们去公园散步吧。",
            {"preset_id": "male_mature", "seed": 42},
        )
        r2 = eng.synthesize_segment(
            "One by one the boys were captured today.",
            {"preset_id": "male_mature", "seed": 43},
        )
        prof = eng.extract_and_save_clone_profile(
            "bdl_toggle_test",
            [r1.wav_bytes, r2.wav_bytes],
            save_to_disk=False,
            profile_id="test_bdl_toggle",
        )
    with eng._clone_lock:
        eng._clone_profiles["test_bdl_toggle"] = prof
        eng._clone_profiles["test_bdl_fast"] = replace(
            prof,
            profile_id="test_bdl_fast",
            syllable_rate_hz=float(prof.syllable_rate_hz) * 1.25,
            mean_pause_ms=75.0,
        )
        eng._clone_profiles["test_bdl_slow"] = replace(
            prof,
            profile_id="test_bdl_slow",
            syllable_rate_hz=float(prof.syllable_rate_hz) * 0.78,
            mean_pause_ms=260.0,
        )
    return eng, prof


def test_multilingual_clone_f0_toggle_changes_pitch_without_altering_duration(studio_and_bdl) -> None:
    eng, _ = studio_and_bdl
    text = "今天天气真好，我们去公园散步吧。"
    clip_on = eng.synthesize_segment(
        text,
        {
            "engine_mode": "multilingual_s13",
            "base_voice_policy": "female_sf",
            "clone_profile_id": "test_bdl_toggle",
            "clone_f0": True,
            "clone_rate": False,
            "seed": 123,
        },
    )
    clip_off = eng.synthesize_segment(
        text,
        {
            "engine_mode": "multilingual_s13",
            "base_voice_policy": "female_sf",
            "clone_profile_id": "test_bdl_toggle",
            "clone_f0": False,
            "clone_rate": False,
            "seed": 123,
        },
    )
    assert clip_on.wav_bytes != clip_off.wav_bytes
    assert abs(clip_on.duration_s - clip_off.duration_s) < 1e-6
    assert clip_off.f0_median_hz - clip_on.f0_median_hz > 50.0


def test_multilingual_clone_rate_toggle_changes_duration_directionally(studio_and_bdl) -> None:
    eng, _ = studio_and_bdl
    text = "今天天气真好，我们去公园散步吧。"
    clip_off = eng.synthesize_segment(
        text,
        {
            "engine_mode": "multilingual_s13",
            "clone_profile_id": "test_bdl_toggle",
            "clone_f0": True,
            "clone_rate": False,
            "seed": 123,
        },
    )
    clip_fast = eng.synthesize_segment(
        text,
        {
            "engine_mode": "multilingual_s13",
            "clone_profile_id": "test_bdl_fast",
            "clone_f0": True,
            "clone_rate": True,
            "seed": 123,
        },
    )
    clip_slow = eng.synthesize_segment(
        text,
        {
            "engine_mode": "multilingual_s13",
            "clone_profile_id": "test_bdl_slow",
            "clone_f0": True,
            "clone_rate": True,
            "seed": 123,
        },
    )
    assert clip_fast.wav_bytes != clip_off.wav_bytes
    assert clip_slow.wav_bytes != clip_off.wav_bytes
    assert clip_fast.duration_s < clip_off.duration_s < clip_slow.duration_s


def test_direct_renderer_none_flags_keep_backward_compatibility(studio_and_bdl) -> None:
    _, prof = studio_and_bdl
    w_default, _, m_default = synthesize_multilingual_native(
        "what's your major and your hobbies",
        target_profile=prof,
        target_enroll_lang="en",
        xling_clone=True,
        habit_strength=0.35,
        seed=2026,
    )
    w_explicit, _, m_explicit = synthesize_multilingual_native(
        "what's your major and your hobbies",
        target_profile=prof,
        target_enroll_lang="en",
        xling_clone=True,
        habit_strength=0.35,
        seed=2026,
        clone_f0=True,
        clone_rate=None,
    )
    assert float(np.max(np.abs(w_default - w_explicit))) == 0.0
    assert m_default["clone"].get("clone_f0") is True
    assert m_explicit["clone"].get("clone_f0") is True
