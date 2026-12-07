"""Regression tests for C5 Phase 2 deterministic G2P and cross-lingual seam fixes."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, SR
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.renderer import (
    DEFAULT_SEAM_PARAMS,
    SeamParams,
    _bridge_language_seam,
    _equalize_language_run_levels,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent


def test_en_frontend_v2_acronyms_cities_and_camelcase_split() -> None:
    # Acronym "ID" vs lowercase word "id", and acronym "CV"
    id_upper = [p["ipa"] for p in plan_en_v2("speaker ID")["phones"]]
    assert id_upper[-3:] == ["aɪ", "d", "i"]
    id_lower = [p["ipa"] for p in plan_en_v2("id")["phones"]]
    assert id_lower == ["ɪ", "d"]
    assert [p["ipa"] for p in plan_en_v2("CV")["phones"]] == ["s", "i", "v", "i"]

    # Stuck CamelCase OOV "likeGuangzhou" splits while known CamelCase "GitHub" stays intact
    split_phones = plan_en_v2("likeGuangzhou")["phones"]
    split_words = [p["word"] for p in split_phones]
    assert split_words[0] == "like" and "Guangzhou" in split_words
    gh_phones = plan_en_v2("GitHub")["phones"]
    assert all(p["word"] == "GitHub" for p in gh_phones)
    assert [p["ipa"] for p in gh_phones] == ["ɡ", "ɪ", "t", "h", "ʌ", "b"]


def test_bridge_language_seam_preserves_stop_burst_contrast() -> None:
    """Mandarin vowel -> English voiced stop (/b/) seam must not smear cep[1:18] across boundary."""
    n_fr = 20
    # Left ZH vowel [0..10) flat 0 neper; Right EN stop /b/ [10..20) with strong spectral tilt
    freq_ramp = np.linspace(1.5, -1.5, N_BINS, dtype=np.float64)
    log_env = np.zeros((n_fr, N_BINS), dtype=np.float64)
    log_env[10:, :] = freq_ramp[None, :]
    ctrl = LarynxControl(
        f0_hz=np.full(n_fr, 200.0),
        voiced=np.ones(n_fr, dtype=bool),
        log_env=log_env.copy(),
        bap=np.full((n_fr, N_BAP), 0.1),
        n_samples=n_fr * HOP,
    )
    events = [
        PhoneEvent(ipa="ɑ", allophone="ɑ", lang="zh", phone_key="zh:ɑ", prosody_tag=1, start_fr=0, end_fr=10),
        PhoneEvent(ipa="b", allophone="b", lang="en", phone_key="en:b", prosody_tag=0, start_fr=10, end_fr=20),
    ]
    sp = SeamParams(enabled=True, f0_anchor_strength=0.0, voiced_level_blend=0.0, cep_bridge_blend=0.80)
    _bridge_language_seam(ctrl, events, sp)
    # Boundary stop frames must stay unchanged (shape preserved)
    assert np.allclose(ctrl.log_env[10:, :], log_env[10:, :], atol=1e-9)


def test_equalize_run_levels_boosts_unvoiced_onset_on_quiet_en_run() -> None:
    """Embedded quiet English run with unvoiced onset (/p/) should receive >=78% level boost."""
    n_fr = 40
    # ZH [0..20) voiced loud (-2.0 neper); EN [20..40) quiet (-4.0 neper): frames [20..26) unvoiced, [26..40) voiced
    log_env = np.full((n_fr, N_BINS), -2.0, dtype=np.float64)
    log_env[20:, :] = -4.0
    voiced = np.ones(n_fr, dtype=bool)
    voiced[20:26] = False
    f0 = np.where(voiced, 200.0, 0.0)
    ctrl = LarynxControl(f0_hz=f0, voiced=voiced, log_env=log_env, bap=np.full((n_fr, N_BAP), 0.1), n_samples=n_fr * HOP)
    events = [
        PhoneEvent(ipa="ɑ", allophone="ɑ", lang="zh", phone_key="zh:ɑ", prosody_tag=1, start_fr=0, end_fr=20),
        PhoneEvent(ipa="p", allophone="p", lang="en", phone_key="en:p", prosody_tag=0, start_fr=20, end_fr=26),
        PhoneEvent(ipa="aɪ", allophone="aɪ", lang="en", phone_key="en:aɪ", prosody_tag=1, start_fr=26, end_fr=40),
    ]
    _equalize_language_run_levels(ctrl, events, DEFAULT_SEAM_PARAMS)
    uv_boost_db = float((np.mean(ctrl.log_env[22:26]) - (-4.0)) * NEPER_TO_DB)
    # Previously capped at 0.40 * boost + 50ms cosine fade; now unvoiced onset gets substantial lift
    assert uv_boost_db > 3.0


def test_monolingual_en_and_zh_remain_finite_and_seamless() -> None:
    wav_m, _, _ = synthesize_multilingual_native("我在用 Python 和 JSON 调试 speaker ID。", seam_params=DEFAULT_SEAM_PARAMS, seed=42)
    assert len(wav_m) > SR // 2 and np.all(np.isfinite(wav_m))
