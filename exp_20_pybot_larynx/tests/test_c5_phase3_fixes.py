"""C5 Phase 3 guardrails and offline ablation helper tests (zero neural nets)."""

from __future__ import annotations

import numpy as np
import pytest

from exp_20_pybot_larynx import N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.ja_frontend import is_ja_frontend_ready
from exp_20_pybot_larynx.multilingual.ko_frontend import is_ko_frontend_ready
from exp_20_pybot_larynx.multilingual.renderer import (
    DEFAULT_SEAM_PARAMS,
    synthesize_multilingual_native,
)
from tools.naturalness.c5_phase3_verify import (
    PART_A_GATE,
    PART_B_GATE,
    PHASE2_RESULT_PATH,
    _apply_xling_en_hf_bap_guard,
    whole_word_en_recall,
)


def _dummy_ctrl(n_fr: int = 12) -> LarynxControl:
    f0 = np.full(n_fr, 185.0, dtype=np.float64)
    f0[:3] = 0.0
    voiced = f0 > 40.0
    log_env = np.full((n_fr, N_BINS), -6.0, dtype=np.float64)
    bap = np.full((n_fr, N_BAP), 0.50, dtype=np.float64)
    return LarynxControl(f0_hz=f0, log_env=log_env, bap=bap, voiced=voiced)


def test_c5_phase3_gate_thresholds_locked() -> None:
    assert PART_A_GATE["sf_seam_cer_simp_lt"] == 0.1275
    assert PART_A_GATE["sf_seam_en_recall_hits_ge"] == 29
    assert PART_A_GATE["monolingual_bit_diff_eq"] == 0.0
    assert PART_B_GATE["overall_en_wer_drop_ge"] == 0.015
    assert PART_B_GATE["ascend_17_wer_drop_ge"] == 0.025
    assert PART_B_GATE["spk_sim_delta_ge"] == -0.004
    assert PART_B_GATE["same_lang_bit_diff_eq"] == 0.0


@pytest.mark.parametrize(
    "clone_meta",
    [
        {"is_cross_lingual": False, "run_lang": "en"},
        {"is_cross_lingual": True, "run_lang": "zh"},
        {"is_cross_lingual": True, "run_lang": "ja"},
        {"is_cross_lingual": True, "run_lang": "ko"},
    ],
)
def test_xling_en_hf_bap_guard_noop_outside_xling_en(clone_meta: dict[str, object]) -> None:
    src = _dummy_ctrl()
    out = src.copy()
    out.log_env[:, 250:] -= 2.0
    out.bap[:, :] = 0.72
    res = _apply_xling_en_hf_bap_guard(out, src, clone_meta)
    assert float(np.max(np.abs(res.log_env - out.log_env))) == 0.0
    assert float(np.max(np.abs(res.bap - out.bap))) == 0.0


def test_xling_en_hf_bap_guard_restores_damped_hf_and_caps_bap() -> None:
    src = _dummy_ctrl()
    out = src.copy()
    # Damp >3 kHz bins (bin ~128+) by 2.0 Np on voiced frames and inflate BAP.
    out.log_env[:, 140:] -= 2.0
    out.bap[out.voiced, :] = 0.68

    res = _apply_xling_en_hf_bap_guard(out, src, {"is_cross_lingual": True, "run_lang": "en"})
    # Unvoiced prefix unchanged
    assert float(np.max(np.abs(res.log_env[:3] - out.log_env[:3]))) == 0.0
    # Low-frequency (<3 kHz) formant core untouched
    assert float(np.max(np.abs(res.log_env[:, :120] - out.log_env[:, :120]))) == 0.0
    # Damped HF boosted toward source & voiced BAP capped at src + 0.03
    assert float(np.mean(res.log_env[3:, 240:])) > float(np.mean(out.log_env[3:, 240:])) + 0.8
    assert float(np.max(res.bap[res.voiced, :] - src.bap[res.voiced, :])) <= 0.030001


@pytest.mark.parametrize(
    ("tag", "text", "needs_ja", "needs_ko"),
    [
        ("zh", "今天天气真好，我们去公园散步吧。", False, False),
        ("en", "The morning train arrived right on time at the central station.", False, False),
        ("ja", "[lang:ja]今日はいい天気ですね。[/lang]", True, False),
        ("ko", "[lang:ko]오늘 날씨가 정말 좋네요.[/lang]", False, True),
    ],
)
def test_monolingual_seam_params_exact_bit_identity(
    tag: str, text: str, needs_ja: bool, needs_ko: bool
) -> None:
    if needs_ja and not is_ja_frontend_ready():
        pytest.skip("ja frontend unavailable")
    if needs_ko and not is_ko_frontend_ready():
        pytest.skip("ko frontend unavailable")

    w1, _, _ = synthesize_multilingual_native(
        text,
        quality_tier="hq",
        base_policy="auto",
        seam_params=DEFAULT_SEAM_PARAMS,
        deep_habit=False,
        seed=2026,
        rms_target_db=-19.5,
    )
    w0, _, _ = synthesize_multilingual_native(
        text,
        quality_tier="hq",
        base_policy="auto",
        seam_params=None,
        deep_habit=False,
        seed=2026,
        rms_target_db=-19.5,
    )
    assert float(np.max(np.abs(w1 - w0))) == 0.0, f"{tag} monolingual drift detected"


def test_phase2_result_path_and_backfilled_item_diffs() -> None:
    import json

    assert PHASE2_RESULT_PATH.name == "result.json"
    assert PHASE2_RESULT_PATH.is_file()
    part_a_path = PHASE2_RESULT_PATH.parent.parent / "c5_phase3" / "part_a.json"
    part_a = json.loads(part_a_path.read_text(encoding="utf-8"))
    sf_s = part_a["subsets"]["m12_hq_sf_seam"]
    assert sf_s["phase2_asr_error_simp"] == pytest.approx(0.1275, abs=1e-4)
    diffs = sf_s["item_diffs"]
    assert len(diffs) == 30
    assert all(d.get("phase2_hyp") is not None and d.get("phase2_cer_simp") is not None for d in diffs)


def test_whole_word_en_recall_rejects_substrings_and_accepts_cjk_neighbors() -> None:
    rows = [
        {"id": "00", "text": "我用 Python 写脚本", "asr_text": "我用Python写脚本"},
        {"id": "01", "text": "检查 API 接口", "asr_text": "检查 rapid 接口"},
        {"id": "02", "text": "关闭 debug mode", "asr_text": "关闭 DevModel"},
    ]
    res = whole_word_en_recall(rows)
    assert res["hits"] == 1
    assert res["total"] == 4
    assert res["missed"] == ["API (01)", "debug (02)", "mode (02)"]
