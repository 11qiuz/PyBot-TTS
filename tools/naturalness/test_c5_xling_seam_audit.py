"""Unit tests for C5 forensic audit helpers."""

from __future__ import annotations

from tools.naturalness.c5_xling_seam_audit import (
    _classify_xling_en_error,
    to_simplified,
)


def test_to_simplified_removes_script_inflation() -> None:
    assert to_simplified("這個Project的Deathline改到了下周五") == "这个Project的Deathline改到了下周五"
    assert to_simplified("我今天再用白號謝音的語音合成腳本") == "我今天再用白号谢音的语音合成脚本"


def test_classify_xling_en_error_buckets() -> None:
    assert _classify_xling_en_error("oh you don't likeGuangzhou", "Oh, you don't like playing, sir.") == "concat_token_oov"
    assert _classify_xling_en_error("really uh close to Guangzhou Guangdong province", "Really...") == "chinese_proper_noun_oov"
    assert _classify_xling_en_error("um so um", "I'm so on.") == "short_disfluency_filler"
    assert _classify_xling_en_error("They were three hundred yards apart.", "They were 300 yards a park.") == "standard_en_sentence"


def test_judge_cli_compute_asr_error_simp_dual_report() -> None:
    from tools.judge.judge_cli import compute_asr_error, compute_asr_error_simp

    ref = "其实只要把参数调好，效果就能达到预期。"
    hyp = "其實只要把參數調好,效果就能達到預期"
    m_raw, err_raw = compute_asr_error(ref, hyp, "mixed")
    m_simp, err_simp = compute_asr_error_simp(ref, hyp, "mixed")
    assert m_raw == "CER" and err_raw > 0.30
    assert m_simp == "CER" and err_simp == 0.0
    # English WER path must be identical
    assert compute_asr_error_simp("hello world", "hello word", "en") == compute_asr_error("hello world", "hello word", "en")
