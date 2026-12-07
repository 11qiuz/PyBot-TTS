"""Unit tests for the 5-sentence BDL Studio_release vs Studio_v8 vs MultiS13_male_hq blind pack."""

from __future__ import annotations

import json
from pathlib import Path

from tools.naturalness.en_nat_step2_clone_ab import (
    ARMS,
    LETTERS,
    OUT,
    build_clone_ab_html,
)


def test_build_clone_ab_html_has_no_label_leakage(tmp_path: Path) -> None:
    dummy = tmp_path / "x.wav"
    dummy.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    items = [
        {
            "blind_id": "k01",
            "key": "bdl_a0051",
            "text": "Sample blind test sentence.",
            "wav_paths": {opt: str(dummy) for opt in LETTERS},
        }
    ]
    out_h = tmp_path / "listen_blind.html"
    build_clone_ab_html(items, out_h)
    raw = out_h.read_text(encoding="utf-8")
    assert "Sample blind test sentence." in raw
    for forbidden in ARMS + ("bdl_a0051", "k01_opt"):
        assert forbidden not in raw


def test_generated_clone_ab_artifacts_when_present() -> None:
    res_p = OUT / "results.json"
    key_p = OUT / "blind_key.json"
    html_p = OUT / "listen_blind.html"
    if not res_p.is_file():
        return
    res = json.loads(res_p.read_text(encoding="utf-8"))
    key = json.loads(key_p.read_text(encoding="utf-8"))
    assert res["runtime_neural_weights_mb"] == 0.0
    assert res["n_sentences"] == 5
    assert res["all_wav_sanity_ok"] is True
    assert len(key["items"]) == 5
    for it in key["items"].values():
        assert set(it["mapping"].keys()) == set(LETTERS)
        assert set(it["mapping"].values()) == set(ARMS)
    raw_html = html_p.read_text(encoding="utf-8")
    for forbidden in ARMS + ("bdl_a0051",):
        assert forbidden not in raw_html
