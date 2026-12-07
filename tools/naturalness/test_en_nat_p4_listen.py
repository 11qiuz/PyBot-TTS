"""Unit tests for Stage P4 BDL blind listening module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from exp_20_pybot_larynx import SR
from tools.naturalness import en_nat_p4_listen as p4l
from tools.naturalness.m15_lj_data import write_json


def _write_dummy_wav(path: Path, freq: float = 220.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(SR // 2, dtype=np.float32) / float(SR)
    sig = 0.2 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), sig, SR, subtype="PCM_16")


def test_build_p4_blind_pairs_balance_and_repeat_spacing() -> None:
    short_ids = [f"S{i:02d}" for i in range(10)]
    long_ids = [f"L{i:02d}" for i in range(10)]
    pairs, meta = p4l.build_p4_blind_pairs(short_ids, long_ids, seed=20261218)

    assert len(pairs) == 36
    g1_orig = [p for p in pairs if p["group"] == "f5_vs_studio" and not p.get("repeat_of")]
    g1_rep = [p for p in pairs if p["group"] == "f5_vs_studio" and p.get("repeat_of")]
    g2_orig = [p for p in pairs if p["group"] == "f5_vs_real" and not p.get("repeat_of")]
    g2_rep = [p for p in pairs if p["group"] == "f5_vs_real" and p.get("repeat_of")]

    assert len(g1_orig) == 20
    assert len(g1_rep) == 4
    assert len(g2_orig) == 10
    assert len(g2_rep) == 2

    # Balanced left/right presentation within f5_vs_studio strata and across f5_vs_real
    assert sum(p["left_is_a"] for p in g1_orig if p["stratum"] == "short") == 5
    assert sum(p["left_is_a"] for p in g1_orig if p["stratum"] == "long") == 5
    assert sum(p["left_is_a"] for p in g2_orig) == 5
    assert sum(p["stratum"] == "short" for p in g2_orig) == 5
    assert sum(p["stratum"] == "long" for p in g2_orig) == 5
    assert len(meta["f5_vs_real_short"]) == 5 and len(meta["f5_vs_real_long"]) == 5

    # Every repeat has swapped left_is_a and appears >= 5 positions after original
    pos = {p["id"]: i for i, p in enumerate(pairs)}
    by_id = {p["id"]: p for p in pairs}
    for r in g1_rep + g2_rep:
        orig = by_id[r["repeat_of"]]
        assert r["group"] == orig["group"]
        assert r["case"] == orig["case"]
        assert r["left_is_a"] != orig["left_is_a"]
        assert pos[r["id"]] >= pos[orig["id"]] + 5


def test_p4_listen_roundtrip_import_and_report(tmp_path: Path) -> None:
    short_cases = [{"id": f"S{i:02d}", "stratum": "short", "text": f"Short sentence {i}."} for i in range(10)]
    long_cases = [{"id": f"L{i:02d}", "stratum": "long", "text": f"Long sentence number {i}."} for i in range(10)]
    stim_p = tmp_path / "stimuli.json"
    mf_p = tmp_path / "manifest.json"
    write_json(stim_p, {"chosen": short_cases + long_cases})
    write_json(mf_p, {"trials": [], "enrollment": {"bdl": ["dummy.wav"]}})

    out_dir = tmp_path / "blind_bdl"
    for c in short_cases + long_cases:
        for arm, hz in ((p4l.STUDIO_ARM, 160.0), (p4l.REAL_ARM, 190.0), (p4l.F5_ARM, 220.0)):
            _write_dummy_wav(out_dir / "wavs" / c["id"] / f"{arm}.wav", freq=hz)

    html_p = tmp_path / "listen.html"
    spec = p4l.build_p4_listen_page(out_dir=out_dir, html_path=html_p, stimuli_path=stim_p, manifest_path=mf_p)
    html_txt = html_p.read_text(encoding="utf-8")
    assert p4l.STUDIO_ARM not in html_txt
    assert p4l.REAL_ARM not in html_txt
    assert p4l.F5_ARM not in html_txt
    assert len(spec["pairs"]) == 36
    assert len(spec["audio"]) == 50

    # Synthetic answers: pick F5_ARM on 17/20 f5_vs_studio and 7/10 f5_vs_real; 6/6 repeats consistent
    pref_by_id: dict[str, str] = {}
    g1_idx, g2_idx = 0, 0
    ans_map: dict[str, dict] = {}
    for p in spec["pairs"]:
        if not p.get("repeat_of"):
            if p["group"] == "f5_vs_studio":
                want_target = g1_idx < 17
                g1_idx += 1
            else:
                want_target = g2_idx < 7
                g2_idx += 1
            choice_key = p["target"] if want_target else (p["b"] if p["a"] == p["target"] else p["a"])
            pref_by_id[p["id"]] = choice_key
        else:
            choice_key = pref_by_id[p["repeat_of"]]
        side = "left" if p["left"] == choice_key else "right"
        ans_map[p["id"]] = {"choice": side, "plays_left": 1, "plays_right": 1, "ms": 2500}

    ans_p = tmp_path / "answers.json"
    ans_doc = {
        "schema": "en-nat-p4-blind-bdl-answers-v1",
        "fingerprint": spec["fingerprint"],
        "started": "2026-12-07T10:00:00Z",
        "finished": "2026-12-07T10:05:00Z",
        "answers": ans_map,
    }
    ans_p.write_text(json.dumps(ans_doc), encoding="utf-8")

    # Tampered fingerprint should be rejected
    bad_p = tmp_path / "bad_answers.json"
    bad_p.write_text(json.dumps({**ans_doc, "fingerprint": "bad"}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        p4l.import_p4_answers(out_dir, bad_p)

    human = p4l.import_p4_answers(out_dir, ans_p)
    assert len(human["rows"]) == 36
    rep = p4l.report_p4_blind(out_dir)
    assert rep["groups"]["f5_vs_studio"]["wins"] == 17
    assert rep["groups"]["f5_vs_studio"]["consistent_repeats"] == 4
    assert rep["groups"]["f5_vs_studio"]["verdict"] == "PASS"
    assert rep["groups"]["f5_vs_real"]["wins"] == 7
    assert rep["groups"]["f5_vs_real"]["consistent_repeats"] == 2
    assert rep["listener"]["consistent_repeats"] == 6


def test_p4_rms_listen_roundtrip_pass_and_fail(tmp_path: Path) -> None:
    short_cases = [{"id": f"S{i:02d}", "stratum": "short", "text": f"Short RMS {i}."} for i in range(10)]
    long_cases = [{"id": f"L{i:02d}", "stratum": "long", "text": f"Long RMS sentence {i}."} for i in range(10)]
    stim_p = tmp_path / "stimuli.json"
    mf_p = tmp_path / "manifest.json"
    write_json(stim_p, {"chosen": short_cases + long_cases})
    write_json(mf_p, {"trials": [], "enrollment": {"rms": ["dummy_rms.wav"], "bdl": ["dummy_bdl.wav"]}})

    out_dir = tmp_path / "blind_rms"
    for c in short_cases + long_cases:
        for arm, hz in ((p4l.STUDIO_ARM, 150.0), (p4l.F5_ARM, 200.0)):
            _write_dummy_wav(out_dir / "wavs" / c["id"] / f"{arm}.wav", freq=hz)

    html_p = tmp_path / "listen_rms.html"
    spec = p4l.build_p4_rms_listen_page(out_dir=out_dir, html_path=html_p, stimuli_path=stim_p, manifest_path=mf_p)
    html_txt = html_p.read_text(encoding="utf-8")
    assert p4l.STUDIO_ARM not in html_txt
    assert p4l.F5_ARM not in html_txt
    assert len(spec["pairs"]) == 24
    assert len(spec["audio"]) == 40

    def _run_case(n_wins: int) -> dict:
        pref_by_id: dict[str, str] = {}
        idx = 0
        ans_map: dict[str, dict] = {}
        for p in spec["pairs"]:
            if not p.get("repeat_of"):
                want_target = idx < n_wins
                idx += 1
                choice_key = p["target"] if want_target else (p["b"] if p["a"] == p["target"] else p["a"])
                pref_by_id[p["id"]] = choice_key
            else:
                choice_key = pref_by_id[p["repeat_of"]]
            side = "left" if p["left"] == choice_key else "right"
            ans_map[p["id"]] = {"choice": side, "plays_left": 1, "plays_right": 1, "ms": 2000}
        ans_doc = {
            "schema": "en-nat-p4-blind-rms-answers-v1",
            "fingerprint": spec["fingerprint"],
            "started": "2026-12-07T10:10:00Z",
            "finished": "2026-12-07T10:14:00Z",
            "answers": ans_map,
        }
        ans_p = tmp_path / f"ans_{n_wins}.json"
        ans_p.write_text(json.dumps(ans_doc), encoding="utf-8")
        p4l.import_p4_rms_answers(out_dir, ans_p)
        return p4l.report_p4_rms_gate20(out_dir)

    bad_p = tmp_path / "bad_rms.json"
    bad_p.write_text(json.dumps({"schema": "wrong", "fingerprint": spec["fingerprint"], "answers": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        p4l.import_p4_rms_answers(out_dir, bad_p)

    rep_pass = _run_case(16)
    assert rep_pass["gate"]["wins"] == 16
    assert rep_pass["gate"]["verdict"] == "PASS"
    assert rep_pass["listener"]["consistent_repeats"] == 4

    rep_fail = _run_case(14)
    assert rep_fail["gate"]["wins"] == 14
    assert rep_fail["gate"]["verdict"] == "FAIL"
