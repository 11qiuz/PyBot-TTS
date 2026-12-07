"""Unit tests for Stage P5 dual-speaker US female blind listening module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from exp_20_pybot_larynx import SR
from tools.naturalness import en_nat_p5_listen as p5l
from tools.naturalness.m15_lj_data import write_json


def _write_dummy_wav(path: Path, freq: float = 220.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(SR // 2, dtype=np.float32) / float(SR)
    sig = 0.2 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), sig, SR, subtype="PCM_16")


def test_p5_listen_roundtrip_clb_and_slt(tmp_path: Path) -> None:
    short_cases = [{"id": f"S{i:02d}", "stratum": "short", "text": f"Short female {i}."} for i in range(10)]
    long_cases = [{"id": f"L{i:02d}", "stratum": "long", "text": f"Long female sentence {i}."} for i in range(10)]
    stim_p = tmp_path / "stimuli.json"
    mf_p = tmp_path / "manifest.json"
    write_json(stim_p, {"chosen": short_cases + long_cases})
    write_json(mf_p, {"trials": [], "enrollment": {"bdl": ["dummy_bdl.wav"]}})

    specs = {}
    for sp in ("clb", "slt"):
        out_dir = tmp_path / f"blind_{sp}"
        for c in short_cases + long_cases:
            for arm, hz in ((p5l.STUDIO_ARM, 195.0), (p5l.F5_ARM, 235.0)):
                _write_dummy_wav(out_dir / "wavs" / c["id"] / f"{arm}.wav", freq=hz)

        html_p = tmp_path / f"listen_{sp}.html"
        spec = p5l.build_p5_listen_page(sp, out_dir=out_dir, html_path=html_p, stimuli_path=stim_p, manifest_path=mf_p)
        specs[sp] = spec
        html_txt = html_p.read_text(encoding="utf-8")
        assert p5l.STUDIO_ARM not in html_txt
        assert p5l.F5_ARM not in html_txt
        assert f"en-nat-p5-blind-{sp}-answers-v1" in html_txt
        assert len(spec["pairs"]) == 24
        assert len(spec["audio"]) == 40

        orig = [p for p in spec["pairs"] if not p.get("repeat_of")]
        rep = [p for p in spec["pairs"] if p.get("repeat_of")]
        assert len(orig) == 20 and len(rep) == 4
        assert sum(p["left_is_a"] for p in orig if p["stratum"] == "short") == 5
        assert sum(p["left_is_a"] for p in orig if p["stratum"] == "long") == 5

        def _run_case(n_wins: int, *, inconsistent_repeats: int = 0) -> dict:
            pref_by_id: dict[str, str] = {}
            idx = 0
            rep_idx = 0
            ans_map: dict[str, dict] = {}
            for p in spec["pairs"]:
                if not p.get("repeat_of"):
                    want_target = idx < n_wins
                    idx += 1
                    choice_key = p["target"] if want_target else (p["b"] if p["a"] == p["target"] else p["a"])
                    pref_by_id[p["id"]] = choice_key
                else:
                    choice_key = pref_by_id[p["repeat_of"]]
                    if rep_idx < inconsistent_repeats:
                        choice_key = p["b"] if p["a"] == choice_key else p["a"]
                    rep_idx += 1
                side = "left" if p["left"] == choice_key else "right"
                ans_map[p["id"]] = {"choice": side, "plays_left": 1, "plays_right": 1, "ms": 2100}
            ans_doc = {
                "schema": f"en-nat-p5-blind-{sp}-answers-v1",
                "fingerprint": spec["fingerprint"],
                "started": "2026-12-07T12:00:00Z",
                "finished": "2026-12-07T12:04:00Z",
                "answers": ans_map,
            }
            ans_p = tmp_path / f"ans_{sp}_{n_wins}_{inconsistent_repeats}.json"
            ans_p.write_text(json.dumps(ans_doc), encoding="utf-8")
            p5l.import_p5_answers(sp, out_dir, ans_p)
            return p5l.report_p5_gate20(sp, out_dir)

        bad_p = tmp_path / f"bad_{sp}.json"
        bad_p.write_text(json.dumps({"schema": "wrong", "fingerprint": spec["fingerprint"], "answers": {}}), encoding="utf-8")
        with pytest.raises(ValueError, match="mismatch"):
            p5l.import_p5_answers(sp, out_dir, bad_p)

        rep_pass = _run_case(16)
        assert rep_pass["gate"]["verdict"] == "PASS"
        assert rep_pass["gate"]["wins"] == 16
        assert rep_pass["listener"]["consistent_repeats"] == 4

        rep_inc = _run_case(16, inconsistent_repeats=2)
        assert rep_inc["gate"]["verdict"] == "INCONCLUSIVE_LOW_CONSISTENCY"
        assert rep_inc["listener"]["consistent_repeats"] == 2

        rep_fail = _run_case(14)
        assert rep_fail["gate"]["verdict"] == "FAIL"
        assert rep_fail["gate"]["wins"] == 14

    assert specs["clb"]["fingerprint"] != specs["slt"]["fingerprint"]
