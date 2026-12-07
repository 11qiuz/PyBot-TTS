"""Unit tests for the Step 3 20-sentence RULER-R1 blind gate (`en_nat_step3_gate20`)."""

from __future__ import annotations

import json
from pathlib import Path

from tools.naturalness.en_nat_step1 import DEV_KEYS, RULER_MANIFEST
from tools.naturalness.en_nat_step3_gate20 import (
    BASE_MODE,
    RULER_R1_STIMULI,
    TARGET_MODE,
    build_gate20_pairs,
    build_listen_page,
    import_answers,
    load_ruler_r1_cases,
    report_gate20,
)
from tools.naturalness.m14_data import normalized
from tools.naturalness.m15_lj_data import read_json, write_json


def test_load_ruler_r1_cases_no_overlap() -> None:
    short_cases, long_cases = load_ruler_r1_cases(speaker="bdl")
    assert len(short_cases) == 10
    assert len(long_cases) == 10
    mf = read_json(RULER_MANIFEST)
    dev_norm = {normalized(t["text"]) for t in mf["trials"] if t["key"] in DEV_KEYS}
    enr_norm = {normalized(Path(p).stem) for p in mf["enrollment"]["bdl"]}
    chosen_norm = {normalized(c["text"]) for c in short_cases + long_cases}
    assert not (chosen_norm & dev_norm)
    assert not (chosen_norm & enr_norm)


def test_build_gate20_pairs_balance_and_repeat_spacing() -> None:
    short_ids = [f"s{i:02d}" for i in range(10)]
    long_ids = [f"l{i:02d}" for i in range(10)]
    pairs, meta = build_gate20_pairs(short_ids, long_ids, seed=20261212)
    assert len(pairs) == 24
    assert meta == {"short": short_ids, "long": long_ids}

    main = [p for p in pairs if not p.get("repeat_of")]
    repeats = [p for p in pairs if p.get("repeat_of")]
    assert len(main) == 20
    assert len(repeats) == 4
    assert sum(1 for p in main if p["stratum"] == "short" and p["left_is_a"]) == 5
    assert sum(1 for p in main if p["stratum"] == "long" and p["left_is_a"]) == 5

    pos = {p["id"]: i for i, p in enumerate(pairs)}
    by_id = {p["id"]: p for p in pairs}
    for r in repeats:
        orig = by_id[r["repeat_of"]]
        assert pos[r["id"]] >= pos[orig["id"]] + 5
        assert r["left_is_a"] != orig["left_is_a"]


def _setup_dummy_gate_dir(tmp_path: Path) -> tuple[Path, Path, dict]:
    stim = read_json(RULER_R1_STIMULI)
    out_dir = tmp_path / "gate_out"
    for c in stim["chosen"]:
        uid = c["id"]
        for mode in (BASE_MODE, TARGET_MODE):
            w_p = out_dir / "wavs" / uid / f"{mode}.wav"
            w_p.parent.mkdir(parents=True, exist_ok=True)
            w_p.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    html_p = tmp_path / "listen_blind_bdl.html"
    spec = build_listen_page(speaker="bdl", out_dir=out_dir, html_path=html_p)
    return out_dir, html_p, spec


def test_build_listen_page_zero_leakage(tmp_path: Path) -> None:
    out_dir, html_p, spec = _setup_dummy_gate_dir(tmp_path)
    assert len(spec["pairs"]) == 24
    assert len(spec["audio"]) == 40
    raw = html_p.read_text(encoding="utf-8")
    assert spec["fingerprint"] in raw
    for forbidden in (
        TARGET_MODE,
        BASE_MODE,
        "male_s16",
        "multilingual",
        "LJ020-0090",
        "Studio_release",
    ):
        assert forbidden not in raw


def _write_synth_answers(
    path: Path,
    spec: dict,
    *,
    wins_target: int,
    consistent_repeats: int,
) -> None:
    main = [p for p in spec["pairs"] if not p.get("repeat_of")]
    repeats = [p for p in spec["pairs"] if p.get("repeat_of")]
    answers: dict[str, dict] = {}
    chosen_by_id: dict[str, str] = {}

    for idx, p in enumerate(main):
        want_target = idx < wins_target
        if want_target:
            choice = "left" if p["left"] == p["target"] else "right"
        else:
            choice = "right" if p["left"] == p["target"] else "left"
        chosen_by_id[p["id"]] = p["left"] if choice == "left" else p["right"]
        answers[p["id"]] = {"choice": choice, "plays_left": 1, "plays_right": 1, "ms": 2500}

    for idx, r in enumerate(repeats):
        orig_pref = chosen_by_id[r["repeat_of"]]
        if idx < consistent_repeats:
            choice = "left" if r["left"] == orig_pref else "right"
        else:
            choice = "right" if r["left"] == orig_pref else "left"
        answers[r["id"]] = {"choice": choice, "plays_left": 1, "plays_right": 1, "ms": 2200}

    write_json(
        path,
        {
            "schema": "en-nat-step3-gate20-bdl-answers-v1",
            "fingerprint": spec["fingerprint"],
            "started": "2026-12-07T00:00:00Z",
            "finished": "2026-12-07T00:10:00Z",
            "answers": answers,
        },
    )


def test_import_and_report_verdicts(tmp_path: Path) -> None:
    out_dir, _, spec = _setup_dummy_gate_dir(tmp_path)
    ans_p = tmp_path / "ans.json"

    _write_synth_answers(ans_p, spec, wins_target=16, consistent_repeats=4)
    import_answers(out_dir, ans_p, speaker="bdl")
    rep_pass = report_gate20(out_dir, speaker="bdl")
    assert rep_pass["gate"]["verdict"] == "PASS"
    assert rep_pass["gate"]["wins"] == 16
    assert rep_pass["listener"]["consistent_repeats"] == 4

    _write_synth_answers(ans_p, spec, wins_target=16, consistent_repeats=2)
    import_answers(out_dir, ans_p, speaker="bdl")
    rep_inc = report_gate20(out_dir, speaker="bdl")
    assert rep_inc["gate"]["verdict"] == "INCONCLUSIVE_LOW_CONSISTENCY"

    _write_synth_answers(ans_p, spec, wins_target=14, consistent_repeats=4)
    import_answers(out_dir, ans_p, speaker="bdl")
    rep_fail = report_gate20(out_dir, speaker="bdl")
    assert rep_fail["gate"]["verdict"] == "FAIL"
