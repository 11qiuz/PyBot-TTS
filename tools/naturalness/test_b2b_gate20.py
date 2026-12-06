"""Unit tests for B2b formal RULER-R1 20-pair blind gate builder and pass/fail verdicts."""

from collections import Counter
import json

import pytest

from tools.naturalness.m15_lj_data import write_json
from tools.naturalness import b2b_gate20 as g20


def test_b2b_gate20_pairs_balance_and_strict_repeat_order():
    short = [f"S{i}" for i in range(10)]
    long = [f"L{i}" for i in range(10)]
    first, meta1 = g20.build_pairs_from_cases(short, long)
    second, meta2 = g20.build_pairs_from_cases(short, long)
    assert first == second and meta1 == meta2
    assert len(first) == 24

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 20 and len(repeats) == 4
    assert Counter(p["stratum"] for p in main) == {"short": 10, "long": 10}
    for st in ("short", "long"):
        assert sum(p["left_is_a"] for p in main if p["stratum"] == st) == 5

    pos_by_id = {p["id"]: idx for idx, p in enumerate(first)}
    by_id = {p["id"]: p for p in main}
    assert Counter(r["stratum"] for r in repeats) == {"short": 2, "long": 2}
    assert len({r["repeat_of"] for r in repeats}) == 4
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert pos_by_id[r["id"]] >= pos_by_id[src["id"]] + 5


@pytest.mark.parametrize("wins_target,expected_verdict", [(16, "PASS"), (14, "FAIL")])
def test_b2b_gate20_pass_and_fail_verdicts(tmp_path, wins_target, expected_verdict):
    held = [{"id": f"H{i:02d}", "text": f"Sentence {i}."} for i in range(20)]
    split_path = tmp_path / "split.json"
    write_json(split_path, {"heldout": held})

    out = tmp_path / f"gate_{wins_target}"
    for h in held:
        for mode in ("b2b_high_resid", "baseline"):
            wav = out / "wavs" / h["id"] / f"{mode}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b"RIFFtest" + f"{h['id']}/{mode}".encode("ascii"))

    write_json(out / "result.json", {"summary": {"utmos22_delta_mean": 0.35}})

    html_path = tmp_path / f"gate_{wins_target}.html"
    g20.page(out, html_path, split_path=split_path)
    spec_data = json.loads((out / "listen_spec.json").read_text(encoding="utf-8"))
    assert len(spec_data["pairs"]) == 24
    assert len(spec_data["audio"]) == 40

    ans = {}
    main_seen = 0
    for i, p in enumerate(spec_data["pairs"]):
        if not p.get("repeat_of"):
            want = p["target"] if main_seen < wins_target else p["b"]
            main_seen += 1
            choice = "left" if want == p["left"] else "right"
        else:
            orig_choice = ans[p["repeat_of"]]["choice"]
            choice = "right" if orig_choice == "left" else "left"
        ans[p["id"]] = {"choice": choice, "plays_left": 1, "plays_right": 1, "ms": 7000 + i * 50}

    ans_path = tmp_path / f"ans_{wins_target}.json"
    ans_path.write_text(
        json.dumps({
            "schema": "b2b-gate20-answers-v1",
            "fingerprint": spec_data["fingerprint"],
            "started": "2026-12-06T00:00:00Z",
            "finished": "2026-12-06T00:05:00Z",
            "answers": ans,
        }),
        encoding="utf-8",
    )

    g20.import_answers(out, ans_path)
    rep = g20.report(out)
    assert rep["listener"]["pairs"] == 20
    assert rep["listener"]["consistent_repeats"] == 4
    assert rep["gate"]["wins"] == wins_target
    assert rep["gate"]["verdict"] == expected_verdict
    assert rep["gate"]["utmos22_mean_delta"] == pytest.approx(0.35)
