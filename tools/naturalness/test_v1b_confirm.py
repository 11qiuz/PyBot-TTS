"""Unit tests for V1b confirmation blind builder and page/import/report cycle."""

from collections import Counter
import json

import pytest

from tools.naturalness.m15_lj_data import write_json
from tools.naturalness import v1_vocoder_audit as v1
from tools.naturalness import v1b_confirm as v1b


def test_v1b_pairs_counts_balance_and_strict_repeat_order():
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    first, meta1 = v1b.build_pairs_from_cases(short, long)
    second, meta2 = v1b.build_pairs_from_cases(short, long)
    assert first == second and meta1 == meta2
    assert len(first) == 28

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 24 and len(repeats) == 4
    assert Counter(p["group"] for p in main) == {
        "synth_world_vs_pybot": 8,
        "ana_world_vs_pybot_on_wsyn": 8,
        "clean_src_vs_pybot_c0": 8,
    }
    for group in ("synth_world_vs_pybot", "ana_world_vs_pybot_on_wsyn", "clean_src_vs_pybot_c0"):
        g_main = [p for p in main if p["group"] == group]
        assert sum(p["left_is_a"] for p in g_main) == 4

    pos_by_id = {p["id"]: idx for idx, p in enumerate(first)}
    by_id = {p["id"]: p for p in main}
    assert Counter(r["group"] for r in repeats) == Counter(v1b.REPEAT_GROUPS)
    assert len({r["repeat_of"] for r in repeats}) == 4
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert pos_by_id[r["id"]] >= pos_by_id[src["id"]] + 4


def test_v1b_page_import_report_round_trip(tmp_path, monkeypatch):
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    v1_out = tmp_path / "v1"
    out = tmp_path / "v1b"
    modes = ("pybot_ana_world_syn", "pybot_c0", "world_c0", "pybot_c0_clean_src")

    for uid in short + long:
        for mode in modes:
            wav = v1_out / "wavs" / uid / f"{mode}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b"RIFFtest" + f"{uid}/{mode}".encode("ascii"))

    rows = [
        {
            "id": uid,
            "utmos22": {
                "pybot_ana_world_syn": 3.0,
                "pybot_c0": 2.7,
                "world_c0": 3.8,
                "pybot_c0_clean_src": 2.85,
            },
        }
        for uid in short + long
    ]
    write_json(v1_out / "result.json", {"rows": rows})

    monkeypatch.setattr(v1b, "_factor_cases", lambda: (short, long))
    monkeypatch.setattr(v1, "_wav_path", lambda base_out, uid, mode: base_out / "wavs" / uid / f"{mode}.wav")

    html_path = tmp_path / "PyBotTTS-V1b-Confirm.html"
    v1b.page(out, html_path, v1_out=v1_out)
    html_text = html_path.read_text(encoding="utf-8")
    assert "v1b-confirm-answers-v1" in html_text
    assert "v1b_confirm_answers.json" in html_text

    spec_data = json.loads((out / "listen_spec.json").read_text(encoding="utf-8"))
    assert len(spec_data["pairs"]) == 28
    assert len(spec_data["audio"]) == 32

    ans = {}
    for i, p in enumerate(spec_data["pairs"]):
        if not p.get("repeat_of"):
            if p["group"] == "synth_world_vs_pybot":
                want = p["target"]
            elif p["group"] == "ana_world_vs_pybot_on_wsyn":
                want = p["b"] if i % 2 == 0 else p["target"]
            else:
                want = p["b"]
            choice = "left" if want == p["left"] else "right"
        else:
            orig_choice = ans[p["repeat_of"]]["choice"]
            if p["id"] == "r1":
                choice = orig_choice  # same side -> flips target/base preference because sides are swapped
            else:
                choice = "right" if orig_choice == "left" else "left"
        ans[p["id"]] = {
            "choice": choice,
            "plays_left": 1,
            "plays_right": 1,
            "ms": 5000 + i * 100,
        }

    ans_path = tmp_path / "v1b_confirm_answers.json"
    ans_path.write_text(
        json.dumps({
            "schema": "v1b-confirm-answers-v1",
            "fingerprint": spec_data["fingerprint"],
            "started": "2026-12-06T00:00:00Z",
            "finished": "2026-12-06T00:05:00Z",
            "answers": ans,
        }),
        encoding="utf-8",
    )

    v1b.import_answers(out, ans_path)
    rep = v1b.report(out, v1_out=v1_out)
    assert rep["listener"]["pairs"] == 24
    assert rep["listener"]["repeats"] == 4
    assert rep["listener"]["consistent_repeats"] == 3
    assert [x["repeat_id"] for x in rep["listener"]["inconsistent"]] == ["r1"]
    assert rep["groups"]["synth_world_vs_pybot"]["wins"] == 8
    assert rep["groups"]["synth_world_vs_pybot"]["p_one_sided"] == pytest.approx(1 / 256)
    assert rep["groups"]["synth_world_vs_pybot"]["utmos22_mean_delta"] == pytest.approx(0.3)
    assert rep["groups"]["clean_src_vs_pybot_c0"]["wins"] == 0
    assert rep["groups"]["ana_world_vs_pybot_on_wsyn"]["utmos22_mean_delta"] == pytest.approx(0.8)
