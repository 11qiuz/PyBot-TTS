"""Unit tests for B2a source-factor 28-pair blind builder and page/import/report cycle."""

from collections import Counter
import json

import pytest

from tools.naturalness.m15_lj_data import write_json
from tools.naturalness import b2a_source_listen as b2a


def test_b2a_pairs_counts_balance_and_strict_repeat_order():
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    first, meta1 = b2a.build_pairs_from_cases(short, long)
    second, meta2 = b2a.build_pairs_from_cases(short, long)
    assert first == second and meta1 == meta2
    assert len(first) == 28

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 24 and len(repeats) == 4
    assert Counter(p["group"] for p in main) == {c[0]: 8 for c in b2a.CONTRASTS}
    for group, _, _ in b2a.CONTRASTS:
        g_main = [p for p in main if p["group"] == group]
        assert sum(p["left_is_a"] for p in g_main) == 4

    pos_by_id = {p["id"]: idx for idx, p in enumerate(first)}
    by_id = {p["id"]: p for p in main}
    assert Counter(r["group"] for r in repeats) == Counter(b2a.REPEAT_GROUPS)
    assert len({r["repeat_of"] for r in repeats}) == 4
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert pos_by_id[r["id"]] >= pos_by_id[src["id"]] + 4


def test_b2a_page_import_report_round_trip(tmp_path, monkeypatch):
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    b1_out = tmp_path / "b1"
    r2_out = tmp_path / "r2"
    out = tmp_path / "b2a"

    for uid in short + long:
        for mode in ("src_f0_only", "src_voicing_only"):
            wav = b1_out / "wavs" / uid / f"{mode}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b"RIFFtest" + f"{uid}/{mode}".encode("ascii"))
        for mode in ("clock", "full_bap"):
            wav = r2_out / "wavs" / uid / f"{mode}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b"RIFFtest" + f"{uid}/{mode}".encode("ascii"))

    rows = [
        {
            "id": uid,
            "utmos22": {
                "src_f0_only": 1.66,
                "src_voicing_only": 1.47,
                "full_bap": 1.36,
                "clock": 1.76,
            },
        }
        for uid in short + long
    ]
    write_json(b1_out / "result.json", {"rows": rows})

    monkeypatch.setattr(b2a, "_factor_cases", lambda: (short, long))
    monkeypatch.setattr(b2a, "_factor_wav_path", lambda uid, mode: r2_out / "wavs" / uid / f"{mode}.wav")

    html_path = tmp_path / "PyBotTTS-B2a-Source.html"
    b2a.page(out, html_path, b1_out=b1_out)
    html_text = html_path.read_text(encoding="utf-8")
    assert "b2a-source-answers-v1" in html_text
    assert "b2a_source_answers.json" in html_text

    spec_data = json.loads((out / "listen_spec.json").read_text(encoding="utf-8"))
    assert len(spec_data["pairs"]) == 28
    assert len(spec_data["audio"]) == 32

    ans = {}
    for i, p in enumerate(spec_data["pairs"]):
        if not p.get("repeat_of"):
            if p["group"] == "src_voicing_vs_clock":
                want = p["target"]
            elif p["group"] == "src_f0_vs_clock":
                want = p["target"] if i % 2 == 0 else p["b"]
            else:
                want = p["b"]
            choice = "left" if want == p["left"] else "right"
        else:
            orig_choice = ans[p["repeat_of"]]["choice"]
            if p["id"] == "r2":
                choice = orig_choice  # same side -> flips target/base preference because sides are swapped
            else:
                choice = "right" if orig_choice == "left" else "left"
        ans[p["id"]] = {
            "choice": choice,
            "plays_left": 1,
            "plays_right": 1,
            "ms": 5000 + i * 100,
        }

    ans_path = tmp_path / "b2a_source_answers.json"
    ans_path.write_text(
        json.dumps({
            "schema": "b2a-source-answers-v1",
            "fingerprint": spec_data["fingerprint"],
            "started": "2026-12-06T00:00:00Z",
            "finished": "2026-12-06T00:05:00Z",
            "answers": ans,
        }),
        encoding="utf-8",
    )

    b2a.import_answers(out, ans_path)
    rep = b2a.report(out, b1_out=b1_out)
    assert rep["listener"]["pairs"] == 24
    assert rep["listener"]["repeats"] == 4
    assert rep["listener"]["consistent_repeats"] == 3
    assert [x["repeat_id"] for x in rep["listener"]["inconsistent"]] == ["r2"]
    assert rep["groups"]["src_voicing_vs_clock"]["wins"] == 8
    assert rep["groups"]["src_voicing_vs_clock"]["p_one_sided"] == pytest.approx(1 / 256)
    assert rep["groups"]["src_voicing_vs_clock"]["utmos22_mean_delta"] == pytest.approx(-0.29)
    assert rep["groups"]["src_bap_vs_clock"]["wins"] == 0
    assert rep["groups"]["src_bap_vs_clock"]["utmos22_mean_delta"] == pytest.approx(-0.40)
