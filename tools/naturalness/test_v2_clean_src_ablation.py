"""Unit tests for V2 clean-source ablation pair builder and page/import/report cycle."""

from collections import Counter
import json

import pytest

from tools.naturalness.m15_lj_data import write_json
from tools.naturalness import v1_vocoder_audit as v1
from tools.naturalness import v2_clean_src_ablation as v2


def test_v2_pairs_counts_balance_and_strict_repeat_order():
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    first, meta1 = v2.build_pairs_from_cases(short, long)
    second, meta2 = v2.build_pairs_from_cases(short, long)
    assert first == second and meta1 == meta2
    assert len(first) == 45

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 40 and len(repeats) == 5
    assert Counter(p["group"] for p in main) == {c[0]: 8 for c in v2.CONTRASTS}
    for group, _, _ in v2.CONTRASTS:
        g_main = [p for p in main if p["group"] == group]
        assert sum(p["left_is_a"] for p in g_main) == 4

    pos_by_id = {p["id"]: idx for idx, p in enumerate(first)}
    by_id = {p["id"]: p for p in main}
    assert Counter(r["group"] for r in repeats) == Counter(v2.REPEAT_GROUPS)
    assert len({r["repeat_of"] for r in repeats}) == 5
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert pos_by_id[r["id"]] >= pos_by_id[src["id"]] + 6


def test_v2_page_import_report_round_trip(tmp_path, monkeypatch):
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    v1_out = tmp_path / "v1"
    out = tmp_path / "v2"
    modes = ("c0_no_lf", "c0_no_disp", "c0_no_apmod", "c0_no_jitshim", "pybot_c0", "stage10_clean_src", "baseline")

    for uid in short + long:
        for mode in modes:
            root = v1_out if mode in v2.ANCHOR_MODES else out
            wav = root / "wavs" / uid / f"{mode}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(b"RIFFtest" + f"{uid}/{mode}".encode("ascii"))

    rows = [
        {
            "id": uid,
            "utmos22": {
                "c0_no_lf": 2.90,
                "c0_no_disp": 2.85,
                "c0_no_apmod": 2.75,
                "c0_no_jitshim": 2.78,
                "pybot_c0": 2.70,
                "stage10_clean_src": 2.25,
                "baseline": 2.15,
            },
        }
        for uid in short + long
    ]
    write_json(out / "result.json", {"rows": rows})

    monkeypatch.setattr(v2, "_factor_cases", lambda: (short, long))
    monkeypatch.setattr(v1, "_wav_path", lambda base_out, uid, mode: base_out / "wavs" / uid / f"{mode}.wav")

    html_path = tmp_path / "PyBotTTS-V2-CleanSrc.html"
    v2.page(out, html_path, v1_out=v1_out)
    html_text = html_path.read_text(encoding="utf-8")
    assert "v2-clean-src-answers-v1" in html_text
    assert "v2_clean_src_answers.json" in html_text

    spec_data = json.loads((out / "listen_spec.json").read_text(encoding="utf-8"))
    assert len(spec_data["pairs"]) == 45
    assert len(spec_data["audio"]) == 56

    ans = {}
    for i, p in enumerate(spec_data["pairs"]):
        if not p.get("repeat_of"):
            want = p["target"] if p["group"] == "c0_no_lf_vs_c0" else p["b"]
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
            "ms": 6000 + i * 100,
        }

    ans_path = tmp_path / "v2_clean_src_answers.json"
    ans_path.write_text(
        json.dumps({
            "schema": "v2-clean-src-answers-v1",
            "fingerprint": spec_data["fingerprint"],
            "started": "2026-12-06T00:00:00Z",
            "finished": "2026-12-06T00:06:00Z",
            "answers": ans,
        }),
        encoding="utf-8",
    )

    v2.import_answers(out, ans_path)
    rep = v2.report(out)
    assert rep["listener"]["pairs"] == 40
    assert rep["listener"]["repeats"] == 5
    assert rep["listener"]["consistent_repeats"] == 4
    assert [x["repeat_id"] for x in rep["listener"]["inconsistent"]] == ["r2"]
    assert rep["groups"]["c0_no_lf_vs_c0"]["wins"] == 8
    assert rep["groups"]["c0_no_lf_vs_c0"]["p_one_sided"] == pytest.approx(1 / 256)
    assert rep["groups"]["c0_no_lf_vs_c0"]["utmos22_mean_delta"] == pytest.approx(0.20)
    assert rep["groups"]["stage10_clean_vs_base"]["wins"] == 0
    assert rep["groups"]["stage10_clean_vs_base"]["utmos22_mean_delta"] == pytest.approx(0.10)
