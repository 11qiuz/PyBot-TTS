"""Unit tests for RULER-R2 factor localization and blind A/B gates.

Pure unit tests (no model loading, no audio touched):
    D:\\Anaconda\\python.exe -B -m pytest tools/naturalness/test_ruler_r2_diag.py -q -p no:cacheprovider
"""

from collections import Counter

import pytest

from tools.naturalness.ruler_r2_diag import (
    GATE_THRESHOLD_20,
    R1_M15_OVERLAP,
    R1_M17_EXCLUDED,
    _select_m17_gate_cases,
    build_pairs_from_lists,
    one_sided_binomial_p,
    summarize_group,
)


def _fake_inputs():
    m15_ids = [f"LJ100-{i:04d}" for i in range(18)] + list(R1_M15_OVERLAP)
    m17_heldout = (
        [{"id": R1_M17_EXCLUDED[1], "text": "Excluded short."}]
        + [{"id": f"LJ200-{i:04d}", "text": f"Short sentence {i}."} for i in range(11)]
        + [{"id": R1_M17_EXCLUDED[0], "text": "Excluded long."}]
        + [{"id": f"LJ300-{i:04d}", "text": f"Long sentence {i}."} for i in range(11)]
    )
    factor_short = [f"FS-{i}" for i in range(4)]
    factor_long = [f"FL-{i}" for i in range(4)]
    return m15_ids, {"heldout": m17_heldout}, factor_short, factor_long


def test_m17_selection_excludes_r1_ids_and_balances_strata():
    _, m17_split, _, _ = _fake_inputs()
    chosen = _select_m17_gate_cases(m17_split)
    assert len(chosen) == 20
    ids = {c["id"] for c in chosen}
    assert not (ids & set(R1_M17_EXCLUDED))
    assert Counter(c["stratum"] for c in chosen) == {"short": 10, "long": 10}


def test_pair_builder_counts_reproducibility_and_repeats():
    m15_ids, m17_split, factor_short, factor_long = _fake_inputs()
    m17_cases = _select_m17_gate_cases(m17_split)
    first, meta1 = build_pairs_from_lists(m15_ids, m17_cases, factor_short, factor_long)
    second, meta2 = build_pairs_from_lists(m15_ids, m17_cases, factor_short, factor_long)
    assert first == second and meta1 == meta2
    assert len(first) == 74

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 68 and len(repeats) == 6

    assert Counter(p["group"] for p in main) == {
        "gate_m15_joint": 20,
        "gate_m17_centered": 20,
        "factor_clock_vs_base": 4,
        "factor_env_vs_clock": 4,
        "factor_src_vs_clock": 4,
        "factor_env_vs_src": 8,
        "factor_env_vs_shape": 4,
        "factor_full_vs_vowel_shape": 4,
    }
    assert sum(p["left_is_a"] for p in main) == 34

    by_id = {p["id"]: p for p in main}
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert first.index(r) >= len(main) // 2

    m15_overlap = [p for p in main if p["group"] == "gate_m15_joint" and p["meta"]["seen_in_r1"]]
    assert {p["case"] for p in m15_overlap} == set(R1_M15_OVERLAP)


def test_binomial_p_and_gate_threshold():
    assert one_sided_binomial_p(14, 20) == pytest.approx(0.057659149169921875)
    assert one_sided_binomial_p(15, 20) == pytest.approx(0.020694732666015625)
    assert one_sided_binomial_p(14, 20) >= 0.05
    assert one_sided_binomial_p(15, 20) < 0.05

    def fake_rows(wins, n=20):
        return [{"preferred": "t" if i < wins else "b", "target": "t"} for i in range(n)]

    s14 = summarize_group(fake_rows(14))
    s15 = summarize_group(fake_rows(15))
    assert (s14["wins"] >= GATE_THRESHOLD_20) is False
    assert (s15["wins"] >= GATE_THRESHOLD_20) is True
