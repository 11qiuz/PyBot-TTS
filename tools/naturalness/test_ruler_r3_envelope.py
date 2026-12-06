"""Unit tests for RULER-R3 2x2 envelope decomposition and blind pair builder."""

from collections import Counter

from tools.naturalness.ruler_r3_envelope import REPEAT_GROUPS, build_pairs_from_cases


def test_r3_pair_builder_counts_balance_and_repeats():
    short = [f"S{i}" for i in range(4)]
    long = [f"L{i}" for i in range(4)]
    first, meta1 = build_pairs_from_cases(short, long)
    second, meta2 = build_pairs_from_cases(short, long)
    assert first == second and meta1 == meta2
    assert len(first) == 32

    main = [p for p in first if not p.get("repeat_of")]
    repeats = [p for p in first if p.get("repeat_of")]
    assert len(main) == 28 and len(repeats) == 4
    assert Counter(p["group"] for p in main) == {
        "level_vs_clock": 4,
        "level_vs_shape": 8,
        "env_vs_level": 8,
        "voiced_vs_unvoiced_level": 4,
        "level_voiced_vs_clock": 4,
    }
    assert sum(p["left_is_a"] for p in main) == 14

    by_id = {p["id"]: p for p in main}
    assert {r["group"] for r in repeats} == set(REPEAT_GROUPS)
    for r in repeats:
        src = by_id[r["repeat_of"]]
        assert (r["a"], r["b"]) == (src["a"], src["b"])
        assert r["left_is_a"] != src["left_is_a"]
        assert first.index(r) >= len(main) // 2
