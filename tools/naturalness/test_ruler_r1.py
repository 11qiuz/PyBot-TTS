"""Unit tests for RULER-R1 statistics, control blending and blind pair construction.

No audio, models or corpora are touched:
    D:\\Anaconda\\python.exe -B -m pytest tools/naturalness/test_ruler_r1.py -q -p no:cacheprovider
"""

from collections import Counter
import math

import numpy as np
import pytest

from tools.naturalness.ruler_r1_stats import (
    binomial_threshold, grouped_bootstrap, ladder_monotonicity, mde, seed_sigma, spearman, wilson,
)


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4], [1, 1, 1, 1]) == 0.0
    # Ties use average ranks: x ranks [0,1,2,3], y ranks [0.5,0.5,2,3].
    assert spearman([1, 2, 3, 4], [5, 5, 6, 7]) == pytest.approx(0.9486833, abs=1e-6)


def test_ladder_monotonicity_direction():
    good = np.array([[4.0, 3.0, 2.0, 1.0], [3.5, 3.4, 3.0, 2.0]])
    bad = good[:, ::-1]
    assert ladder_monotonicity(good)["mean_rho"] == pytest.approx(1.0)
    assert ladder_monotonicity(good)["fully_monotone"] == 2
    assert ladder_monotonicity(bad)["mean_rho"] == pytest.approx(-1.0)


def test_grouped_bootstrap_brackets_mean_and_respects_groups():
    rng = np.random.default_rng(1)
    diffs = rng.normal(0.5, 0.1, size=20)
    groups = np.repeat(np.arange(10), 2)
    mean, lo, hi = grouped_bootstrap(diffs, groups, n=4000)
    assert lo < mean < hi
    assert mean == pytest.approx(diffs.mean())
    assert lo > 0
    same_mean, *_ = grouped_bootstrap(np.zeros(6), [0, 0, 1, 1, 2, 2], n=200)
    assert same_mean == 0.0


def test_wilson_interval():
    lo, hi = wilson(8, 10)
    assert 0.49 < lo < 0.50 and 0.94 < hi < 0.95
    assert all(math.isnan(v) for v in wilson(0, 0))


def test_mde_and_seed_sigma():
    assert mde(1.0, 20) == pytest.approx(2.8 / math.sqrt(20))
    retest = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    assert seed_sigma(retest) == 0.0
    noisy = np.array([[0.0, 1.0], [0.0, -1.0], [0.0, 1.0], [0.0, -1.0]])
    assert seed_sigma(noisy) == pytest.approx(np.std([-1, 1, -1, 1], ddof=1))


def test_binomial_threshold_matches_fallback_gate():
    assert binomial_threshold(20) == 15
    assert binomial_threshold(10) == 9


class _Ctrl:
    """Minimal stand-in for LarynxControl with the attributes ``blend`` touches."""

    def __init__(self, f0, voiced, env, bap, n_samples=100):
        self.f0_hz, self.voiced, self.log_env, self.bap, self.n_samples = f0, voiced, env, bap, n_samples

    def copy(self):
        return _Ctrl(self.f0_hz.copy(), self.voiced.copy(), self.log_env.copy(), self.bap.copy(), self.n_samples)


def _pair():
    rng = np.random.default_rng(3)
    ref = _Ctrl(np.array([100., 0., 120., 130.]), np.array([True, False, True, True]),
                rng.normal(size=(4, 5)), rng.uniform(size=(4, 6)))
    base = _Ctrl(np.array([110., 105., 0., 140.]), np.array([True, True, False, True]),
                 rng.normal(size=(4, 5)), rng.uniform(size=(4, 6)))
    return ref, base


def test_blend_endpoints_equal_sources():
    from tools.naturalness.ruler_r1_data import blend
    ref, base = _pair()
    for alpha, src in ((0.0, ref), (1.0, base)):
        out = blend(ref, base, alpha)
        np.testing.assert_allclose(out.log_env, src.log_env, atol=1e-12)
        np.testing.assert_allclose(out.bap, src.bap, atol=1e-12)
        np.testing.assert_allclose(out.f0_hz, src.f0_hz, rtol=1e-12)
        np.testing.assert_array_equal(out.voiced, src.voiced)


def test_blend_midpoints_interpolate_geometrically():
    from tools.naturalness.ruler_r1_data import blend
    ref, base = _pair()
    third = blend(ref, base, 1 / 3)
    assert third.f0_hz[0] == pytest.approx(math.exp((2 / 3) * math.log(100.) + (1 / 3) * math.log(110.)))
    np.testing.assert_array_equal(third.voiced, ref.voiced)
    np.testing.assert_array_equal(blend(ref, base, 2 / 3).voiced, base.voiced)
    with pytest.raises(ValueError):
        blend(ref, _Ctrl(np.zeros(3), np.zeros(3, bool), np.zeros((3, 5)), np.zeros((3, 6))), .5)


def _fake_manifest():
    stimuli, chosen = [], []
    for i in range(20):
        uid = f"LJ900-{i:04d}"
        chosen.append({"id": uid})
        for c in ("human", "ladder_0", "ladder_1", "ladder_2", "ladder_3"):
            stimuli.append({"key": f"ladder/{uid}/{c}", "group": "ladder", "case": uid, "condition": c})
    for t in range(10):
        for d in range(2):
            uid = f"LJ800-{t:02d}{d}"
            for c in ("human", "other_human", "base"):
                stimuli.append({"key": f"reread/{uid}/{c}", "group": "reread", "case": uid,
                                "condition": c, "text": f"repeat text {chr(97 + t) * 3}"})
    from tools.naturalness.ruler_r1_listen import HISTORY_PAIRS
    for study, arm, _ in HISTORY_PAIRS:
        for u in range(5):
            for c in ("baseline", arm):
                stimuli.append({"key": f"history:{study}/H{u}/{c}", "group": "history", "study": study,
                                "case": f"H{u}", "condition": c})
    return {"chosen": chosen, "stimuli": stimuli}


def test_blind_pairs_are_reproducible_and_balanced():
    from tools.naturalness.ruler_r1_listen import build_pairs
    manifest = _fake_manifest()
    first, second = build_pairs(manifest), build_pairs(manifest)
    assert first == second
    assert len(first) == 46
    main = [p for p in first if not p.get("repeat_of")]
    assert Counter(p["group"] for p in main) == {"ladder_adjacent": 12, "ladder_ends": 4, "human_vs_c0": 4,
                                                 "reread_vs_base": 6, "human_vs_human": 4, "history": 10}
    by_id = {p["id"]: p for p in main}
    for p in first:
        if p.get("repeat_of"):
            src = by_id[p["repeat_of"]]
            assert (p["a"], p["b"]) == (src["a"], src["b"]) and p["left_is_a"] != src["left_is_a"]
            assert first.index(p) >= len(main) // 2
    assert 12 <= sum(p["left_is_a"] for p in main) <= 28
